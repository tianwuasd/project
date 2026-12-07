# 2026-12-07，N1：真实双卡原生微调、共同梯度和逐rank完整随机状态。
import math
import json
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from hc06.native import FUSION_MODULES, native_forward_loss
from hc06.native_experiment import NativeExperimentSession, capture_rng, restore_rng


def device_identity(device):
    if device.type == 'cpu':
        # 本机Gloo参数/完整状态组件；正式配置仍严格要求双CUDA。
        return dict(type='cpu',backend=dist.get_backend())
    return dict(type=device.type,capability=list(torch.cuda.get_device_capability(device)),
                name=torch.cuda.get_device_name(device),nccl=list(torch.cuda.nccl.version()))


class DistributedSession(NativeExperimentSession):
    def __init__(self, model, *, learning_rate, precision, max_updates, max_attempts):
        if not dist.is_initialized() or dist.get_world_size() != 2:
            raise RuntimeError('ddp2 Session要求已初始化的两个真实rank')
        if precision not in ('fp32','bf16'):
            raise ValueError('ddp2训练合同仅支持FP32或BF16')
        super().__init__(model, learning_rate=learning_rate, precision=precision,
                         max_updates=max_updates, max_attempts=max_attempts)
        self.rank = dist.get_rank()
        self.training_spec['distributed'] = dict(protocol='voxtell-ddp2-v1',world_size=2,
            local_batch=1,global_batch=2,gradient_reduction='mean-case-query-loss')
        self.parallel = DistributedDataParallel(model,
            device_ids=[self.device.index] if self.device.type == 'cuda' else None,
            broadcast_buffers=False,find_unused_parameters=True)

    def step(self, *, image, text_embeddings, targets, known, valid_voxels):
        if self.attempts >= self.max_attempts or self.updates >= self.max_updates:
            raise RuntimeError('ddp2已达到明确累计更新/尝试上限')
        if image.shape[0] != 1 or targets.shape[1] != 1 or not bool(known.all()):
            raise ValueError('ddp2每rank必须恰好一个已知case/query')
        self._checkpoint_ready = False
        for name,module in self.model.named_modules():
            module.training = self.training_modes[name]
        self.attempts += 1
        self.optimizer.zero_grad(set_to_none=True)
        mark = perf_counter()
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.precision == 'bf16'):
            logits,loss = native_forward_loss(self.parallel,image,text_embeddings,targets,known,valid_voxels)
        loss.backward()
        parameters = [(name,p) for name,p in self.model.named_parameters() if p.requires_grad and p.grad is not None]
        if not parameters:
            raise RuntimeError('真实DDP forward没有可训练参数梯度')
        norms = torch._foreach_norm([p.grad for _,p in parameters],float('inf'))
        total_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for _,p in parameters],2)),2)
        inspected = dict(zip((name for name,_ in parameters),
                            torch.stack([*norms]).detach().cpu().tolist()))
        gradients = {}
        for prefix in ('encoder','decoder',*FUSION_MODULES):
            values = [value for name,value in inspected.items() if name.startswith(prefix+'.')]
            gradients[prefix] = dict(tensors=len(values),finite=all(math.isfinite(x) for x in values),
                                     nonzero_tensors=sum(x != 0 for x in values))
        invalid = (not bool(torch.isfinite(loss.detach())) or
                   not bool(torch.isfinite(total_norm)) or
                   not all(item['finite'] for item in gradients.values()) or
                   any(not gradients[name]['nonzero_tensors'] for name in self.required_gradient_prefixes))
        failure = torch.tensor(int(invalid),dtype=torch.int32,device=self.device)
        dist.all_reduce(failure,op=dist.ReduceOp.MAX)
        if failure.item():
            raise FloatingPointError('至少一个rank的loss/梯度非有限或必需模块无梯度，未更新')
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),12,error_if_nonfinite=True)
        probes = {prefix:next(p for name,p in parameters if name.startswith(prefix+'.'))
                  for prefix,item in gradients.items() if item['tensors']}
        previous = {name:p.detach().reshape(-1)[:256].clone() for name,p in probes.items()}
        self.optimizer.step()
        print(json.dumps(dict(event='voxtell_ddp_optimizer_step_completed',rank=self.rank,
                              updates=self.updates,attempts=self.attempts)),flush=True)
        differences = torch.stack([(p.detach().reshape(-1)[:256]-previous[name]).abs().max()
                                   for name,p in probes.items()]).cpu().tolist()
        mean_loss = loss.detach().to(torch.float64)
        dist.all_reduce(mean_loss,op=dist.ReduceOp.SUM)
        progress = [None,None]
        dist.all_gather_object(progress,(self.updates,self.attempts))
        if len(set(progress)) != 1:
            raise RuntimeError('两个rank的真实optimizer进度不一致')
        self._checkpoint_ready = True
        return dict(attempt=self.attempts,completed_updates=self.updates,optimizer_step_called=True,
            loss=mean_loss.item()/2,rank_loss=float(loss.detach()),seconds=perf_counter()-mark,
            rank=self.rank,world_size=2,local_batch=1,global_batch=2,gradients=gradients,
            parameter_probe_max_abs_delta=dict(zip(probes,differences)),
            parameter_probe_elements={name:p.numel() for name,p in previous.items()},
            device=str(self.device),precision=self.precision,output_shape=list(logits.shape))

    def save_checkpoint(self, output_path, *, contract, sampler_state, extra_state,
                        scheduler_state=None, overwrite=False):
        gathered = [None,None]
        dist.all_gather_object(gathered,dict(rank=self.rank,rng=capture_rng(self.device),
            device=device_identity(self.device),updates=self.updates,attempts=self.attempts,sampler_state=sampler_state))
        if any(item['rank'] != rank or item['updates'] != self.updates or item['attempts'] != self.attempts or
               item['sampler_state'] != sampler_state for rank,item in enumerate(gathered)):
            raise ValueError('保存前两rank的采样/更新进度不同')
        result = None
        if self.rank == 0:
            result = super().save_checkpoint(output_path,contract=contract,sampler_state=sampler_state,
                extra_state=dict(extra_state,distributed_state=dict(world_size=2,ranks=gathered)),
                scheduler_state=scheduler_state,overwrite=overwrite)
        values = [result]
        dist.broadcast_object_list(values,src=0)
        return values[0]

    def restore_state(self, checkpoint, *, contract):
        if checkpoint['training_spec'].get('distributed') != self.training_spec['distributed']:
            raise ValueError('ddp2不得跨world/归约或从旧单卡恢复')
        distributed = checkpoint['extra_state']['distributed_state']
        ranks = distributed['ranks']
        if distributed['world_size'] != 2 or len(ranks) != 2 or any(
                item['rank'] != rank or item['updates'] != checkpoint['updates'] or
                item['attempts'] != checkpoint['attempts'] or item['sampler_state'] != checkpoint['sampler_state']
                for rank,item in enumerate(ranks)):
            raise ValueError('检查点缺少完整两rank随机状态/进度')
        if ranks[self.rank]['device'] != device_identity(self.device):
            raise ValueError('ddp2恢复设备架构/NCCL版本不同，需要独立实验迁移合同')
        values = super().restore_state(checkpoint,contract=contract)
        restore_rng(ranks[self.rank]['rng'],self.device)
        values['extra_state'] = {key:value for key,value in values['extra_state'].items()
                                 if key != 'distributed_state'}
        return values

    def close(self):
        self.parallel = None
        super().close()
