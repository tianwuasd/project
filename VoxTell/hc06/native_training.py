import math
from time import perf_counter

import torch

from hc06.native import FUSION_MODULES, native_forward_loss
from hc06.execution_contract import validate_training_device

# 2026-12-02；模型未提供；先心代码助手5；CHT消费的单卡原生训练步骤。
# 2026-12-04；模型未提供；先心代码助手5；显式CPU FP32路径，CUDA数值及累计上限保持。
# 2026-12-06；模型未提供；先心代码助手5；更新前梯度与更新后probe分别合并传输，保留框架保护。
class NativeTrainingSession:
    def __init__(self, model, *, learning_rate, precision, max_updates, max_attempts):
        self._validate_limits(max_updates, max_attempts)
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('learning_rate必须为正')
        self.model = model
        self.device = next(model.parameters()).device
        validate_training_device(str(self.device), precision)
        if self.device.type == 'cuda' and precision == 'bf16':
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError('当前CUDA设备不支持所声明的BF16训练')
        self.precision = precision
        self.max_updates = max_updates
        self.max_attempts = max_attempts
        self.updates = 0
        self.attempts = 0
        self.required_gradient_prefixes = tuple(
            prefix for prefix in ('encoder', 'decoder', *FUSION_MODULES)
            if any(name.startswith(prefix + '.') and parameter.requires_grad
                   for name, parameter in model.named_parameters()))
        if not self.required_gradient_prefixes:
            raise ValueError('当前原生模型没有可训练模块')
        self.optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=learning_rate, momentum=0.99, nesterov=True,
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=precision == 'fp16')
        self._step_hook = self.optimizer.register_step_post_hook(self._updated)

    @staticmethod
    def _validate_limits(max_updates, max_attempts):
        if (type(max_updates) is not int or type(max_attempts) is not int
                or max_updates not in (1, 2) or max_attempts not in (1, 2)
                or max_updates > max_attempts):
            raise ValueError('短流程累计成功更新和尝试次数各最多2次')

    def _updated(self, optimizer, args, kwargs):
        self.updates += 1

    def close(self):
        self._step_hook.remove()

    def step(self, *, image, text_embeddings, targets, known, valid_voxels):
        if self.attempts >= self.max_attempts or self.updates >= self.max_updates:
            raise RuntimeError('短流程已达到获准的尝试或更新上限')
        self.attempts += 1
        self.optimizer.zero_grad(set_to_none=True)
        started = perf_counter()
        dtype = torch.float16 if self.precision == 'fp16' else torch.bfloat16
        with torch.autocast(self.device.type, dtype=dtype, enabled=self.precision != 'fp32'):
            logits, loss = native_forward_loss(
                self.model, image, text_embeddings, targets, known, valid_voxels)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        parameters = [(name, p) for name, p in self.model.named_parameters()
                      if p.requires_grad and p.grad is not None]
        if not parameters:
            raise RuntimeError('原生forward未给任何可训练参数梯度')
        # infinity norm检测真实元素有限性，避免把有限元素L2溢出误报为元素NaN。
        magnitudes = torch._foreach_norm([p.grad for _, p in parameters], float('inf'))
        checked = torch.stack([loss.detach().float(), *magnitudes]).detach().cpu().tolist()
        if not math.isfinite(checked[0]):
            raise FloatingPointError('原生loss出现非有限值，未执行optimizer更新')
        inspected = {name: value for (name, _), value in zip(parameters, checked[1:])}
        gradients = {}
        for prefix in ('encoder', 'decoder', *FUSION_MODULES):
            values = [value for name, value in inspected.items() if name.startswith(prefix + '.')]
            gradients[prefix] = dict(
                tensors=len(values), finite=all(math.isfinite(value) for value in values),
                nonzero_tensors=sum(value != 0 for value in values),
            )
        if not all(item['finite'] for item in gradients.values()):
            raise FloatingPointError('反向传播出现非有限梯度，未执行optimizer更新')
        for name in self.required_gradient_prefixes:
            if not gradients[name]['nonzero_tensors']:
                raise RuntimeError(f'原生训练模块未获得非零梯度：{name}')
        # 保留PyTorch原裁剪和更新前非有限总norm检查；其内部同步单独披露。
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 12, error_if_nonfinite=True)
        before_updates = self.updates
        probes = {prefix: next(p for name, p in self.model.named_parameters()
                              if name.startswith(prefix + '.') and p.requires_grad and p.grad is not None)
                  for prefix, item in gradients.items() if item['tensors']}
        old = {name: value.detach().reshape(-1)[:256].clone() for name, value in probes.items()}
        self.scaler.step(self.optimizer)
        self.scaler.update()
        differences = torch.stack([(value.detach().reshape(-1)[:256] - old[name]).abs().max()
                                   for name, value in probes.items()]).cpu().tolist()
        return dict(
            attempt=self.attempts, completed_updates=self.updates,
            optimizer_step_called=self.updates > before_updates,
            loss=checked[0], seconds=perf_counter() - started,
            gradients=gradients,
            required_gradient_prefixes=self.required_gradient_prefixes,
            parameter_probe_max_abs_delta=dict(zip(probes, differences)),
            parameter_probe_elements={name: value.numel() for name, value in old.items()},
            device=str(self.device), precision=self.precision,
            synchronization_policy=dict(explicit_diagnostic_host_payloads=2, explicit_cuda_synchronize=False,
                framework_guards_preserved=['known_target_loss', 'clip_grad_norm_(error_if_nonfinite=True)',
                                            'GradScaler.step/update']),
            cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated(self.device)
                                       if self.device.type == 'cuda' else None),
            cuda_peak_reserved_bytes=(torch.cuda.max_memory_reserved(self.device)
                                      if self.device.type == 'cuda' else None),
            output_shape=tuple(logits.shape),
        )
