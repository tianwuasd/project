import torch
import torch.distributed as dist


def all_states(value):
    if not dist.is_initialized():
        return [value]
    values = [None]*dist.get_world_size()
    dist.all_gather_object(values,value)
    return values


def synchronize_gradients(model):
    if not dist.is_initialized():
        return
    # 2026-11-29，模型未提供，代码助手3：按设备汇总存在标志，按类型汇总梯度。
    devices = {}
    for parameter in model.parameters():
        if parameter.requires_grad:
            devices.setdefault(parameter.device, []).append(parameter)
    for device, parameters in devices.items():
        present = torch.tensor([p.grad is not None for p in parameters], device=device, dtype=torch.int32)
        dist.all_reduce(present, op=dist.ReduceOp.SUM)
        groups = {}
        for parameter, active in zip(parameters, present.cpu().tolist(), strict=True):
            if active:
                groups.setdefault(parameter.dtype, []).append(parameter)
        for parameters in groups.values():
            flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                              for p in parameters])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            offset = 0
            for parameter in parameters:
                parameter.grad = flat[offset:offset+parameter.numel()].view_as(parameter)
                offset += parameter.numel()


def distributed_backend(device,requested=None):
    kind = torch.device(device).type
    if kind not in ('cpu','cuda') or requested not in (None,'gloo','nccl'):
        raise ValueError('分布式设备或显式后端无效')
    selected = requested if requested is not None else 'nccl' if kind=='cuda' else 'gloo'
    if kind=='cpu' and selected!='gloo':
        raise ValueError('CPU执行需要Gloo后端')
    if selected=='nccl' and not dist.is_nccl_available():
        raise RuntimeError('当前Torch未提供NCCL；需要显式选择真实可用的后端')
    if selected=='gloo' and not dist.is_gloo_available():
        raise RuntimeError('当前Torch未提供Gloo')
    if kind=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('当前Torch没有可用的CUDA设备')
    if kind not in dist.Backend.backend_capability[selected]:
        raise RuntimeError('所选后端未声明支持当前设备')
    return selected
