import math

import torch

from ..observability.events import event


def select_window_batch(device, patch, classes, reserve_bytes, max_batch=8):
    device = torch.device(device)
    if type(max_batch) is not int or max_batch < 1 or len(patch) != 3 or min(patch) < 1 or classes < 1:
        raise ValueError('窗口批量、读取尺寸及类别数必须为正数')
    if device.type != 'cuda':
        return 1
    free,total = torch.cuda.mem_get_info(device)
    usable = max(0,free-max(reserve_bytes,int(total*.1)))
    per_window = math.prod(patch)*(classes*16+128)
    return int(max(1,min(max_batch,usable//per_window)))


def window_buffer_bytes(patch, classes, batch=1):
    return int(math.prod(patch) * (classes + 2) * 4 * batch)


def window_options(device, patch, classes, execution, block_bytes):
    device = torch.device(device)
    reserve = execution.get('vram_reserve_bytes', 2**30)
    if device.type == 'cuda':
        reserve = max(reserve, int(torch.cuda.get_device_properties(device).total_memory *
                                  execution.get('vram_reserve_fraction', .1)))
    # 同时容纳输入复制及返回CPU的加权输出，增加GPU并发时不扩大CPU块额度。
    host_window = window_buffer_bytes(patch, classes)
    if block_bytes < host_window:
        raise MemoryError(f'单窗口CPU输入及返回缓冲至少需要{host_window}字节，当前块额度{block_bytes}字节')
    maximum = int(min(8, block_bytes // host_window))
    batch = select_window_batch(device, patch, classes, reserve, maximum)
    return dict(overlap=.5, blend='gaussian', window_batch=batch, adaptive=True)


def batch_diagnostics(workspace, device, batch):
    state = dict(selected_window_batch=batch, safe_window_batch=batch, oom_retries=0)
    identity = workspace.owner['identity']
    case = identity.get('case_id', identity.get('case'))

    def report(**fields):
        state['oom_retries'] += 1
        state['safe_window_batch'] = fields['retry_batch']
        event(workspace.config['run_dir'], 'q_window_batch_reduced', case_id=case,
              device=str(device), **state, **fields)

    event(workspace.config['run_dir'], 'q_window_batch_selected', case_id=case,
          device=str(device), **state)
    return state, report


def network_output(model, inputs):
    values = model(inputs)
    return values[0] if isinstance(values,(tuple,list)) else values


def parallel_windows(model, inputs, weight, device):
    current = torch.cuda.current_stream(device)
    streams = [torch.cuda.Stream(device=device) for _ in range(len(inputs))]
    values = []
    try:
        for index,stream in enumerate(streams):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # 保持原单窗口卷积形状，用独立流并发处理同一批窗口。
                values.append((network_output(model,inputs[index:index+1])*weight).float())
                inputs.record_stream(stream)
    finally:
        for stream in streams:
            current.wait_stream(stream)
    return torch.cat(values,0)


def weighted_windows(array, model, weight, device, classes, patch, batch, *, retry_oom=True, report=None):
    cursor = 0
    while cursor < len(array):
        size = min(batch,len(array)-cursor)
        failed = False
        try:
            with torch.inference_mode():
                inputs = torch.from_numpy(array[cursor:cursor+size]).to(device)
                values = parallel_windows(model,inputs,weight,device) if retry_oom and device.type=='cuda' and size>1 \
                    else (network_output(model,inputs)*weight).float()
                if tuple(values.shape)!=(size,classes,*patch) or not torch.isfinite(values).all():
                    raise ValueError('冻结窗口的输出尺寸或数值无效')
                result = values.cpu().numpy()
                del values,inputs
        except torch.cuda.OutOfMemoryError:
            if not retry_oom or device.type!='cuda' or size==1:
                raise
            failed = True
        if failed:
            # 失败的前向未写入累积区，缩小批量后从同一窗口重试。
            inputs = values = None
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            batch = max(1,size//2)
            if report is not None:
                report(previous_batch=size, retry_batch=batch, window_offset=cursor,
                       reason='cuda_out_of_memory')
            continue
        yield cursor,result,batch
        cursor += size
