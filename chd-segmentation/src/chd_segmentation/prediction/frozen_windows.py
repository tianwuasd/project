import math

import torch


def select_window_batch(device, patch, classes, reserve_bytes, max_batch=8):
    if device.type != 'cuda':
        return 1
    free,total = torch.cuda.mem_get_info(device)
    usable = max(0,free-max(reserve_bytes,int(total*.1)))
    per_window = math.prod(patch)*(classes*16+128)
    return max(1,min(max_batch,usable//per_window))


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


def weighted_windows(array, model, weight, device, classes, patch, batch, *, retry_oom=True):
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
            continue
        yield cursor,result,batch
        cursor += size
