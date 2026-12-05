from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import operator
from time import perf_counter,sleep

from monai.data.utils import dense_patch_slices, compute_importance_map
import numpy as np
import torch

from .blocks import window_inputs
from .frozen_windows import weighted_windows, batch_diagnostics


def slab_layout(shape, patch, classes, budget):
    padded = tuple(max(a,b) for a,b in zip(shape,patch))
    plane = math.prod(padded[1:])
    per_depth = (classes+1)*plane*4
    minimum = patch[0]*per_depth
    if budget < minimum:
        raise MemoryError(f'原窗口的连续累积区需要{minimum}字节，当前额度为{budget}')
    depth = min(padded[0],budget//per_depth)
    return dict(padded=padded,depth=depth,bytes=depth*per_depth,minimum_bytes=minimum)


def ring_sections(begin, end, depth):
    while begin < end:
        offset = begin % depth
        stop = min(end,begin+depth-offset)
        yield slice(begin,stop),slice(offset,offset+stop-begin)
        begin = stop


def ring_overlap(left, right, depth):
    return any(max(a.start,b.start)<min(a.stop,b.stop)
        for _,a in ring_sections(*left,depth) for _,b in ring_sections(*right,depth))


class SlabWriter:
    def __init__(self, workspace, target, sums, counts, runtime, *, shape=None, consume=None):
        self.workspace,self.target,self.sums,self.counts,self.runtime = workspace,target,sums,counts,runtime
        self.shape = target.shape if target is not None else shape
        self.consume = consume
        self.completed,self.bytes,self.seconds = 0,0,0.

    def write(self, begin, end):
        begin,end = operator.index(begin),operator.index(end)
        if begin != self.completed:
            raise ValueError('已完成概率区域必须连续且只写一次')
        began = perf_counter()
        channels,full_depth,height,width = self.shape
        plane = height*width
        depth = len(self.counts) if self.consume is not None else self.counts.shape[0]
        for native,ring in ring_sections(begin,end,depth):
            if self.consume is not None:
                segments = ((slice(z,z+1),slice(z%len(self.counts),z%len(self.counts)+1)) for z in range(native.start,native.stop))
            else:
                segments = ((native,ring),)
            for native,ring in segments:
                self._write_region(native,ring,channels)
        self.completed = end
        self.seconds += perf_counter()-began
        self.workspace.progress('probability_slabs',end,self.shape[1],written_bytes=self.bytes)

    def _write_region(self,native,ring,channels):
        values = (self.sums[ring.start] if self.consume is not None else self.sums[:,ring]).reshape(channels,-1)
        counts = (self.counts[ring.start] if self.consume is not None else self.counts[ring]).reshape(-1)
        if self.consume is None:
            destination = self.target[:,native].reshape(channels,-1)
            if not np.shares_memory(destination,self.target):
                raise ValueError('概率写出区域必须保持连续视图')

        def compute(part):
            first,last = part
            weights = np.array(counts[first:last],copy=True)
            if not np.all(weights>0):
                raise ValueError('完成区域仍有未覆盖体素')
            current = np.array(values[:,first:last],copy=True)
            current /= weights
            if not np.isfinite(current).all():
                raise ValueError('概率累积包含非有限数值')
            return torch.from_numpy(current).softmax(0).numpy()

        def consume(part,result,ticket=None):
            first,last = part
            if self.consume is not None:
                self.consume(native,first,last,result)
                self.bytes += result.nbytes
                return
            # 2026-11-29，模型未提供，先心代码助手1-2：写入页面按公共预算保留，压力时统一刷盘。
            ticket = self.runtime.executor.wave_ticket if self.runtime is not None else ticket
            reservation = ticket.split_bytes(result.nbytes,'q_probability_written_pages') if ticket is not None else None
            self.workspace.write_probability(self.target,native,first,last,result,reservation)
            self.bytes += result.nbytes

        if self.runtime is not None:
            self.runtime.executor.linear((counts.size,),channels*16+32,compute,'q_frozen_softmax',consume=consume)
        else:
            step = max(1,self.workspace.block_bytes//(channels*16+32))
            for first in range(0,counts.size,step):
                part = first,min(first+step,counts.size)
                guard = None if getattr(self.workspace,'reserved_bytes',0) else self.workspace.guard
                reservation = (guard.client.reserve((part[1]-part[0])*(channels*16+32),purpose='q_frozen_softmax')
                               if guard is not None else nullcontext())
                with reservation as ticket:
                    consume(part,compute(part),ticket)
        if self.consume is not None:
            self.sums[ring.start].fill(0)
            self.counts[ring.start].fill(0)
        else:
            self.sums[:,ring] = 0
            self.counts[ring] = 0


def slab_probabilities(image, model, patch, classes, options, device, workspace,
                       runtime, slab_bytes, *, prefetch=False, asynchronous=False, consume=None):
    shape = tuple(image.shape[1:])
    layout = slab_layout(shape,patch,classes,slab_bytes)
    padded,depth = layout['padded'],layout['depth']
    before = tuple((b-a)//2 for a,b in zip(shape,padded))
    intervals = tuple(size if size==full else max(1,int(size*(1-options['overlap'])))
                      for size,full in zip(patch,padded))
    windows = dense_patch_slices(padded,patch,intervals)
    batch = options['window_batch']
    batch_state, report_batch = batch_diagnostics(workspace, device, batch)
    target = workspace.create('logits',(classes,*padded),np.float32) if consume is None else None
    if consume is None:
        sums = np.zeros((classes,depth,*padded[1:]),np.float32)
        counts = np.zeros((depth,*padded[1:]),np.float32)
    else:
        if classes*math.prod(padded[1:])*4>4*2**30:
            raise MemoryError('单个概率平面超过4GiB独立数组上限')
        sums = [np.zeros((classes,*padded[1:]),np.float32) for _ in range(depth)]
        counts = [np.zeros(padded[1:],np.float32) for _ in range(depth)]
    weight = compute_importance_map(tuple(patch),mode=options['blend'],device=device,dtype=torch.float32)
    cpu_weight = weight.cpu().numpy()
    writer = SlabWriter(workspace,target,sums,counts,runtime,shape=(classes,*padded),consume=consume)
    if runtime is not None:
        runtime.executor.flush_output = lambda:workspace.release(force=True,required_bytes=runtime.executor.bytes)
    pending,pending_region = None,None
    previous_depth,completed = 0,0
    network_seconds,merge_seconds,input_seconds,write_wait_seconds = 0.,0.,0.,0.
    with ThreadPoolExecutor(1) if prefetch else nullcontext() as reader, \
            ThreadPoolExecutor(1) if asynchronous else nullcontext() as output:
        # 同一深度的窗口组成批次，完成区域始终先于下一深度的写入提交。
        groups = []
        for section in windows:
            if not groups or len(groups[-1])==batch or groups[-1][0][0].start!=section[0].start:
                groups.append([])
            groups[-1].append(section)
        allow_prefetch = reader is not None
        incoming = reader.submit(window_inputs,image,groups[0],before,shape) if reader else None
        def pause_inputs():
            if incoming is not None:
                incoming.result()
            if runtime is not None:
                runtime.executor.companion_threads = 0

        def resume_inputs():
            nonlocal allow_prefetch
            if runtime is not None:
                threads = runtime.executor.cpu.request(1+int(reader is not None))
                while threads<1:
                    workspace.guard.checkpoint()
                    sleep(.25)
                    threads = runtime.executor.cpu.request(1+int(reader is not None))
                allow_prefetch = reader is not None and threads>1
                runtime.executor.companion_threads = 1+int(allow_prefetch)

        def wait_pending():
            # 主计算和预取停止后，写入可独占一个CPU名额，避免额度缩减后相互等待。
            pause_inputs()
            pending.result()
            resume_inputs()
        done = 0
        for index,sections in enumerate(groups):
            section = sections[0]
            if section[0].start != previous_depth:
                began = perf_counter()
                if pending is not None:
                    wait_pending()
                write_wait_seconds += perf_counter()-began
                end = section[0].start
                pending_region = completed,end
                if output:
                    pending = output.submit(writer.write,completed,end)
                else:
                    pause_inputs()
                    writer.write(completed,end)
                    resume_inputs()
                    pending = None
                completed,previous_depth = end,end
            with workspace.boundary(),torch.inference_mode():
                began = perf_counter()
                array = incoming.result() if incoming is not None else window_inputs(image,sections,before,shape)
                incoming = None
                if allow_prefetch and index+1<len(groups):
                    incoming = reader.submit(window_inputs,image,groups[index+1],before,shape)
                input_seconds += perf_counter()-began
                if pending is not None and ring_overlap((section[0].start,section[0].stop),pending_region,depth):
                    began = perf_counter()
                    wait_pending()
                    pending = None
                    write_wait_seconds += perf_counter()-began
                began = perf_counter()
                for offset,weighted,batch in weighted_windows(array,model,weight,device,classes,patch,batch,
                        report=report_batch):
                    network_seconds += perf_counter()-began
                    began = perf_counter()
                    for section,value in zip(sections[offset:offset+len(weighted)],weighted):
                        for native,ring in ring_sections(section[0].start,section[0].stop,depth):
                            source = slice(native.start-section[0].start,native.stop-section[0].start)
                            target_section = ring,*section[1:]
                            if consume is None:
                                sums[(slice(None),*target_section)] += value[:,source]
                                counts[target_section] += cpu_weight[source]
                            else:
                                for z in range(native.start,native.stop):
                                    current = z-section[0].start
                                    sums[z%depth][(slice(None),*section[1:])] += value[:,current]
                                    counts[z%depth][section[1:]] += cpu_weight[current]
                    merge_seconds += perf_counter()-began
                    began = perf_counter()
                del array,weighted,value
            done += len(sections)
            workspace.progress('sliding_window',done,len(windows),slab_bytes=layout['bytes'],window_batch=batch,
                input_wait_seconds=input_seconds,network_seconds=network_seconds,merge_seconds=merge_seconds,
                write_wait_seconds=write_wait_seconds,written_bytes=writer.bytes,**batch_state)
        if pending is not None:
            wait_pending()
        pause_inputs()
        writer.write(completed,padded[0])
    if writer.bytes != math.prod(padded)*classes*4:
        raise ValueError('最终概率数组未完整写出或发生重复写出')
    workspace.progress('slabs_completed',len(windows),len(windows),slab_bytes=layout['bytes'],
        written_bytes=writer.bytes,write_seconds=writer.seconds,release_seconds=workspace.flush_seconds)
    if consume is not None:
        return None
    crop = tuple(slice(b,b+n) for b,n in zip(before,shape))
    return target[(slice(None),*crop)]
