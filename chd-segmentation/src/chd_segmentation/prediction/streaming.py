# 2026-12-03｜模型未提供｜代码助手1-2｜完成平面消费与原图连续恢复。
import math

import numpy as np
from scipy.ndimage import map_coordinates
from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis

from ..models.stunet.streaming import tiles


class ProbabilityPlanes:
    def __init__(self, shape, padded, classes, consume):
        self.shape,self.padded = tuple(shape),tuple(padded)
        self.before = tuple((p-n)//2 for p,n in zip(padded,shape))
        self.buffer = np.empty((classes,*padded[1:]),np.float32)
        self.cursor,self.completed,self.consume = 0,0,consume

    def __call__(self, native, first, last, values):
        plane = math.prod(self.padded[1:])
        begin,end = native.start*plane+first,native.start*plane+last
        if begin!=self.cursor or values.shape!=(self.buffer.shape[0],end-begin):
            raise ValueError('概率平面流不连续或尺寸不同')
        offset = 0
        while begin<end:
            depth,within = divmod(begin,plane)
            amount = min(end-begin,plane-within)
            self.buffer.reshape(self.buffer.shape[0],-1)[:,within:within+amount] = values[:,offset:offset+amount]
            begin,offset = begin+amount,offset+amount
            if within+amount==plane:
                current = depth-self.before[0]
                if 0<=current<self.shape[0]:
                    crop = tuple(slice(b,b+n) for b,n in zip(self.before[1:],self.shape[1:]))
                    self.consume(current,self.buffer[(slice(None),*crop)])
                    self.completed += 1
        self.cursor = end

    def finish(self):
        if self.cursor!=math.prod(self.padded) or self.completed!=self.shape[0]:
            raise ValueError('概率平面流未完成全部原图体素')


class NativePlaneRestore:
    def __init__(self, source_shape, channels, entry, workspace):
        self.source_shape,self.channels = tuple(source_shape),channels
        if 2*channels*math.prod(self.source_shape[1:])*np.dtype(np.float32).itemsize>4*2**30:
            raise MemoryError('原图恢复双平面数组超过4GiB独立数组上限')
        self.entry,self.workspace = entry,workspace
        self.shape = tuple(map(int,entry['properties']['shape_after_cropping_and_before_resampling']))
        plan = entry['source_plan']
        self.backward,self.box = plan['transpose_backward'],entry['properties']['bbox_used_for_cropping']
        forward = plan['transpose_forward']
        current = entry.get('processed_spacing',plan['configurations']['3d_fullres']['spacing'])
        spacing = np.asarray(entry['spacing_xyz'])[::-1][forward]
        self.separate,self.axis = determine_do_sep_z_and_axis(None,current,spacing)
        before_shape = entry['properties']['shape_before_cropping']
        roi_shape = [b-a for a,b in entry['roi_xyz']]
        if ([before_shape[i] for i in self.backward[::-1]]!=roi_shape or
                [b-a for a,b in self.box]!=list(self.shape)):
            raise ValueError('原图ROI、裁剪框或轴顺序不一致')
        self.output = workspace.create('native',entry['source_shape_xyz'],np.uint8,fortran=True)
        self.planes,self.next_depth,self.received = {},0,0

    def point(self, value, axis):
        result = (value+.5)*(float(self.source_shape[axis])/self.shape[axis])-.5
        if self.separate and self.source_shape!=self.shape and self.source_shape[self.axis]!=self.shape[self.axis] and axis==self.axis:
            result = np.clip(np.floor(result+.5),0,self.source_shape[axis]-1)
        return result

    def required(self):
        point = float(self.point(self.next_depth,0))
        low = int(np.floor(np.clip(point,0,self.source_shape[0]-1)))
        return point,low,min(low+1,self.source_shape[0]-1)

    def __call__(self, depth, values):
        if depth!=self.received or values.shape!=(self.channels,*self.source_shape[1:]):
            raise ValueError('原图恢复接收平面不连续或尺寸不同')
        self.received += 1
        self.planes[depth] = np.array(values,copy=True)
        while self.next_depth<self.shape[0]:
            point,low,high = self.required()
            if high>depth:
                break
            dtype = np.result_type(self.planes[low],self.planes[high])
            if 2*self.planes[low].size*dtype.itemsize>4*2**30:
                raise MemoryError('原图恢复双平面数组超过4GiB独立数组上限')
            slab = np.stack([self.planes[low],self.planes[high]],axis=1)
            for section in tiles((1,*self.shape[1:]),max(1,self.workspace.block_bytes//160)):
                with self.workspace.boundary():
                    pass
                indices = np.asarray(np.meshgrid(np.array([self.next_depth]),
                    *(np.arange(s.start,s.stop) for s in section[1:]),indexing='ij'))
                points = np.asarray([np.full(indices.shape[1:],point-low),
                                     self.point(indices[1],1),self.point(indices[2],2)])
                best = np.full(indices.shape[1:],-np.inf,np.float32)
                labels = np.zeros(indices.shape[1:],np.uint8)
                for channel in range(self.channels):
                    scores = map_coordinates(slab[channel],points,output=np.float64,
                                             order=1,mode='nearest',prefilter=False).astype(np.float32)
                    if not np.isfinite(scores).all():
                        raise ValueError('原图恢复出现非有限概率')
                    take = scores>best
                    labels[take],best[take] = channel,scores[take]
                target = tuple(indices[i]+self.box[i][0]+self.entry['roi_xyz'][xyz][0]
                               for xyz,i in enumerate(self.backward[::-1]))
                self.output[target] = labels
                self.workspace.release()
            del slab
            self.next_depth += 1
        needed = self.required()[1] if self.next_depth<self.shape[0] else self.source_shape[0]
        self.planes = {z:plane for z,plane in self.planes.items() if z>=needed}
        self.workspace.progress('restore_source_planes',self.next_depth,self.shape[0])

    def finish(self):
        if self.received!=self.source_shape[0] or self.next_depth!=self.shape[0]:
            raise ValueError('原图恢复未消费全部平面')
        self.planes.clear()
        return self.output
