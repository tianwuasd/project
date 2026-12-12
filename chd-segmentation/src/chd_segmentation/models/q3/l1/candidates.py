# 2026-11-29｜GPT-6｜代码助手2｜先取地标峰值，再分配覆盖名额。
# 2026-12-12｜先心代码助手2-2｜候选中心按当前池化坐标返回原图。
from dataclasses import dataclass
from itertools import product
import math
import numpy as np
from scipy import ndimage

from ...q_route1.candidates import Candidate
from .targets import decode_point
from .grid import layout


@dataclass(frozen=True)
class LandmarkCandidate(Candidate):
    center_index: tuple = ()
    crop_size: int = 128
    low_confidence: bool = False
    uncertain_tasks: tuple = ()

    @property
    def center(self):
        return self.center_index

    @property
    def core_start(self):
        return tuple(s+self.crop_size//8 for s in self.start)


def candidate(point,task,score,low=False,uncertain=()):
    size = 160 if low else 128
    start = tuple(math.floor(float(c)-(size-1)/2+.5) for c in point)
    return LandmarkCandidate(start,'landmark_l1_low' if low else 'landmark_l1',task,float(score),
                             tuple(map(float,point)),size,low,tuple(uncertain))


def iou(a,b,shape):
    boxes = [[(max(0,s),min(n,s+c.crop_size*3//4)) for s,n in zip(c.core_start,shape)] for c in (a,b)]
    volumes = [math.prod(max(0,hi-lo) for lo,hi in box) for box in boxes]
    shared = math.prod(max(0,min(y,v)-max(x,u)) for (x,y),(u,v) in zip(*boxes))
    return shared/(sum(volumes)-shared) if sum(volumes)>shared else 0.


def select(heat,offset,shape,settings,coarse=None,budget=24):
    heat,offset = np.asarray(heat),np.asarray(offset)
    if heat.ndim!=4 or heat.shape[0]!=6 or offset.shape!=(6,3,*heat.shape[1:]) or not (
            np.isfinite(heat).all() and np.isfinite(offset).all()) or (heat<0).any() or (heat>1).any():
        raise ValueError('L1候选需要六张有限概率图与逐通道三维偏移')
    if not 12<=budget<=24:
        raise ValueError('L1候选预算需为12至24，保留逐通道名额')
    geometry = layout(shape,settings)
    stride,origin = geometry['pool_stride'],geometry['feature_origin']
    if settings.get('max_input_size') is not None and heat.shape[1:]!=geometry['shape']:
        raise ValueError('L1候选概率图与当前有界输入网格不同')
    valid = np.ones(heat.shape[1:],bool)
    for axis,(n,limit) in enumerate(zip(heat.shape[1:],shape)):
        view = [1,1,1]
        view[axis] = n
        valid &= (origin+stride*np.arange(n)<limit).reshape(view)
    uncertain = tuple(task for task in settings['enabled_tasks']
                      if float(np.where(valid,heat[task],0).max())<settings['low_conf_threshold'])
    pools = {}
    for task in settings['enabled_tasks']:
        h = heat[task]
        maxima = (h==ndimage.maximum_filter(h,size=settings['nms_size'],mode='constant',cval=-1))&valid
        indices = np.flatnonzero(maxima&(h>=settings['threshold']))
        mean = ndimage.uniform_filter(np.where(valid,h,0).astype(np.float32),size=12,mode='constant')
        scores = h.ravel()[indices]*mean.ravel()[indices]
        order = np.lexsort((indices,-scores))[:settings['max_peaks_per_channel']]
        values = []
        for idx in order:
            grid = np.unravel_index(indices[idx],h.shape)
            point = decode_point(grid,offset[(task,slice(None),*grid)],stride)
            if ((point<0)|(point>np.asarray(shape)-1)).any():
                continue
            values.append(candidate(point,task,scores[idx],task in uncertain,uncertain))
        if task in uncertain:
            peak = np.unravel_index(np.where(valid,h,-1).argmax(),h.shape)
            point = np.clip(decode_point(peak,offset[(task,slice(None),*peak)],stride),0,np.asarray(shape)-1)
            values.insert(0,candidate(point,task,h[peak]*mean[peak],True,uncertain))
        pools[task] = values
    selected = []
    def append(value):
        if all(iou(value,old,shape)<.8 for old in selected):
            selected.append(value)
            return True
        return False
    for task in settings['enabled_tasks']:
        added = 0
        while pools[task] and added<2 and len(selected)<min(20,budget-4):
            added += int(append(pools[task].pop(0)))
    remaining = sorted((v for values in pools.values() for v in values),key=lambda v:(-v.score,v.task,v.start))
    for value in remaining:
        if len(selected)>=min(20,budget-4):
            break
        append(value)
    low,high = np.zeros(3),np.asarray(shape)-1
    if coarse is not None:
        body = np.argwhere(np.asarray(coarse)[1:].max(0)>.2)
        if len(body):
            low,high = body.min(0),body.max(0)
    for fractions in product((.25,.75),repeat=3):
        if len(selected)>=budget or sum(c.source=='coverage_l1' for c in selected)>=4:
            break
        point = low+np.asarray(fractions)*(high-low)
        if any(all(s<=p<s+c.crop_size*3//4 for s,p in zip(c.core_start,point)) for c in selected):
            continue
        value = candidate(point,-1,0,False,uncertain)
        value = LandmarkCandidate(value.start,'coverage_l1',-1,0.,value.center_index,128,False,uncertain)
        append(value)
    return selected
