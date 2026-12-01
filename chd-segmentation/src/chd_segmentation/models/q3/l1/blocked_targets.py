# 2026-12-01｜GPT-6｜代码助手2｜有界交界计算、跨块连通域合并及原目标重建。
import math
import os

import numpy as np
from scipy import ndimage
import torch

from ....prediction.workspace import PredictionWorkspace
from ....artifacts.cache import release_mapping_range
from ...q_route1.events import CLASSES
from ...q_route1.preparation import preparation
from ...q_route1.training_inputs import planned_sections
from ..dataset import canonical_support
from .config import NAMES
from .targets import PAIRS, paint_points


class Components:
    def __init__(self, limit):
        self.limit = limit
        self.parent, self.rows = [0], [(0,0,0,0,0)]

    def root(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def merge(self, a, b):
        a,b = self.root(int(a)),self.root(int(b))
        if a == b:
            return
        if self.rows[a][4] > self.rows[b][4]:
            a,b = b,a
        x,y = self.rows[a],self.rows[b]
        self.rows[a] = tuple(x[k]+y[k] for k in range(4))+(min(x[4],y[4]),)
        self.parent[b] = a

    def append(self, labels, count, start, full_shape):
        if len(self.parent)+count > self.limit:
            raise MemoryError('L1跨块连通域数量超过已申请的元数据容量，停止本例并保留已有训练成果')
        base = len(self.parent)-1
        positions = np.indices(labels.shape,dtype=np.int64)
        for axis in range(3):
            positions[axis] += start[axis]
        flat = labels.ravel()
        counts = np.bincount(flat,minlength=count+1)
        sums = [np.bincount(flat,weights=values.ravel(),minlength=count+1) for values in positions]
        linear = (positions[0]*full_shape[1]+positions[1])*full_shape[2]+positions[2]
        first = np.full(count+1,np.iinfo(np.int64).max,np.int64)
        np.minimum.at(first,flat,linear.ravel())
        for k in range(1,count+1):
            self.parent.append(base+k)
            self.rows.append((int(counts[k]),*(int(v[k]) for v in sums),int(first[k])))
        return np.where(labels>0,labels.astype(np.int64)+base,0)

    def centers(self):
        roots = [self.rows[k] for k in range(1,len(self.parent)) if self.root(k)==k]
        roots.sort(key=lambda row:row[4])
        return np.asarray([[row[k]/row[0] for k in (1,2,3)] for row in roots],np.float64).reshape(-1,3)


def reviewed_centers(reviewed, shape, affine):
    if reviewed.get('state') not in ('present','known_absent','unknown') or not reviewed.get('source'):
        raise ValueError('独立地标必须登记状态及来源')
    state = reviewed['state']
    centers = np.asarray(reviewed.get('points_mm',[]),dtype=np.float64).reshape(-1,3)
    if state=='present' and (not len(centers) or affine is None):
        raise ValueError('独立地标阳性需要毫米点及患者仿射')
    if not np.isfinite(centers).all() or (state!='present' and len(centers)):
        raise ValueError('独立地标状态与坐标不符')
    if state=='present':
        centers = np.linalg.solve(affine[:3,:3],(centers-affine[:3,3]).T).T
        if ((centers<0)|(centers>np.asarray(shape)-1)).any():
            raise ValueError('独立地标超出当前输入视野，须使用相符范围的参考')
    return centers,'independent' if state=='present' else state


def block_values(entry, section, halo, pair, independent, radius):
    shape = entry['label'].shape
    core = tuple(slice(s.start*4,min(n,s.stop*4)) for s,n in zip(section,shape))
    region = tuple(slice(max(0,s.start-h),min(n,s.stop+h)) for s,h,n in zip(core,halo,shape))
    raw = np.array(entry['label'][region],copy=True)
    valid = raw>=0
    if independent:
        known = valid
        band = np.zeros(raw.shape,bool)
    else:
        support = canonical_support(raw,entry['unknown_classes'],order=CLASSES)
        exact = support.sum(0)==1
        known = valid.copy()
        for c in set((*pair[0],*pair[1])):
            known &= exact | ~support[c]
        band = known.copy()
        for classes in pair:
            foreground = support[list(classes)].any(0)&exact&valid
            if not foreground.any():
                band[:] = False
            else:
                distance = ndimage.distance_transform_edt(~foreground,sampling=entry['processed_spacing'])
                band &= distance<=radius
                del distance
    reliable = ndimage.distance_transform_edt(np.pad(known,1),sampling=entry['processed_spacing'])[1:-1,1:-1,1:-1]>radius
    crop = tuple(slice(s.start-r.start,s.stop-r.start) for s,r in zip(core,region))
    reliable = reliable[crop]
    pooled_shape = tuple((s.stop-s.start)*2 for s in section)
    reliable = np.pad(reliable,tuple((0,2*n-old) for n,old in zip(pooled_shape,reliable.shape)))
    pooled_mask = reliable.reshape(pooled_shape[0],2,pooled_shape[1],2,pooled_shape[2],2).all((1,3,5))
    return core,band[crop].copy(),pooled_mask,bool((valid[crop]&~known[crop]).any())


def build_chunked_targets(entry, settings, guard, config, stage, independent=None, affine=None):
    shape = tuple(entry['label'].shape)
    spacing = np.asarray(entry['processed_spacing'],dtype=np.float64)
    if len(shape)!=3 or min(shape)<1 or spacing.shape!=(3,) or not np.isfinite(spacing).all() or min(spacing)<=0:
        raise ValueError('L1分块需要有效三维输入与真实毫米间距')
    output = tuple(math.ceil(n/16)*8 for n in shape)
    heat = np.zeros((6,*output),np.float32)
    mask = np.zeros((6,*output),bool)
    offset = np.zeros((6,3,*output),np.float32)
    offset_mask = np.zeros_like(mask)
    halo = tuple(math.ceil(settings['radius_mm']/s)+1 for s in spacing)
    maximum = config.get('cpu_preparation',{}).get('block_bytes',2*2**30)
    # 元数据单独登记，避免连通域碎片数量随病例无限增加。
    free = guard.client.budget()[0] if hasattr(guard.client,'budget') else maximum
    metadata = min(64*2**20,max(64*1024,free//8))
    points,states,collisions = [],[],[]
    identity = dict(route='Q3-A',case_id=entry['case_id'],phase='l1-target-components',pid=os.getpid())
    workspace = PredictionWorkspace(guard.config,identity,maximum,guard)
    with guard.admit(metadata,label='q3_l1_component_metadata'),workspace,preparation(config,guard,entry,stage) as runtime:
        workspace.check_disk(math.prod(shape)*8)
        labels = workspace.create('native',shape,np.int64)
        for task,pair in enumerate(PAIRS):
            reviewed = (independent or {}).get(NAMES[task])
            if reviewed is None and (pair is None or task not in settings['enabled_tasks']):
                points.append([]); states.append('unknown'); collisions.append(0)
                continue
            centers,state = reviewed_centers(reviewed,shape,affine) if reviewed else (None,None)
            components = Components(metadata//512)
            unknown = False
            tag = (task+1)*2**48
            def produce(section):
                return block_values(entry,section,halo,pair,reviewed is not None,settings['radius_mm'])
            def consume(section,value):
                nonlocal unknown
                core,band,validity,has_unknown = value
                unknown |= has_unknown
                pooled = tuple(slice(s.start*2,s.stop*2) for s in section)
                mask[(task,*pooled)] = validity
                if reviewed is not None:
                    return
                local,count = ndimage.label(band)
                ids = components.append(local,count,tuple(s.start for s in core),shape)
                # 两侧均检查；公共准备的块划分顺序不影响最终连通域。
                for axis in range(3):
                    for side in (0,1):
                        at = core[axis].stop if side else core[axis].start-1
                        if not 0<=at<shape[axis]:
                            continue
                        neighbor = list(core); neighbor[axis] = at
                        other = np.asarray(labels[tuple(neighbor)])-tag
                        current = np.take(ids,-1 if side else 0,axis=axis)
                        selected = (current>0)&(other>0)&(other<2**48)
                        pairs = np.unique(np.stack((current[selected],other[selected]),1),axis=0)
                        for a,b in pairs:
                            components.merge(a,b)
                labels[core] = np.where(ids>0,ids+tag,0)
                low = np.ravel_multi_index(tuple(s.start for s in core),shape)*8
                high = (np.ravel_multi_index(tuple(s.stop-1 for s in core),shape)+1)*8
                release_mapping_range(labels,int(low),int(high),write=True)
            for section,amount,_,_ in planned_sections(tuple(math.ceil(n/4) for n in shape),halo,maximum,guard,192):
                if runtime is None:
                    with guard.admit(amount,label='q3_l1_target_block'):
                        consume(section,produce(section))
                else:
                    runtime.map((section,),amount,produce,consume)
            if reviewed is None:
                centers = components.centers()
                state = 'weak_proxy' if len(centers) else 'unknown' if unknown else 'known_absent'
            if state=='unknown' or task not in settings['enabled_tasks']:
                mask[task] = False
            collided = paint_points(heat,mask,offset,offset_mask,task,centers,spacing,settings)
            points.append(centers.tolist()); states.append(state); collisions.append(collided)
    return dict(heat=torch.from_numpy(heat)[None],mask=torch.from_numpy(mask)[None],
        offset=torch.from_numpy(offset)[None],offset_mask=torch.from_numpy(offset_mask)[None],
        points=points,states=states,collisions=collisions)
