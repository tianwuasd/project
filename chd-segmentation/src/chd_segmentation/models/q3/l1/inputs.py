# 2026-11-29｜GPT-6｜代码助手2｜纯图像二倍池化与受控全例交界监督。
import math
import numpy as np
import torch
from torch.nn import functional as F

from ...q_route1.events import CLASSES
from ...q_route1.preparation import preparation
from ...q_route1.training_inputs import planned_sections,boundary
from ..space import patient_affine
from ..dataset import canonical_support
from .targets import build_targets
from .config import NAMES


def grid(shape):
    return tuple(math.ceil(n/16)*8 for n in shape)


def pooled(entry,config,guard,stage):
    shape = entry['image'].shape[1:]
    output = grid(shape)
    image,valid = torch.empty((1,*output)),torch.empty((1,*output))

    def produce(section):
        axes = [np.arange(s.start*2,s.stop*2) for s in section]
        indices = np.ix_(*(a.clip(0,n-1) for a,n in zip(axes,shape)))
        raw = np.array(entry['image'][(0,*indices)],dtype=np.float32,copy=True)
        inside = np.ones(raw.shape,bool)
        for axis,(positions,n) in enumerate(zip(axes,shape)):
            sizes = [1,1,1]
            sizes[axis] = len(positions)
            inside &= ((positions>=0)&(positions<n)).reshape(sizes)
        return F.avg_pool3d(torch.from_numpy(raw)[None,None],2,2)[0],F.avg_pool3d(torch.from_numpy(inside)[None,None].float(),2,2)[0]

    def consume(section,value):
        image[(slice(None),*section)],valid[(slice(None),*section)] = value

    maximum = config.get('cpu_preparation',{}).get('block_bytes',2*2**30)
    with preparation(config,guard,entry,stage) as runtime:
        if runtime is not None:
            # 公共计划按四倍源网格核算，覆盖本模式二倍源网格的实际工作区。
            runtime.sections(output,(0,0,0),produce,consume,per_voxel=16)
        else:
            for section,amount,_,_ in planned_sections(output,(0,0,0),maximum,guard,per_voxel=16):
                with boundary(guard,amount):
                    consume(section,produce(section))
    return image[None],valid[None]


def targets(entry,row,config,guard,stage,references):
    reviewed = references.get(entry['case_id'])
    # RAS独立阳性点需要患者坐标；无坐标状态不要求患者原点。
    physical = patient_affine(entry,(0,0,0),row) if reviewed and any(
        reviewed.get(name,{}).get('state')=='present' for name in NAMES) else None
    amount = entry['label'].size*192+math.prod(grid(entry['label'].shape))*108+2**20

    def produce(_):
        raw = np.asarray(entry['label'])
        return build_targets(canonical_support(raw,entry['unknown_classes'],order=CLASSES),raw>=0,
            entry['processed_spacing'],config['localizer'],reviewed,physical)

    with preparation(config,guard,entry,stage) as runtime:
        if runtime is None:
            with boundary(guard,amount):
                return produce(0)
        result = []
        runtime.map((0,),amount,produce,lambda _,value:result.append(value))
        return result[0]
