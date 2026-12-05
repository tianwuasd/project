# 2026-11-29｜GPT-6｜代码助手2｜纯图像二倍池化与受控全例交界监督。
import math
import numpy as np
import torch
from torch.nn import functional as F

from ...q_route1.preparation import preparation
from ...q_route1.training_inputs import planned_sections,boundary
from ..space import patient_affine
from .config import NAMES


def grid(shape):
    return tuple(math.ceil(n/16)*8 for n in shape)


def preparation_config(config):
    # 2026-12-02｜GPT-6｜代码助手2｜HC-02新批次使用独立4GiB上限，显式冲突直接报错。
    settings = dict(config.get('cpu_preparation',{}))
    maximum = 4*2**30
    if settings.get('block_bytes',2*2**30)>maximum or (
            settings.get('max_block_bytes') is not None and settings['max_block_bytes']>maximum):
        raise ValueError('Q3-A新批次的block_bytes及max_block_bytes不得超过4GiB，请核对原配置与冻结运行合同')
    if settings.get('max_block_bytes') is None:
        settings['max_block_bytes'] = maximum
    return dict(config,cpu_preparation=settings)


def pooled(entry,config,guard,stage):
    config = preparation_config(config)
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
            # 四倍网格计划的2字节等于二倍源网格的16字节，覆盖复制、有效区与池化。
            runtime.sections(output,(0,0,0),produce,consume,per_voxel=2)
        else:
            for section,amount,_,_ in planned_sections(output,(0,0,0),maximum,guard,per_voxel=2):
                with boundary(guard,amount):
                    consume(section,produce(section))
    return image[None],valid[None]


def targets(entry,row,config,guard,stage,references):
    reviewed = references.get(entry['case_id'])
    # RAS独立阳性点需要患者坐标；无坐标状态不要求患者原点。
    physical = patient_affine(entry,(0,0,0),row) if reviewed and any(
        reviewed.get(name,{}).get('state')=='present' for name in NAMES) else None
    from .blocked_targets import build_chunked_targets
    if guard is None:
        raise ValueError('L1监督准备需要活动资源会话')
    return build_chunked_targets(entry,config['localizer'],guard,config,stage,reviewed,physical)
