# 2026-11-29｜GPT-6｜代码助手2｜纯图像二倍池化与受控全例交界监督。
# 2026-12-12｜先心代码助手2-2｜按逐例有界网格准备影像及有效视野。
import numpy as np
import torch
from torch.nn import functional as F

from ...q_route1.preparation import preparation
from ...q_route1.training_inputs import planned_sections,boundary
from ..space import patient_affine
from .config import NAMES
from .grid import layout


def grid(shape,settings=None):
    return layout(shape,settings)['shape']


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
    geometry = layout(shape,config['localizer'])
    output,stride = geometry['shape'],geometry['pool_stride']
    image,valid = torch.empty((1,*output)),torch.empty((1,*output))

    def produce(section):
        axes = [np.arange(s.start*stride,s.stop*stride) for s in section]
        indices = np.ix_(*(a.clip(0,n-1) for a,n in zip(axes,shape)))
        raw = np.array(entry['image'][(0,*indices)],dtype=np.float32,copy=True)
        inside = np.ones(raw.shape,bool)
        for axis,(positions,n) in enumerate(zip(axes,shape)):
            sizes = [1,1,1]
            sizes[axis] = len(positions)
            inside &= ((positions>=0)&(positions<n)).reshape(sizes)
        return (F.avg_pool3d(torch.from_numpy(raw)[None,None],stride,stride)[0],
                F.avg_pool3d(torch.from_numpy(inside)[None,None].float(),stride,stride)[0])

    def consume(section,value):
        image[(slice(None),*section)],valid[(slice(None),*section)] = value

    maximum = config.get('cpu_preparation',{}).get('block_bytes',2*2**30)
    per_voxel = (16*stride**3+63)//64
    with preparation(config,guard,entry,stage) as runtime:
        if runtime is not None:
            # 公共规划使用四倍源网格，按当前池化步长计入真实复制与有效区工作量。
            runtime.sections(output,(0,0,0),produce,consume,per_voxel=per_voxel)
        else:
            for section,amount,_,_ in planned_sections(output,(0,0,0),maximum,guard,per_voxel=per_voxel):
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
