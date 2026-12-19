# 2026-12-02｜GPT-6｜代码助手2｜L1启动与病例执行共用实际保留张量预算。
# 2026-12-12｜先心代码助手2-2｜按配置中的有界定位器网格估计保留量。
import math

from ..resources import budget as legacy_budget
from .inputs import grid


def budget(shape,native_shape,patch,local_size,block,stage,settings=None):
    estimate = legacy_budget(shape,native_shape,patch,local_size,block,stage)
    if stage!='base':
        cells = math.prod(grid(shape,settings))
        estimate['locator_device_bytes'] = cells*2048
        estimate['rank_prediction_bytes'] += cells*160
        if settings and settings.get('max_input_size') is not None:
            estimate['rank_prediction_bytes'] -= math.prod(math.ceil(int(n)/32)*8 for n in shape)*96
        if stage=='localizer':
            estimate['rank_prediction_bytes'] -= math.prod(shape)*192
    if stage in ('local','prediction'):
        estimate['rank_prediction_bytes'] += 160**3*128
    return estimate


def refinement_budget(estimate, shape, native, prediction):
    estimate['local_device_estimate_bytes'] = max(3*2**30, estimate['local_device_estimate_bytes'])
    estimate['rank_prediction_bytes'] += math.prod(native)*8 + 512*2**20
    if prediction:
        estimate['rank_prediction_bytes'] += math.prod(native)*96 + 2**30
        estimate['prediction_disk_bytes'] += math.prod(shape)*32 + math.prod(native) + 65536
    return estimate
