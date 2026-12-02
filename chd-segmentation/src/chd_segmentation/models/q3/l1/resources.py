# 2026-12-02｜GPT-6｜代码助手2｜L1启动与病例执行共用实际保留张量预算。
import math

from ..resources import budget as legacy_budget
from .inputs import grid


def budget(shape,native_shape,patch,local_size,block,stage):
    estimate = legacy_budget(shape,native_shape,patch,local_size,block,stage)
    if stage!='base':
        cells = math.prod(grid(shape))
        estimate['locator_device_bytes'] = cells*2048
        estimate['rank_prediction_bytes'] += cells*160
        if stage=='localizer':
            estimate['rank_prediction_bytes'] -= math.prod(shape)*192
    if stage in ('local','prediction'):
        estimate['rank_prediction_bytes'] += 160**3*128
    return estimate
