import numpy as np

# 2026-12-04；模型未提供；先心代码助手5；作者crop/pad后按局部种子选择原192³补丁。
def select_patch_start(shape, patch_size, *, crop_start=None, crop_seed=None):
    if crop_start is not None and crop_seed is not None:
        raise ValueError('crop_start与crop_seed互斥')
    if len(shape) != 3 or len(patch_size) != 3 or any(
            actual < size for actual, size in zip(shape, patch_size)):
        raise ValueError('裁剪空间必须已补齐到三个patch轴长度')
    if crop_seed is not None:
        if type(crop_seed) is not int or crop_seed < 0:
            raise ValueError('crop_seed必须为非负整数')
        generator = np.random.default_rng(crop_seed)
        crop_start = tuple(int(generator.integers(actual - size + 1))
                           for actual, size in zip(shape, patch_size))
    elif crop_start is None:
        crop_start = tuple((actual - size) // 2 for actual, size in zip(shape, patch_size))
    if len(crop_start) != 3 or any(type(start) is not int or start < 0 or start + size > actual
                                  for start, size, actual in zip(crop_start, patch_size, shape)):
        raise ValueError('crop_start必须在作者裁剪/补齐空间内给出三个有效整数')
    return tuple(crop_start)
