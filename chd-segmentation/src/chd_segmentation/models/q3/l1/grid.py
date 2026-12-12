# 2026-12-12｜先心代码助手2-2｜全视野等比例整数池化及统一格点坐标。
from numbers import Integral


def sampling(stride):
    if not isinstance(stride,Integral) or isinstance(stride,bool) or stride<2:
        raise ValueError('L1池化步长必须为不小于2的整数')
    stride = int(stride)
    return dict(pool_stride=stride,feature_origin=(stride-1)/2,feature_stride=8*stride)


def layout(shape,settings=None):
    if len(shape)!=3 or any(not isinstance(n,Integral) or isinstance(n,bool) or n<1 for n in shape):
        raise ValueError('L1输入需要三个正整数边长')
    settings = settings or {}
    stride = sampling(settings.get('pool_stride',2))['pool_stride']
    limit = settings.get('max_input_size')
    if limit is not None:
        if type(limit) is not int or limit<8 or limit%8:
            raise ValueError('L1最大输入边长必须是正的8的倍数')
        stride = max(stride,max((int(n)+limit-1)//limit for n in shape))
    output = tuple(((int(n)+8*stride-1)//(8*stride))*8 for n in shape)
    return dict(shape=output,**sampling(stride))
