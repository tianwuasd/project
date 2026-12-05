import re

# 2026-12-04；模型未提供；先心代码助手5；CPU与CUDA共用显式训练设备/精度合同。
TRAINABLE_SCOPES = ('decoders', 'all', 'final_mask_projection')


def validate_training_scope(scope):
    if scope not in TRAINABLE_SCOPES:
        raise ValueError('训练范围必须为decoders、all或final_mask_projection')


def validate_training_device(device, precision):
    if not isinstance(device, str) or (device != 'cpu' and re.fullmatch(r'cuda:[0-9]+', device) is None):
        raise ValueError('训练设备必须为cpu或显式cuda:<编号>')
    if precision not in ('fp32', 'fp16', 'bf16'):
        raise ValueError('必须明确指定训练精度')
    if device == 'cpu' and precision != 'fp32':
        raise ValueError('本原生短流程CPU训练仅支持显式fp32')
