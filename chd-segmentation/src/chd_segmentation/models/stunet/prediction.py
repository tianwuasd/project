from copy import deepcopy
from pathlib import Path

import torch

from ...artifacts.store import digest, json_data, read_json


def prediction_context(config, *, frozen_prediction=None, prepared_path=None):
    # 2026-12-04｜gpt-6.1-sol｜稳健性助手：纯预测来源与完整训练恢复分别核验。
    if (frozen_prediction is None) != (prepared_path is None):
        raise ValueError('冻结预测来源与实际预处理描述必须同时指定')
    if frozen_prediction is not None:
        from ...preprocessing.prepare import load_prepared, validate_prepared_config
        from ...training.checkpoint import load_frozen_prediction
        prepared = load_prepared(prepared_path)
        validate_prepared_config(prepared, config)
        state, receipt = load_frozen_prediction(frozen_prediction, prepared)
        context = dict(kind='frozen_prediction', identity=state['identity'], spec=state['spec'],
                       state=state, source=receipt, prepared_path=str(Path(prepared_path).resolve()))
    else:
        training = read_json(Path(config['run_dir'])/'run.json')
        prepared = deepcopy(training['prepared'])
        context = dict(kind='training_run', identity=training['identity'], spec=training['scientific']['spec'],
                       prepared_identity=training['scientific']['prepared_identity'],
                       training_run=str(Path(config['run_dir']).resolve()))
    return context, prepared


def prediction_task(context, prepared, names, options):
    task = dict(dataset=prepared['dataset'], source=prepared.get('storage'), geometry=prepared['plan'],
                technical=prepared['technical'], available_cases=sorted(names), prediction=options)
    if context['kind'] == 'training_run':
        task['training_run'] = context['training_run']
    else:
        task.update(model_context=deepcopy(context['source']['model_context']),
                    model_source=deepcopy(context['source']),
                    selected_input_context=dict(prepared_path=context['prepared_path'],
                        prepared_identity=prepared['identity'], dataset_json=prepared['dataset_json'],
                        manifest_identity=digest(prepared['manifest'])))
    return json_data(task)


def prediction_case_identity(context, prepared, row, pointer, options):
    if context['kind'] == 'training_run':
        return digest(dict(checkpoint=pointer.get('sha256', pointer['file']),
                           plan=context['prepared_identity'], row=row, options=options,
                           technical=prepared['technical']))
    from ...prediction.metrics import case_data_identity
    return digest(dict(protocol='cht-frozen-prediction-v1',
                       checkpoint=context['source']['snapshot_sha256'], model_identity=context['identity'],
                       data_identity=case_data_identity(prepared, row), row=row, options=options))


def prediction_options(config, recorded=None):
    options = config['prediction']
    result = {key: value for key, value in options.items()
              if key not in ('execution', 'block_bytes', 'max_block_bytes')}
    if recorded is not None and 'checkpoint' not in config.get('_explicit_prediction', options):
        if 'checkpoint' in recorded:
            result['checkpoint'] = recorded['checkpoint']
        else:
            result.pop('checkpoint', None)
    return result


def softmax_in_place(logits, block_bytes):
    # 2026-12-02｜模型未提供｜稳健性助手：复用CPU整例输出，临时概率仅占一个空间块。
    if (logits.ndim != 5 or logits.shape[0] != 1 or min(logits.shape) < 1 or
            logits.device.type != 'cpu' or logits.dtype != torch.float32 or
            not logits.is_contiguous() or logits.requires_grad):
        raise ValueError('STU概率转换需要单例连续CPU FP32推理输出')
    classes = logits.shape[1]
    per_voxel = classes * 12
    if type(block_bytes) is not int or block_bytes < per_voxel:
        raise MemoryError('STU概率转换块额度不足一个全类别体素')
    values = logits[0].view(classes, -1)
    step = block_bytes // per_voxel
    for start in range(0, values.shape[1], step):
        block = values[:, start:start + step]
        if not torch.isfinite(block).all():
            raise ValueError('滑窗预测出现非有限数值')
        block.copy_(block.softmax(0))
    return logits[0].numpy()
