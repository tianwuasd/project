import os
import re
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path

import torch

from ..artifacts.store import digest, file_digest, operation_lock, read_json, write_json
from ..observability.events import event, logged_directory


def tensors_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(tensors_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(tensors_equal(a, b) for a, b in zip(left, right))
    return left == right


def require_resume_device(saved,device):
    if torch.device(saved).type!=torch.device(device).type:
        raise ValueError('完整训练恢复需要原CPU或CUDA类型；权重可用于跨设备预测')


def verify_optimizer_device(optimizer):
    count = 0
    for parameter,values in optimizer.state.items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor) and name!='step':
                if value.device!=parameter.device or value.dtype!=parameter.dtype:
                    raise ValueError('优化器状态的设备或精度与参数不同')
                count += 1
    return count


@logged_directory("checkpoint_load")
def load_checkpoint(directory, identity, pointer=None):
    directory = Path(directory)
    pointer = read_json(directory / "latest.json") if pointer is None else pointer
    filename = pointer["file"]
    if Path(filename).name != filename or not filename.startswith("state-") or not filename.endswith(".pt"):
        raise ValueError("检查点索引包含非法路径")
    path = directory / filename
    if path.is_symlink():
        raise ValueError('检查点不能是符号链接')
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {"identity", "model", "optimizer", "torch_rng", "sampler_rng", "attempts", "updates", "spec", "config",
                "skipped", "pretrained_receipt"}
    if not required <= state.keys() or state["identity"] != identity:
        raise ValueError("检查点不完整或训练身份不一致")
    if state["attempts"] != pointer["attempts"]:
        raise ValueError("检查点与进度索引不一致")
    event(directory, "checkpoint_loaded", file=filename, bytes=path.stat().st_size,
          attempts=state["attempts"], updates=state["updates"])
    return state


@contextmanager
def prediction_snapshot(directory, selection='latest'):
    with operation_lock(directory):
        if selection not in ('latest','best'):
            raise ValueError('检查点选择必须为best或latest')
        yield read_json(Path(directory) / (selection+'.json'))


FROZEN_PREDICTION_PROTOCOL = 'cht-frozen-prediction-v1'


def _frozen_file(directory, name):
    if not isinstance(name,str) or not name or '/' in name or '\\' in name or name in ('.','..'):
        raise ValueError('冻结预测索引包含非法文件名')
    path = directory/name
    if path.is_symlink() or not path.is_file():
        raise ValueError('冻结预测来源需要实际普通文件：'+str(path))
    return path


def frozen_prediction_contract(source_dir, prepared):
    # 2026-12-04｜模型未提供｜代码助手1-2：只恢复预测语义，不构造训练运行记录。
    if not isinstance(prepared,dict) or not {'dataset','dataset_json','manifest'}<=prepared.keys():
        raise ValueError('缺少真实预测输入及标签合同')
    directory = Path(source_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('冻结预测来源需要实际目录')
    directory = directory.resolve(strict=True)
    task_path = _frozen_file(directory,'prediction-task.json')
    hashes = {str(task_path):file_digest(task_path)}
    record = read_json(task_path)
    task, pointer = record['task'], record['pointer']
    snapshot = _frozen_file(directory,record['snapshot'])
    if 'snapshot_sha256' in record or 'snapshot_bytes' in record:
        if (not isinstance(record.get('snapshot_sha256'),str) or
                not re.fullmatch(r'[0-9a-f]{64}',record['snapshot_sha256']) or
                type(record.get('snapshot_bytes')) is not int or record['snapshot_bytes']<1):
            raise ValueError('冻结副本摘要与大小记录不完整')
        if snapshot.stat().st_size!=record['snapshot_bytes'] or file_digest(snapshot)!=record['snapshot_sha256']:
            raise ValueError('本目录冻结权重副本与记录不同')
        hashes[str(snapshot)] = record['snapshot_sha256']
    if not re.fullmatch(r'state-[0-9]{9}-[0-9a-f]{8}\.pt',pointer['file']):
        raise ValueError('冻结预测缺少原CHT状态指针')
    identity = pointer.get('writer_identity')
    if not isinstance(identity,str) or not identity or task['dataset']!=prepared['dataset']:
        raise ValueError('冻结预测模型身份或数据集合同不符')
    labels = prepared['dataset_json']['labels']
    if (not isinstance(labels,dict) or labels.get('background')!=0 or
            any(type(v) is not int for v in labels.values()) or
            sorted(labels.values())!=list(range(len(labels)))):
        raise ValueError('预测合同需要真实连续编号的完整标签字典')
    if 'model_context' in task:
        context = deepcopy(task['model_context'])
        source = task['model_source']
        if (not {'protocol','identity','spec','dataset_json'}<=context.keys() or
                context.get('protocol')!=FROZEN_PREDICTION_PROTOCOL or context.get('identity')!=identity or
                context['dataset_json']['labels']!=labels or source.get('protocol')!=FROZEN_PREDICTION_PROTOCOL or
                source.get('identity')!=identity or digest(source['model_context'])!=digest(context)):
            raise ValueError('冻结预测显式模型合同不一致')
        selection = source['checkpoint_selection']
        witness = deepcopy(source['label_witness'])
    else:
        from ..prediction.metrics import case_data_identity
        receipts_path = _frozen_file(directory,'predictions.json')
        hashes[str(receipts_path)] = file_digest(receipts_path)
        receipts = read_json(receipts_path)['cases']
        frozen = dict(prepared,plan=task['geometry'],technical=task['technical'])
        witness = None
        for row in prepared['manifest']['cases']:
            name = row['case_id']
            prior = receipts.get(name)
            if (prior is None or name not in task['available_cases'] or prior.get('case_id')!=name or
                    prior.get('dataset')!=task['dataset'] or prior.get('checkpoint_file')!=pointer['file'] or
                    not row.get('sha256',{}).get('image')):
                continue
            if prior.get('checkpoint_sha256') is not None and prior['checkpoint_sha256']!=pointer.get('sha256'):
                raise ValueError('归档病例与原状态指针摘要不同')
            for generation in (False,True):
                if case_data_identity(frozen,row,include_generation=generation)==prior['data_identity']:
                    witness = dict(kind='archived_case_data_identity',case_id=name,
                        data_identity=prior['data_identity'],include_generation=generation,
                        checkpoint_file=prior['checkpoint_file'],image_sha256=row['sha256']['image'])
                    break
            if witness is not None:
                break
        if witness is None:
            raise ValueError('缺少冻结模型标签语义合同：没有真实归档病例见证')
        context = dict(protocol=FROZEN_PREDICTION_PROTOCOL,identity=identity,
                       dataset_json=deepcopy(prepared['dataset_json']))
        selection = task['prediction']['checkpoint']
    if selection not in ('best','latest'):
        raise ValueError('冻结预测缺少原best/latest选择记录')
    if any(file_digest(path)!=value for path,value in hashes.items()):
        raise ValueError('读取期间冻结预测合同发生变化')
    return dict(protocol=FROZEN_PREDICTION_PROTOCOL,identity=identity,source_dir=str(directory),
        snapshot_file=snapshot.name,source_metadata_sha256=hashes,original_pointer=deepcopy(pointer),
        checkpoint_selection=selection,model_context=context,label_witness=witness,
        frozen_input_context={key:deepcopy(task[key]) for key in ('dataset','geometry','source','technical')})


def load_frozen_prediction(source_dir, prepared):
    receipt = frozen_prediction_contract(source_dir,prepared)
    path = Path(receipt['source_dir'])/receipt['snapshot_file']
    before = file_digest(path)
    state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if not {'identity','model','spec'}<=state.keys() or state['identity']!=receipt['identity']:
        raise ValueError('冻结权重与原预测模型身份不同')
    model, spec = state['model'], state['spec']
    if not isinstance(model,dict) or not model or not all(isinstance(v,torch.Tensor) for v in model.values()):
        raise ValueError('冻结预测缺少完整模型参数')
    if not isinstance(spec,dict) or not {'num_classes','patch','strides'}<=spec.keys():
        raise ValueError('冻结预测缺少原始ModelSpec')
    if (type(spec['num_classes']) is not int or spec['num_classes']<2 or
            spec['num_classes']!=len(receipt['model_context']['dataset_json']['labels'])):
        raise ValueError('冻结模型输出通道与真实类别字典不同')
    if len(spec['patch'])!=3 or any(type(v) is not int or v<1 for v in spec['patch']):
        raise ValueError('冻结模型原始输入块无效')
    if len(spec['strides'])!=5 or any(len(s)!=3 or any(type(v) is not int or v<1 for v in s) for s in spec['strides']):
        raise ValueError('冻结模型原始步长无效')
    context = receipt['model_context']
    if 'spec' in context and digest(context['spec'])!=digest(spec):
        raise ValueError('冻结权重结构与显式预测合同不同')
    context['spec'] = deepcopy(spec)
    if file_digest(path)!=before or any(file_digest(p)!=h for p,h in receipt['source_metadata_sha256'].items()):
        raise ValueError('加载期间冻结权重或来源合同发生变化')
    receipt.update(snapshot_sha256=before,snapshot_bytes=path.stat().st_size)
    return state, receipt


def remove_owned_state(directory, pointer, identity, protected):
    filename = pointer['file']
    directory = Path(directory).resolve()
    path = directory/filename
    if filename in protected:
        return
    if (not re.fullmatch(r'state-[0-9]{9}-[0-9a-f]{8}\.pt', filename) or path.parent != directory or
            path.is_symlink() or not path.is_file() or pointer.get('writer_identity') != identity or
            'written_stamp' not in pointer):
        event(directory, 'checkpoint_retained', file=filename, reason='缺少本运行写出登记或路径归属不明确')
        return
    stat = path.stat()
    if [stat.st_size, stat.st_mtime_ns] != pointer['written_stamp']:
        event(directory, 'checkpoint_retained', file=filename, reason='文件信息与本运行写出登记不同')
        return
    path.unlink()


@logged_directory("checkpoint_save")
def save_checkpoint(directory, state):
    directory = Path(directory)
    previous = read_json(directory / "latest.json") if (directory / "latest.json").exists() else None
    progress = state.get("progress", {"attempts": state["attempts"]})
    if previous and previous.get("progress", {"attempts": previous["attempts"]}) == progress:
        event(directory, "checkpoint_reused", file=previous["file"], attempts=state["attempts"])
        return previous
    filename = f"state-{state['attempts']:09d}-{digest(progress)[:8]}.pt"
    path = directory / filename
    pending = path.with_name(path.name + ".pending")
    if path.is_symlink() or pending.is_symlink():
        raise ValueError('检查点写入路径不能是符号链接')
    event(directory, "checkpoint_writing", file=filename, attempts=state["attempts"], updates=state["updates"])
    with pending.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    stat = path.stat()
    pointer = {"file": filename, "writer_identity": state['identity'],
               "written_stamp": [stat.st_size, stat.st_mtime_ns], "attempts": state["attempts"],
               "updates": state["updates"], "progress": progress}
    write_json(directory / "latest.json", pointer)
    best_path = directory/'best.json'
    best = read_json(best_path) if best_path.exists() else None
    old_best = best
    selection = progress.get('selection')
    same_scope = best is not None and best.get('progress',{}).get('selection_scope')==progress.get('selection_scope')
    if selection and (best is None or not same_scope or selection['best'] < best['metric']):
        best = dict(pointer, metric=selection['best'], monitor=selection['monitor'], position=selection['best_position'])
        write_json(best_path, best)
    protected = {filename}
    if best:
        protected.add(best['file'])
    if previous and previous["file"] != filename:
        remove_owned_state(directory, previous, state['identity'], protected)
    if old_best and (not previous or old_best['file'] != previous['file']):
        remove_owned_state(directory, old_best, state['identity'], protected)
    event(directory, "checkpoint_committed", **pointer, bytes=path.stat().st_size)
    return pointer
