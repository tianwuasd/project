from pathlib import Path

from ...artifacts.store import digest,read_json,write_json


# 2026-11-29｜模型未提供｜代码助手3：静态合同和检查点提交接口。
def static_contract(directory,contract):
    path = Path(directory)/'contract.json'
    identity = digest(contract)
    if path.exists():
        existing = read_json(path)
        normalize_contract(existing['contract'])
        if existing['identity'] != identity or existing['contract'] != contract:
            raise ValueError('训练目录已有静态合同不同')
    else:
        write_json(path,dict(schema=1,identity=identity,contract=contract))
    return dict(file=path.name,sha256=identity)


def normalize_contract(contract):
    contract['science']['prompts'] = {int(k):v for k,v in contract['science']['prompts'].items()}
    return contract


def hydrate(record,directory):
    if 'contract_ref' in record:
        reference = record['contract_ref']
        if reference['file'] != 'contract.json':
            raise ValueError('静态合同引用文件名无效')
        path = Path(directory)/reference['file']
        if path.is_symlink():
            raise ValueError('静态合同不能是链接')
        saved = read_json(path)
        contract = normalize_contract(saved['contract'])
        if saved['schema'] != 1 or saved['identity'] != reference['sha256'] or digest(contract) != reference['sha256']:
            raise ValueError('静态合同摘要不同')
        record['contract'] = contract
    elif 'contract' in record:
        normalize_contract(record['contract'])
    return record


def atomic_torch(path,value,durable=True):
    import os
    import torch
    path = Path(path)
    pending = path.with_name(path.name+'.pending')
    with pending.open('wb') as stream:
        torch.save(value,stream)
        stream.flush()
        if durable:
            os.fsync(stream.fileno())
    os.replace(pending,path)


def require_lora_state(saved,expected):
    if set(saved) != set(expected):
        raise ValueError('训练检查点LoRA键集合不同')
    if any(saved[key].shape != value.shape or saved[key].dtype != value.dtype for key,value in expected.items()):
        raise ValueError('训练检查点LoRA形状或精度不同')


def stamp(path):
    info = Path(path).stat()
    return [info.st_size,info.st_mtime_ns]


def publish(path,saved,name):
    path = Path(path)
    fields = ('identity','contract_identity','implementation','migration',
              'complete_update','topology','step','validation_pending')
    record = {key:saved[key] for key in fields}
    key = 'contract_ref' if 'contract_ref' in saved else 'contract'
    record[key] = saved[key]
    record.update(schema=2 if key=='contract_ref' else 1,checkpoint=path.name,stamp=stamp(path),
        rank_rng_count=len(saved['rank_rng']),weights_export=dict(file=name+'_lora_weights.pt',step=saved['step']))
    write_json(path.parent/(name+'.json'),record)


def checkpoint_path(path):
    path = Path(path)
    pointer = path.with_suffix('.json')
    if not pointer.is_file():
        return path.resolve(strict=True)
    record = read_json(pointer)
    filename = record['checkpoint']
    if Path(filename).name != filename or not filename.startswith('state-') or not filename.endswith('.pt'):
        raise ValueError('检查点元信息包含非法文件名')
    actual = path.parent/filename
    if actual.is_symlink() or record.get('schema') not in (1,2) or record['stamp'] != stamp(actual):
        raise ValueError('检查点元信息与实际文件不同')
    return actual


def metadata(path):
    path = Path(path)
    pointer = path.with_suffix('.json')
    if pointer.is_file():
        record = read_json(pointer)
        checkpoint_path(path)
        return hydrate(record,path.parent)
    # 旧格式迁移仅在父进程读取一次完整状态；下一次保存发布元信息。
    import torch
    saved = torch.load(path,map_location='cpu',weights_only=True)
    record = {key:value for key,value in saved.items() if key not in ('lora','optimizer','scheduler','rank_rng')}
    record['rank_rng_count'] = len(saved['rank_rng'])
    return hydrate(record,path.parent)


def export_weights(directory,name='best'):
    import torch
    from ...artifacts.store import operation_lock
    root = Path(directory).resolve(strict=True)
    if name not in ('latest','best'):
        raise ValueError('导出选择必须为latest或best')
    with operation_lock(root):
        saved = torch.load(checkpoint_path(root/(name+'.pt')),map_location='cpu',weights_only=True)
        if not saved['lora'] or any(not k.endswith(('.lora_A','.lora_B')) for k in saved['lora']):
            raise ValueError('导出检查点不是医学LoRA状态')
        destination = root/(name+'_lora_weights.pt')
        atomic_torch(destination,saved['lora'])
    return dict(file=str(destination),step=saved['step'],identity=saved['identity'],training_updates=0)
