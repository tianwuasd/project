from pathlib import Path

from ...artifacts.store import read_json,write_json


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
    fields = ('identity','contract','contract_identity','implementation','migration',
              'complete_update','topology','step','validation_pending')
    record = {key:saved[key] for key in fields}
    record.update(schema=1,checkpoint=path.name,stamp=stamp(path),rank_rng_count=len(saved['rank_rng']))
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
    if actual.is_symlink() or record.get('schema') != 1 or record['stamp'] != stamp(actual):
        raise ValueError('检查点元信息与实际文件不同')
    return actual


def metadata(path):
    path = Path(path)
    pointer = path.with_suffix('.json')
    if pointer.is_file():
        record = read_json(pointer)
        checkpoint_path(path)
        record['contract']['science']['prompts'] = {
            int(key):value for key,value in record['contract']['science']['prompts'].items()}
        return record
    # 旧格式迁移仅在父进程读取一次完整状态；下一次保存发布元信息。
    import torch
    saved = torch.load(path,map_location='cpu',weights_only=True)
    record = {key:value for key,value in saved.items() if key not in ('lora','optimizer','scheduler','rank_rng')}
    record['rank_rng_count'] = len(saved['rank_rng'])
    return record
