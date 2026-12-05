from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
from .cache import discard_file_pages


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def file_digest(path, *, evict=False, boundary=None):
    with Path(path).open("rb") as stream:
        return sha256_file(stream, evict=evict, boundary=boundary)


def sha256_file(stream, *, evict=False, boundary=None):
    value = sha256()
    while True:
        if boundary is not None:
            boundary()
        begin = stream.tell() if evict else 0
        block = stream.read(4 * 1024 ** 2)
        if not block:
            break
        value.update(block)
        if evict:
            discard_file_pages(stream, begin, len(block))
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_data(value):
    # 2026-11-30，模型未提供，先心代码助手1-2：JSON边界统一保留数值类型及整数精度。
    if isinstance(value,np.ndarray):
        return json_data(value.tolist())
    if isinstance(value,np.integer):
        return int(value)
    if isinstance(value,np.floating):
        return float(value)
    if isinstance(value,np.bool_):
        return bool(value)
    if isinstance(value,dict):
        return {json_data(key):json_data(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_data(item) for item in value]
    return value


def json_dumps(value, **options):
    return json.dumps(json_data(value),**options)


def write_json(path, value, *, durable=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    with pending.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(json_data(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        if durable:
            os.fsync(stream.fileno())
    os.replace(pending, path)


@contextmanager
def operation_lock(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".run.lock"), timeout=0):
        yield


def require_output(path, work_root, protected=()):
    result, root = Path(path).resolve(), Path(work_root).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError("输出必须位于工作目录的专用子目录中")
    for source in protected:
        source = Path(source).resolve()
        if result == source or result.is_relative_to(source) or source.is_relative_to(result):
            raise ValueError("输出与受保护的输入或代码位置重叠")
    return result


def require_result_output(config, path, protected=()):
    root = config["work_root"] if config.get("result_root") is None else config["result_root"]
    inputs = [config[key] for key in ("run_dir", "manifest", "plan", "pretrained")]
    return require_output(path, root, [*inputs, Path(__file__).parents[3], *protected])
