# 2026-12-09，N1：未开始训练的实验只允许修复运行入口和资源等待设置。
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import yaml

from ...artifacts.store import operation_lock
from .backend import API_SHA256, python_executable
from .config import config_value


def interpreter_identity(executable):
    entry = python_executable(executable)
    result = subprocess.run([str(entry),'-B','-c',
        'import json,sys; print(json.dumps(dict(executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix)))'],
        check=True,text=True,encoding='utf-8',stdout=subprocess.PIPE,timeout=30,
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
    value = json.loads(result.stdout)
    if os.path.normcase(os.path.abspath(value['executable'])) != os.path.normcase(str(entry)):
        raise ValueError('实际Python启动入口与所选入口不同')
    root = entry.parent.parent
    if (root/'pyvenv.cfg').is_file() and Path(value['prefix']).resolve() != root.resolve():
        raise ValueError('所选入口没有激活对应虚拟环境')
    return value


def repair_value(raw, *, python, backend_root):
    if not isinstance(raw,dict) or raw.get('model') != 'voxtell' or 'experiment' not in raw:
        raise ValueError('修复需要已有VoxTell实验配置')
    value = deepcopy(raw)
    value['python'] = str(python_executable(python))
    value['backend_root'] = str(Path(backend_root).resolve(strict=True))
    for name, expected in API_SHA256.items():
        if sha256((Path(value['backend_root'])/name).read_bytes()).hexdigest() != expected:
            raise ValueError('新后端与固定原生接口不同：'+name)
    value['resources'].update(gpu_ids=None,max_wait=None,host_max_wait=None,memory_wait_seconds=None)
    return value


@contextmanager
def idle_configuration(config_path, *, launcher_lock_fd=None):
    experiment = config_path.parent.parent
    with ExitStack() as locks:
        path = experiment/'logs/experiment.lock'
        if sys.platform == 'linux':
            import fcntl
            if launcher_lock_fd is not None:
                if not os.path.samestat(os.fstat(launcher_lock_fd),path.stat()):
                    raise ValueError('继承的启动锁描述符不属于本实验')
                fcntl.flock(launcher_lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            elif path.exists():
                stream = locks.enter_context(path.open('a'))
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        elif path.exists() or launcher_lock_fd is not None:
            raise RuntimeError('非Linux修复不能核验已有服务器启动锁')
        locks.enter_context(operation_lock(experiment))
        train = experiment/'train'
        if train.exists():
            locks.enter_context(FileLock(str(train/'.run.lock'),timeout=0))
            if any(path.name != '.run.lock' for path in train.iterdir()):
                raise FileExistsError('训练目录已有产物，保持原配置并拒绝修复')
        yield


def repair_config(path, *, python, backend_root, launcher_lock_fd=None):
    path = Path(path).resolve(strict=True)
    if path.name != 'voxtell_imagechd.yaml' or path.parent.name != 'config':
        raise ValueError('修复只接受实验config/voxtell_imagechd.yaml')
    with idle_configuration(path,launcher_lock_fd=launcher_lock_fd):
        original = path.read_bytes()
        raw = yaml.safe_load(original)
        value = repair_value(raw,python=python,backend_root=backend_root)
        environment = interpreter_identity(value['python'])
        # 只修复运行设置；来源与模型材料由后续check原位核验。
        config_value(raw)
        config_value(value)
        if raw == value:
            return dict(status='unchanged',config=str(path),python_environment=environment,
                        sha256=sha256(original).hexdigest())
        backup = path.with_name(path.name+'.before-runtime-repair-'+sha256(original).hexdigest()+'.bak')
        if backup.exists():
            if backup.read_bytes() != original:
                raise ValueError('备份内容与原配置不同')
        else:
            with backup.open('xb') as stream:
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())
        pending = path.with_name(path.name+'.repair.pending')
        with pending.open('x',encoding='utf-8',newline='\n') as stream:
            yaml.safe_dump(value,stream,allow_unicode=True,sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        if path.read_bytes() != original:
            raise ValueError('配置在修复期间变化，保留原件和备份')
        os.replace(pending,path)
        return dict(status='repaired',config=str(path),backup=str(backup),
            original_sha256=sha256(original).hexdigest(),sha256=sha256(path.read_bytes()).hexdigest(),
            changed_keys=['python','backend_root','resources.gpu_ids','resources.max_wait',
                          'resources.host_max_wait','resources.memory_wait_seconds'],
            python_environment=environment,model_loaded=False,updates=0)
