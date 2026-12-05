from contextlib import ExitStack
import math
from pathlib import Path
import re

from filelock import FileLock

from ...artifacts.store import digest,read_json,write_json
from ...observability.events import event
from .local_cache import _readers,_remove


# 2026-12-01，模型未提供，先心代码助手1-2：全部rank退出后，仅清理当前run生成的冻结准备缓存。
def remove_namespace(path,owner):
    if not path.exists():
        return dict(files=0,bytes=0)
    if path.is_symlink() or read_json(path/'owner.json')!=owner:
        raise ValueError('准备缓存归属不同，停止清理')
    count,amount = 0,0
    with ExitStack() as locks:
        locks.enter_context(FileLock(path/'cache.lock',timeout=0))
        children = list(path.iterdir())
        directories = []
        for child in children:
            if child.is_symlink():
                raise ValueError('准备缓存包含链接，停止清理')
            if child.is_dir() and re.fullmatch(r'[0-9a-f]{64}\.(case|pending)',child.name):
                key = child.name.split('.')[0]
                locks.enter_context(FileLock(path/(key+'.lock'),timeout=0))
                if _readers(child):
                    raise RuntimeError('准备缓存仍有活跃读者，停止清理')
                record = read_json(child/'owner.json')
                expected = dict(owner,key=key) if owner['protocol']=='q-validation-prepared-b2nd-v1' else dict(protocol=owner['protocol'],key=key)
                if record!=expected:
                    raise ValueError('准备病例归属不同，停止清理')
                allowed = {'owner.json','entry.json','entry.json.pending','probability.npy','features.npy',
                           'probability.b2nd','features.b2nd'}
                files = list(child.iterdir())
                if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in files):
                    raise ValueError('准备病例存在未知内容，停止清理')
                directories.append((child,key,files))
            elif not child.is_file() or not (child.name in ('owner.json','owner.json.pending','cache.lock') or
                    re.fullmatch(r'[0-9a-f]{64}\.lock',child.name)):
                raise ValueError('准备目录存在未知内容，停止清理')
        for child,key,files in directories:
            count += len(files)
            amount += sum(p.stat().st_size for p in files)
            _remove(child,key)
    files = list(path.iterdir())
    if any(p.is_symlink() or not p.is_file() or not (p.name in ('owner.json','owner.json.pending','cache.lock') or
            re.fullmatch(r'[0-9a-f]{64}\.lock',p.name)) for p in files):
        raise ValueError('准备目录在清理期间发生变化')
    for file in files:
        count += 1
        amount += file.stat().st_size
        file.unlink()
    path.rmdir()
    return dict(files=count,bytes=amount)


def complete(config,stage,summary):
    if config['model']!='q_route1' or stage!='local' or 'q3' in config or config.get('localizer',{}).get('mode')=='landmark_l1':
        return dict(state='not_applicable')
    if summary['update']!=config['updates'] and summary.get('reason')!='early_stopping':
        return dict(state='retained',reason='training_incomplete')
    history = summary['history']
    if not history or not math.isfinite(history[-1].get('validation_loss',float('nan'))):
        raise ValueError('最终验证尚未成功，准备缓存保持原位置')
    run = Path(config['run_dir'])
    checkpoint = run/stage/'latest.pt'
    if checkpoint.is_symlink() or not checkpoint.is_file() or Path(summary['checkpoint']).resolve()!=checkpoint.resolve():
        raise ValueError('最终检查点未确认，准备缓存保持原位置')
    root = Path(config.get('work_root') or run)/'q-training-cache'
    outputs = []
    for name,protocol in (('local-prepared','q-local-prepared-b2nd-v1'),
                          ('local-sparse-prepared','q-local-candidate-b2nd-v1'),
                          ('local-validation-prepared','q-validation-prepared-b2nd-v1')):
        owner = dict(protocol=protocol,run_dir=str(run.resolve()))
        parent = root/name
        path = parent/digest(owner)[:24]
        if parent.is_symlink() or path.resolve().parent!=parent.resolve():
            raise ValueError('准备清理目录被重定向')
        outputs.append(dict(path=str(path),**remove_namespace(path,owner)))
    result = dict(state='removed',update=summary['update'],namespaces=outputs,
                  files=sum(v['files'] for v in outputs),bytes=sum(v['bytes'] for v in outputs))
    write_json(run/stage/'prepared-cleanup.json',dict(date='2026-12-01',model='模型未提供',
        identity='先心代码助手1-2',**result))
    event(run/stage,'q_input_cache_cleanup_completed',**result)
    return result


def complete_prediction(config):
    if (config['model']!='q_route1' or 'q3' in config or
            config.get('localizer',{}).get('mode')=='landmark_l1' or
            not config.get('training_cache',{}).get('sparse_local',False)):
        return dict(state='not_applicable')
    run = Path(config['run_dir'])
    owner = dict(protocol='q-local-candidate-b2nd-v1',run_dir=str(run.resolve()))
    parent = Path(config.get('work_root') or run)/'q-training-cache'/'local-sparse-prepared'
    path = parent/digest(owner)[:24]
    if parent.is_symlink() or path.resolve().parent!=parent.resolve():
        raise ValueError('预测准备清理目录被重定向')
    result = dict(state='removed',path=str(path),**remove_namespace(path,owner))
    event(run/'prediction','q_prediction_cache_cleanup_completed',**result)
    return result
