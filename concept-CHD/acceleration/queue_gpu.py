# 2026-12-20 先心代码助手1-2，隔离服务内等卡。只交接给同一版本的实验一编码。
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


def uuid(value):
    if not isinstance(value, str) or not re.fullmatch(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}', value):
        raise ValueError('GPU UUID 无法核实')
    return value


def registered(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_nlink != 1 or not 0 < st.st_size <= 1048576:
            raise ValueError('共享登记文件身份异常')
        rows = json.load(f)
    if not isinstance(rows, list) or not all(isinstance(r['uuids'], list) for r in rows):
        raise ValueError('共享登记格式异常')
    return {uuid(key) for row in rows for key in row['uuids']}


def query(option):
    return subprocess.check_output(['/usr/bin/nvidia-smi', option, '--format=csv,noheader,nounits'],
                                   timeout=8, text=True).splitlines()


def host_cards(raw, visible):
    # 2026-12-20 先心代码助手1-2，物理编号只来自宿主机，隔离内按完整 UUID 关联。
    pairs = json.loads(raw)
    cards = {}
    for key, index in pairs:
        if type(index) is not int or index <= 0:
            raise ValueError('宿主候选卡必须为非零物理编号')
        if uuid(key) in cards or index in cards.values():
            raise ValueError('宿主候选 UUID 或物理编号重复')
        cards[key] = index
    keys = visible.split(',')
    if len(keys) < 2 or len(keys)!=len(set(keys)) or not set(keys) <= cards.keys():
        raise ValueError('可见设备不满足宿主授权映射')
    return cards


def check_device(idx, key, mig, seen):
    if not idx.isdecimal():
        raise ValueError('隔离内设备编号无效')
    if key in seen or int(idx) in seen.values():
        raise ValueError('隔离内候选 UUID 或局部编号重复')
    if mig not in ('Disabled','[N/A]','N/A'):
        raise ValueError(f'候选显卡 MIG 模式不允许 {mig!r}')
    seen[key] = int(idx)


def idle(candidates, registry):
    visible = os.environ['CUDA_VISIBLE_DEVICES']
    host_cards(os.environ['CONCEPT_HOST_CARDS'], visible)
    if candidates != set(visible.split(',')):
        raise ValueError('实际调度 UUID 与可见设备不符')
    rows = query('--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu,mig.mode.current')
    used = {uuid(x.strip()) for x in query('--query-compute-apps=gpu_uuid')} | registered(registry)
    seen, free = {}, {}
    for row in rows:
        idx, key, total, spare, load, mig = map(str.strip, row.split(','))
        if key not in candidates:
            continue
        check_device(idx, key, mig, seen)
        total, spare, load = int(total), int(spare), int(load)
        if key not in used and load == 0 and 0 < total * 95 <= spare * 100 <= total * 100:
            free[key] = spare
    if seen.keys() != candidates:
        raise RuntimeError('授权候选显卡不可见')
    return free


def main():
    registry, seconds, *args = sys.argv[1:]
    if (seconds != '43180' or args[:1] != ['encode'] or args[args.index('--gpus')+1] != '2'
            or '--verify-pair' in args or '--devices' in args or '--auto' not in args):
        raise ValueError('仅支持实验一双卡自动编码')
    candidates = {uuid(k) for k in os.environ['CUDA_VISIBLE_DEVICES'].split(',')}
    host = host_cards(os.environ['CONCEPT_HOST_CARDS'], os.environ['CUDA_VISIBLE_DEVICES'])
    if set(host) != candidates:
        raise ValueError('初始候选范围与宿主授权不一致')
    previous, last = set(), None
    started = time.monotonic()
    while True:
        free = idle(candidates, registry)
        stable = previous.intersection(free)
        if len(stable) >= 2:
            chosen = sorted(stable, key=lambda k: (-free[k], k))[:2]
            if set(chosen) <= idle(candidates, registry).keys():
                break
            free = {}
        now = time.monotonic()
        if last is None or now - last >= 60:
            print(json.dumps(dict(wait_gpu_seconds=int(now-started), idle=len(free), required=2)), flush=True)
            last = now
        previous = set(free)
        time.sleep(5)
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(chosen)
    os.environ['CONCEPT_QUEUE_REGISTRY'] = registry
    print(json.dumps(dict(selected=chosen, physical_indices=[host[k] for k in chosen],
                          encoding_limit_seconds=int(seconds))), flush=True)
    run = Path(__file__).resolve().parents[1] / 'run.py'
    os.execv('/usr/bin/timeout', ['timeout','--kill-after=20s',seconds+'s',
                                sys.executable,'-B','-s',str(run),*args])


if __name__ == '__main__':
    main()
