import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch

from cohort import cohort, image_rows, signature
from encoding_ct import digest, encode_worker
from engine import execute


def parser():
    p = argparse.ArgumentParser(description='concept-CHD | 冻结编码、概念学习与疾病预测')
    commands = p.add_subparsers(dest='command', required=True)
    for mode in ('audit','encode','train','evaluate'):
        c = commands.add_parser(mode)
        for name in ('labels','run'):
            c.add_argument('--'+name, type=Path, required=True)
        c.add_argument('--experiment', choices=('E1','E3'), default='E1')
        c.add_argument('--features', type=Path)
        c.add_argument('--coverage', type=Path)
        if mode == 'audit':
            continue
        c.add_argument('--cache', type=Path, required=True)
        c.add_argument('--gpus', type=int, choices=range(5), default=0)
        c.add_argument('--devices', type=int, nargs='+')
        c.add_argument('--auto', action='store_true', help='加载可移除的资源等待模块')
        c.add_argument('--wait', type=float, help='最长等待秒数，默认持续等待')
        if mode == 'encode':
            for name in ('images','weights','bert'):
                c.add_argument('--'+name, type=Path, required=True)
            c.add_argument('--encoder-version', required=True, help='已核的 CT-CLIP 源码版本')
            continue
        c.add_argument('--output', type=Path, required=True)
        c.add_argument('--groups', type=Path)
        c.add_argument('--keep', type=float, default=0.)
        c.add_argument('--epochs', type=int, default=100)
        c.add_argument('--batch', type=int, default=32)
        c.add_argument('--patience', type=int, default=15)
        c.add_argument('--lr', type=float, default=.001)
        c.add_argument('--seed', type=int, default=42)
        if mode == 'train':
            c.add_argument('--phase', choices=('concept','disease','both'), default='both')
            c.add_argument('--resume', action='store_true')
        else:
            c.add_argument('--automatic', type=Path)
            c.add_argument('--report', type=Path, required=True)
    return p


@contextmanager
def resources(a):
    if a.auto:
        from acceleration import allocate, cpu_threads
        with allocate(a.gpus, a.devices, a.wait) as devices:
            yield devices, cpu_threads(len(devices) if a.command == 'encode' else 1)
        return
    if a.wait is not None:
        raise ValueError('--wait 需与 --auto 一起使用')
    indices = list(range(a.gpus)) if a.devices is None else a.devices
    if len(set(indices)) != len(indices) or len(indices) != a.gpus or any(
            i not in range(torch.cuda.device_count()) for i in indices):
        raise ValueError('请检查可见设备序号、重复项和数量')
    yield [f'cuda:{i}' for i in indices] or ['cpu'], max(1, torch.get_num_threads() // max(a.gpus, 1))


def encode(a, d, devices, threads):
    rows = image_rows(a.images, d['ids'])
    bert = [[str(i.relative_to(a.bert)), digest(i)] for i in sorted(a.bert.rglob('*')) if i.is_file()]
    if not bert or not a.encoder_version.strip():
        raise ValueError('需要本机文本编码器及版本')
    identity = signature([a.encoder_version, digest(a.weights), bert, digest(a.images),
                          digest(Path(__file__).with_name('encoding_ct.py'))])
    axis = signature([d['ids'], d['concepts'], d['pairs']])
    a.cache.mkdir(parents=True, exist_ok=False)
    params = devices, threads, rows, d['pairs'], a, identity
    if len(devices) == 1:
        encode_worker(0, *params)
    else:
        torch.multiprocessing.spawn(encode_worker, args=params, nprocs=len(devices), join=True)
    files = {name:digest(a.cache / name) for name in ['text.pt']+[f'{i}.pt' for i in range(len(rows))]}
    with (a.cache / 'index.json').open('x', encoding='utf8') as stream:
        json.dump(dict(axis=axis, identity=identity, files=files), stream)


def main():
    a = parser().parse_args()
    threads_before = torch.get_num_threads()
    torch.set_num_threads(1)
    d = cohort(a)
    torch.set_num_threads(threads_before)
    print(json.dumps(d['statistics']), flush=True)
    if a.command == 'audit':
        return
    if a.command in ('train','evaluate'):
        if min(a.epochs,a.patience,a.batch) <= 0 or not (0 < a.lr < math.inf and 0 <= a.keep < math.inf):
            raise ValueError('超参数不合法')
        if a.command == 'train' and a.phase != 'concept' and not d['statistics']['eligible_diseases']:
            raise ValueError('请提供有效的疾病覆盖审核表')
    with resources(a) as (devices, threads):
        torch.set_num_threads(threads)
        print(json.dumps(dict(devices=devices, threads=threads)), flush=True)
        if a.command == 'encode':
            encode(a, d, devices, threads)
        else:
            execute(a, d, devices)


if __name__ == '__main__':
    main()
