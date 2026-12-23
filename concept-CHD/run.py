import argparse
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from cohort import cohort, image_rows, signature, read_cache
from encoding_ct import digest, encode_worker
from engine import execute


def parser():
    p = argparse.ArgumentParser(description='concept-CHD | 冻结编码、概念学习与疾病预测')
    commands = p.add_subparsers(dest='command', required=True)
    # 2026-12-23 科研助手1-2。E3 研究入口与既有冻结训练使用独立参数。
    from e3 import arguments
    arguments(commands.add_parser('e3', help='A4、B1 与可移除的两轮 E3 对照'))
    for mode in ('audit','encode','train','evaluate'):
        c = commands.add_parser(mode)
        for name in ('labels','run'):
            c.add_argument('--'+name, type=Path, required=True)
        c.add_argument('--experiment', choices=('E1','E2','E3'), default='E1')
        c.add_argument('--features', type=Path)
        c.add_argument('--coverage', type=Path)
        c.add_argument('--threads', type=int, help='申请整个任务的 CPU 计算线程总数，资源不足时等待')
        c.add_argument('--wait', type=float, help='最长等待秒数，默认持续等待')
        c.set_defaults(gpus=0, devices=None, auto=False, lock_dir=None)
        if mode == 'audit':
            continue
        c.add_argument('--cache', type=Path, required=True)
        c.add_argument('--gpus', type=int, choices=range(5), default=0)
        c.add_argument('--devices', type=int, nargs='+')
        c.add_argument('--auto', action='store_true', help='加载可移除的资源等待模块')
        c.add_argument('--lock-dir', type=Path, help='同机各任务共用的资源锁目录')
        if mode == 'encode':
            c.add_argument('--resume-cache', help='原扫描轴、编码来源和文本文件摘要的联合 SHA256')
            c.add_argument('--author-manifest-sha256', help='启用 CHD1282 作者间距，核对扩展影像清单摘要')
            c.add_argument('--verify-pair', action='store_true', help='只验证前两例，不写入编码缓存')
            c.add_argument('--prefetch', type=int, choices=range(5),
                           help='每个编码进程最多提前准备的病例数，0 关闭，加速模式 GPU 默认 2')
            for name in ('images','weights','bert'):
                c.add_argument('--'+name, type=Path, required=True)
            c.add_argument('--encoder-version', required=True, help='已核的 CT-CLIP 源码版本')
            continue
        c.add_argument('--output', type=Path, required=True)
        c.add_argument('--groups', type=Path)
        c.add_argument('--keep', type=float, default=0.)
        c.add_argument('--epochs', type=int, default=200)
        c.add_argument('--batch', type=int, default=32)
        c.add_argument('--patience', type=int, default=50)
        c.add_argument('--lr', type=float, default=.001)
        c.add_argument('--seed', type=int, default=42)
        c.add_argument('--aux-weight', type=float, help='E2 第一阶段辅助回归系数，默认 0.1')
        if mode == 'train':
            c.add_argument('--phase', choices=('concept','disease','both'), default='both')
            c.add_argument('--resume', action='store_true')
        else:
            c.add_argument('--automatic', type=Path)
            c.add_argument('--report', type=Path, required=True)
    return p


def thread_plan(total, workers):
    if total < workers:
        raise ValueError('每个计算进程至少需要一个 CPU 线程')
    base, extra = divmod(total, workers)
    return [base + (i < extra) for i in range(workers)]


@contextmanager
def resources(a):
    workers = max(1, a.gpus) if a.command == 'encode' else 1
    if a.threads is not None:
        plan = thread_plan(a.threads, workers)
        a.auto = True
    if a.auto:
        from acceleration import allocate, cpu_threads
        with allocate(a.gpus, a.devices, a.wait, threads=a.threads, lock_dir=a.lock_dir,
                      readonly=a.command == 'audit',
                      persistent_memory=a.command=='encode' and a.experiment=='E1' and not a.verify_pair) as devices:
            yield devices, plan if a.threads is not None else [cpu_threads(workers)] * workers
        return
    if a.wait is not None or a.lock_dir is not None:
        raise ValueError('--wait 和 --lock-dir 需配合 --threads 或 --auto')
    indices = list(range(a.gpus)) if a.devices is None else a.devices
    if len(set(indices)) != len(indices) or len(indices) != a.gpus or any(
            i not in range(torch.cuda.device_count()) for i in indices):
        raise ValueError('请检查可见设备序号、重复项和数量')
    n = 1 if a.command == 'audit' else max(1, torch.get_num_threads() // max(a.gpus, 1))
    yield [f'cuda:{i}' for i in indices] or ['cpu'], [n] * workers


def encode_rank(rank, devices, threads, rows, pairs, args, identity):
    if len(devices) > 1:
        # 每个子进程仅暴露自己获准的设备，保留原分片步长。
        if torch.cuda.is_initialized():
            raise RuntimeError('必须在子进程初始化 CUDA 之前绑定编码设备')
        indices = [torch.device(d).index for d in devices]
        if None in indices or len(set(indices)) != len(indices):
            raise ValueError('编码设备序号无效或重复')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        ids = [v.strip() for v in visible.split(',')] if visible is not None else None
        assigned = [ids[i] if ids is not None else str(i) for i in indices]
        if not all(assigned) or len(set(assigned)) != len(assigned):
            raise ValueError('编码设备映射为空或重复')
        os.environ['CUDA_VISIBLE_DEVICES'] = assigned[rank]
        if torch.cuda.device_count() != 1:
            raise RuntimeError('编码进程必须只看到获准的单张显卡')
        torch.cuda.set_device(0)
        devices = list(devices)
        devices[rank] = 'cuda:0'
        print(json.dumps(dict(rank=rank, assigned_gpu=assigned[rank], local_device=0)), flush=True)
    if args.threads and len(devices) > 1 and hasattr(os, 'sched_setaffinity'):
        cores = sorted(os.sched_getaffinity(0))
        start = sum(threads[:rank])
        os.sched_setaffinity(0, cores[start:start+threads[rank]])
    count = len(rows[rank::len(devices)])
    workers = min(args.prefetch, threads[rank] - 1, count) if count > 1 else 0
    intra = threads[rank] // (workers + 1)
    print(json.dumps(dict(rank=rank, prefetch=workers, intra_threads=intra)), flush=True)
    with threadpool_limits(intra):
        encode_worker(rank, devices, intra, rows, pairs, args, identity, workers)


def checked_partial(cache, rows, axis, identities, proof):
    # 2026-12-19 先心代码助手1-2，旧任务没有逐例索引，按实际文件核验并保留其首次核验摘要。
    if cache.is_symlink() or not cache.is_dir() or cache.resolve() != cache.absolute():
        raise ValueError('续接要求真实的原编码目录')
    owned = {f'{row[0]}.pt' for row in rows} | {'text.pt'}
    paths = list(cache.iterdir())
    for p in paths:
        if p.name not in owned or p.is_symlink() or not p.is_file() or p.stat().st_nlink!=1:
            raise ValueError('缓存中存在计划外条目或链接')
        if hasattr(os,'getuid') and p.stat().st_uid!=os.getuid():
            raise PermissionError('缓存文件不属于当前账号')
    hashes = {p.name:digest(p) for p in paths}
    text = torch.load(cache/'text.pt',map_location='cpu',weights_only=True)
    identity = text['identity']
    if (identity not in identities
            or signature([axis,identity,hashes['text.pt']])!=proof
            or not 0<float(text['temperature'])<math.inf):
        raise ValueError('原始编码来源、扫描轴或文本摘要不符')
    for p in paths:
        is_text = p.name=='text.pt'
        value = text['text'] if is_text else torch.load(p,map_location='cpu',weights_only=True)
        if (value.shape!=((171,2,512) if is_text else (512,)) or value.dtype!=torch.float32
                or not torch.isfinite(value).all() or (value.norm(dim=-1)-1).abs().max()>1e-4):
            raise ValueError(f'不完整的编码文件，原件保留 {p.name}')
    missing = [row for row in rows if f'{row[0]}.pt' not in hashes]
    print(json.dumps(dict(reused=len(rows)-len(missing),remaining=len(missing))),flush=True)
    return missing, identity, hashes


def encoding_inputs(a, d):
    rows = image_rows(a.images, d['ids'], a.author_manifest_sha256)
    bert = [[str(i.relative_to(a.bert)), digest(i)] for i in sorted(a.bert.rglob('*')) if i.is_file()]
    if not bert or not a.encoder_version.strip():
        raise ValueError('需要本机文本编码器及版本')
    sources = [a.encoder_version, digest(a.weights), bert, digest(a.images)]
    if a.author_manifest_sha256 is not None:
        if sources[-1] != a.author_manifest_sha256:
            raise ValueError('读取期间作者间距清单已变化')
        sources.append('chd1282-author-ras-v1')
    identity = signature([*sources, digest(Path(__file__).with_name('encoding_ct.py'))])
    axis = signature([d['ids'], d['concepts'], d['pairs']])
    legacy = 'edc8e486a4ce56fc281039485ce3322ba489b2875545541b5588bacb00a48d2b'
    identities = {identity, signature([*sources,legacy])}
    if a.resume_cache and not (a.cache/'index.json').exists():
        missing, identity, a.original_files = checked_partial(a.cache,rows,axis,identities,a.resume_cache)
        return missing, identity, axis
    if a.verify_pair:
        if len(rows) < 2 or a.gpus != 1 or not a.auto or a.devices:
            raise ValueError('两例验证要求自动分配一张空闲显卡')
        return rows[:2], identity, axis
    if a.cache.exists():
        if not (a.cache / 'index.json').is_file():
            raise ValueError('缓存未完成，保留原目录，请指定新的 --cache')
        text = read_cache(d, a.cache)
        # 362a118d 使用相同的预处理、编码和向量格式。
        previous = '62220439f76328dc7f7c8223fcc958b3df7af6983662d0ae95ef4b3102622179'
        if a.resume_cache and signature([axis,text['identity'],digest(a.cache/'text.pt')])!=a.resume_cache:
            raise ValueError('已完成缓存与续接凭据不符')
        if text['identity'] not in identities and (a.author_manifest_sha256 is not None or
                                            text['identity'] != signature([*sources, previous])):
            raise ValueError('缓存与编码器版本、权重、BERT 或影像清单不匹配')
        print(json.dumps(dict(cache_reused=True, scans=len(rows), cache_id=d['cache_id'])), flush=True)
        return None
    return rows, identity, axis


def encode(a, d, devices, threads, inputs):
    rows, identity, axis = inputs
    if a.verify_pair:
        if len(rows) != 2 or len(devices) != 1:
            raise ValueError('验证只能执行两例和单卡')
        encode_rank(0, devices, threads, rows, d['pairs'], a, identity)
        return
    if not a.resume_cache:
        a.cache.mkdir(parents=True, exist_ok=False)
    params = devices, threads, rows, d['pairs'], a, identity
    if rows and len(devices) == 1:
        encode_rank(0, *params)
    elif rows:
        torch.multiprocessing.spawn(encode_rank, args=params, nprocs=len(devices), join=True)
    files = {name:digest(a.cache / name) for name in ['text.pt']+[f'{i}.pt' for i in range(len(d['ids']))]}
    if a.resume_cache and any(files[k]!=v for k,v in a.original_files.items()):
        raise ValueError('续接期间已有向量发生变化，拒绝生成索引')
    with (a.cache / 'index.json').open('x', encoding='utf8') as stream:
        json.dump(dict(axis=axis, identity=identity, files=files), stream)


def options(argv=None):
    a = parser().parse_args(argv)
    if a.command == 'e3':
        return a
    if a.command=='encode' and a.resume_cache is not None:
        if a.experiment!='E1' or a.verify_pair or len(a.resume_cache)!=64 or len(bytes.fromhex(a.resume_cache))!=32:
            raise ValueError('续接须提供完整来源摘要，且不能与两例验证共用')
    if a.command in ('train','evaluate'):
        if a.experiment == 'E2':
            if a.aux_weight is None:
                a.aux_weight = .1
            if not 0 < a.aux_weight < math.inf:
                raise ValueError('E2 辅助回归系数须为有限正数')
        elif a.aux_weight is not None:
            raise ValueError('--aux-weight 仅用于 E2')
    if a.experiment == 'E2':
        if a.command=='evaluate' and a.features is None:
            a.features = Path(__file__).with_name('volumes.csv')
        if (a.command in ('train','audit','evaluate')) != (a.features is not None):
            raise ValueError('E2 审计、训练和评价需要 --features')
        if getattr(a, 'automatic', None) is not None:
            raise ValueError('E2 预测只使用 CT')
    return a


def main():
    a = options()
    if a.command == 'e3':
        from e3 import execute as run_e3
        run_e3(a)
        return
    if a.command == 'encode':
        if a.prefetch is None:
            a.prefetch = 2 if a.gpus and (a.auto or a.threads is not None) else 0
        if a.prefetch:
            a.auto = True
        # 缓存命中时无需获取 GPU 锁或加载模型。
        with threadpool_limits(1):
            d = cohort(a)
            inputs = encoding_inputs(a, d)
        if inputs is None:
            return
    if a.command in ('train','evaluate'):
        if min(a.epochs,a.patience,a.batch) <= 0 or not (0 < a.lr < math.inf and 0 <= a.keep < math.inf):
            raise ValueError('超参数不合法')
    with resources(a) as (devices, threads), threadpool_limits(threads[0] if len(threads)==1 else 1):
        torch.set_num_threads(threads[0] if len(threads)==1 else 1)
        print(json.dumps(dict(devices=devices, threads=sum(threads), worker_threads=threads)),
              file=sys.stderr, flush=True)
        if a.command != 'encode':
            d = cohort(a)
        print(json.dumps(d['statistics']), flush=True)
        if a.command == 'audit':
            return
        if a.command == 'train' and a.phase != 'concept' and not d['statistics']['eligible_diseases']:
            raise ValueError('请提供有效的疾病覆盖审核表')
        if a.command == 'encode':
            encode(a, d, devices, threads, inputs)
        else:
            execute(a, d, devices)


if __name__ == '__main__':
    main()
