# 2026-12-07，N1：双rank真实身份、资源登记与完成后释放协议。
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time
from uuid import uuid4

import psutil

from ...artifacts.store import read_json, write_json


def require_time(payload):
    if payload['deadline_epoch'] is not None and time() >= payload['deadline_epoch']:
        raise TimeoutError('双卡进程启动/登记/完成超过本次执行截止时间')
    memory = psutil.virtual_memory()
    if memory.available < memory.total*.05:
        raise MemoryError('双卡进程共同主存余量低于5%')


def coordinate(payload, worker_identity):
    from .worker import await_completion_release

    root = Path(payload['output'])
    directory = root/'ddp-runs'/uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    payload = dict(payload,deadline_epoch=time()+payload['timeout_seconds'] if payload['timeout_seconds'] is not None else None,
                   rendezvous=(directory/'rendezvous').as_uri())
    ranks = []
    try:
        for rank in range(2):
            ready,completed = directory/f'ready-{rank}.json',directory/f'completed-{rank}.json'
            log = (directory/f'rank-{rank}.log').open('x',encoding='utf-8')
            env = dict(os.environ,CHD_VOXTELL_RANK_READY=str(ready),
                OMP_NUM_THREADS=str(payload['cpu_threads']),MKL_NUM_THREADS=str(payload['cpu_threads']),
                ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(payload['cpu_threads']),
                TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
            process = subprocess.Popen([payload['config']['python'],'-B','-m',
                'chd_segmentation.models.voxtell.distributed_worker','--rank',str(rank)],
                stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True,encoding='utf-8',
                env=env,cwd=payload['config']['backend_root'])
            ranks.append(dict(rank=rank,process=process,ready=ready,completed=completed,
                              failed=directory/f'failed-{rank}.json',log=log,
                              birth=psutil.Process(process.pid).create_time()))
        while not all(item['ready'].is_file() for item in ranks):
            require_time(payload)
            for item in ranks:
                if item['process'].poll() is not None:
                    raise subprocess.CalledProcessError(item['process'].returncode,item['process'].args)
            sleep(.05)
        identities = []
        for item in ranks:
            actual = read_json(item['ready'])
            process = psutil.Process(actual['pid'])
            if (actual != dict(rank=item['rank'],pid=item['process'].pid,birth=item['birth']) or
                    process.create_time() != actual['birth'] or not any(
                        p.pid == worker_identity['pid'] and p.create_time() == worker_identity['birth'] for p in process.parents())):
                raise ValueError('双rank真实出生身份或父子归属不同')
            identities.append(actual)
        admission = dict(worker_identity=worker_identity,rank_workers=identities,identity=payload['identity'])
        write_json(payload['ranks_ready'],admission)
        while not Path(payload['ranks_admitted']).is_file():
            require_time(payload)
            for item in ranks:
                if item['process'].poll() is not None:
                    raise subprocess.CalledProcessError(item['process'].returncode,item['process'].args)
            sleep(.05)
        if read_json(payload['ranks_admitted']) != admission:
            raise ValueError('父资源会话没有确认同一双rank身份')
        for item in ranks:
            request = dict(payload,rank=item['rank'],rank_completed=str(item['completed']),rank_failed=str(item['failed']))
            item['process'].stdin.write(json.dumps(request,allow_nan=False)+'\n')
            item['process'].stdin.flush()
        while not all(item['completed'].is_file() for item in ranks):
            require_time(payload)
            for item in ranks:
                if item['failed'].is_file():
                    failure = read_json(item['failed'])
                    if (failure.get('identity') != payload['identity'] or failure.get('rank') != item['rank'] or
                            failure.get('worker_identity') != identities[item['rank']]):
                        raise ValueError('双rank失败记录的归属不同')
                    raise RuntimeError('真实ddp2 rank失败：'+failure['traceback'])
                if item['process'].poll() is not None:
                    raise subprocess.CalledProcessError(item['process'].returncode,item['process'].args)
            sleep(.2)
        results = []
        for item,identity in zip(ranks,identities):
            if read_json(item['completed']) != dict(worker_identity=identity,identity=payload['identity'],action='train'):
                raise ValueError('双rank工作完成证据与登记身份不同')
            result = read_json(root/f'result-rank{item["rank"]}.json')
            if result['worker_identity'] != identity or result['identity'] != payload['identity']:
                raise ValueError('双rank实际结果不属于本次运行')
            results.append(result)
        if any(results[0][key] != results[1][key] for key in (
                'updates','attempts','sampling_state','experiment_contract','distributed')):
            raise ValueError('双rank完成后的真实进度/科学合同不一致')
        result = dict(results[0],worker_identity=worker_identity,rank_workers=identities,
            rank_results=[dict(rank=r['rank'],restore_verification=r['restore_verification'],
                seconds=r['seconds'],torch_peak_allocated_bytes=r['torch_peak_allocated_bytes'],
                torch_peak_reserved_bytes=r['torch_peak_reserved_bytes']) for r in results])
        write_json(root/'result.json',result)
        # 所有计算rank仍在等待，父进程先核监控成功，再逐一放行退出。
        await_completion_release(payload,worker_identity)
        for item,identity in zip(ranks,identities):
            item['process'].stdin.write(json.dumps(dict(action='release_completed_rank',worker_identity=identity,
                                                      identity=payload['identity']))+'\n')
            item['process'].stdin.flush()
            item['process'].stdin.close()
        for item in ranks:
            if item['process'].wait(timeout=30) != 0:
                raise subprocess.CalledProcessError(item['process'].returncode,item['process'].args)
    finally:
        for item in ranks:
            process = item['process']
            if process.poll() is None:
                actual = psutil.Process(process.pid)
                if actual.create_time() != item['birth']:
                    raise ValueError('清理时双rank出生身份不同，保留未知进程')
                process.terminate()
                process.wait(timeout=30)
            if not process.stdin.closed:
                process.stdin.close()
            item['log'].close()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--rank',type=int,choices=(0,1),required=True)
    args = parser.parse_args()
    process = psutil.Process()
    identity = dict(rank=args.rank,pid=process.pid,birth=process.create_time())
    write_json(os.environ['CHD_VOXTELL_RANK_READY'],identity)
    payload = json.loads(sys.stdin.readline())
    if payload['rank'] != args.rank:
        raise ValueError('双rank启动参数与载荷不同')
    from .distributed_training import execute_rank
    execute_rank(payload,identity)
    write_json(payload['rank_completed'],dict(worker_identity=identity,identity=payload['identity'],action='train'))
    expected = dict(action='release_completed_rank',worker_identity=identity,identity=payload['identity'])
    if json.loads(sys.stdin.readline()) != expected:
        raise ValueError('双rank正常退出放行不同')


if __name__ == '__main__':
    main()
