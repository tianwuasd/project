# 2026-11-30｜GPT-6｜代码助手2｜原子快照完成后核对完整目录清单。
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic,sleep

from check_windows_inventory import inventory


def run_entry(command,project,environment,batch,tag,timeout,ram_bytes,file_limit,byte_limit,
              tool_root,pending_event=None):
    batch = Path(batch).resolve(strict=True)
    if Path(tag).name!=tag or not tag or timeout<=0:
        raise ValueError('步骤名称或剩余时限无效')
    sys.path.insert(0,str(Path(tool_root).resolve(strict=True)/'src'))
    from chd_mini.windows_job import supervise
    from chd_mini.processes import stop_owned
    log,receipt = batch/(tag+'.log'),batch/(tag+'.job.json')
    owner_path = batch/(tag+'.owner.json')
    if pending_event is not None:
        pending_event = Path(pending_event).absolute()
        if not pending_event.is_relative_to(batch):
            raise ValueError('待验证事件路径超出本轮目录')
    pool = ThreadPoolExecutor(max_workers=1)
    interrupted,peak_files,peak_bytes = False,0,0
    began = monotonic()
    future = pool.submit(supervise,command,project,environment,log,timeout,256*2**10,ram_bytes,receipt)
    try:
        while not future.done():
            # 实际监督入口复用Windows枚举缓存，避免二次读取瞬时锁的路径元数据。
            rows = inventory(batch,skip_snapshot_pending=True)
            peak_files = max(peak_files,len(rows))
            peak_bytes = max(peak_bytes,sum(row['bytes'] for row in rows))
            if peak_files>file_limit or peak_bytes>byte_limit:
                raise OSError('本轮副产物达到文件或容量上限')
            if pending_event is not None and not interrupted and pending_event.is_file():
                if '"event": "model_pending_validation_saved"' in pending_event.read_text(encoding='utf-8'):
                    owner = json.loads(owner_path.read_text(encoding='utf-8'))
                    stop_owned({owner['pid']:owner['birth']})
                    interrupted = True
            sleep(.05 if pending_event is not None else .5)
        if not interrupted:
            future.result()
        if pending_event is not None and not interrupted:
            raise RuntimeError('没有在真实pending保存后中断，停止本轮')
    finally:
        if not future.done() and owner_path.is_file():
            owner = json.loads(owner_path.read_text(encoding='utf-8'))
            stop_owned({owner['pid']:owner['birth']})
        pool.shutdown(wait=True)
        if not receipt.is_file():
            raise RuntimeError('监督器缺少实际作业回执')
        job = json.loads(receipt.read_text(encoding='utf-8'))
        if not job['all_workers_exited']:
            raise RuntimeError('步骤仍有活动进程，保留现场')
    return dict(job=job,intentional_pending_interruption=interrupted,
                peak_files=peak_files,peak_bytes=peak_bytes,seconds=monotonic()-began)


def main():
    if not sys.dont_write_bytecode:
        raise ValueError('请使用python -B执行')
    parser = argparse.ArgumentParser()
    parser.add_argument('--inspect-root',type=Path,action='append',required=True)
    args = parser.parse_args()
    if not 1<=len(args.inspect_root)<=2:
        parser.error('仅检查1–2个真实目录')
    from check_windows_inventory import no_writes
    sys.addaudithook(no_writes)
    began = monotonic()
    rows = [inventory(root) for root in args.inspect_root]
    print(json.dumps(dict(entry='run_q3_case_entry',directories=len(rows),files=[len(r) for r in rows],
        bytes=[sum(f['bytes'] for f in r) for r in rows],seconds=monotonic()-began,
        updates=0,output_files=0,scope='实际监督入口使用的清单函数；未启动作业'),ensure_ascii=False))


if __name__=='__main__':
    main()
