# 2026-12-13｜先心代码助手2-2｜正常诊断退出保留外层会话至凭据核验结束。
from contextlib import contextmanager
import ctypes
import os
import signal

import psutil

from ..acceleration.registry import close_members
from ..observability.events import event


def children(*, exclude=()):
    owner = psutil.Process()
    parents = {owner.pid: owner.create_time()}
    observed = list(psutil.process_iter(['ppid', 'create_time']))
    found = {}
    while True:
        added = [p for p in observed if p.pid not in parents and p.info['ppid'] in parents
                 and (p.pid, p.info['create_time']) not in exclude]
        if not added:
            return found
        for process in added:
            birth = process.info['create_time']
            if birth is None or birth < parents[process.info['ppid']]:
                raise RuntimeError('子进程出生身份缺失或与父进程不同')
            parents[process.pid] = birth
            found[(process.pid, birth)] = process


@contextmanager
def worker_lifecycle(config, owner, cancel, directory,*,cancel_on_success=True):
    # 2026-12-02｜模型未提供｜代码助手1-2｜生产launcher停止及本批子进程回收。
    before = set(children())
    subreaper = ctypes.c_int()
    native = None
    if os.name == 'posix' and hasattr(os, 'pidfd_open'):
        native = ctypes.CDLL(None, use_errno=True)
        if native.prctl(37, ctypes.byref(subreaper), 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), '读取Linux子进程回收属性失败')
        if native.prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), '设置Linux子进程回收属性失败')
    received = []

    def stop(number, frame):
        received.append(number)
        cancel.set()
        raise SystemExit(128 + number)

    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    completed = False
    try:
        for number in previous:
            signal.signal(number, stop)
        yield
        completed = True
    finally:
        for number in previous:
            signal.signal(number, signal.SIG_IGN)
        try:
            if not completed or cancel_on_success:
                cancel.set()
            closed = {}
            # subreaper使退出rank遗留的后代归属本launcher，第二次检查覆盖回收后的新归属。
            for _ in range(2):
                current = children(exclude=before)
                extra = [dict(pid=pid, birth=birth) for pid, birth in current]
                members = close_members(config, owner, only_members=extra)
                closed.update({(row['pid'], row['birth']): row for row in members})
                if not children(exclude=before):
                    break
            remaining = [dict(pid=pid, birth=birth) for pid, birth in children(exclude=before)]
            event(directory, 'model_workers_reaped', launcher_pid=os.getpid(), signals=received,
                  members=list(closed.values()), remaining=remaining, complete=not remaining)
            if remaining:
                raise RuntimeError('本批worker后代尚未全部退出：'+str(remaining))
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
            if native is not None and native.prctl(36, subreaper.value, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), '恢复Linux子进程回收属性失败')
