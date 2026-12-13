# 2026-12-13｜先心代码助手2-2｜资源代理保留请求者的真实宿主出生身份。
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from time import monotonic
from uuid import uuid4
import os

import psutil

from .contracts import BoundaryDecision, Reservation, ResourceSnapshot
from .accounting import add_claim, remove_claim, available
from .limits import memory_wait_limit
from .wait_diagnostics import reservation_snapshot,emit_reservation_wait


class ResourceClient:
    def __init__(self, handle,peer=None):
        self.handle, self.wait_started = handle, None
        self.peer = peer

    def snapshot(self):
        h = self.handle
        with h.condition:
            state = dict(h.state)
        if state.get('monitor_failed'):
            raise RuntimeError('资源监控异常结束，停止新增分配')
        return ResourceSnapshot(state['sampled_at'], state['sampled_monotonic'],
            monotonic() - state['sampled_monotonic'], state['host'], state['project_bytes'],
            available(state),
            state['paused'] or state.get('replanning',False), h.cancel.is_set(), state['sampling_seconds'])

    def boundary(self):
        value = self.snapshot()
        if value.cancelled:
            return BoundaryDecision('stop', 'cancelled')
        with self.handle.condition:
            quota_full = available(self.handle.state) <= 0
        if value.paused or quota_full:
            self.wait_started = monotonic() if self.wait_started is None else self.wait_started
            elapsed = monotonic() - self.wait_started
            limit = memory_wait_limit(self.handle.resources)
            return BoundaryDecision('stop' if limit is not None and elapsed >= limit else 'wait',
                                    'resource_pressure', elapsed)
        self.wait_started = None
        return BoundaryDecision('continue', 'eligible')

    def wait_active(self):
        began = monotonic()
        last_log = -float('inf')
        while True:
            value = self.snapshot()
            if value.cancelled:
                raise InterruptedError('已持有额度的计算已取消')
            if not value.paused:
                return
            limit = memory_wait_limit(self.handle.resources)
            timed_out = limit is not None and monotonic()-began >= limit
            if timed_out or monotonic()-last_log>=15:
                with self.handle.condition:
                    record = reservation_snapshot(self.handle.state,0,'active_memory_pressure',
                        available(self.handle.state),began,limit)
                emit_reservation_wait(record,timed_out)
                last_log = monotonic()
            if timed_out:
                raise TimeoutError('已持有额度的计算等待达到显式时限')
            if self.handle.cancel.wait(.2):
                raise InterruptedError('已持有额度的计算已取消')

    def release_idle_grant(self, *, purpose, wait=False):
        h, began = self.handle, monotonic()
        record = None
        with h.condition:
            token = h.state.get('memory_reclaim_requested',0)+1
            h.state['memory_reclaim_requested'] = token
            h.state['memory_reclaim_purpose'] = purpose
            h.condition.notify_all()
            while wait and h.state.get('memory_reclaim_completed',0)<token:
                if h.state.get('monitor_failed'):
                    raise RuntimeError('资源监控异常结束，停止闲置额度回收')
                if h.cancel.is_set():
                    raise InterruptedError('闲置额度回收已取消')
                limit = memory_wait_limit(h.resources)
                if limit is not None and monotonic()-began>=limit:
                    record = reservation_snapshot(h.state,0,purpose,available(h.state),began,limit)
                    break
                self._wait(began)
            result = dict(request=token,completed=h.state.get('memory_reclaim_completed',0),
                          capacity=h.state['capacity'])
        if record is not None:
            emit_reservation_wait(record,True)
            raise TimeoutError('闲置额度回收等待达到显式时限')
        return result

    @contextmanager
    def _pending(self, token, amount, purpose, kind):
        h = self.handle
        registered = False
        def register():
            nonlocal registered
            rows = dict(h.state.get('waiting', {}))
            member = self.peer or dict(pid=os.getpid(),birth=psutil.Process().create_time())
            rows[token] = dict(bytes=amount, purpose=purpose, kind=kind,**member)
            h.state['waiting'] = rows
            registered = True
            h.condition.notify_all()
        def clear():
            nonlocal registered
            if registered:
                with h.condition:
                    rows = dict(h.state.get('waiting', {}))
                    rows.pop(token, None)
                    h.state['waiting'] = rows
                    registered = False
                    h.condition.notify_all()
        try:
            yield register,clear
        finally:
            clear()

    @contextmanager
    def reserve(self, amount_bytes, *, purpose, wait=True):
        if type(amount_bytes) is not int or amount_bytes < 0:
            raise ValueError('资源申请字节数必须为非负整数')
        h, began, acquired, token = self.handle, monotonic(), False, uuid4().hex
        last_log = -float('inf')
        with self._pending(token, amount_bytes, purpose, 'ordinary') as (pending,clear_pending):
            while True:
                record = None
                with h.condition:
                    if h.state.get('monitor_failed'):
                        raise RuntimeError('资源监控异常结束，停止新增分配')
                    if h.cancel.is_set():
                        raise InterruptedError('资源等待已取消')
                    free = available(h.state,protect_pool=amount_bytes>0)
                    if not h.state['paused'] and not h.state.get('replanning',False) and amount_bytes <= free:
                        h.state['reserved'] += amount_bytes
                        if amount_bytes:
                            add_claim(h.state,token,amount_bytes,'ordinary')
                        acquired = True
                        self.wait_started = None
                        clear_pending()
                        break
                    limit = memory_wait_limit(h.resources)
                    timed_out = limit is not None and monotonic()-began >= limit
                    if wait:
                        pending()
                    if timed_out or wait and monotonic()-last_log >= 15:
                        record = reservation_snapshot(h.state,amount_bytes,purpose,free,began,limit)
                        last_log = monotonic()
                if record is not None:
                    emit_reservation_wait(record,timed_out)
                if timed_out:
                    raise TimeoutError('已达到显式资源等待时限')
                if not wait:
                    break
                with h.condition:
                    self._wait(began)
        ticket = Reservation(amount_bytes,purpose)
        def release_bytes(amount):
            # 2026-11-29，模型未提供，先心代码助手1-2：阶段结束仅缩减当前申请，保留仍驻留的部分。
            nonlocal amount_bytes
            if type(amount) is not int or not 0<=amount<=amount_bytes:
                raise ValueError('阶段释放字节数必须处于当前已申请额度内')
            if not amount:
                return
            with h.condition:
                claim = dict(h.state['claims'][token])
                before = claim['amount']-claim['realized']
                claim['amount'] -= amount
                claim['realized'] = min(claim['realized'],claim['amount'])
                claims = dict(h.state['claims'])
                claims[token] = claim
                h.state['claims'] = claims
                h.state['unrealized_bytes'] += claim['amount']-claim['realized']-before
                h.state['reserved'] -= amount
                amount_bytes -= amount
                ticket.amount_bytes = amount_bytes
                h.condition.notify_all()
        ticket.release_callback = release_bytes
        @contextmanager
        def split_bytes(amount,purpose):
            # 临时计算区转为输出页面时保留已兑现的RSS，避免同一批内存再次申请和重复记账。
            nonlocal amount_bytes
            if type(amount) is not int or not 0<amount<=amount_bytes:
                raise ValueError('转交字节数必须处于当前已申请额度内')
            child = uuid4().hex
            with h.condition:
                claims = dict(h.state['claims'])
                parent = dict(claims[token])
                realized = min(amount,parent['realized'])
                parent['amount'] -= amount
                parent['realized'] -= realized
                claims[token] = parent
                claims[child] = dict(amount=amount,realized=realized,kind='ordinary')
                h.state['claims'] = claims
                amount_bytes -= amount
                ticket.amount_bytes = amount_bytes
            try:
                yield Reservation(amount,purpose)
            finally:
                with h.condition:
                    h.state['reserved'] -= amount
                    remove_claim(h.state,child)
                    h.condition.notify_all()
        ticket.split_callback = split_bytes
        try:
            yield ticket if acquired else None
        finally:
            if acquired:
                with h.condition:
                    h.state['reserved'] -= amount_bytes
                    if token in h.state.get('claims',{}):
                        remove_claim(h.state,token)
                    h.condition.notify_all()

    @contextmanager
    def case(self, amount_bytes, *, purpose, wait=True):
        if type(amount_bytes) is not int or amount_bytes < 1:
            raise ValueError('病例工作空间必须为正整数字节数')
        h, began, acquired, token = self.handle, monotonic(), False, uuid4().hex
        with self._pending(token, amount_bytes, purpose, 'case') as (pending,clear_pending), h.condition:
            while True:
                if h.state.get('monitor_failed'):
                    raise RuntimeError('资源监控异常结束，停止病例构建')
                if h.cancel.is_set():
                    raise InterruptedError('病例额度等待已取消')
                capacity = h.state.get('workspace_capacity',0)
                if not h.state.get('reader_slots',0):
                    raise RuntimeError('此会话尚未配置病例构建额度池')
                if amount_bytes > capacity:
                    raise MemoryError('单例工作空间超过当前病例额度池')
                if (not h.state['paused'] and not h.state.get('replanning',False) and
                        h.state['active_readers'] < h.state['reader_slots'] and
                        h.state['workspace_reserved'] + amount_bytes <= capacity and
                        amount_bytes <= available(h.state)):
                    h.state['active_readers'] += 1
                    h.state['workspace_reserved'] += amount_bytes
                    add_claim(h.state,token,amount_bytes,'case')
                    acquired = True
                    clear_pending()
                    break
                limit = memory_wait_limit(h.resources)
                if limit is not None and monotonic()-began >= limit:
                    raise TimeoutError('已达到显式病例额度等待时限')
                if not wait:
                    break
                pending()
                self._wait(began)
        try:
            yield Reservation(amount_bytes,purpose) if acquired else None
        finally:
            if acquired:
                with h.condition:
                    h.state['workspace_reserved'] -= amount_bytes
                    h.state['active_readers'] -= 1
                    remove_claim(h.state,token)
                    h.condition.notify_all()

    def request_replan(self, demand, *, safe_boundary, layout=None, minimum_memory_bytes=None):
        if minimum_memory_bytes is not None and (type(minimum_memory_bytes) is not int or
                not demand.memory_bytes-demand.fixed_bytes<=minimum_memory_bytes<=demand.memory_bytes):
            raise ValueError('自适应重规划的最小内存额度无效')
        h, token, began = self.handle, uuid4().hex, monotonic()
        completed = False
        with h.condition:
            if h.state.get('replan_request') is not None or h.state.get('replanning',False):
                raise RuntimeError('已有资源重规划正在执行')
            if h.state.get('active_readers',0):
                raise RuntimeError('病例构建结束后才能请求重规划')
            h.state['replan_request'] = dict(token=token,demand=asdict(demand),boundary=asdict(safe_boundary),
                                           layout=layout,abandoned=False,minimum_memory_bytes=minimum_memory_bytes)
            h.state['replan_result'] = None
            h.state['replanning'] = True
            h.condition.notify_all()
        try:
            with h.condition:
                while True:
                    result = h.state.get('replan_result')
                    if result is not None and result['token']==token:
                        if result.get('failed'):
                            raise RuntimeError('会话所有者重规划失败，请查看所有者异常')
                        completed = True
                        return result['allocation']
                    if h.state.get('monitor_failed'):
                        raise RuntimeError('资源监控异常结束，重规划已停止')
                    if h.cancel.is_set():
                        raise InterruptedError('资源重规划等待已取消')
                    limit = memory_wait_limit(h.resources)
                    if minimum_memory_bytes is not None:
                        limit = min(30.,limit) if limit is not None else 30.
                    if limit is not None and monotonic()-began >= limit:
                        raise TimeoutError('已达到显式资源重规划等待时限')
                    self._wait(began)
        finally:
            if not completed:
                with h.condition:
                    request = h.state.get('replan_request')
                    if request is not None and request['token']==token:
                        h.state['replan_request'] = dict(request,abandoned=True)
                    h.condition.notify_all()

    def _wait(self,began):
        limit = memory_wait_limit(self.handle.resources)
        timeout = .2 if limit is None else max(.001,min(.2,limit-(monotonic()-began)))
        self.handle.condition.wait(timeout=timeout)

    def close(self):
        # 进程结束前继续计入RSS，避免关闭一个调用句柄就漏记驻留内存。
        return None
