# 2026-12-01｜GPT-6｜代码助手2｜A路线内存申请的容量检查与有界等待。
from contextlib import contextmanager
from time import monotonic
from uuid import uuid4

from ...acceleration.accounting import available
from ...acceleration.legacy import SessionGuard
from ...acceleration.limits import raw_capacity
from ...observability.events import event


class AClient:
    def __init__(self, client):
        self.original, self.handle = client, client.handle

    def __getattr__(self, name):
        return getattr(self.original, name)

    def budget(self):
        snapshot = self.original.snapshot()
        h = self.handle
        with h.condition:
            state = dict(h.state)
            pool = max(0, state['workspace_capacity']-state['workspace_reserved'])
            used = state['task_rss']+state['unrealized_bytes']+pool
            maximum = raw_capacity(h.resources, snapshot.host)
            free = available(state, protect_pool=True)
        return free, max(0, maximum-used), state

    def failure(self, amount, purpose, elapsed=0):
        free, ceiling, state = self.budget()
        return MemoryError(f'A路线内存申请无法满足：阶段={purpose}，新增申请={amount}字节，'
            f'当前可用={free}字节，扣除当前占用及预留后的上限={ceiling}字节，'
            f'已等待={elapsed:.2f}秒；请减少并发或释放内存后从原检查点继续')

    @contextmanager
    def reserve(self, amount_bytes, *, purpose, wait=True):
        if type(amount_bytes) is not int or amount_bytes < 0:
            raise ValueError('A路线内存申请必须为非负整数字节数')
        began = monotonic()
        configured = self.handle.resources.get('host_max_wait',self.handle.resources.get('max_wait'))
        limit = 30. if configured is None else float(configured)
        logged = False
        # 等待仍登记在公共账本，所有者可据此扩展额度。
        token = uuid4().hex
        with self.original._pending(token,amount_bytes,purpose,'ordinary') as registration:
            pending = registration[0] if isinstance(registration,tuple) else registration
            def clear():
                with self.handle.condition:
                    waiting = dict(self.handle.state.get('waiting',{}))
                    waiting.pop(token,None)
                    self.handle.state['waiting'] = waiting
                    self.handle.condition.notify_all()
            while True:
                with self.original.reserve(amount_bytes, purpose=purpose, wait=False) as ticket:
                    if ticket is not None:
                        clear()
                        yield ticket
                        return
                free, ceiling, state = self.budget()
                elapsed = monotonic()-began
                stale = monotonic()-state['sampled_monotonic']
                if not wait:
                    yield None
                    return
                if amount_bytes > ceiling and elapsed >= max(1.,2*state['sampling_seconds']):
                    raise self.failure(amount_bytes, purpose, elapsed)
                if elapsed >= limit:
                    raise self.failure(amount_bytes, purpose, elapsed)
                with self.handle.condition:
                    pending()
                if not logged:
                    event(self.log_dir, 'q3_memory_wait', purpose=purpose, requested_bytes=amount_bytes,
                        available_bytes=free, additional_ceiling_bytes=ceiling,timeout_seconds=limit,
                        sampled_age_seconds=stale)
                    logged = True
                if self.handle.cancel.wait(min(.2,max(.001,limit-elapsed))):
                    raise InterruptedError('A路线内存等待已取消')

    def wait_active(self):
        began = monotonic()
        configured = self.handle.resources.get('host_max_wait',self.handle.resources.get('max_wait'))
        limit = 30. if configured is None else float(configured)
        while True:
            snapshot = self.original.snapshot()
            if self.handle.cancel.is_set():
                raise InterruptedError('A路线计算已取消')
            if not snapshot.paused:
                return
            if monotonic()-began >= limit:
                raise self.failure(0, 'active_memory_pressure', monotonic()-began)
            if self.handle.cancel.wait(.2):
                raise InterruptedError('A路线计算已取消')


class AGuard(SessionGuard):
    def __init__(self, handle):
        super().__init__(handle)
        self.client = AClient(self.client)

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        self._config = value
        self.client.log_dir = value['run_dir']
