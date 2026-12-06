# 2026-12-01｜GPT-6｜代码助手2｜A路线内存申请的容量检查与有界等待。
from contextlib import contextmanager
from ...acceleration.accounting import available,expandable
from ...acceleration.legacy import SessionGuard


class AClient:
    def __init__(self, client):
        self.original, self.handle = client, client.handle

    def __getattr__(self, name):
        return getattr(self.original, name)

    def budget(self):
        self.original.snapshot()
        h = self.handle
        with h.condition:
            state = dict(h.state)
            free = available(state, protect_pool=True)
            ceiling = expandable(state,protect_pool=True)
        return free, ceiling, state

    def failure(self, amount, purpose, elapsed=0):
        free, ceiling, state = self.budget()
        return MemoryError(f'A路线内存申请无法满足：阶段={purpose}，新增申请={amount}字节，'
            f'当前可用={free}字节，扣除当前占用及预留后的上限={ceiling}字节，'
            f'已等待={elapsed:.2f}秒；请减少并发或释放内存后从原检查点继续')

    @contextmanager
    def reserve(self, amount_bytes, *, purpose, wait=True):
        with self.original.reserve(amount_bytes,purpose=purpose,wait=wait) as ticket:
            yield ticket

    def wait_active(self):
        return self.original.wait_active()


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
