# 2026-12-13｜先心代码助手2-2｜隔离模型进程通过有界JSON消费真实宿主会话。
from contextlib import contextmanager
from dataclasses import asdict
import json
import socket
from time import monotonic,sleep
from types import MappingProxyType

from .contracts import Reservation,ResourceSnapshot,BoundaryDecision,ResourceDemand,Allocation


REQUEST_LIMIT = 65536
RESPONSE_LIMIT = 4*2**20


def receive(stream,limit):
    value = stream.readline(limit+1)
    if not value or len(value)>limit or not value.endswith(b'\n'):
        raise RuntimeError('资源桥JSON消息为空、不完整或超出长度限制')
    result = json.loads(value)
    if not isinstance(result,dict):
        raise ValueError('资源桥只接受JSON对象')
    return result


def send(stream,value,limit):
    data = json.dumps(value,allow_nan=False,separators=(',',':')).encode('utf-8')+b'\n'
    if len(data)>limit:
        raise ValueError('资源桥JSON消息超出长度限制')
    stream.write(data)
    stream.flush()


class RemoteHandle:
    remote_resource = True

    def __init__(self,path,stage,identity,owner,resources,timeout):
        self.path,self.stage,self.identity = path,stage,identity
        self.owner,self.resources,self.timeout = owner,resources,timeout
        self.condition,self.cancel = RemoteCondition(self),RemoteCancel(self)
        self._state,self._members = {},{}

    def call(self,operation,**arguments):
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            connection.connect(self.path)
            with connection.makefile('rwb') as stream:
                send(stream,dict(protocol='q3-resource-json-v1',stage=self.stage,
                    identity=self.identity,operation=operation,arguments=arguments),REQUEST_LIMIT)
                result = receive(stream,RESPONSE_LIMIT)
        if set(result)!={'result'}:
            raise RuntimeError('资源桥响应字段无效')
        return result['result']

    def refresh(self):
        value = self.call('state')
        self._state,self._members = value['state'],value['members']
        return value

    @property
    def state(self):
        return MappingProxyType(self._state)

    @property
    def members(self):
        return self._members


class RemoteCondition:
    def __init__(self,handle):
        self.handle = handle

    def __enter__(self):
        self.handle.refresh()
        return self

    def __exit__(self,*_):
        return False

    def wait(self,timeout):
        sleep(min(.25,max(0,timeout)))
        self.handle.refresh()

    def notify_all(self):
        # 共享状态的修改由宿主执行，并通知真实Condition。
        return None


class RemoteCancel:
    def __init__(self,handle):
        self.handle = handle

    def is_set(self):
        return self.handle.call('cancelled')

    def set(self):
        self.handle.call('cancel')

    def wait(self,timeout):
        began = monotonic()
        while True:
            if self.is_set():
                return True
            remaining = timeout-(monotonic()-began)
            if remaining<=0:
                return False
            sleep(min(.2,remaining))


class RemoteClient:
    def __init__(self,handle):
        self.handle = handle
        self.handle.call('attach')

    def snapshot(self):
        self.handle.refresh()
        return ResourceSnapshot(**self.handle.call('snapshot'))

    def boundary(self):
        return BoundaryDecision(**self.handle.call('boundary'))

    def wait_active(self):
        return self.handle.call('wait_active')

    def release_idle_grant(self,*,purpose,wait=False):
        return self.handle.call('release_idle',purpose=purpose,wait=wait)

    @contextmanager
    def _reservation(self,kind,amount_bytes,purpose,wait,parent=None):
        result = self.handle.call('reserve',kind=kind,amount_bytes=amount_bytes,
            purpose=purpose,wait=wait,parent=parent)
        if result is None:
            yield None
            return
        token = result['token']
        ticket = Reservation(result['amount_bytes'],purpose)

        def release_bytes(amount):
            value = self.handle.call('release_bytes',token=token,amount_bytes=amount)
            ticket.amount_bytes = value

        @contextmanager
        def split_bytes(amount,purpose):
            with self._reservation('split',amount,purpose,True,parent=token) as child:
                ticket.amount_bytes -= amount
                yield child

        ticket.release_callback = release_bytes
        ticket.split_callback = split_bytes
        try:
            yield ticket
        finally:
            self.handle.call('release',token=token)

    def reserve(self,amount_bytes,*,purpose,wait=True):
        return self._reservation('ordinary',amount_bytes,purpose,wait)

    def case(self,amount_bytes,*,purpose,wait=True):
        return self._reservation('case',amount_bytes,purpose,wait)

    @contextmanager
    def disk_lease(self,path,amount):
        value = self.handle.call('disk_reserve',path=str(path),amount=amount)
        try:
            yield
        finally:
            self.handle.call('disk_release',token=value['token'])

    def request_replan(self,demand,*,safe_boundary,layout=None,minimum_memory_bytes=None):
        return self.handle.call('replan',demand=asdict(demand),boundary=asdict(safe_boundary),
            layout=layout,minimum_memory_bytes=minimum_memory_bytes)

    def close(self):
        return None


class RemoteSession:
    def __init__(self,handle,request):
        self.handle,self.request = handle,request
        self.condition = handle.condition

    @property
    def state(self):
        return self.handle.state

    @property
    def capacity(self):
        return self.handle.refresh()['state']['capacity']

    @property
    def allocation(self):
        return Allocation(**self.handle.call('allocation'))

    @property
    def applied_demand(self):
        return ResourceDemand(**self.handle.call('demand'))

    def replan(self,demand,**kwargs):
        return RemoteClient(self.handle).request_replan(demand,**kwargs)

    def service_replans(self):
        self.handle.call('health')
