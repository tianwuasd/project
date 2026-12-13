# 2026-12-13｜先心代码助手2-2｜宿主凭真实进程身份代理单一资源会话。
from contextlib import ExitStack
from dataclasses import asdict
import os
from pathlib import Path
import socket
import struct
import sys
from threading import Event,Lock,Thread
from time import monotonic
from uuid import uuid4

import psutil
from filelock import FileLock

from ...acceleration.client import ResourceClient
from ...acceleration.contracts import ResourceDemand,SafeBoundary
from ...acceleration.remote import receive,send,REQUEST_LIMIT,RESPONSE_LIMIT
from ...acceleration.runtime import register_process
from ...acceleration.memory import alive
from ...artifacts.store import digest,read_json,write_json


class HostBridge:
    def __init__(self,session,common,allocation,check,stage,remaining,storage):
        self.session,self.common,self.allocation = session,common,allocation
        self.identity,self.stage = digest(check),stage
        self.storage = storage
        self.socket_dir = Path(check['root'])/'ipc'/stage
        self.deadline = monotonic()+remaining
        self.bound,self.stopping = Event(),Event()
        self.lock = Lock()
        self.launcher = None
        self.failures,self.threads = [],[]
        self.tickets,self.cpu_claims = {},{}
        self.clients,self.descendants = {},{}
        self.disk_tickets = {}
        self.socket = socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)

    def __enter__(self):
        self.socket_dir.mkdir(parents=True,exist_ok=False,mode=0o700)
        path = self.socket_dir/'rpc.sock'
        if len(os.fsencode(path))>=108:
            raise ValueError('宿主资源通道路径超出Linux AF_UNIX限制')
        self.socket.bind(str(path))
        self.socket.listen(64)
        self.accept_thread = Thread(target=self._accept,daemon=True)
        self.accept_thread.start()
        return self

    def bind_launcher(self,pid,birth):
        process = psutil.Process(pid)
        if process.create_time()!=birth or process.uids().real!=os.getuid():
            raise PermissionError('launcher宿主身份不符')
        if not any(p.pid==os.getpid() and p.create_time()==psutil.Process().create_time() for p in process.parents()):
            raise PermissionError('launcher不属于本次可信宿主控制器')
        with self.lock:
            if self.launcher is not None:
                raise RuntimeError('launcher只允许绑定一次')
            self.launcher = dict(pid=pid,birth=birth)
            register_process(self.session.handle,process)
            self.bound.set()

    def _peer(self,connection):
        pid,uid,_ = struct.unpack('3i',connection.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
        if pid<=0 or uid!=os.getuid():
            raise PermissionError('资源请求的宿主凭据无效')
        remaining = self.deadline-monotonic()
        if remaining<=0 or not self.bound.wait(remaining):
            raise TimeoutError('等待真实launcher绑定达到本批时限')
        process = psutil.Process(pid)
        parent = psutil.Process(self.launcher['pid'])
        if parent.create_time()!=self.launcher['birth']:
            raise PermissionError('launcher出生身份变化')
        lineage = [process,*process.parents()]
        if not any(p.pid==parent.pid and p.create_time()==self.launcher['birth'] for p in lineage):
            raise PermissionError('资源请求不属于本次launcher后代')
        with self.session.handle.condition:
            registered = self.session.handle.members.get(pid)
        member = (registered if registered is not None and registered['birth']==process.create_time()
                  else register_process(self.session.handle,process))
        self.descendants[(member['pid'],member['birth'])] = dict(pid=member['pid'],birth=member['birth'])
        return (member['pid'],member['birth']),dict(pid=member['pid'],birth=member['birth'])

    def _accept(self):
        try:
            while not self.stopping.is_set():
                connection,_ = self.socket.accept()
                if self.stopping.is_set():
                    connection.close()
                    return
                self.threads = [thread for thread in self.threads if thread.is_alive()]
                if len(self.threads)>=128:
                    connection.close()
                    raise RuntimeError('资源桥并行请求超过128上限')
                thread = Thread(target=self._serve,args=(connection,),daemon=True)
                self.threads.append(thread)
                thread.start()
        finally:
            error = sys.exception()
            if error is not None:
                self.failures.append(error)
                self.session.cancel.set()

    def _serve(self,connection):
        try:
            with connection:
                connection.settimeout(max(.001,self.deadline-monotonic()))
                key,member = self._peer(connection)
                with connection.makefile('rwb') as stream:
                    request = receive(stream,REQUEST_LIMIT)
                    if (set(request)!={'protocol','stage','identity','operation','arguments'} or
                            request['protocol']!='q3-resource-json-v1' or request['stage']!=self.stage or
                            request['identity']!=self.identity or not isinstance(request['arguments'],dict)):
                        raise PermissionError('资源请求协议、阶段或job身份不符')
                    with self.lock:
                        client = self.clients.setdefault(key,ResourceClient(self.session.handle,peer=member))
                    result = self._dispatch(key,client,
                        request['operation'],request['arguments'])
                    send(stream,dict(result=result),RESPONSE_LIMIT)
        finally:
            error = sys.exception()
            if error is not None:
                self.failures.append(error)
                self.session.cancel.set()

    def _ticket(self,key,token):
        value = self.tickets[token]
        if value['peer']!=key:
            raise PermissionError('资源票据属于其他宿主进程')
        return value

    def _dispatch(self,key,client,operation,args):
        if monotonic()>=self.deadline:
            raise TimeoutError('本批累计时限已到')
        h = self.session.handle
        empty = {'attach','state','snapshot','boundary','wait_active','cancelled','cancel',
                 'allocation','demand','health','hello','storage'}
        if operation in empty and args:
            raise ValueError('资源操作不接受参数')
        if operation=='attach':
            return None
        if operation=='state':
            with h.condition:
                return dict(state=dict(h.state),members=list(h.members.values()))
        if operation=='snapshot':
            return asdict(client.snapshot())
        if operation=='boundary':
            return asdict(client.boundary())
        if operation=='wait_active':
            return client.wait_active()
        if operation=='cancelled':
            return h.cancel.is_set()
        if operation=='cancel':
            h.cancel.set()
            return None
        if operation=='allocation':
            return asdict(self.session.allocation)
        if operation=='demand':
            return asdict(self.session.applied_demand)
        if operation=='hello':
            return dict(common=self.common,allocation=self.allocation,owner=self.session.owner,
                resources=self.session.request.resources,timeout=max(.001,self.deadline-monotonic()))
        if operation=='storage':
            return self.storage
        if operation=='health':
            self.check()
            return None
        if operation=='release_idle':
            if set(args)!={'purpose','wait'} or not isinstance(args['purpose'],str) or type(args['wait']) is not bool:
                raise ValueError('闲置额度回收参数无效')
            return client.release_idle_grant(**args)
        if operation=='vram':
            if set(args)!={'uuid'} or args['uuid'] not in {row['uuid'] for row in self.session.gpus}:
                raise PermissionError('显存观测仅允许本阶段获准设备')
            from ...acceleration.measurements import process_vram_observation
            return process_vram_observation(args['uuid'],key[0],resources=self.session.request.resources,
                cancel=self.session.cancel,log_dir=self.session.request.run_dir)
        if operation=='disk_reserve':
            path = Path(args['path']) if set(args)=={'path','amount'} else None
            root = self.socket_dir.parent.parent/'work'
            if (path is None or path.resolve()!=path or not path.is_relative_to(root) or
                    type(args['amount']) is not int or not 0<=args['amount']<=2**40):
                raise PermissionError('卷锁仅允许本job/work的实际路径及有限容量')
            value = dict(peer=key,ready=Event(),release=Event(),done=Event(),failure=None)
            token = uuid4().hex

            def hold():
                try:
                    from .resources import host_disk_lease
                    from .memory import AGuard
                    with AGuard(self.session.handle) as guard,host_disk_lease(guard,path,args['amount']):
                        value['ready'].set()
                        if not value['release'].wait(max(0,self.deadline-monotonic())):
                            raise TimeoutError('宿主卷锁达到本批累计时限')
                finally:
                    value['failure'] = sys.exception()
                    value['ready'].set()
                    value['done'].set()
                    if value['failure'] is not None:
                        self.failures.append(value['failure'])
                        self.session.cancel.set()

            with self.lock:
                if len(self.disk_tickets)>=32:
                    raise RuntimeError('本批卷锁请求达到32上限')
                self.disk_tickets[token] = value
            value['thread'] = Thread(target=hold,daemon=True)
            value['thread'].start()
            if not value['ready'].wait(max(0,self.deadline-monotonic())):
                raise TimeoutError('等待宿主卷锁达到本批累计时限')
            if value['failure'] is not None:
                raise RuntimeError('宿主卷锁申请失败') from value['failure']
            return dict(token=token)
        if operation=='disk_release':
            if set(args)!={'token'} or self.disk_tickets[args['token']]['peer']!=key:
                raise PermissionError('宿主卷锁不属于此实际进程')
            value = self.disk_tickets[args['token']]
            value['release'].set()
            if not value['done'].wait(max(0,self.deadline-monotonic())):
                raise TimeoutError('宿主卷锁退出达到本批累计时限')
            value['thread'].join()
            if value['failure'] is not None:
                raise RuntimeError('宿主卷锁释放失败') from value['failure']
            del self.disk_tickets[args['token']]
            return None
        if operation=='cpu_slots':
            if set(args)-{'wanted','shrink'} or type(args.get('wanted')) is not int or args['wanted']<0:
                raise ValueError('CPU子额度参数无效')
            wanted = args['wanted']
            with self.lock:
                self.cpu_claims = {k:v for k,v in self.cpu_claims.items() if alive(dict(pid=k[0],birth=k[1]))}
                before = self.cpu_claims.get(key,0)
                if args.get('shrink') and wanted>before:
                    raise ValueError('CPU子额度缩减不能增加线程')
                slots = max(1,self.session.world)
                fair = self.session.cpu_slots//slots
                spare = max(0,self.session.cpu_slots-(slots-1)-sum(max(0,n-1)
                    for k,n in self.cpu_claims.items() if k!=key))
                limit = min(fair,spare)
                granted = min(wanted,limit)
                if granted:
                    self.cpu_claims[key] = granted
                else:
                    self.cpu_claims.pop(key,None)
                claims = [dict(pid=pid,birth=birth,threads=threads,included_in_parent=True)
                    for (pid,birth),threads in self.cpu_claims.items()]
                registry = Path(self.session.request.registry_root)
                with self.session.control_lock,FileLock(registry/'.resource.lock',timeout=min(5.,max(0,self.deadline-monotonic()))):
                    rows = read_json(registry/'active.json')
                    own = next(row for row in rows if row['pid']==self.session.owner['pid'] and row['birth']==self.session.owner['birth'])
                    own['q3_cpu_suballocations'] = claims
                    write_json(registry/'active.json',rows,durable=False)
                    with h.condition:
                        h.state['q3_cpu_suballocations'] = claims
                return dict(granted=granted,slots=slots,fair=fair,limit=limit)
        if operation=='preparation_ranks':
            if set(args)!={'action','rank'} or args['action'] not in ('start','remove','finish'):
                raise ValueError('候选准备阶段参数无效')
            if args['action']=='remove' and (type(args['rank']) is not int or not 0<=args['rank']<self.session.world):
                raise ValueError('候选准备rank超出本阶段拓扑')
            from ...acceleration.model_supply import preparation_ranks
            preparation_ranks(h,args['action'],args['rank'])
            return None
        if operation=='reserve':
            if (set(args)!={'kind','amount_bytes','purpose','wait','parent'} or
                    type(args['amount_bytes']) is not int or not 0<=args['amount_bytes']<=self.session.grant_limit_bytes or
                    not isinstance(args['purpose'],str) or not 0<len(args['purpose'])<=256 or type(args['wait']) is not bool):
                raise ValueError('资源票据申请字段或容量无效')
            kind = args['kind']
            if kind=='split':
                value = self._ticket(key,args['parent'])
                context = value['ticket'].split_bytes(args['amount_bytes'],args['purpose'])
            elif kind in ('ordinary','case') and args['parent'] is None:
                factory = client.reserve if kind=='ordinary' else client.case
                context = factory(args['amount_bytes'],purpose=args['purpose'],wait=args['wait'])
            else:
                raise ValueError('资源票据类型无效')
            ticket = context.__enter__()
            if ticket is None:
                context.__exit__(None,None,None)
                return None
            token = uuid4().hex
            with self.lock:
                if len(self.tickets)>=4096:
                    context.__exit__(None,None,None)
                    raise RuntimeError('诊断资源票据数量达到4096上限')
                self.tickets[token] = dict(peer=key,context=context,ticket=ticket)
            return dict(token=token,amount_bytes=ticket.amount_bytes)
        if operation in ('release','release_bytes'):
            fields = {'token'} if operation=='release' else {'token','amount_bytes'}
            if set(args)!=fields:
                raise ValueError('释放票据字段无效')
            with self.lock:
                value = self._ticket(key,args['token'])
                if operation=='release':
                    value['context'].__exit__(None,None,None)
                    del self.tickets[args['token']]
                    return None
                value['ticket'].release_bytes(args['amount_bytes'])
                return value['ticket'].amount_bytes
        if operation=='replan':
            if set(args)!={'demand','boundary','layout','minimum_memory_bytes'}:
                raise ValueError('重规划字段无效')
            demand = ResourceDemand(**args['demand'])
            original = self.session.applied_demand
            if (demand.gpu_count!=original.gpu_count or demand.gpu_ids!=original.gpu_ids or
                    demand.local_batches!=original.local_batches or demand.cpu_slots>self.session.cpu_slots or
                    demand.memory_bytes>self.session.grant_limit_bytes):
                raise PermissionError('内层重规划不能扩展设备、线程或本批容量边界')
            boundary = SafeBoundary(**args['boundary'])
            self.session.replan(demand,safe_boundary=boundary,layout=args['layout'],
                minimum_memory_bytes=args['minimum_memory_bytes'])
            return asdict(self.session.allocation)
        raise ValueError('资源桥操作未获批准：'+str(operation))

    def check(self):
        if self.failures:
            raise RuntimeError('宿主资源桥已失败') from self.failures[0]
        if monotonic()>=self.deadline:
            self.session.cancel.set()
            raise TimeoutError('本批累计时限已到')
        if self.session.failure is not None:
            raise RuntimeError('宿主资源会话监控失败') from self.session.failure
        if not 0<self.session.capacity<=self.session.grant_limit_bytes:
            raise MemoryError('真实会话额度超出OS组内批准上限')
        if self.launcher is not None and alive(self.launcher):
            for process in psutil.Process(self.launcher['pid']).children(recursive=True):
                member_identity = dict(pid=process.pid,birth=process.create_time())
                key = (member_identity['pid'],member_identity['birth'])
                if key in self.descendants or not alive(member_identity):
                    continue
                member = register_process(self.session.handle,process)
                self.descendants[(member['pid'],member['birth'])] = dict(pid=member['pid'],birth=member['birth'])
        self.session.service_replans()

    def __exit__(self,*error):
        self.stopping.set()
        self.session.cancel.set()
        self.bound.set()
        for value in self.disk_tickets.values():
            value['release'].set()
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as wake:
            wake.connect(str(self.socket_dir/'rpc.sock'))
        self.accept_thread.join(timeout=2)
        deadline = monotonic()+10
        for thread in self.threads:
            thread.join(timeout=max(0,deadline-monotonic()))
        for value in self.disk_tickets.values():
            value['thread'].join(timeout=max(0,deadline-monotonic()))
        if any(thread.is_alive() for thread in self.threads) or self.accept_thread.is_alive():
            raise RuntimeError('本批资源桥请求尚未全部退出')
        with ExitStack() as cleanup:
            for value in self.tickets.values():
                cleanup.push(value['context'])
        self.socket.close()
        (self.socket_dir/'rpc.sock').unlink()
        if error[0] is None:
            self.check_failures()
            if any(alive(member) for member in self.descendants.values()):
                raise RuntimeError('诊断namespace退出后仍有本批实际宿主成员存活')
        return False

    def check_failures(self):
        if self.failures:
            raise RuntimeError('本批资源桥请求失败') from self.failures[0]
