# 2026-12-13｜先心代码助手2-2｜候选准备份额通过真实会话更新。
from contextlib import contextmanager
import hashlib
import os
from time import perf_counter

import torch

from ..observability.events import event
from .memory import alive
from .runtime import attach


def preparation_ranks(handle,operation,rank=None):
    if getattr(handle,'remote_resource',False):
        handle.call('preparation_ranks',action=operation,rank=rank)
        return
    with handle.condition:
        if operation=='start':
            handle.state['q_preparation_ranks'] = list(range(handle.state['world']))
        elif operation=='remove':
            active = handle.state.get('q_preparation_ranks',[])
            handle.state['q_preparation_ranks'] = [r for r in active if r!=rank]
        elif operation=='finish':
            handle.state.pop('q_preparation_ranks',None)
        else:
            raise ValueError('候选准备阶段操作无效')


class CpuReady:
    def __init__(self,context,world,root,owner=None,cancel=None,handle=None):
        self.world,self.root = world,root
        self.owner,self.cancel = owner,handle.cancel if handle is not None else cancel
        self.handle,self._client,self._client_pid = handle,None,None
        self.condition = context.Condition()
        self.generation = context.Value('q',0)
        self.arrived = context.Array('q',[-1]*world)
        self.phases = context.Array('q',[0]*world)
        # 2026-11-29，模型未提供，先心代码助手1-2：同步和步内计时共享汇总，由rank0写出。
        self.metrics = {name:(context.Array('q',[0]*world),context.Array('d',[0.]*world))
                        for name in ('cpu_ready','device_completion','cpu_wait','sample','gradient_communication')}
        self.localizer_loads = context.Array('q',[0]*world)
        self.last_summary = context.Value('d',perf_counter())

    def record(self, name, rank, seconds):
        with self.condition:
            counts,totals = self.metrics[name]
            counts[rank] += 1
            totals[rank] += seconds

    def flush(self, rank, *, force=False):
        if rank!=0:
            return
        with self.condition:
            now = perf_counter()
            if not force and now-self.last_summary.value<30:
                return
            values = {name:dict(counts=list(counts),seconds=list(totals))
                      for name,(counts,totals) in self.metrics.items()}
            loads = list(self.localizer_loads)
            if not any(sum(value['counts']) for value in values.values()):
                return
            seconds = now-self.last_summary.value
            self.last_summary.value = now
            for counts,totals in self.metrics.values():
                counts[:] = [0]*self.world
                totals[:] = [0.]*self.world
        event(self.root,'model_step_summary',window_seconds=seconds,ranks=values,localizer_work_voxels=loads)

    @property
    def client(self):
        if self.handle is None:
            return None
        if self._client_pid != os.getpid():
            self._client,self._client_pid = attach(self.handle),os.getpid()
        return self._client

    def require_active(self,started=None):
        if self.owner is not None and not alive(self.owner):
            raise RuntimeError('模型协调进程已经退出，停止CPU等候')
        if self.cancel is not None and self.cancel.is_set():
            raise InterruptedError('模型任务已取消，停止CPU等候')
        if self.client is not None:
            self.client.snapshot()
            limit = self.handle.resources.get('max_wait')
            if started is not None and limit is not None and perf_counter()-started >= limit:
                raise TimeoutError('已达到显式模型供数等待时限')

    def wait_seconds(self,started):
        limit = None if self.handle is None else self.handle.resources.get('max_wait')
        return 1. if limit is None else max(.001,min(1.,limit-(perf_counter()-started)))

    def wait(self,rank,phase,device=None):
        started = perf_counter()
        self.require_active()
        if device is not None and device.type=='cuda':
            completed_event = torch.cuda.Event()
            completed_event.record(torch.cuda.current_stream(device))
            completed_event.synchronize()
        completed = perf_counter()
        token = int.from_bytes(hashlib.sha256(phase.encode('utf-8')).digest()[:8],'big',signed=True)
        with self.condition:
            generation = self.generation.value
            if self.arrived[rank]==generation:
                raise RuntimeError('同一rank重复进入CPU就绪阶段')
            self.arrived[rank],self.phases[rank] = generation,token
            if all(value==generation for value in self.arrived):
                if len(set(self.phases))!=1:
                    raise ValueError('各rank的CPU就绪阶段或批次不同')
                self.generation.value += 1
                self.condition.notify_all()
            last_wait_log = -float('inf')
            while self.generation.value==generation:
                self.require_active(started)
                self.condition.wait(timeout=self.wait_seconds(started))
                self.require_active(started)
                now = perf_counter()
                if self.generation.value==generation and now-completed>=1 and now-last_wait_log>=60:
                    last_wait_log = now
                    self.condition.release()
                    try:
                        event(self.root,'model_cpu_wait',rank=rank,phase=phase,
                              waiting_seconds=now-completed,device_collective_submitted=False)
                    finally:
                        self.condition.acquire()
            now = perf_counter()
            for name,seconds in (('cpu_ready',now-started),('device_completion',completed-started),('cpu_wait',now-completed)):
                counts,totals = self.metrics[name]
                counts[rank] += 1
                totals[rank] += seconds
        self.flush(rank)


class OrderedSupply:
    def __init__(self,context,shares,slots,ready,root,capacity_bytes=0,estimates=(),unit='item',handle=None):
        if slots<1 or not shares or any(value<1 for value in shares):
            raise ValueError('供数名额和训练份额必须为正')
        self.ready,self.root,self.world = ready,root,len(shares)
        self.condition = context.Condition()
        self.slots = slots
        self.batch = context.Value('q',0)
        self.next_case = context.Value('q',0)
        self.active = context.Value('q',0)
        self.built = context.Array('q',[0]*self.world)
        self.quotas = context.Array('q',shares)
        self.waiting = context.Array('q',[0]*self.world)
        self.reserved = context.Array('q',[0]*self.world)
        self.queued = context.Array('q',[0]*self.world)
        self.consumer_active = context.Array('q',[0]*self.world)
        self.unit = unit
        self.capacity = capacity_bytes
        self.estimates = {row['case_id']:row['workspace_bytes'] for row in estimates}
        self.phase = context.Array('c',256)
        self.handle = handle if handle is not None else ready.handle
        if self.handle is not None and ready.handle is None:
            raise ValueError('共享病例门控需要CpuReady使用同一个ResourceHandle')
        self._tickets = {}

    def snapshot(self):
        with self.condition:
            readers = self.slots if self.handle is None else self.handle.state['reader_slots']
            capacity = self.capacity if self.handle is None else self.handle.state['workspace_capacity']
            return dict(phase=self.phase.value.decode('utf-8'),batch=self.batch.value,active=self.active.value,
                reader_slots=readers,active_readers=self.active.value if self.handle is None else self.handle.state['active_readers'],
                built=list(self.built),quotas=list(self.quotas),waiting=list(self.waiting),
                active_workspace_bytes=sum(self.reserved),workspace_capacity_bytes=capacity,
                samples_built_complete=[int(q>0 and b==q) for b,q in zip(self.built,self.quotas)],
                ready_depth=list(self.queued),consumer_active=list(self.consumer_active),queue_unit=self.unit,
                ready_depth_min=0,ready_depth_max=1)

    def start(self,rank,phase,quotas,device=None):
        if len(phase.encode('utf-8'))>=256 or len(quotas)!=self.world or any(value<0 for value in quotas):
            raise ValueError('供数份额需要覆盖全部rank且不能为负')
        self.ready.wait(rank,f'supply-start:{phase}:{quotas}',device)
        if rank==0:
            with self.condition:
                if self.active.value or any(self.waiting) or any(self.queued) or any(self.consumer_active):
                    raise RuntimeError('前一阶段供数尚未结束')
                self.batch.value = 0
                self.next_case.value = 0
                self.phase.value = phase.encode('utf-8')
                self.quotas[:] = quotas
                self.built[:] = [0]*self.world
                if phase=='q-candidates' and self.handle is not None:
                    preparation_ranks(self.handle,'start')
                self.condition.notify_all()
        self.ready.wait(rank,f'supply-started:{phase}')

    def claim_case(self,rank,total):
        self.ready.require_active()
        with self.condition:
            index = self.next_case.value
            if index >= total:
                if self.handle is not None:
                    preparation_ranks(self.handle,'remove',rank)
                return None
            self.next_case.value += 1
            self.quotas[rank] += 1
            self.condition.notify_all()
            return index

    def mark_ready(self,rank):
        with self.condition:
            if self.queued[rank] or not self.built[rank]:
                raise RuntimeError('数据尚未构建或发生重复就绪登记')
            self.queued[rank] = 1
        event(self.root,'model_data_ready',rank=rank,**self.snapshot())

    def deliver(self,rank):
        with self.condition:
            if self.queued[rank]!=1:
                raise RuntimeError('交付前没有已就绪的数据')
            self.queued[rank] = 0
            self.consumer_active[rank] = 1
        event(self.root,'model_data_delivered',rank=rank,**self.snapshot())

    def reserve(self,rank,name):
        self.ready.require_active()
        amount = self.estimates[name]
        started = perf_counter()
        if self.handle is not None:
            if rank in self._tickets:
                raise RuntimeError('当前病例尚未释放工作空间')
            ticket = self.ready.client.case(amount,purpose='model_case:'+name)
            ticket.__enter__()
            self._tickets[rank] = ticket
            with self.condition:
                self.reserved[rank] = amount
            event(self.root,'model_case_workspace',rank=rank,case_id=name,case_estimate_bytes=amount,
                  workspace_wait_seconds=perf_counter()-started,**self.snapshot())
            return
        with self.condition:
            if self.reserved[rank] or amount<1 or amount>self.capacity:
                raise MemoryError('病例工作空间预留无效或超过已准入预算')
            while sum(self.reserved)+amount>self.capacity:
                self.ready.require_active(started)
                self.condition.wait(timeout=1)
            self.ready.require_active()
            self.reserved[rank] = amount
        event(self.root,'model_case_workspace',rank=rank,case_id=name,case_estimate_bytes=amount,
              workspace_wait_seconds=perf_counter()-started,**self.snapshot())

    @contextmanager
    def build(self,rank,batch,position,ordered=True):
        started = perf_counter()
        self.ready.require_active()
        with self.condition:
            if not 0<=position<self.quotas[rank] or batch<self.batch.value:
                raise ValueError('病例构建序号超出当前供数计划')
            if batch==self.batch.value and position<self.built[rank]:
                raise ValueError('病例构建序号已经完成')
            self.waiting[rank] += 1
            try:
                while not (batch==self.batch.value and position==self.built[rank] and
                           (not ordered or all(b>=min(position,q) for b,q in zip(self.built,self.quotas))) and
                           self.active.value<self.slots):
                    self.ready.require_active(started)
                    self.condition.wait(timeout=self.ready.wait_seconds(started))
                self.active.value += 1
            finally:
                self.waiting[rank] -= 1
        admitted = perf_counter()
        finished = False
        try:
            event(self.root,'model_build_started',rank=rank,batch=batch,position=position,
                  admission_wait_seconds=admitted-started,**{k:v for k,v in self.snapshot().items() if k!='batch'})
            yield
            finished = True
        finally:
            ticket = self._tickets.pop(rank,None)
            if ticket is not None:
                ticket.__exit__(None,None,None)
            with self.condition:
                self.active.value -= 1
                self.reserved[rank] = 0
                if finished:
                    self.built[rank] += 1
                self.condition.notify_all()
            event(self.root,'model_build_completed',rank=rank,batch=batch,position=position,
                  seconds=perf_counter()-admitted,success=finished,
                  **{k:v for k,v in self.snapshot().items() if k!='batch'})

    def finish(self,rank,phase,device=None):
        batch = self.batch.value
        self.ready.wait(rank,f'supply-consumed:{phase}:{batch}',device)
        if rank==0:
            with self.condition:
                if self.active.value or any(self.queued) or list(self.built)!=list(self.quotas):
                    raise RuntimeError('当前批次未完成构建或消费')
                event(self.root,'model_batch_credit_returned',rank=rank,**self.snapshot())
                self.batch.value += 1
                self.built[:] = [0]*self.world
                self.consumer_active[:] = [0]*self.world
                if phase=='q-candidates' and self.handle is not None:
                    preparation_ranks(self.handle,'finish')
                self.condition.notify_all()
        self.ready.wait(rank,f'supply-released:{phase}:{batch}')
        event(self.root,'model_batch_released',rank=rank,consumed_batch=batch,**self.snapshot())
