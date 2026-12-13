from dataclasses import asdict, replace
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from copy import deepcopy
import multiprocessing as mp
import os
import sys
from pathlib import Path
from threading import Event, RLock
from time import monotonic, sleep
from traceback import format_exception

from filelock import FileLock, Timeout
import psutil

from ..artifacts.store import read_json, write_json
from ..observability.events import event
from .client import ResourceClient
from .contracts import Allocation, ResourceHandle, ResourceDemand, SafeBoundary
from .host import host_capacity
from .memory import identity, alive, system_headroom, process_memory, fresh_snapshot
from .shared_memory import shared_budget, scope_ids
from .timing import TimingBook
from .accounting import reconcile
from .admission import select_admission, minimum_host_bytes
from .limits import host_fraction, memory_ceiling, project_usage, raw_capacity, burst_safety


def register_process(handle, process):
    member = identity(process)
    member['baseline_rss'] = process.memory_info().rss
    if handle.resources.get('memory_policy') == 'shared_host_95':
        member['baseline_accounted_bytes'] = process_memory(member,full=True)['accounted_bytes']
        if member['baseline_accounted_bytes'] is None:
            raise MemoryError('外部进程缺少PSS/USS计量，停止登记及模型执行')
    with handle.condition:
        previous = handle.members.get(member['pid'])
        if previous is None or previous['birth'] != member['birth']:
            handle.members[member['pid']] = member
            handle.condition.notify_all()
        else:
            member = dict(previous)
    return member


def attach(handle):
    if getattr(handle,'remote_resource',False):
        from .remote import RemoteClient
        return RemoteClient(handle)
    register_process(handle,psutil.Process())
    return ResourceClient(handle)


class ResourceSession:
    def __init__(self, request, *, context=None, cancel=None, layout=None, planner=None,grant_limit_bytes=None):
        # 2026-12-13｜先心代码助手2-2｜诊断外层OS限制内的单会话额度上限。
        if grant_limit_bytes is not None and (type(grant_limit_bytes) is not int or grant_limit_bytes<1):
            raise ValueError('会话额度上限须为正整数字节')
        self.grant_limit_bytes = grant_limit_bytes
        self.request = request
        self.context = context or mp.get_context('spawn')
        self.cancel = cancel or self.context.Event()
        self.stopping, self.timing = Event(), TimingBook()
        self.failure = None
        self.control_lock = RLock()
        self.requested_layout = self._layout(layout)
        self.pending_token = None
        self.planner = planner
        self.last_registry = None
        self.registry_refresh_pending = True
        self.registry_delay_started = None

    @staticmethod
    def _layout(layout):
        value = deepcopy(layout or {})
        workers = value.setdefault('workers',[0])
        if not workers or any(type(n) is not int or n < 0 for n in workers):
            raise ValueError('供数worker布局必须为非空非负整数列表')
        if value.setdefault('prefetch',2) not in (1,2):
            raise ValueError('供数预取容量必须为1或2')
        return value

    def _admit(self, demand, *, layout=None, keep_gpus=None, initial=False, minimum_memory_bytes=None):
        root = Path(self.request.registry_root)
        root.mkdir(parents=True, exist_ok=True)
        began = monotonic()
        last_log = -float('inf')
        last_reason = None
        host_began = None
        history = []
        while True:
            if self.cancel.is_set():
                raise InterruptedError('资源准入已取消')
            if self.pending_token is not None:
                with self.condition:
                    pending_request = self.state.get('replan_request')
                    if (pending_request is None or pending_request['token'] != self.pending_token or
                            pending_request['abandoned']):
                        raise InterruptedError('资源重规划请求已经结束等待')
            facts = host_capacity()
            r = self.request.resources
            host_wait = r.get('host_max_wait')
            hard_limit = raw_capacity(r,facts)
            if self.grant_limit_bytes is not None:
                hard_limit = min(hard_limit,self.grant_limit_bytes)
            minimum_demand = (replace(demand,fixed_bytes=demand.fixed_bytes+minimum_memory_bytes-demand.memory_bytes)
                              if minimum_memory_bytes is not None else demand)
            raw_minimum, hard_plans = minimum_host_bytes(self.request,minimum_demand,
                self.planner if initial else None,facts,hard_limit)
            if raw_minimum > hard_limit:
                event(self.request.run_dir,'resource_request_impossible',stage=self.request.stage,
                      raw_minimum_bytes=raw_minimum,hard_limit_bytes=hard_limit,alternatives=hard_plans,
                      reason='所有允许布局的原始最小工作集超过硬上限；需要调整执行策略或配置')
                raise MemoryError(f'原始最小工作集{raw_minimum}字节超过硬上限{hard_limit}字节；请调整执行策略或配置')
            observed = None
            if demand.gpu_count and keep_gpus is None:
                from .registry import inventory
                owned = [self.owner['pid']]
                if hasattr(self, 'members'):
                    owned.extend(m['pid'] for m in self.members.values() if alive(m))
                observed = inventory(owned_pids=owned,resources=r,cancel=self.cancel,log_dir=self.request.run_dir,log_success=False)
                history.append((monotonic(), observed))
                while len(history)>1 and history[-1][0]-history[1][0] >= r.get('share_window_seconds',30):
                    history.pop(0)
            headroom, _ = system_headroom(facts, host_fraction(r), r.get('reserve_ram_bytes', 4*2**30))
            lock_wait = 5 if minimum_memory_bytes is not None else -1
            if host_wait is not None:
                lock_wait = min(5.,host_wait if host_began is None else max(0.,host_wait-(monotonic()-host_began)))
            with self.control_lock, FileLock(str(root / '.resource.lock'),timeout=lock_wait):
                path = root / 'active.json'
                rows = [row for row in (read_json(path) if path.exists() else []) if alive(row)]
                peers = [row for row in rows if row['pid'] != self.owner['pid'] or row['birth'] != self.owner['birth']]
                cpu_claims = [claim for row in rows if row not in peers
                              for claim in row.get('model_cpu_claims',[]) if alive(claim)]
                preparation_slots = sum(max(0,claim['threads']-1) for claim in cpu_claims)
                limit = memory_ceiling(r, facts)
                project = project_usage(peers, r)
                pending = sum(max(0, row.get('ram_bytes', 0)-row.get('rss_bytes', 0)) for row in peers)
                current = psutil.Process().memory_info().rss
                if hasattr(self, 'members') and r.get('memory_policy') != 'shared_host_95':
                    current = sum(psutil.Process(m['pid']).memory_info().rss
                                  for m in self.members.values() if alive(m))
                occupied = current
                if hasattr(self,'condition'):
                    with self.condition:
                        occupied += self.state.get('unrealized_bytes',0)
                cpu_available = max(0, int(facts['cores']*r.get('cpu_fraction', .8))-
                                    sum(row.get('cpu_slots', 0) for row in peers)-preparation_slots)
                budget = min(limit-project,current+headroom-pending)
                shared = None
                if r.get('memory_policy') == 'shared_host_95':
                    shared = shared_budget(facts,rows,self.owner,
                        members=list(self.members.values()) if hasattr(self,'members') else None,
                        capacity=self.capacity if hasattr(self,'capacity') else None)
                    current = shared['resident_bytes']
                    occupied = current + (self.state.get('unrealized_bytes',0) if hasattr(self,'state') else 0)
                    budget = shared['task_total_budget_bytes']
                    if shared['overcommitted']:
                        budget = min(budget,occupied)
                    headroom = shared['new_commit_headroom_bytes']
                elif r.get('memory_burst',False):
                    budget = min(budget,max(r.get('memory_limit_bytes',100_000_000_000)-project,
                                           current+headroom-pending-burst_safety(r,facts)))
                if self.grant_limit_bytes is not None:
                    budget = min(budget,self.grant_limit_bytes)
                selected_demand = demand
                if minimum_memory_bytes is not None:
                    target = min(demand.memory_bytes,max(0,int(budget)))
                    if target < minimum_memory_bytes:
                        event(self.request.run_dir,'resource_minimum_unavailable',stage=self.request.stage,
                              minimum_bytes=minimum_memory_bytes,available_bytes=max(0,int(budget)),
                              requested_bytes=demand.memory_bytes)
                        raise MemoryError(f'最小验证布局需要{minimum_memory_bytes}字节，当前仅可申请{max(0,int(budget))}字节')
                    selected_demand = replace(demand,fixed_bytes=demand.fixed_bytes+target-demand.memory_bytes)
                peak_path = root/'gpu-peaks.json'
                peaks = read_json(peak_path) if observed is not None and peak_path.is_file() else {}
                decision = select_admission(self.request,selected_demand,self.planner if initial else None,
                    facts=facts,memory_budget_bytes=budget,cpu_budget_slots=cpu_available,
                    occupied_bytes=occupied,history=history,peaks=peaks,peers=peers,
                    layout=layout if layout is not None else self.requested_layout,
                    keep_gpus=keep_gpus,initial=initial)
                host_fields = {}
                if host_wait is not None:
                    minimum_cpu = (min(row['world'] for row in hard_plans) if hard_plans else
                                   1 if demand.allow_partial_cpu else demand.cpu_slots)
                    shortage = budget<max(raw_minimum,occupied) or cpu_available<minimum_cpu
                    plan = decision.get('plan')
                    shortage = shortage or (plan is not None and not plan['admitted'])
                    host_began = (monotonic() if host_began is None else host_began) if shortage else None
                    host_fields = dict(host_timeout_seconds=host_wait,
                        host_wait_seconds=0. if host_began is None else monotonic()-host_began,
                        minimum_cpu_slots=minimum_cpu,host_resource_shortage=shortage,
                        blocking_peers=[{key:row.get(key) for key in ('pid','birth','task_id','stage','ram_bytes',
                            'rss_bytes','cpu_slots','memory_policy')} for row in peers])
                    total_wait = r.get('max_wait')
                    if shortage and (monotonic()-host_began>=host_wait or
                            total_wait is not None and monotonic()-began>=total_wait):
                        event(self.request.run_dir,'host_resource_timeout',stage=self.request.stage,
                            raw_minimum_bytes=raw_minimum,memory_budget_bytes=budget,
                            available_cpu_slots=cpu_available,project_accounted_bytes=project,**host_fields)
                        raise TimeoutError(f'阶段{self.request.stage}的CPU/RAM准入等待达到{host_wait:g}秒：'
                            f'最低内存{raw_minimum}字节，当前额度{max(0,int(budget))}字节，'
                            f'最低CPU名额{minimum_cpu}，可用{cpu_available}；'
                            '请查看host_resource_timeout中的blocking_peers；已有检查点保留')
                if decision['gpus'] is not None:
                    plan = decision['plan']
                    selected,amount,cpu_slots = plan['demand'],plan['memory_bytes'],plan['cpu_slots']
                    gpus,world,shares = decision['gpus'],decision['world'],decision['shares']
                    applied_layout = self._layout(plan['layout'])
                    generation = self.state['plan_generation']+1 if hasattr(self,'state') else 0
                    rows = peers + [{**self.owner, 'members': list(self.members.values()) if hasattr(self,'members') else [],
                        'task_id':self.request.task_id,'stage':self.request.stage,
                        **(dict(memory_scope_ids=scope_ids(facts),accounted_bytes=current,
                                accounting_metric=shared['accounting_metric']) if shared is not None else {}),
                        'ram_bytes': amount, 'rss_bytes': shared['rss_sum_bytes'] if shared is not None else current,
                        'cpu_slots': cpu_slots+preparation_slots,
                        'model_cpu_claims':cpu_claims,
                        'uuids': [g['uuid'] for g in gpus], 'memory_limit_bytes': limit,
                        'memory_policy': r.get('memory_policy', 'project_limit'),
                        'memory_burst': bool(r.get('memory_burst',False)),
                        'layout': applied_layout, 'reader_slots': selected.reader_slots,
                        'workspace_capacity': selected.workspace_bytes if selected.reader_slots else 0,
                        'plan_generation': generation,'world':world,'shares':shares,'precision':r.get('precision')}]
                    if hasattr(self,'condition'):
                        with self.condition:
                            write_json(path,rows,durable=False)
                            self.capacity,self.cpu_slots,self.gpus = amount,cpu_slots,gpus
                            self.rows = rows
                            self.state.update(capacity=amount,reader_slots=selected.reader_slots,
                                workspace_capacity=selected.workspace_bytes if selected.reader_slots else 0,
                                layout=applied_layout,plan_generation=generation,cpu_slots=cpu_slots,gpus=gpus,
                                world=world,shares=shares,precision=r.get('precision'))
                            self.condition.notify_all()
                    else:
                        write_json(path,rows,durable=False)
                        self.capacity,self.cpu_slots,self.gpus = amount,cpu_slots,gpus
                        self.rows = rows
                    self.applied_demand = selected
                    self.minimum_memory_commitment = selected.memory_bytes
                    if hasattr(self,'state'):
                        self.state['minimum_memory_commitment'] = self.minimum_memory_commitment
                    self.applied_plan = dict(layout=applied_layout,supply=plan['supply'])
                    self.world,self.shares = world,shares
                    self.admission_decision = decision
                    if shared is not None:
                        event(self.request.run_dir,'shared_host_memory_admitted',
                            minimum_required_bytes=raw_minimum,desired_bytes=demand.memory_bytes,
                            granted_bytes=amount,**shared)
                    event(self.request.run_dir,'resource_admission_memory',stage=self.request.stage,
                          memory_bytes=amount,raw_minimum_bytes=raw_minimum,hard_limit_bytes=hard_limit,
                          policy_budget_bytes=budget,
                          estimated_ram_bytes=plan['supply'].get('estimated_ram_bytes'),
                          requested_memory_margin_fraction=r.get('memory_margin_fraction',.5),
                          memory_margin_fraction=plan['supply'].get('memory_margin_fraction'),
                          margin_bytes=plan['supply'].get('margin_bytes'))
                    return
                if minimum_memory_bytes is not None:
                    raise MemoryError('自适应重规划无法立即准入：'+decision['reason']+
                                      f'；最小{minimum_memory_bytes}字节，可用{max(0,int(budget))}字节')
            limit = r.get('max_wait')
            signature = (decision['reason'],host_began is not None,tuple((g['uuid'],g['busy']) for g in observed or ()))
            if signature!=last_reason or monotonic()-last_log >= 60.:
                event(self.request.run_dir, 'waiting_resources', stage=self.request.stage,
                      seconds=monotonic()-began, wait_forever=limit is None and host_began is None,
                      reason=decision['reason'], requested_bytes=demand.memory_bytes,
                      raw_minimum_bytes=raw_minimum,hard_limit_bytes=hard_limit,
                      requested_memory_margin_fraction=r.get('memory_margin_fraction',.5),
                      requested_cpu_slots=demand.cpu_slots, available_cpu_slots=cpu_available,
                      requested_gpu_count=demand.gpu_count,precision=r.get('precision'),
                      memory_budget_bytes=budget,alternatives=decision['alternatives'],
                      allow_partial_cpu=demand.allow_partial_cpu,
                      project_accounted_bytes=project, system_headroom_bytes=headroom,**host_fields)
                last_log = monotonic()
                last_reason = signature
            if limit is not None and monotonic()-began >= limit:
                raise TimeoutError('已达到显式资源准入等待时限')
            delay = r.get('poll_seconds',2.)
            # 2026-11-29，模型未提供，先心代码助手1-2：长等待减少GPU查询，取消事件仍立即唤醒。
            if monotonic()-began>=60:
                delay = max(delay,min(15.,delay*2**min(4,1+int((monotonic()-began-60)//30))))
            if limit is not None:
                delay = min(delay,max(0,limit-(monotonic()-began)))
            if host_began is not None:
                delay = min(delay,max(0,host_wait-(monotonic()-host_began)))
            self.cancel.wait(delay)

    def _sample(self):
        with self.control_lock:
            self._sample_locked()

    def _sample_locked(self):
        with self.timing.measure('resource_sampling'):
            began, facts = monotonic(), host_capacity()
            members = list(self.members.values())
            r = self.request.resources
            rss = (fresh_snapshot([dict(self.owner,members=members)],facts)['project']['rss_bytes']
                   if r.get('memory_policy') == 'shared_host_95' else
                   sum(psutil.Process(m['pid']).memory_info().rss for m in members if alive(m)))
            if rss is None:
                raise MemoryError('本任务缺少完整RSS观测，停止新增分配')
            spare, scopes = system_headroom(facts, host_fraction(r), r.get('reserve_ram_bytes', 4*2**30))
            root = Path(self.request.registry_root)
            if self.registry_refresh_pending or self.last_registry is None or monotonic()-self.last_registry >= 5.:
                # 2026-11-29，模型未提供，代码助手3：登记锁竞争不阻塞本机安全采样。
                try:
                    with FileLock(str(root / '.resource.lock'), timeout=0):
                        self.rows = [row for row in read_json(root/'active.json') if alive(row)]
                        own = next(row for row in self.rows if row['pid']==self.owner['pid'] and row['birth']==self.owner['birth'])
                        own.update(rss_bytes=rss, members=[m for m in members if m != self.owner])
                        write_json(root/'active.json', self.rows, durable=False)
                    self.last_registry = monotonic()
                    self.registry_refresh_pending = False
                    self.registry_delay_started = None
                    self.state['registry_delayed'] = False
                except Timeout:
                    self.state['registry_delayed'] = True
                    delayed_at = monotonic()
                    if self.registry_delay_started is None:
                        self.registry_delay_started = delayed_at
                    if monotonic()-getattr(self, 'registry_delay_log', -float('inf')) >= 30:
                        event(self.request.run_dir, 'resource_registry_delayed',
                              seconds=delayed_at-self.registry_delay_started,
                              last_success_age_seconds=None if self.last_registry is None else delayed_at-self.last_registry)
                        self.registry_delay_log = delayed_at
            own = next(row for row in self.rows if row['pid']==self.owner['pid'] and row['birth']==self.owner['birth'])
            own['rss_bytes'] = rss
            shared = None
            if r.get('memory_policy') == 'shared_host_95':
                shared = shared_budget(facts,self.rows,self.owner,members=members,capacity=self.capacity)
                actual_rss = shared['rss_sum_bytes']
                rss = shared['resident_bytes']
                own.update(accounted_bytes=rss,memory_scope_ids=scope_ids(facts),
                           accounting_metric=shared['accounting_metric'],rss_bytes=actual_rss)
            project = sum(max(row.get('ram_bytes', 0), row.get('rss_bytes', 0)) for row in self.rows)
            pending = sum(max(0, row.get('ram_bytes', 0)-row.get('rss_bytes', 0)) for row in self.rows)
            limit = memory_ceiling(r, facts)
            limited_project = project_usage(self.rows, r)
            pressure = []
            if spare-pending < 0:
                pressure.append('host_reservation_headroom')
            if limited_project > limit:
                pressure.append('project_limit')
            if rss > self.capacity:
                pressure.append('task_capacity')
            if shared is not None:
                spare = shared['new_commit_headroom_bytes']
                scopes = shared['memory_scopes']
                pending = shared['self_unrealized_bytes']+shared['peer_unrealized_bytes']
                pressure = ['host_reservation_headroom'] if shared['overcommitted'] else []
                if rss > self.capacity:
                    pressure.append('task_capacity')
            with self.condition:
                fixed_rss = sum(m.get('baseline_rss',0) for m in members if alive(m))
                if shared is not None:
                    fixed_rss = sum(m.get('baseline_accounted_bytes',0) or 0 for m in members if alive(m))
                reconcile(self.state,rss,fixed_rss)
                self.state.update(sampled_at=datetime.now(timezone.utc).isoformat(), sampled_monotonic=monotonic(),
                    host=facts, project_bytes=project,
                    system_headroom_bytes=spare,pending_bytes=pending,
                    limited_project_bytes=limited_project,project_limit_bytes=limit,
                    memory_burst=bool(r.get('memory_burst',False)),
                    nominal_limit_bytes=r.get('memory_limit_bytes',100_000_000_000),
                    burst_safety_bytes=burst_safety(r,facts),
                    memory_scopes=[dict(scope=row['scope'] if row['scope'] in ('physical','windows_job','windows_process') else 'cgroup',
                        **{key:value for key,value in row.items() if key!='scope'}) for row in scopes[:16]],
                    headroom=max(0, min(self.capacity-rss, spare-pending+max(0,self.capacity-rss))),
                    task_rss=rss, peak_task_rss=max(rss,self.state.get('peak_task_rss',0)),
                    fixed_rss=fixed_rss,
                    paused=bool(pressure), pressure_reasons=pressure,
                    sampling_seconds=monotonic()-began)
                if shared is not None:
                    self.state.update(memory_policy='shared_host_95',shared_memory=shared,
                        new_commit_headroom_bytes=shared['new_commit_headroom_bytes'],task_rss=actual_rss,
                        task_accounted_bytes=rss,peak_task_rss=max(actual_rss,self.state.get('peak_task_rss',0)),
                        headroom=max(0,self.capacity-rss) if not shared['overcommitted'] else 0)
                self.condition.notify_all()

            if hasattr(self, 'allocation'):
                from .elastic_memory import grow_memory,shrink_idle_memory
                try:
                    shrink_idle_memory(self)
                    grow_memory(self, spare)
                except Timeout:
                    self.state['registry_delayed'] = True

    def _monitor(self):
        try:
            while not self.stopping.wait(1.):
                self._sample()
        finally:
            error = sys.exception()
            if error is not None:
                self.state['monitor_error'] = dict(type=type(error).__name__, message=str(error))
            self.state['monitor_failed'] = not self.stopping.is_set()

    def __enter__(self):
        self.owner = identity()
        self.owner['baseline_rss'] = psutil.Process().memory_info().rss
        if self.request.resources.get('memory_policy') == 'shared_host_95':
            self.owner['baseline_accounted_bytes'] = process_memory(self.owner,full=True)['accounted_bytes']
        with ExitStack() as cleanup:
            cleanup.callback(self._release_registration)
            self._admit(self.request.demand,initial=True)
            self.manager = self.context.Manager()
            cleanup.callback(self.manager.shutdown)
            self.condition = self.context.Condition()
            demand = self.applied_demand
            self.requested_layout = self.applied_plan['layout']
            self.state = self.manager.dict(capacity=self.capacity, reserved=0, monitor_failed=False,
                reader_slots=demand.reader_slots,active_readers=0,workspace_reserved=0,
                workspace_capacity=demand.workspace_bytes if demand.reader_slots else 0,
                layout=self.requested_layout,plan_generation=0,replanning=False,replan_request=None,replan_result=None,
                cpu_slots=self.cpu_slots,gpus=self.gpus,world=self.world,shares=self.shares,
                precision=self.request.resources.get('precision'))
            self.state.update(claims={},unrealized_bytes=0,waiting={},
                              memory_reclaim_requested=0,memory_reclaim_completed=0,
                              minimum_memory_commitment=self.minimum_memory_commitment)
            self.state['diagnostics_dir'] = str(self.request.run_dir)
            if self.grant_limit_bytes is not None:
                self.state['grant_limit_bytes'] = self.grant_limit_bytes
            manager_member = identity(psutil.Process(self.manager._process.pid))
            manager_member['baseline_rss'] = psutil.Process(manager_member['pid']).memory_info().rss
            if self.request.resources.get('memory_policy') == 'shared_host_95':
                manager_member['baseline_accounted_bytes'] = process_memory(manager_member,full=True)['accounted_bytes']
            self.members = self.manager.dict({self.owner['pid']: self.owner, manager_member['pid']: manager_member})
            self.handle = ResourceHandle(self.owner, self.condition, self.state, self.cancel,
                                         self.request.resources, self.members)
            self._sample()
            self.allocation = Allocation(self.owner, self.gpus, self.requested_layout['workers'],
                                        demand.reader_slots, self.requested_layout['prefetch'], self.cpu_slots, self.capacity,
                                        requested=asdict(self.request.demand),
                                        applied=self._applied(),world=self.world,shares=self.shares,
                                        supply=self.applied_plan['supply'])
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='resource-monitor')
            cleanup.callback(self.executor.shutdown,wait=True)
            cleanup.callback(self.stopping.set)
            self.future = self.executor.submit(self._monitor)
            cleanup.pop_all()
        return self

    def _applied(self):
        return dict(memory_bytes=self.capacity,cpu_slots=self.cpu_slots,gpus=self.gpus,
            world=self.world,shares=self.shares,precision=self.request.resources.get('precision'),
            layout=self.requested_layout,plan_generation=self.state['plan_generation'])

    def replan(self, demand, *, safe_boundary, layout=None, minimum_memory_bytes=None):
        if os.getpid() != self.owner['pid']:
            raise RuntimeError('只有会话所有者可以应用重规划，请使用request_replan')
        if safe_boundary.kind not in ('before_case','block_group','batch_consumed','checkpoint_saved','prediction_case_completed'):
            raise ValueError('资源调整需要明确安全边界')
        if minimum_memory_bytes is not None and (type(minimum_memory_bytes) is not int or
                not demand.memory_bytes-demand.fixed_bytes<=minimum_memory_bytes<=demand.memory_bytes):
            raise ValueError('自适应重规划的最小内存额度无效')
        previous = self.applied_demand
        if demand.gpu_count == previous.gpu_count and demand.gpu_ids in (None,self.request.demand.gpu_ids):
            demand = replace(demand,gpu_ids=previous.gpu_ids)
        changed_gpu = ((demand.gpu_count,demand.gpu_ids) != (previous.gpu_count,previous.gpu_ids) or
                       demand.gpu_count and demand.local_batches != previous.local_batches)
        if changed_gpu and not safe_boundary.checkpoint_path:
            raise ValueError('改变GPU组需要完整恢复点')
        if changed_gpu and minimum_memory_bytes is not None:
            raise ValueError('自适应内存重规划必须保留原GPU组')
        with self.condition:
            if self.state['active_readers'] or self.state['workspace_reserved']:
                raise RuntimeError('活动病例额度释放后才能应用重规划')
            if self.state.get('replanning') and self.pending_token is None:
                raise RuntimeError('已有资源重规划正在执行')
            self.state['replanning'] = True
        try:
            self._admit(demand,layout=layout if layout is not None else self.state['layout'],
                        keep_gpus=None if changed_gpu else self.gpus,minimum_memory_bytes=minimum_memory_bytes)
            with self.control_lock, self.condition:
                self.requested_layout = self.state['layout']
                self.registry_refresh_pending = True
                self.allocation.memory_bytes = self.capacity
                self.allocation.gpus = self.gpus
                self.allocation.cpu_threads = self.cpu_slots
                self.allocation.reader_slots = demand.reader_slots
                self.allocation.workers = self.requested_layout['workers']
                self.allocation.prefetch = self.requested_layout['prefetch']
                self.allocation.applied = self._applied()
                self.allocation.applied['replan_request'] = asdict(demand)
                self.allocation.world,self.allocation.shares = self.world,self.shares
                self.allocation.supply = self.applied_plan['supply']
                return self.allocation
        finally:
            with self.condition:
                self.state['replanning'] = False
                self.condition.notify_all()

    def service_replans(self):
        if os.getpid() != self.owner['pid']:
            raise RuntimeError('重规划服务只能在会话所有者中执行')
        with self.condition:
            request = self.state.get('replan_request')
            if request is None:
                return None
            if request['abandoned']:
                self.state.update(replan_request=None,replanning=False)
                self.condition.notify_all()
                return None
            self.pending_token = request['token']
        succeeded = False
        try:
            result = self.replan(ResourceDemand(**request['demand']),safe_boundary=SafeBoundary(**request['boundary']),
                                 layout=request['layout'],minimum_memory_bytes=request.get('minimum_memory_bytes'))
            succeeded = True
            return result
        finally:
            with self.condition:
                self.state['replan_result'] = dict(token=request['token'],failed=not succeeded,
                    allocation=asdict(self.allocation) if succeeded else None)
                self.state['replan_request'] = None
                self.state['replanning'] = False
                self.pending_token = None
                self.condition.notify_all()

    def _release_registration(self):
        root = Path(self.request.registry_root)
        path = root/'active.json'
        if not path.exists():
            return
        with FileLock(str(root/'.resource.lock'), timeout=10):
            rows = read_json(path)
            remaining = [r for r in rows if r['pid']!=self.owner['pid'] or r['birth']!=self.owner['birth']]
            if len(remaining)!=len(rows):
                write_json(path,remaining,durable=False)

    def __exit__(self, exception_type, exception, trace):
        self.stopping.set()
        self.executor.shutdown(wait=True)
        try:
            self._release_registration()
            monitor_error = self.future.exception()
            if exception is not None and monitor_error is not None:
                exception.add_note('资源监控同时失败：\n'+''.join(format_exception(monitor_error)))
            else:
                self.future.result()
        finally:
            self.manager.shutdown()
