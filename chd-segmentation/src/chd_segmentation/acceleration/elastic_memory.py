# 2026-12-13｜先心代码助手2-2｜诊断会话动态扩容遵守已批准最大额度。
from dataclasses import replace
from pathlib import Path
from time import monotonic

from filelock import FileLock

from ..artifacts.store import read_json, write_json
from ..observability.events import event
from .memory import alive
from .limits import memory_ceiling, project_usage, reserve_margin, burst_safety
from .host import host_capacity
from .shared_memory import shared_budget, scope_ids
from .accounting import resident_bytes


def shrink_idle_memory(session):
    h = session.handle
    with h.condition:
        requested = h.state.get('memory_reclaim_requested',0)
        explicit = requested>h.state.get('memory_reclaim_completed',0)
        if not explicit and not h.state.get('paused',False):
            return
        if h.cancel.is_set() or h.state.get('replanning',False):
            return
        if h.resources.get('memory_policy')!='shared_host_95':
            h.state['memory_reclaim_completed'] = requested
            h.condition.notify_all()
            return
    root = Path(session.request.registry_root)
    with FileLock(str(root/'.resource.lock'),timeout=0), h.condition:
        if h.cancel.is_set() or h.state.get('replanning',False):
            return
        rows = [row for row in read_json(root/'active.json') if alive(row)]
        own = next(row for row in rows if row['pid']==session.owner['pid'] and row['birth']==session.owner['birth'])
        facts = host_capacity()
        shared = shared_budget(facts,rows,session.owner,members=list(session.members.values()),capacity=session.capacity)
        previous_shared = shared
        previous_pressure = list(h.state.get('pressure_reasons',[]))
        resident = shared['resident_bytes']
        idle_pool = max(0,h.state['workspace_capacity']-h.state['workspace_reserved'])
        claims = h.state.get('claims',{})
        # 保留全部活票据和病例池；真实驻留与已兑现票据采用同一份信用。
        live = h.state.get('fixed_rss',0)+sum(row['amount'] for row in claims.values())
        retained = max(resident+h.state['unrealized_bytes'],live)+idle_pool
        nonfixed = session.applied_demand.memory_bytes-session.applied_demand.fixed_bytes
        protected = session.minimum_memory_commitment+sum(row['amount'] for row in claims.values()
            if row['kind']=='ordinary')
        target = min(session.capacity,max(retained,nonfixed,protected,1))
        previous = session.capacity
        if target<previous:
            generation = h.state['plan_generation']+1
            own.update(ram_bytes=target,rss_bytes=shared['rss_sum_bytes'],accounted_bytes=resident,
                memory_scope_ids=scope_ids(facts),accounting_metric=shared['accounting_metric'],plan_generation=generation)
            write_json(root/'active.json',rows,durable=False)
            session.rows,session.capacity = rows,target
            session.applied_demand = replace(session.applied_demand,
                fixed_bytes=target-nonfixed)
            h.state.update(capacity=target,plan_generation=generation)
            shared = shared_budget(facts,rows,session.owner,members=list(session.members.values()),capacity=target)
        reasons = ['host_reservation_headroom'] if shared['overcommitted'] else []
        if shared['resident_bytes']>target:
            reasons.append('task_capacity')
        h.state.update(shared_memory=shared,new_commit_headroom_bytes=shared['new_commit_headroom_bytes'],
            task_accounted_bytes=shared['resident_bytes'],task_rss=shared['rss_sum_bytes'],
            memory_scopes=shared['memory_scopes'],system_headroom_bytes=shared['new_commit_headroom_bytes'],
            pending_bytes=shared['self_unrealized_bytes']+shared['peer_unrealized_bytes'],
            headroom=max(0,target-shared['resident_bytes']) if not shared['overcommitted'] else 0,
            paused=bool(reasons),pressure_reasons=reasons,memory_reclaim_completed=requested)
        session.allocation.memory_bytes = target
        session.allocation.applied = session._applied()
        h.condition.notify_all()
    if target<previous:
        event(session.request.run_dir,'memory_capacity_released',previous_bytes=previous,memory_bytes=target,
            released_bytes=previous-target,retained_live_bytes=live,idle_pool_bytes=idle_pool,
            live_claim_count=len(claims),shared_memory=shared,pressure_reasons=reasons,
            previous_pressure_reasons=previous_pressure,previous_shared_memory=previous_shared,
            minimum_memory_commitment=session.minimum_memory_commitment,protected_commitment_bytes=protected)


def memory_floor(state):
    idle = max(0, state['workspace_capacity'] - state['workspace_reserved'])
    used = resident_bytes(state) + state['unrealized_bytes']
    required = used + idle + (0 if state.get('memory_policy') == 'shared_host_95' else 1)
    waiting = {}
    for token, row in state.get('waiting', {}).items():
        if not alive(row):
            continue
        waiting[token] = row
        if row['kind'] == 'case':
            if (state['active_readers'] >= state['reader_slots'] or
                    state['workspace_reserved'] + row['bytes'] > state['workspace_capacity']):
                continue
            candidate = used + row['bytes']
        else:
            candidate = used + idle + row['bytes']
        required = max(required, candidate)
    return required, waiting


def grow_memory(session, spare):
    h = session.handle
    with h.condition:
        if h.cancel.is_set() or h.state.get('replanning', False):
            return
        required, waiting = memory_floor(h.state)
        h.state['waiting'] = waiting
        if required <= session.capacity:
            return
    root, r = Path(session.request.registry_root), session.request.resources
    with FileLock(str(root / '.resource.lock'), timeout=0), h.condition:
        if h.cancel.is_set() or h.state.get('replanning', False):
            return
        required, waiting = memory_floor(h.state)
        if required <= session.capacity:
            return
        rows = [row for row in read_json(root / 'active.json') if alive(row)]
        own = next(row for row in rows if row['pid'] == session.owner['pid'] and row['birth'] == session.owner['birth'])
        peers = [row for row in rows if row is not own]
        facts = host_capacity()
        limit = memory_ceiling(r, facts)
        rss = resident_bytes(h.state)
        peer_used = project_usage(peers, r)
        peer_pending = sum(max(0, row['ram_bytes'] - row.get('rss_bytes', 0)) for row in peers)
        nominal = r.get('memory_limit_bytes',100_000_000_000)
        safety = burst_safety(r,facts)
        host_budget = rss+spare-peer_pending
        if r.get('memory_burst',False):
            host_budget = min(host_budget,max(nominal-peer_used,host_budget-safety))
        budget = min(limit - peer_used,host_budget)
        shared = None
        if r.get('memory_policy') == 'shared_host_95':
            shared = shared_budget(facts,rows,session.owner,
                members=list(session.members.values()),capacity=session.capacity)
            rss = shared['resident_bytes']
            budget = shared['task_total_budget_bytes']
            if shared['overcommitted']:
                budget = min(budget,session.capacity)
            spare = shared['new_commit_headroom_bytes']
        if session.grant_limit_bytes is not None:
            budget = min(budget,session.grant_limit_bytes)
        plan = reserve_margin(required,budget,r.get('memory_margin_fraction', .5))
        target = plan['memory_bytes']
        fields = dict(required_bytes=required, requested_bytes=plan['requested_memory_bytes'], available_budget_bytes=budget,
                      requested_memory_margin_fraction=plan['requested_memory_margin_fraction'],
                      memory_margin_fraction=plan['memory_margin_fraction'],margin_bytes=plan['margin_bytes'],
                      previous_bytes=session.capacity, waiting=list(waiting.values()),
                      nominal_limit_bytes=nominal,memory_burst=bool(r.get('memory_burst',False)),
                      host_safety_bytes=safety,host_headroom_bytes=spare)
        if shared is not None:
            fields['shared_memory'] = shared
        if not plan['admitted']:
            if monotonic() - getattr(session, 'memory_wait_log', -float('inf')) >= 15:
                event(session.request.run_dir, 'memory_capacity_waiting', **fields)
                session.memory_wait_log = monotonic()
            return
        generation = h.state['plan_generation'] + 1
        own.update(ram_bytes=target, rss_bytes=rss, plan_generation=generation)
        if shared is not None:
            own.update(rss_bytes=shared['rss_sum_bytes'],accounted_bytes=rss,
                       memory_scope_ids=scope_ids(facts),accounting_metric=shared['accounting_metric'])
        write_json(root / 'active.json', rows, durable=False)
        session.rows, session.capacity = rows, target
        session.applied_demand = replace(session.applied_demand,
            fixed_bytes=session.applied_demand.fixed_bytes + target - h.state['capacity'])
        pressure = []
        if spare-peer_pending < 0:
            pressure.append('host_reservation_headroom')
        if rss > target:
            pressure.append('task_capacity')
        if peer_used+target > limit:
            pressure.append('project_limit')
        h.state.update(capacity=target, plan_generation=generation, project_bytes=peer_used+target,
            limited_project_bytes=peer_used+target, project_limit_bytes=limit,
            headroom=max(0, min(target-rss, spare-peer_pending)),
            paused=bool(pressure), pressure_reasons=pressure)
        if shared is not None:
            reasons = ['host_reservation_headroom'] if shared['overcommitted'] else []
            if rss>target:
                reasons.append('task_capacity')
            h.state.update(new_commit_headroom_bytes=max(0,shared['new_commit_headroom_bytes']-
                           (target-fields['previous_bytes'])),
                headroom=max(0,target-rss) if not shared['overcommitted'] else 0,
                paused=bool(reasons),pressure_reasons=reasons)
        session.allocation.memory_bytes = target
        session.allocation.applied = session._applied()
        h.condition.notify_all()
    event(session.request.run_dir, 'memory_capacity_increased', memory_bytes=target,
          plan_generation=generation, **fields)
