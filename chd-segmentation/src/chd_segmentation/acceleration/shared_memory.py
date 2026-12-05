import math
import json
import os

from .memory import fresh_snapshot, same_process


def scope_ids(facts):
    result = ['cgroup:' + row['path'] for row in facts['cgroups'] if row['limit_bytes'] is not None]
    if facts.get('windows_job') is not None:
        result.append('windows_job_unknown_id')
    return result


def shared_budget(facts, records, owner, *, members=None, capacity=None):
    # 2026-12-02｜模型未提供｜代码助手1-2｜容量grant为唯一承诺，内部token不再次计入整机。
    rows = [dict(row) for row in records]
    own = next((row for row in rows if same_process(row,owner)), None)
    if own is None:
        own = dict(owner,ram_bytes=0,members=[])
        rows.append(own)
    if members is not None:
        own['members'] = members
    if capacity is not None:
        own['ram_bytes'] = capacity
    own['memory_scope_ids'] = scope_ids(facts)
    keys = [(row['pid'],row['birth']) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('共享主存账本存在重复owner出生身份')
    snapshot = fresh_snapshot(rows,facts,full=True)
    if not snapshot['project']['complete']:
        details = dict(missing=snapshot['project']['missing'],processes=[
            row for row in snapshot['processes']
            if row['state'] not in ('exited','pid_reused') and row['accounted_bytes'] is None])
        raise MemoryError('共享主存缺少完整PSS/USS驻留计量，停止新增承诺：'+
                          json.dumps(details,ensure_ascii=False))
    seen = set()
    pending = []
    own_measurement = None
    for row,measured in zip(rows,snapshot['tasks']):
        identities = {(m['pid'],m['birth']) for m in measured['members']}
        if seen.intersection(identities):
            raise ValueError('共享主存成员重复归属不同owner')
        seen.update(identities)
        amount = max(0,int(row['ram_bytes'])-int(measured['accounted_bytes']))
        pending.append((row,amount))
        if same_process(row,owner):
            own_measurement = measured
            own_pending = amount
    scopes = [dict(scope='physical',available_bytes=int(facts['host_available_bytes']),
                   reserve_bytes=math.ceil(facts['host_total_bytes']*.05),
                   pending_bytes=sum(amount for _,amount in pending))]
    for group in facts['cgroups']:
        if group['limit_bytes'] is None:
            continue
        key = 'cgroup:'+group['path']
        committed = sum(amount for row,amount in pending if 'memory_scope_ids' not in row or
                        key in row['memory_scope_ids'])
        scopes.append(dict(scope=key,available_bytes=max(0,group['limit_bytes']-group['current_bytes']),
                           reserve_bytes=0,pending_bytes=committed))
    job = facts.get('windows_job')
    if job is not None:
        if job['limit_bytes'] is not None:
            # Job身份未命名时保守计入同行承诺，不能假定其他任务在Job外。
            scopes.append(dict(scope='windows_job_unknown_id',
                available_bytes=max(0,job['limit_bytes']-job['current_bytes']),reserve_bytes=0,
                pending_bytes=sum(amount for _,amount in pending)))
        if job['process_limit_bytes'] is not None:
            scopes.append(dict(scope='windows_process',
                available_bytes=max(0,job['process_limit_bytes']-job['process_current_bytes']),
                reserve_bytes=0,pending_bytes=own_pending))
    for row in scopes:
        row['new_headroom_bytes'] = row['available_bytes']-row['reserve_bytes']-row['pending_bytes']
    headroom = max(0,min(row['new_headroom_bytes'] for row in scopes))
    resident = int(own_measurement['accounted_bytes'])
    peer_pending = sum(amount for row,amount in pending if not same_process(row,owner))
    return dict(resident_bytes=resident,rss_sum_bytes=own_measurement['rss_bytes'],
        self_unrealized_bytes=own_pending,peer_unrealized_bytes=peer_pending,
        new_commit_headroom_bytes=headroom,task_total_budget_bytes=resident+own_pending+headroom,
        overcommitted=any(row['new_headroom_bytes']<0 for row in scopes),memory_scopes=scopes,
        accounting_metric='uss_private_credit' if os.name == 'nt' else 'pss_proportional_credit',
        unknown_peer_scopes=sum('memory_scope_ids' not in row for row in rows),
        grant_tokens=[dict(pid=row['pid'],birth=row['birth'],generation=row.get('plan_generation',0)) for row in rows])
