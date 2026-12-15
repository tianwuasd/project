import math
import json
import os
from time import monotonic

from .memory import fresh_snapshot, same_process


def scope_ids(facts):
    result = ['cgroup:' + row['path'] for row in facts['cgroups'] if row['limit_bytes'] is not None]
    if facts.get('windows_job') is not None:
        result.append('windows_job_unknown_id')
    return result


def own_sample(facts, owner, members):
    snapshot = fresh_snapshot([dict(owner,members=members)],facts,full=True)
    if not snapshot['project']['complete']:
        details = dict(missing=snapshot['project']['missing'],processes=[
            row for row in snapshot['processes']
            if row['state'] not in ('exited','pid_reused') and row['accounted_bytes'] is None])
        raise MemoryError('本任务缺少完整PSS/USS驻留计量，停止新增承诺：'+
                          json.dumps(details,ensure_ascii=False))
    return snapshot['tasks'][0],snapshot['monotonic']


def peer_pending(row, now):
    # 登记每五秒刷新。两轮未更新、旧版或计量口径不同的任务保留完整承诺。
    grant = int(row['ram_bytes'])
    stamp = row.get('accounted_monotonic')
    resident = row.get('accounted_bytes')
    metric = 'uss_private_credit' if os.name == 'nt' else 'pss_proportional_credit'
    if (row.get('accounting_metric') == metric and type(stamp) in (float,int)
            and 0 <= now-stamp <= 10 and type(resident) is int and resident >= 0):
        return max(0,grant-resident)
    return grant


def shared_budget(facts, records, owner, *, members=None, capacity=None, sample=None):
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
    if sample is None:
        sample = own_sample(facts,owner,own.get('members',[]))
    own_measurement,stamp = sample
    if not same_process(own_measurement['owner'],owner):
        raise ValueError('主存采样任务身份不一致')
    now = monotonic()
    seen = set()
    pending = []
    own_pending = max(0,int(own['ram_bytes'])-own_measurement['accounted_bytes'])
    for row in rows:
        identities = {(m['pid'],m['birth']) for m in (row,*row.get('members',[]))}
        if seen.intersection(identities):
            raise ValueError('共享主存成员重复归属不同owner')
        seen.update(identities)
        amount = own_pending if row is own else peer_pending(row,now)
        pending.append((row,amount))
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
    other_pending = sum(amount for row,amount in pending if row is not own)
    return dict(resident_bytes=resident,rss_sum_bytes=own_measurement['rss_bytes'],
        self_unrealized_bytes=own_pending,peer_unrealized_bytes=other_pending,
        accounted_monotonic=stamp,
        new_commit_headroom_bytes=headroom,task_total_budget_bytes=resident+own_pending+headroom,
        overcommitted=any(row['new_headroom_bytes']<0 for row in scopes),memory_scopes=scopes,
        accounting_metric='uss_private_credit' if os.name == 'nt' else 'pss_proportional_credit',
        unknown_peer_scopes=sum('memory_scope_ids' not in row for row in rows),
        grant_tokens=[dict(pid=row['pid'],birth=row['birth'],generation=row.get('plan_generation',0)) for row in rows])
