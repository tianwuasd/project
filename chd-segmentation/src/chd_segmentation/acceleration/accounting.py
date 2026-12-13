# 2026-12-13｜先心代码助手2-2｜诊断会话的可扩额度保留本批上限。
def reconcile(state, rss, fixed_rss):
    # 只将申请之后采样到的工作内存增长抵扣预留；新worker的启动基数单独计入。
    working = max(0,rss-fixed_rss)
    change = working-state.get('claim_working_rss',working)
    claims = state.get('claims',{})
    for token in list(claims) if change >= 0 else reversed(list(claims)):
        claim = claims[token]
        amount = min(change,claim['amount']-claim['realized']) if change >= 0 else -min(-change,claim['realized'])
        claim['realized'] += amount
        change -= amount
    state['claims'] = claims
    state['claim_working_rss'] = working
    state['unrealized_bytes'] = sum(row['amount']-row['realized'] for row in claims.values())


def add_claim(state, token, amount, kind):
    claims = state['claims']
    claims[token] = dict(amount=amount,realized=0,kind=kind)
    state['claims'] = claims
    state['unrealized_bytes'] += amount


def remove_claim(state, token):
    claims = state['claims']
    row = claims.pop(token)
    state['claims'] = claims
    state['unrealized_bytes'] -= row['amount']-row['realized']


def resident_bytes(state):
    return state['task_accounted_bytes'] if state.get('memory_policy') == 'shared_host_95' else state.get('task_rss',0)


def available(state, *, protect_pool=False):
    idle_pool = max(0,state.get('workspace_capacity',0)-state.get('workspace_reserved',0)) if protect_pool else 0
    free = state['capacity']-resident_bytes(state)-state.get('unrealized_bytes',0)-idle_pool
    return max(0,min(state['headroom'],free))


# 2026-11-29，模型未提供，先心代码助手1-2：包含公共管理器可申请扩展的真实余量。
def expandable(state, *, protect_pool=True, protect_waiters=False):
    if state.get('memory_policy') == 'shared_host_95':
        waiting = (sum(row['bytes'] for row in state.get('waiting',{}).values() if row['kind']=='ordinary')
                   if protect_waiters else 0)
        extra = state['new_commit_headroom_bytes']
        if state.get('grant_limit_bytes') is not None:
            extra = min(extra,max(0,state['grant_limit_bytes']-state['capacity']))
        return max(0,available(state,protect_pool=protect_pool)+extra-waiting)
    extra = max(0,min(state['project_limit_bytes']-state['limited_project_bytes'],
                      state['system_headroom_bytes']-state['pending_bytes']))
    if state.get('memory_burst',False):
        extra = min(extra,max(0,state['nominal_limit_bytes']-state['limited_project_bytes'],
                              extra-state['burst_safety_bytes']))
    waiting = (sum(row['bytes'] for row in state.get('waiting',{}).values() if row['kind']=='ordinary')
               if protect_waiters else 0)
    return max(0,available(state,protect_pool=protect_pool)+extra-waiting)
