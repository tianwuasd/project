def rank_indices(step, batch, shares, rank):
    if sum(shares) != batch or not 0 <= rank < len(shares) or min(shares) < 1 or step < 0:
        raise ValueError('全局批量、份额或rank无效')
    start = step*batch+sum(shares[:rank])
    return range(start,start+shares[rank])


def topology(config):
    from ...acceleration.registry import layout
    resources = config['resources']
    world = resources['gpu_count'] if config['device'] == 'cuda' else 1
    batch = config['training']['batch'] if 'training' in config else world
    return dict(world=world,batch=batch,shares=layout(batch,world,resources['batch_layout'] if 'training' in config else None))


def require_topology(saved, expected, complete_update=False):
    from ...acceleration.registry import layout
    for value in (saved,expected):
        layout(value['batch'],value['world'],value['shares'])
    changed = saved != expected
    if changed and (not complete_update or saved['batch'] != expected['batch']):
        raise ValueError('调整卡数和份额需要完整更新边界，且global batch保持相同')
    return changed


def claim_prediction_slice(handle, limit):
    if limit is None:
        return True
    with handle.condition:
        count = handle.state['medsam3_prediction_claimed']
        if count >= limit:
            return False
        handle.state['medsam3_prediction_claimed'] = count+1
        return True


def validation_rounds(items, world, rank):
    for start in range(0,len(items),world):
        index = start+rank
        yield items[index] if index < len(items) else None


def rng_state():
    import random
    import numpy as np
    import torch
    rng = np.random.get_state()
    return dict(python=random.getstate(),numpy=(rng[0],rng[1].tolist(),*rng[2:]),
        torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)


def restore_rng(value):
    import random
    import numpy as np
    import torch
    random.setstate(value['python'])
    rng = value['numpy']
    np.random.set_state((rng[0],np.asarray(rng[1],dtype=np.uint32),*rng[2:]))
    torch.set_rng_state(value['torch'])
    if value['cuda'] is not None:
        torch.cuda.set_rng_state(value['cuda'])


def claim_case(handle,count):
    # 2026-11-29，模型未提供，代码助手3：同一病例仅由一个存活rank处理。
    with handle.condition:
        index = handle.state.get('medsam3_next_case',0)
        if index >= count:
            return None
        handle.state['medsam3_next_case'] = index+1
        return index


def resumed_rng(states, rank, world, step):
    if not states or not 0 <= rank < world:
        raise ValueError('恢复缺少有效逐rank随机状态')
    if rank < len(states):
        return states[rank]
    from hashlib import sha256
    import random
    import numpy as np
    import torch
    seed = int.from_bytes(sha256(states[0]['torch'].numpy().tobytes()+
        f':{world}:{rank}:{step}'.encode()).digest()[:8],'little') % 2**63
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    return rng_state()
