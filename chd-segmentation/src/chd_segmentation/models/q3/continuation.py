# 2026-12-16｜先心代码助手1-2｜正式 L1 局部训练从单卡完整检查点转为四卡。
from copy import deepcopy
import random

import numpy as np
import torch


SINGLE = dict(world=1, shares=[4], workers=[])
FOUR = dict(world=4, shares=[1]*4, workers=[])


def target_topology(config, stage, saved):
    r = config['execution']
    if (stage != 'local' or saved not in (SINGLE, FOUR) or
            config['model'] != 'q_route1' or config.get('q3', {}).get('route') != 'Q3-A' or
            config.get('localizer', {}).get('mode') != 'landmark_l1' or
            config['technical'] or config['device'] != 'cuda' or config['precision'] != 'fp32' or
            config['accumulation'] != 4 or config['validate_every'] != 250 or config.get('resume_budget') or
            not config['prepared_cache'].get('enabled', True) or config['prepared_cache'].get('cleanup_after_training', True) or
            r.get('gpu_count') != 4 or r.get('min_gpus') != 4 or r.get('gpu_ids') is not None or
            r.get('share', False) or r.get('batch_layout') != FOUR['shares'] or
            r.get('memory_policy') != 'shared_host_95' or r.get('memory_margin_fraction') != 0 or
            r.get('memory_wait_seconds',30.) is not None or r.get('memory_pressure_action','wait')!='wait' or
            any(r.get(k) is not None for k in ('wait_seconds','max_wait','host_max_wait'))):
        raise ValueError('四卡迁移仅允许正式单卡 L1 局部续训，独占四卡、全局批量4、每250步验证')
    return deepcopy(FOUR)


def resume_rank(state, rank, device, topology, config):
    old = state['config']
    states = state['rank_states']
    if (old['run_dir'] != config['run_dir'] or old['prepared_cache']['root'] != config['prepared_cache']['root'] or not states or
            state['update'] <= 0 or not state['history'] or state['history'][-1]['update'] != state['update'] or
            states[0]['extra']['q3_draws'] < 4*state['update'] or states[0]['extra']['q3_draws'] % 4):
        raise ValueError('局部检查点更新历史或抽样进度不完整')
    if old.get('resume_local_1to4'):
        if not state.get('local_migration') or len(states) != 4 or state['batch_layout'] != FOUR['shares'] or any(
                s['data_rng'] != states[0]['data_rng'] or
                s['extra']['q3_draws'] != states[0]['extra']['q3_draws'] for s in states):
            raise ValueError('四卡检查点的全局采样位置不同')
        return states[rank]
    if (topology != SINGLE or len(states) != 1 or state['batch_layout'] != SINGLE['shares'] or
            old['validate_every'] != 1000 or old['device'] != 'cuda' or
            states[0]['extra']['sampler'] is not None or states[0]['cuda_rng'] is None):
        raise ValueError('迁移要求原单卡四份额的完整局部检查点')
    if rank == 0:
        return states[0]
    # 数据流共用原游标。新增进程的非采样随机流从原种子、更新和编号确定性派生。
    local = deepcopy(states[0])
    seed = int(np.random.SeedSequence([old['seed'],state['update'],rank]).generate_state(1)[0])
    local.update(torch_rng=torch.Generator().manual_seed(seed).get_state(),
                 cuda_rng=torch.Generator(device=device).manual_seed(seed).get_state(),
                 python_rng=random.Random(seed).getstate(),numpy_rng=np.random.RandomState(seed).get_state())
    local['extra']['corruption_rng'] = np.random.default_rng(seed).bit_generator.state
    return local


def sample_slot(rng, names, counts, rank):
    # 按原顺序抽病例和候选。零候选不消耗第二次抽样，每个进程仅加载自己的病例。
    for slot in range(4):
        if slot == rank:
            stream = deepcopy(rng)
        name = names[int(rng.integers(len(names)))]
        if counts[name]:
            rng.integers(counts[name])
        if slot == rank:
            expected = deepcopy(rng.bit_generator.state)
    return stream, expected
