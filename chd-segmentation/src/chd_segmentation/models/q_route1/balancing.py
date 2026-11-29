# 2026-11-29，模型未提供，先心代码助手1-2：固定抽样及随机状态后的localizer工作分派。
from copy import deepcopy
import math

from ...data.dataset import patch_region


def assign_samples(samples, shares):
    groups,loads = [[] for _ in shares],[0]*len(shares)
    for sample in sorted(samples,key=lambda row:(-row['cost'],row['source_rank'],row['position'])):
        rank = min((i for i,n in enumerate(shares) if len(groups[i])<n),key=lambda i:(loads[i],i))
        groups[rank].append(sample)
        loads[rank] += sample['cost']
    for group in groups:
        group.sort(key=lambda row:(row['source_rank'],row['position']))
    if [len(group) for group in groups]!=list(shares):
        raise ValueError('定位器分派必须保留原全局批量及各进程份额')
    return groups,loads


def balanced_samples(bundle,dataset,names,rng,update,replay,rank,shares,gate):
    from ..execution import all_states
    phase = f'q-sampling:{update}:replay:{replay}'
    gate.start(rank,phase,shares)
    dataset.mode,dataset.position = 'training',0
    samples = []
    for position in range(shares[rank]):
        entry = bundle.sample(dataset,names,rng)
        samples.append(dict(case_id=entry['case_id'],source_rank=rank,position=position,
                            data_rng=deepcopy(rng.bit_generator.state),
                            cost=math.prod(math.ceil(n/32)*8 for n in entry['label'].shape)))
        patch_region(entry,[bundle.config['patch']]*3,rng,.33)
        del entry
    gate.finish(rank,phase)
    groups,loads = assign_samples([sample for part in all_states(samples) for sample in part],shares)
    with gate.ready.condition:
        gate.ready.localizer_loads[rank] = loads[rank]
    return groups[rank]
