from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import math

from ..q_route1.candidates import Candidate


# 2026-11-29｜GPT-6｜代码助手2｜L1候选类型与科学配方隔离。
class Q3TrainingCache:
    def __init__(self,config,prepared,stage,parents=None):
        from ..q_route1.training_cache import TrainingCache
        identity = dict(route='Q3-A',settings=config['q3'],labels=prepared['dataset_json'],
            input_source=config['input_source'],precision=config['precision'],device=config['device'],
            geometry={row['case_id']:row.get('patient_geometry') for row in prepared['manifest']['cases']},
            parents=parents)
        if 'localizer' in config:
            identity['localizer'] = config['localizer']
        self.candidate_type = Candidate
        self.cache = TrainingCache(config,prepared,stage,identity)
        self.pool_cache = TrainingCache(config,prepared,stage,dict(identity,payload='q3-image-fov-pooled-v1')) if stage=='localizer' else None

    def pooled(self,entry,produce):
        pooled = math.prod(math.ceil(n/32)*8 for n in entry['image'].shape[1:])
        return self.pool_cache.get(entry,produce,pooled*8+2**20)

    def targets(self,entry,produce):
        pooled = math.prod(math.ceil(n/32)*8 for n in entry['label'].shape)
        return self.cache.get(entry,produce,pooled*15+2**20)

    @contextmanager
    def candidates(self,entry,workspace,produce):
        shape = entry['image'].shape[1:]
        pooled = math.prod(math.ceil(n/32)*8 for n in shape)
        # 同时覆盖缓存读取结果及序列化缓冲，不复用病例工作区的预留。
        amount = 2*(44*math.prod(shape)+4*pooled+2**20)
        caching = self.cache.settings['enabled'] and 0<amount<=self.cache.limit
        reservation = workspace.guard.admit(amount,label='q3_frozen_cache') if caching else nullcontext(True)
        with reservation as ticket:
            if ticket is None:
                raise InterruptedError('冻结上游缓存等待已取消')
            if caching:
                workspace.check_disk(amount)

            def packed():
                coarse,features,original,selected = produce()
                return dict(coarse=coarse.detach().cpu(),features=features.detach().cpu(),
                    original=[asdict(value) for value in original],selected=[asdict(value) for value in selected])

            value = self.cache.get(entry,packed,amount)
            yield (value['coarse'],value['features'],
                [self.candidate_type(**row) for row in value['original']],[self.candidate_type(**row) for row in value['selected']])
