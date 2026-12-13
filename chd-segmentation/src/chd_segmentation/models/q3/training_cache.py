from contextlib import contextmanager, nullcontext
# 2026-12-13｜先心代码助手2-2｜诊断缓存载荷身份与正式缓存隔离。
# 2026-12-12｜先心代码助手2-2｜有界池化缓存与旧配方分别登记。
from dataclasses import asdict
import math

from ..q_route1.candidates import Candidate


# 2026-11-29｜GPT-6｜代码助手2｜L1候选类型与科学配方隔离。
class Q3TrainingCache:
    def __init__(self,config,prepared,stage,parents=None):
        self.compressed = config.get('localizer',{}).get('mode')=='landmark_l1'
        self.landmark_settings = config.get('localizer',{})
        numerical = {k:config[k] for k in ('tf32','cudnn_benchmark') if config.get(k) is not None}
        if self.compressed:
            from .cache import PreparedCache
            cpu = dict(protocol='q3-l1-cpu-v1',labels=prepared['dataset_json'],plan=prepared['plan'],
                       input_source=config['input_source'])
            if config.get('q3_check') is not None:
                cpu['q3_check'] = config['q3_check']
            target = dict(cpu,localizer=config['localizer'],
                geometry={r['case_id']:r.get('patient_geometry') for r in prepared['manifest']['cases']})
            self.cache = PreparedCache(config,prepared,'targets',target)
            pool = dict(cpu,pool_stride=2)
            if config['localizer'].get('max_input_size') is not None:
                pool.update(version=config['localizer']['version'],max_input_size=config['localizer']['max_input_size'])
            payload = 'image-fov-bounded' if config['localizer'].get('max_input_size') is not None else 'image-fov-pool2'
            self.pool_cache = PreparedCache(config,prepared,payload,pool)
            self.frozen_cache = PreparedCache(config,prepared,'frozen',dict(cpu,settings=config['q3'],
                localizer=config['localizer'],geometry=target['geometry'],parents=parents,
                precision=config['precision'],device=config['device']))
            if numerical:
                self.frozen_cache.identity = dict(self.frozen_cache.identity,numerical_execution=numerical)
            from .l1.space import coordinate_contract
            coordinates = coordinate_contract(config,prepared)
            if coordinates:
                self.frozen_cache.identity = dict(self.frozen_cache.identity,coordinates=coordinates)
            self.candidate_type = Candidate
            return
        from ..q_route1.training_cache import TrainingCache
        identity = dict(route='Q3-A',settings=config['q3'],labels=prepared['dataset_json'],
            input_source=config['input_source'],precision=config['precision'],device=config['device'],
            geometry={row['case_id']:row.get('patient_geometry') for row in prepared['manifest']['cases']},
            parents=parents)
        if 'localizer' in config:
            identity['localizer'] = config['localizer']
        if numerical:
            identity['numerical_execution'] = numerical
        self.candidate_type = Candidate
        self.cache = TrainingCache(config,prepared,stage,identity)
        self.pool_cache = TrainingCache(config,prepared,stage,dict(identity,payload='q3-image-fov-pooled-v1')) if stage=='localizer' else None

    def clear(self):
        if self.compressed:
            for cache in (self.cache,self.pool_cache,self.frozen_cache):
                cache.clear()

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
        feature_bytes = 4*pooled
        if self.compressed:
            from .l1.grid import layout
            feature_bytes = math.prod(n//8 for n in layout(shape,self.landmark_settings)['shape'])*64*4
        cache = self.frozen_cache if self.compressed else self.cache
        # 同时覆盖缓存读取结果及序列化缓冲，不复用病例工作区的预留。
        amount = 2*(44*math.prod(shape)+feature_bytes+2**20)
        caching = cache.settings['enabled'] and 0<amount<=cache.limit
        host = (2*feature_bytes+2**20) if self.compressed else amount
        reservation = workspace.guard.admit(host,label='q3_frozen_cache') if caching else nullcontext(True)
        with reservation as ticket:
            if ticket is None:
                raise InterruptedError('冻结上游缓存等待已取消')
            if caching and not self.compressed:
                workspace.check_disk(amount)

            def packed():
                coarse,features,original,selected = produce()
                return dict(coarse=coarse.detach().cpu(),features=features.detach().cpu(),
                    original=[asdict(value) for value in original],selected=[asdict(value) for value in selected])

            cache.guard = workspace.guard
            value = cache.get(entry,packed,amount)
            yield (value['coarse'],value['features'],
                [self.candidate_type(**row) for row in value['original']],[self.candidate_type(**row) for row in value['selected']])
