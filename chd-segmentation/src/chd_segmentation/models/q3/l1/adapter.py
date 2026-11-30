# 2026-11-29｜GPT-6｜代码助手2｜Q-3-A L1训练、冻结候选与物理坐标融合。
import math
import numpy as np
import torch

from ..adapter import DenseAdapter
from ..resources import admit_case,budget
from ..space import LABELS,to_mm
from ..supervision import field_losses
from ...q_route1.events import CLASSES
from .config import overrides,NAMES,VERSION
from .network import LocalizerL1
from .candidates import LandmarkCandidate,select
from .geometry import local_inputs,local_labels,fusion_region,transform
from .inputs import pooled,targets,grid
from .targets import losses
from .space import local_affine,coordinate_contract


class LandmarkAdapter(DenseAdapter):
    def __init__(self,config,prepared,stage,initialize=True,parent_states=None):
        if stage=='local' and coordinate_contract(config,prepared) and config['q3']['reference_file']:
            raise ValueError('ImageCHD工作坐标的局部训练不能直接消费独立RAS毫米参考')
        if stage=='local':
            if parent_states is None:
                from ...workflow import load_state
                from ....artifacts.store import file_digest
                from pathlib import Path
                parent_states = {key:dict(load_state(path),q3_parent_sha256=file_digest(Path(path)))
                                 for key,path in config['parents'].items()}
            if parent_states['localizer']['config'].get('localizer')!=config['localizer']:
                raise ValueError('L1冻结定位器配方与当前配置不同')
            def geometry(description):
                return {r['case_id']:r.get('patient_geometry') for r in description['manifest']['cases']}
            if geometry(parent_states['localizer']['prepared'])!=geometry(prepared):
                raise ValueError('L1父定位器与局部模型的患者物理几何不同')
        super().__init__(config,prepared,stage,initialize,parent_states)
        self.landmark_settings = config['localizer']
        self.landmark_references = overrides(self.landmark_settings) if stage=='localizer' else {}
        if stage=='local' and self.parent_models['localizer']['config'].get('localizer')!=self.landmark_settings:
            raise ValueError('L1冻结定位器配方与当前配置不同')
        if self.q3_cache is not None:
            self.q3_cache.candidate_type = LandmarkCandidate

    def localizer_model(self):
        return LocalizerL1()

    def case_affine(self,entry,start):
        return local_affine(entry,start,self.rows[entry['case_id']])

    def locator_targets(self,entry):
        amount = math.prod(grid(entry['label'].shape))*108+2**20
        self.q3_cache.cache.guard = self.guard
        return self.q3_cache.cache.get(entry,lambda:targets(entry,self.rows[entry['case_id']],self.config,
            self.guard,self.stage,self.landmark_references),amount)

    def _locate(self,model,entry):
        produce = lambda:pooled(entry,self.config,self.guard,self.stage)
        self.q3_cache.pool_cache.guard = self.guard
        image,valid = self.q3_cache.pool_cache.get(entry,produce,math.prod(grid(entry['image'].shape[1:]))*8+2**20)
        return model.forward_pooled(image.to(self.device),valid.to(self.device))

    def locator_counts(self,entry):
        patient = self.rows[entry['case_id']]['patient']
        if not patient:
            raise ValueError('L1样本缺少患者标识')
        with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'localizer'):
            target = self.locator_targets(self.canonical_entry(entry))
            values = {f'locator_{k}':1 for k in range(6) if target['mask'][:,k].any()}
            values.update({f'offset_{k}':int(target['offset_mask'][:,k].sum())*3 for k in range(6)
                           if target['offset_mask'][:,k].any()})
            return patient,values

    def training_fields(self,entry,rng,consume,window=None):
        if self.stage!='localizer':
            return super().training_fields(entry,rng,consume,window)
        patient = self.rows[entry['case_id']]['patient']
        if not patient:
            raise ValueError('L1样本缺少患者标识')
        with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'localizer'):
            target = self.locator_targets(self.canonical_entry(entry))
            if not target['mask'].any():
                return consume(patient,{})
            target = {k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in target.items()}
            located = self._locate(self.model,entry)
            return consume(patient,losses(located['logits'],located['offset'],target))

    def weights(self,gather):
        if self.stage=='localizer':
            return {**{f'locator_{k}':1/6 for k in range(6)},**{f'offset_{k}':.5/6 for k in range(6)}}
        return super().weights(gather)

    def prepare_training(self,dataset,names):
        super().prepare_training(dataset,names)
        if self.stage=='localizer':
            from ...workflow import stage_case_names
            permitted = set(stage_case_names(self.config,self.prepared,self.stage))
            if self.landmark_references.keys()-permitted:
                raise ValueError('L1训练参考只允许当前A训练与C验证名单')
            if 5 in self.landmark_settings['enabled_tasks'] and not any(
                    self.landmark_references.get(n,{}).get(NAMES[5],{}).get('state')=='present' for n in names):
                raise ValueError('启用峡部候选需要A训练患者的真实独立阳性地标')

    def candidates(self,entry,workspace):
        from ....prediction.blocks import window_probabilities
        probabilities = window_probabilities(entry['image'],self.base,self.spec['patch'],11,
            dict(overlap=.5,blend='gaussian',window_batch=1,sequential_normalization=True),self.device,workspace)
        coarse = torch.from_numpy(probabilities)[None]
        with torch.no_grad():
            located = self._locate(self.locator,entry)
            features = located['features'].float().cpu()
            heat,offset = located['heatmap'][0].float().cpu().numpy(),located['offset'][0].float().cpu().numpy()
        with workspace.boundary():
            candidates = select(heat,offset,entry['image'].shape[1:],self.landmark_settings,
                                probabilities,self.config['max_candidates'])
        return coarse,features,candidates,candidates

    def local_input(self,entry,probability,features,candidate,index,correction=None):
        inputs,editable,start,affine,context = local_inputs(entry,probability,features,candidate,
            self.rows[entry['case_id']],self.config['local_size'])
        inputs[:,1:12] = inputs[:,[1+CLASSES.index(label) for label in LABELS]]
        with torch.autocast(self.device.type,enabled=False):
            out = self.model(inputs.to(self.device),context.to(self.device),editable.to(self.device),affine,str(index),
                             features.mean((2,3,4)).to(self.device),correction)
        out['base'] = inputs[:,1:12]
        return out,editable,start,affine

    def local_fields(self,entry,rng,consume):
        with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'local'),self.q3_cache.candidates(
                entry,workspace,lambda:self.candidates(entry,workspace)) as (coarse,features,_,candidates):
            patient = self.rows[entry['case_id']]['patient']
            if not candidates:
                return consume(patient,{})
            index = int(rng.integers(len(candidates)))
            with workspace.boundary():
                out,edit,_,affine = self.local_input(entry,coarse,features,candidates[index],index)
            from ..cpu_prepare import label_support
            label = local_labels(entry,candidates[index],self.config['local_size'])
            support = label_support(self.config,self.guard,entry,label,entry['unknown_classes'],self.stage,self.native)
            from ..dataset import unannotated_labels
            missing = unannotated_labels(self.native,entry['unknown_classes']) if self.prepared['dataset']=='imagechd' else ()
            fields = field_losses(out,support,edit.to(self.device),affine,
                                  LABELS,self.reference.get(entry['case_id'],{}),self.settings,unannotated=missing)
            return consume(patient,fields)

    def fusion_region(self,delta,weight,start,candidate):
        return fusion_region(delta,weight,start,candidate,self.config['local_size'])

    def case_scope(self,entry,workspace,stage,copies=1):
        shape = entry['image'].shape[1:]
        estimate = budget(shape,entry['source_shape_xyz'],self.spec['patch'],self.config['local_size'],workspace.block_bytes,stage)
        if stage!='base':
            cells = math.prod(grid(shape))
            estimate['locator_device_bytes'] = cells*2048
            estimate['rank_prediction_bytes'] += cells*160
            if stage=='localizer':
                # 交界计算由公共preparation按波次登记，病例只持有保留张量与模型额度。
                estimate['rank_prediction_bytes'] -= math.prod(shape)*192
        if stage in ('local','prediction'):
            estimate['rank_prediction_bytes'] += 160**3*128
        return admit_case(entry,workspace,self.device,self.spec['patch'],self.config['local_size'],stage,self.settings,
                          copies,estimate=estimate)

    def workspace(self,entry,phase,identity=None):
        from .workspace import LandmarkWorkspace
        from ....acceleration.accounting import available
        handle = self.guard.client.handle
        with handle.condition:
            block = max(16*2**20,min(512*2**20,available(handle.state,protect_pool=True)//16))
        owner = dict(route='Q3-A',localizer=VERSION,case_id=entry['case_id'],
            phase=phase,rank_device=str(self.device),rank=torch.distributed.get_rank(),
            run_dir=self.config['run_dir'],**(identity or {}))
        return LandmarkWorkspace(self.guard.config,owner,block,self.guard)

    def _predict_cached(self,entry,workspace,values,*,correction=None,fixed_candidates=None):
        if fixed_candidates is not None:
            def restored(c):
                if isinstance(c,LandmarkCandidate):
                    return c
                if c.source=='independent_manual_upper_bound':
                    return LandmarkCandidate(c.start,c.source,c.task,c.score,tuple(c.center))
                matched = [v for v in values[3] if tuple(v.start)==tuple(c.start) and v.source==c.source and v.task==c.task]
                if len(matched)!=1:
                    raise ValueError('机制对照的L1候选未保留唯一原始视野身份')
                return matched[0]
            fixed_candidates = [restored(c) for c in fixed_candidates]
        result,evidence = super()._predict_cached(entry,workspace,values,correction=correction,fixed_candidates=fixed_candidates)
        candidates = fixed_candidates if fixed_candidates is not None else values[3]
        for roi,value in zip(evidence['rois'],candidates):
            roi.update(source_size=value.crop_size,network_size=128,source_core_size=value.crop_size*3//4,
                       scale=value.crop_size/128,low_confidence=value.low_confidence)
        original = values[2][:self.config['max_candidates']]
        evidence['original_candidates'] = [dict(source=c.source,task=c.task,score=c.score,
            center_index=list(c.center),center_mm=to_mm(np.asarray(c.center),self.case_affine(entry,(0,0,0))).tolist(),crop_size=c.crop_size,
            affine=(self.case_affine(entry,c.start)@transform(c.crop_size)).tolist()) for c in original]
        coordinates = coordinate_contract(self.config,self.prepared)
        if coordinates:
            evidence.update(space=coordinates['space'],coordinate_source=coordinates['source'],coordinates=coordinates,
                            source_units=entry['source_units'])
        evidence['localizer'] = dict(mode='landmark_l1',version=VERSION,pool_stride=2,feature_origin=.5,feature_stride=16,
            enabled_tasks=self.landmark_settings['enabled_tasks'],disabled_tasks=sorted(set(range(6))-set(self.landmark_settings['enabled_tasks'])),
            low_confidence_tasks=sorted({k for c in original for k in c.uncertain_tasks}),
            confidence='uncalibrated',names=list(NAMES),proxy_tasks=[0,1,2,3,4])
        return result,evidence

    def validate(self,dataset,names):
        if self.stage!='localizer':
            return super().validate(dataset,names)
        patients = {}
        for name in names:
            entry = dataset.get(name)
            with self.workspace(entry,'validation') as workspace,self.case_scope(entry,workspace,'localizer'):
                target = self.locator_targets(self.canonical_entry(entry))
                if not target['mask'].any():
                    continue
                target = {k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in target.items()}
                located = self._locate(self.model,entry)
                fields = losses(located['logits'],located['offset'],target)
                weights = self.weights(None)
                for key,(value,n) in fields.items():
                    row = patients.setdefault(key,{}).setdefault(self.rows[name]['patient'],[0.,0])
                    row[0] += float(value)
                    row[1] += n
        return sum(weights[k]*float(np.mean([s/n for s,n in values.values()]))
                   for k,values in patients.items()) if patients else None
