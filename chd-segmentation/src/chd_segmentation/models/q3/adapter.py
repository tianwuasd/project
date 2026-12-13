# 2026-12-13｜先心代码助手2-2｜诊断定位器latest与原正式r2父来源分别校验。
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from ...artifacts.store import file_digest
from ..q_route1.adapter import QAdapter
from ..q_route1.events import CLASSES
from ..q_route1.geometry import crop_local_input,sample_context
from ..q_route1.fusion import core_weight
from ..q_route1.candidates import select_candidates
from .fusion import DeltaFusion
from .resources import admit_case
from .receivers import attach_receivers
from ...prediction.workspace import PredictionWorkspace
from ..workflow import load_state,validated_q_groups
from .config import reference_cases,check_parent_source
from .candidates import extend_candidates
from .dense import DenseModel
from .space import LABELS,channel_order,patient_affine
from .evidence import aggregate,export_value
from .supervision import field_losses,prepare_field_supervision
from .anatomy import FIELDS,SUPPORT_KEYS
from .space import VESSELS
from ..q_route1.adapter import allowed
from ..q_route1.targets import localizer_loss
from ..q_route1.losses import segmentation_loss
from .dataset import native_labels,canonical_labels,project_probabilities,export_blocks,case_rows


class DenseAdapter(QAdapter):
    def __init__(self,config,prepared,stage,initialize=True,parent_states=None):
        self.settings = config['q3']
        self.native = native_labels(prepared)
        self.legacy = [CLASSES.index(name) for name in self.native]
        if prepared['dataset']=='imagechd' and config.get('localizer',{}).get('mode')!='landmark_l1':
            raise ValueError('ImageCHD方案A使用L1定位器')
        self.rows = case_rows(prepared)
        self.reference = {}
        if stage=='local':
            if parent_states is None:
                for key,path in config['parents'].items():
                    if not Path(path).is_file():
                        raise FileNotFoundError(f'方案A缺少{key}权重。可训练该阶段或显式提供相容的外部最佳检查点：{path}')
                parent_states = {key:dict(load_state(path,config.get('q3_check') if key=='localizer' else None),q3_parent_sha256=file_digest(Path(path)))
                                 for key,path in config['parents'].items()}
            for key,state in parent_states.items():
                parent = state['config']
                if self.settings['parent_source']=='route' and parent.get('q3',{}).get('route')!='Q3-A':
                    raise ValueError('内部上游必须来自本方案')
                if state['prepared']['dataset_json']!=prepared['dataset_json'] or parent['technical']!=config['technical']:
                    raise ValueError('上游类别合同或运行范围不同')
                expected_cases = ([config['q3_check']['case_a']] if config.get('q3_check') is not None and key=='localizer'
                                  else validated_q_groups(config,prepared)['A']) if not config['technical'] else None
                if not config['technical'] and (validated_q_groups(parent,state['prepared'])!=validated_q_groups(config,prepared)
                        or state['training_cases']!=expected_cases):
                    raise ValueError('上游患者划分或实际训练名单不同')
                check_parent_source(state['prepared'],prepared)
                if not state.get('q3_parent_sha256'):
                    raise ValueError('固定父权重缺少文件摘要')
        super().__init__(config,prepared,stage,initialize,parent_states)
        if stage=='local':
            self.model = DenseModel(self.settings,LABELS).to(self.device)
            self.model.backbone_precision = config['precision']
            for key,state in parent_states.items():
                self.parent_models[key]['q3_parent_sha256'] = state['q3_parent_sha256']
        self.sample_cursor = 0
        self.q3_cache = None
        if stage in ('localizer','local'):
            from .training_cache import Q3TrainingCache
            parents = {key:value['q3_parent_sha256'] for key,value in self.parent_models.items()} if stage=='local' else None
            self.q3_cache = Q3TrainingCache(config,prepared,stage,parents)

    def extra_state(self):
        return dict(**super().extra_state(),q3_draws=self.sample_cursor)

    def canonical_entry(self,entry):
        if tuple(LABELS)==self.native or entry['label'] is None:
            return entry
        if self.stage=='localizer' and self.config.get('localizer',{}).get('mode')=='landmark_l1':
            from .dataset import CanonicalLabelArray
            if isinstance(entry['label'],CanonicalLabelArray):
                return entry
            labels = CanonicalLabelArray(entry['label'],entry['unknown_classes'],self.native)
            return dict(entry,label=labels,unknown_classes=labels.unknown_classes)
        raw,unknown = canonical_labels(entry['label'],entry['unknown_classes'],self.native)
        return dict(entry,label=raw,unknown_classes=unknown)

    def loss(self,entry,rng,update):
        return super().loss(self.canonical_entry(entry),rng,update)

    def training_fields(self,entry,rng,consume,window=None):
        if self.stage=='local':
            return self.local_fields(entry,rng,consume)
        if self.stage=='base':
            with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'base'):
                return self.base_fields(entry,window,consume)
        patient = self.rows[entry['case_id']]['patient']
        if not patient:
            raise ValueError('方案A监督样本缺少患者标识')
        if self.stage=='localizer':
            with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'localizer'):
                entry = self.canonical_entry(entry)
                target,mask = self.locator_targets(entry)
                if not mask.any():
                    return consume(patient,{})
                logits = self._locate(self.model,entry)['logits'].float()
                fields = {}
                for k in range(3):
                    n = int(mask[:,k].sum())
                    if n:
                        selected = torch.zeros_like(mask)
                        selected[:,k] = mask[:,k]
                        fields[f'locator_{k}'] = (localizer_loss(logits,target,selected)*n,n)
                return consume(patient,fields)

    def base_fields(self,entry,window,consume):
        from .training_replay import read_patch
        patient = self.rows[entry['case_id']]['patient']
        image,label = read_patch(entry,window)
        cropped = self.canonical_entry(dict(entry,label=label))
        label = cropped['label']
        support = torch.as_tensor(allowed(label,cropped['unknown_classes'],'chd1282'),device=self.device)[None]
        valid = torch.as_tensor(label>=0,device=self.device)[None,None]
        if not (valid & ~support.all(1,keepdim=True)).any():
            return consume(patient,{})
        outputs = self.model(torch.from_numpy(image)[None].to(self.device))
        weights = np.asarray([.5**i for i in range(len(outputs))])
        fields = {}
        self.base_weights = {f'base_{i}':float(w) for i,w in enumerate(weights/weights.sum())}
        for i,value in enumerate(outputs):
            truth = F.interpolate(support.float(),size=value.shape[2:],mode='nearest').bool()
            mask = F.interpolate(valid.float(),size=value.shape[2:],mode='nearest').bool()
            n = int((mask & ~truth.all(1,keepdim=True)).sum())
            if n:
                fields[f'base_{i}'] = (segmentation_loss(value.float(),truth,mask)*n,n)
        return consume(patient,fields)

    def locator_targets(self,entry):
        def produce():
            from .cpu_prepare import target_inputs
            return target_inputs(self.config,self.guard,entry,self.stage)
        target,mask = self.q3_cache.targets(entry,produce)
        return target.to(self.device),mask.to(self.device)

    def locator_counts(self,entry):
        patient = self.rows[entry['case_id']]['patient']
        if not patient:
            raise ValueError('方案A监督样本缺少患者标识')
        with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'localizer'):
            _,mask = self.locator_targets(self.canonical_entry(entry))
            return patient,{f'locator_{k}':int(mask[:,k].sum()) for k in range(3) if mask[:,k].any()}

    def weights(self,gather):
        if self.stage=='local':
            return {**self.settings['weights'],'independent_radius':self.settings['weights']['radius'],
                **{'dice_'+key:self.settings['weights']['seg']/10 for key in LABELS[1:]},
                **{'receiver_'+key:self.settings['weights']['edge'] for key in self.model.receiver_names},
                **{'field_'+key:self.settings['weights']['visibility'] for key in FIELDS},
                **{key:self.settings['weights']['visibility'] for key in SUPPORT_KEYS},
                **{'visibility_'+key:self.settings['weights']['visibility'] for key in VESSELS}}
        if self.stage=='localizer':
            return {f'locator_{i}':1/3 for i in range(3)}
        weights = [w for w in gather(getattr(self,'base_weights',{})) if w]
        if weights and any(w!=weights[0] for w in weights):
            raise ValueError('基座的多尺度输出在各进程不一致')
        return weights[0] if weights else {}

    def restore_extra(self,state):
        super().restore_extra(state)
        self.sample_cursor = state['q3_draws']

    def prepare_training(self,dataset,names):
        if self.stage=='local':
            self.reference = reference_cases(self.settings['reference_file'])
            if self.reference.keys()-set(names):
                raise ValueError('局部训练参考文件只能登记当前训练患者')
            if self.q3_cache.compressed and self.q3_cache.frozen_cache.settings['enabled']:
                from ..workflow import stage_case_names
                ordered = stage_case_names(self.config,self.prepared,'local')
                rank,world = torch.distributed.get_rank(),torch.distributed.get_world_size()
                selected = ordered[rank::world]
                # 公共供数计划先登记各rank的真实份额，分片之间不逐例互等。
                with dataset.gate.condition:
                    dataset.gate.quotas[rank] = len(selected)
                    dataset.gate.condition.notify_all()
                dataset.gate.ready.wait(rank,'q3-frozen-warmup-plan',self.device)
                previous = dataset.mode,dataset.position
                dataset.mode,dataset.position = 'candidate_shard',0
                try:
                    for name in selected:
                        entry = dataset.get(name)
                        with torch.no_grad(),torch.autocast(self.device.type,dtype=torch.bfloat16,
                                enabled=self.config['precision']=='bf16'),self.workspace(entry,'warmup') as workspace,self.case_scope(entry,workspace,'local'):
                            with self.q3_cache.candidates(entry,workspace,lambda:self.candidates(entry,workspace)):
                                pass
                        del entry
                finally:
                    dataset.mode,dataset.position = previous
                torch.distributed.barrier()

    def clear_frozen(self):
        super().clear_frozen()
        if self.q3_cache is not None:
            self.q3_cache.clear()

    def release_samples(self,batch):
        for record in batch:
            if isinstance(record[3],dict) and 'retained' in record[3]:
                record[3]['retained'].close()

    def sample(self,dataset,names,rng):
        if self.stage!='local':
            return super().sample(dataset,names,rng)
        self.sample_cursor += 1
        return dataset.get(names[int(rng.integers(len(names)))])

    def workspace(self,entry,phase):
        return PredictionWorkspace(self.guard.config,dict(route='Q3-A',case_id=entry['case_id'],
            phase=phase,rank_device=str(self.device),rank=torch.distributed.get_rank(),
            run_dir=self.config['run_dir']),16*2**20,self.guard)

    def window_options(self,workspace):
        from ...prediction.frozen_windows import window_options
        # 2026-12-02｜GPT-6｜代码助手2｜窗口缓冲使用病例已申请额度，IO块继续独立限制。
        amount = getattr(workspace,'q3_window_buffer_bytes',0)
        if not workspace.held_cases or amount<=0:
            raise ValueError('Q3冻结滑窗需要活动病例中已申请的CPU窗口缓冲')
        options = window_options(self.device,self.spec['patch'],11,workspace.config['resources'],amount)
        if self.config.get('q3_check') is not None:
            # 两例诊断固定逐窗口消费；任一OOM直接终止本批，不追加冻结模型前向重试。
            options.update(window_batch=1,adaptive=False)
        return options

    def candidates(self,entry,workspace):
        from ...prediction.blocks import window_probabilities
        options = self.window_options(workspace)
        probabilities = window_probabilities(entry['image'],self.base,self.spec['patch'],11,
            options,self.device,workspace)
        coarse = torch.from_numpy(probabilities)[None]
        with torch.no_grad():
            located = self._locate(self.locator,entry)
            features = located['features'].float().cpu()
            heat = located['heatmap'][0].float().cpu().numpy()
            del located
        with workspace.boundary():
            original = select_candidates(heat,entry['image'].shape[1:])
            selected = extend_candidates(entry['image'],coarse,original,self.settings)
        return coarse,features,original,selected[:self.config['max_candidates']]

    def _locate(self,model,entry):
        from .cpu_prepare import pooled_input
        def produce():
            return pooled_input(self.config,self.guard,entry,self.stage)
        image,valid = self.q3_cache.pooled(entry,produce) if self.stage=='localizer' else produce()
        return model.forward_pooled(image.to(self.device),valid.to(self.device))

    def case_scope(self,entry,workspace,stage,copies=1):
        return admit_case(entry,workspace,self.device,self.spec['patch'],self.config['local_size'],stage,self.settings,copies)

    def case_affine(self,entry,start):
        return patient_affine(entry,start,self.rows[entry['case_id']])

    def local_tensors(self,entry,probability,features,candidate):
        size = self.config['local_size']
        start = tuple(int(np.floor(c-(size-1)/2+.5)) for c in candidate.center)
        image = entry['image']
        inputs,editable = crop_local_input(image,probability,start,size)
        inputs[:,1:12] = inputs[:,[1+CLASSES.index(label) for label in LABELS]]
        context = sample_context(features,candidate.center,samples=size//8)
        affine = self.case_affine(entry,start)
        return inputs,editable,start,affine,context

    def forward_local(self,tensors,global_context,index,correction=None):
        inputs,editable,start,affine,context = tensors
        out = self.model(inputs.to(self.device),context.to(self.device),editable.to(self.device),affine,str(index),
                         global_context.to(self.device),correction)
        out['base'] = inputs[:,1:12]
        return out,editable,start,affine

    def local_input(self,entry,probability,features,candidate,index,correction=None):
        return self.forward_local(self.local_tensors(entry,probability,features,candidate),
                                  features.mean((2,3,4)),index,correction)

    def allowed_native(self,label,unknown):
        if not ((label>=-1)&(label<len(self.native))).all():
            raise ValueError('标签超出全心类别范围')
        support = np.stack([label==i for i in range(len(self.native))])
        for i in unknown:
            support[i] |= label==0
        support[:,label==-1] = True
        return support

    def local_label(self,entry,candidate,start):
        size = self.config['local_size']
        axes = [np.clip(np.arange(s,s+size),0,n-1) for s,n in zip(start,entry['label'].shape)]
        return entry['label'][np.ix_(*axes)]

    def local_unannotated(self,entry):
        return ()

    def prepare_local_sample(self,entry,rng):
        patient = self.rows[entry['case_id']]['patient']
        with self.workspace(entry,'train') as workspace,self.case_scope(entry,workspace,'local'),self.q3_cache.candidates(
                entry,workspace,lambda:self.candidates(entry,workspace)) as (coarse,features,_,candidates):
            if not candidates:
                return dict(patient=patient,empty=True)
            index = int(rng.integers(len(candidates)))
            with workspace.boundary():
                tensors = self.local_tensors(entry,coarse,features,candidates[index])
            _,edit,start,affine,_ = tensors
            label = self.local_label(entry,candidates[index],start)
            from .cpu_prepare import label_support
            support = label_support(self.config,self.guard,entry,label,entry['unknown_classes'],self.stage,self.native)
            geometry = prepare_field_supervision(support,edit,affine,LABELS,self.settings,self.local_unannotated(entry))
            return dict(patient=patient,empty=False,tensors=tensors,geometry=geometry,index=index,
                        global_context=features.mean((2,3,4)),reference=self.reference.get(entry['case_id'],{}))

    def prepared_local_fields(self,sample,consume):
        if sample['empty']:
            return consume(sample['patient'],{})
        from .resources import active_resources
        voxels = self.config['local_size']**3
        host = voxels*(1152 if self.device.type=='cpu' else 128)
        with active_resources(self.guard,self.device,host,voxels*1024,'q3_local_replay'):
            out,edit,_,affine = self.forward_local(sample['tensors'],sample['global_context'],sample['index'])
            fields = field_losses(out,None,edit.to(self.device),affine,LABELS,sample['reference'],self.settings,
                                  prepared=sample['geometry'])
            return consume(sample['patient'],fields)

    def local_fields(self,entry,rng,consume):
        from .retention import RetainedPayload
        retained = RetainedPayload(self.guard,self.prepare_local_sample(entry,rng),'q3_local_sample',
                                   release=self.q3_cache.clear)
        try:
            return self.prepared_local_fields(retained.value,consume)
        finally:
            retained.close()

    def predict(self,entry,prompts=None,internal=False,workspace=None,*,correction=None,fixed_candidates=None):
        if workspace is None:
            raise ValueError('方案A病例推理需要分块工作区')
        with self.case_scope(entry,workspace,'prediction'):
            return self.predict_admitted(entry,workspace,correction=correction,fixed_candidates=fixed_candidates)

    def predict_admitted(self,entry,workspace,*,correction=None,fixed_candidates=None):
        if correction is not None:
            if correction.get('case_id')!=entry['case_id'] or not correction.get('reference_source') or (
                ('branch_id' in correction)==('edge_id' in correction)):
                raise ValueError('机制干预需要单项独立参考及同一病例')
            if 'edge_id' in correction and not 0<=correction['probability']<=1:
                raise ValueError('机制干预的边概率无效')
        if workspace is None:
            raise ValueError('方案 A 病例推理需要受控的分块工作区')
        with self.q3_cache.candidates(entry,workspace,lambda:self.candidates(entry,workspace)) as values:
            return self._predict_cached(entry,workspace,values,correction=correction,fixed_candidates=fixed_candidates)

    def _predict_cached(self,entry,workspace,values,*,correction=None,fixed_candidates=None):
        probability,features,original,candidates = values
        if fixed_candidates is not None:
            candidates = fixed_candidates
        # 融合“相对原概率的差值”与规定的加权公式等价，零差值逐位保留原值。
        order = list(range(11)) if self.prepared['dataset']=='imagechd' else self.legacy
        fusion = DeltaFusion(probability,order,workspace)
        branches,edges,rois,fields = [],[],[],[]
        from .resources import CaseEvidenceBudget
        retained = CaseEvidenceBudget(self.settings)
        size = self.config['local_size']
        margin = size//8
        core = (slice(None),slice(None),*(slice(margin,-margin) for _ in range(3)))
        weight = core_weight(size-2*margin,width=min(8,(size-2*margin)//3))
        for i,candidate in enumerate(candidates[:self.config['max_candidates']]):
            with workspace.boundary():
                out,edit,start,affine = self.local_input(entry,probability,features,candidate,i,correction)
            refined = out['probability'][core].cpu()
            changed = out['support'][core].cpu()[0,0]
            # 相同基础值参与重叠区域的权重，整例只归一化一次。
            delta = refined-out['base'][core]
            if self.prepared['dataset']!='imagechd':
                delta = delta[:,[LABELS.index(n) for n in self.native]]
            else:
                delta = delta[:,[LABELS.index(n) for n in CLASSES]]
            fusion.add(*self.fusion_region(delta,weight*edit[core][0,0],start,candidate))
            if retained.admit(str(i),out):
                branches.extend(export_value(out['branches']))
                edges.extend(export_value(out['edges']))
                fields.extend(export_value(out['anatomy_fields']))
            rois.append(dict(id=str(i),start=start,affine=affine.tolist(),source=candidate.source,
                candidate_start=list(candidate.start),task=candidate.task,candidate_score=candidate.score,
                supported_edit_voxels=int(changed.sum())))
        combined = fusion.finish()
        if self.prepared['dataset']=='imagechd':
            combined = export_blocks(combined,self.native,workspace)
        result = combined[0].numpy()
        evidence = aggregate(entry['case_id'],rois,branches,edges,self.settings,fields)
        evidence['omitted_roi_evidence'] = retained.omitted
        if retained.omitted:
            evidence['pulmonary_inventory']['coverage_verified'] = False
            for finding in evidence['findings']:
                if finding['status']=='negative' or finding['rule']=='14-APVC-case':
                    finding.update(status='insufficient_evidence',reason='incomplete_case_evidence')
        with workspace.boundary():
            atlas = attach_receivers(edges,probability,self.case_affine(entry,(0,0,0)),self.settings)
        evidence['receiver_atlas'] = atlas
        if correction is not None:
            ids = correction['branch_ids']+correction['edge_ids']
            applied = bool(ids)
            evidence['intervention'] = dict(reference_source=correction['reference_source'],source_ids=ids,applied=applied,
                conflict=None if applied else 'no_image_supported_candidate')
        evidence['original_candidates'] = [dict(source=c.source,
            affine=self.case_affine(entry,tuple(int(np.floor(x-(size-1)/2+.5)) for x in c.center)).tolist())
            for c in original[:self.config['max_candidates']]]
        evidence['core_interval'] = [margin,size-margin]
        row = self.rows[entry['case_id']]
        evidence['coordinate_source'] = row['patient_geometry']['source'] if row['geometry_policy']=='shared_index_excel' else 'native_header'
        evidence['parents'] = {key:dict(sha256=state['q3_parent_sha256'],seed=state['config']['seed'],
            route=state['config'].get('q3',{}).get('route','q_route1')) for key,state in self.parent_models.items()}
        if self.prepared['dataset']=='imagechd':
            evidence['annotation_scope'] = dict(dataset='imagechd',native_labels=list(self.native),
                unannotated_structures=sorted(set(LABELS)-set(self.native)),
                reduction_unit=self.prepared['manifest'].get('split_source',{}).get('unit','case'))
        return result,evidence

    # 2026-11-29｜GPT-6｜代码助手2｜逐模式的核心逆映射接口。
    def fusion_region(self,delta,weight,start,candidate):
        margin = self.config['local_size']//8
        return delta,tuple(s+margin for s in start),weight

    def validation_records(self,dataset,names):
        records = {}
        for name in names:
            record = records[name] = dict(patient=self.rows[name]['patient'],fields={})
            entry = dataset.get(name)
            if self.stage=='localizer':
                canonical = self.canonical_entry(entry)
                with self.workspace(entry,'validation') as workspace,self.case_scope(entry,workspace,self.stage):
                    target,mask = self.locator_targets(canonical)
                    if mask.any():
                        logits = self._locate(self.model,entry)['logits']
                        value = localizer_loss(logits.float(),target,mask)
                        record['fields']['loss'] = [float(value),1]
                continue
            from ...prediction.blocks import window_probabilities
            from ..stunet.streaming import tiles
            with self.workspace(entry,'validation') as workspace,self.case_scope(entry,workspace,self.stage):
                if self.stage=='base':
                    prob = window_probabilities(entry['image'],self.model,self.spec['patch'],11,
                        self.window_options(workspace),self.device,workspace)
                else:
                    prob,_ = self.predict_admitted(entry,workspace)
                total,count = 0.,0
                for region in tiles(entry['label'].shape,workspace.block_bytes//200):
                    with workspace.boundary():
                        label = entry['label'][region]
                        allowed = self.allowed_native(label,entry['unknown_classes'])
                        valid = (label>=0)&~allowed.all(0)
                        p = prob[(slice(None),*region)]
                        if self.stage=='base':
                            if self.prepared['dataset']=='imagechd':
                                p = project_probabilities(torch.from_numpy(p[None])[:,[CLASSES.index(n) for n in LABELS]],
                                                          self.native)[0].numpy()
                            else:
                                p = p[self.legacy]
                        lp = np.log(np.maximum(np.where(allowed,p,0).sum(0)[valid],self.settings['epsilon']))
                        total -= lp.sum(dtype=np.float64)
                        count += len(lp)
                if count:
                    record['fields']['loss'] = [total/count,1]
        return records

    def validation_result(self,records):
        values = {}
        for record in records.values():
            if record['fields']:
                value,n = record['fields']['loss']
                values.setdefault(record['patient'],[]).append(value/n)
        return float(np.mean([np.mean(v) for v in values.values()])) if values else None

    def validate(self,dataset,names):
        return self.validation_result(self.validation_records(dataset,names))
