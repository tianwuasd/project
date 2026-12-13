# 2026-12-13｜先心代码助手2-2｜诊断仅消费同job原B单例并标记预测来源。
from copy import deepcopy
from contextlib import nullcontext,ExitStack
from pathlib import Path
import os
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
import yaml

from ..artifacts.store import digest, read_json, write_json, operation_lock
from ..datasets.splits import select_test
from ..observability.events import event
from ..prediction.dice import supervised_dice
from ..prediction.metrics import case_data_identity
from ..prediction.restore import restore
from ..preprocessing.prepare import load_prepared
from ..preprocessing.inputs import preprocessing_history
from ..acceleration.distributed import all_states


def merge_completed(target,records):
    for name,record in records.items():
        if name in target and target[name]!=record:
            raise ValueError('同一病例的多进程完成记录不同：'+name)
        target[name] = record


def recover_prediction_shards(root,task,completed):
    from ..prediction.commit import CaseCommit
    commits = CaseCommit(root,task)
    progress = root/'completed-cases.json'
    for path in sorted(root.glob('completed-cases.rank*.json')):
        record = read_json(commits.path(path.name))
        if record.get('task')!=task:
            raise ValueError('多进程病例完成记录不属于当前预测任务')
        merge_completed(completed,record['cases'])
    for journal in [root/'pending-case.json',*sorted(root.glob('pending-case.rank*.json'))]:
        CaseCommit(root,task,journal=journal.name).recover(completed,
            lambda records:write_json(progress,dict(cases=records)))
    write_json(progress,dict(cases=completed))


def prediction_rows(config, prepared, case_ids, test_set, test_group):
    if config.get('q3_check') is not None:
        from .workflow import validated_q_groups
        from .q3.check_protocol import selected
        names = selected(config,prepared,validated_q_groups(config,prepared),'prediction')
        if case_ids!=names or test_set is not None or test_group is not None:
            raise ValueError('诊断预测只允许同job原B单例，不进入正式测试集')
        return [row for row in prepared['manifest']['cases'] if row['case_id'] in names]
    if test_group is not None and test_set is None:
        raise ValueError('测试子组需要同时指定内部或外部测试入口')
    if test_set is not None:
        rows = select_test(prepared['manifest'], test_set, test_group, case_ids)['cases']
        if config['model'] == 'q_route1' and not config['technical']:
            groups = yaml.safe_load(Path(config['groups']).read_text(encoding='utf-8'))
            if not {row['case_id'] for row in rows} <= set(groups['D']):
                raise ValueError('Q测试病例必须属于D组')
    else:
        rows = prepared['manifest']['cases']
        if 'q3' in config and not config['technical']:
            from .workflow import validated_q_groups
            groups = validated_q_groups(config,prepared)
            assigned = set().union(*groups.values())
            rows = [row for row in rows if row['case_id'] in assigned]
        if case_ids is not None:
            if not case_ids or len(set(case_ids)) != len(case_ids) or not set(case_ids) <= {r['case_id'] for r in rows}:
                raise ValueError('预测病例为空、重复或未登记')
            rows = [row for row in rows if row['case_id'] in case_ids]
    if not rows:
        raise ValueError('没有选中的预测病例')
    return rows


def evaluation_records(completed,prepared,checkpoint,check=None):
    by_id = {row['case_id']:row for row in prepared['manifest']['cases']}
    records = {name:dict(file=Path(result['file']).name,checkpoint=checkpoint,scope=prepared['scope'],
        roi_xyz=result['roi_xyz'],data_identity=case_data_identity(prepared,by_id[name]),
        reference_sha256=by_id[name].get('sha256',{}).get('label')) for name,result in completed.items()}
    for name,result in completed.items():
        if check is not None:
            from .q3.check_protocol import SCOPE
            records[name].update(scope=SCOPE,q3_check=check,independent_effect=False)
        if result['diagnostics'].get('route')=='Q3-A':
            sidecar = result['diagnostics']['evidence_file']
            records[name]['q3_evidence_file'] = sidecar
            if 'baseline_file' in result['diagnostics']:
                baseline = result['diagnostics']['baseline_file']
                records[name]['baseline_file'] = baseline
    return records


def predict(config, prepared_path, checkpoint, output, case_ids=None, prompts=None,
            prompt_mode='external', label_classes=None, box_seed=2024, box_max_shift=20,
            official_weights=False, test_set=None, test_group=None,q3_experiment=None):
    from .execution import admitted, run_workers
    from .offline import model_storage_lease
    prepared = load_prepared(prepared_path)
    if prompt_mode not in ('external', 'label-box') or prompt_mode == 'label-box' and config['model'] != 'medsam2':
        raise ValueError('标签框模式仅适用于MedSAM2')
    if official_weights and config['model'] != 'medsam2':
        raise ValueError('直接发布权重入口仅适用于MedSAM2')
    if prompt_mode == 'label-box' and prompts is not None or prompt_mode == 'external' and label_classes is not None:
        raise ValueError('标签框与外部提示参数不能混用')
    if config['technical'] != (prepared['scope'] == 'technical'):
        raise ValueError('模型配置与准备描述的正式或技术范围不同')
    rows = prediction_rows(config, prepared, case_ids, test_set, test_group)
    names = [row['case_id'] for row in rows]
    if config.get('input_source',{}).get('path'):
        from ..data.input_binding import bind_prepared_source
        prepared = bind_prepared_source(prepared,config['input_source']['path'],case_ids=names)
    if config['model'] == 'medsam2' and prompt_mode == 'external' and (
            not prompts or any(not prompts.get(name) for name in names)):
        raise ValueError('MedSAM2普通预测需要每例的人工或图像定位器提示')
    protocol = dict(prompt_mode=prompt_mode, label_classes=label_classes, box_seed=box_seed,
                    box_max_shift=box_max_shift, official_weights=official_weights,
                    test_set=test_set, test_group=test_group)
    if q3_experiment is not None:
        if 'q3' not in config or names!=[q3_experiment['case_id']] or not q3_experiment.get('reference_source') or (
                q3_experiment['kind'] not in ('concept_intervention','manual_candidate_upper_bound')):
            raise ValueError('机制评价需要显式选择一个病例、独立参考及实验类型')
        protocol['q3_experiment'] = q3_experiment
    applied = deepcopy(config)
    requested = applied['execution'].get('gpu_ids')
    requested_world = len(requested) if requested else applied['execution'].get('gpu_count',1)
    world = min(4,len(rows),requested_world) if (config['model']=='q_route1' and
        torch.device(config['device']).type=='cuda' and q3_experiment is None) else 1
    applied['execution'].update(gpu_count=world, min_gpus=world if world>1 else None,
        cpu_processes=1, batch_layout=None, workers=0)
    if applied['execution'].get('gpu_ids'):
        applied['execution']['gpu_ids'] = applied['execution']['gpu_ids'][:world]
    key = digest(dict(checkpoint=str(Path(checkpoint).resolve()), prepared_path=str(Path(prepared_path).resolve()),
        output=str(Path(output).resolve()), names=names, prompts=prompts, protocol=protocol))[:16]
    label = ('ImageCHD' if prepared['dataset'] == 'imagechd' else 'CHD1282')+'-'+('Q' if config['model'] == 'q_route1' else 'MedSAM2')
    if 'q3' in config:
        label = prepared['dataset']+'-'+config['q3']['route']
    applied['run_dir'] = str(Path(config['work_root'] or Path(config['run_dir']).parent)/'runs'/label/'predictions'/key)
    budget = deepcopy(prepared)
    budget['manifest']['cases'] = rows
    root = Path(output).resolve()
    if root.is_relative_to(Path(prepared['manifest']['data_root']).resolve()):
        raise ValueError('预测输出不能位于原始数据目录内')
    with operation_lock(root),model_storage_lease(applied,budget,'prediction'), admitted(applied, budget, 'prediction') as (common, allocation):
        return run_workers(dict(operation='predict', config=applied, prepared=prepared, stage='prediction',
            prepared_path=str(Path(prepared_path).resolve()), checkpoint=str(Path(checkpoint).resolve()),
            output=str(Path(output).resolve()), case_ids=names, prompts=prompts,
            prediction_options=protocol), common, allocation)


def _predict(config, prepared_path, checkpoint, output, case_ids=None, prompts=None,
             prompt_mode='external', label_classes=None, box_seed=2024, box_max_shift=20,
             official_weights=False, test_set=None, test_group=None,q3_experiment=None, *, memory,rank=0,world=1):
    with ExitStack() as cleanup:
        return _predict_body(config,prepared_path,checkpoint,output,case_ids,prompts,prompt_mode,label_classes,
            box_seed,box_max_shift,official_weights,test_set,test_group,q3_experiment,
            memory=memory,rank=rank,world=world,cleanup=cleanup)


def _predict_body(config, prepared_path, checkpoint, output, case_ids=None, prompts=None,
                  prompt_mode='external', label_classes=None, box_seed=2024, box_max_shift=20,
                  official_weights=False, test_set=None, test_group=None,q3_experiment=None, *, memory,rank,world,cleanup):
    from .workflow import resources,load_state,save_state,adapter,dataset_for,selected_prepared
    started = perf_counter()
    resources(config)
    prepared = load_prepared(prepared_path)
    selected = prediction_rows(config,prepared,case_ids,test_set,test_group)
    if config.get('input_source',{}).get('path'):
        from ..data.input_binding import bind_prepared_source
        prepared = bind_prepared_source(prepared,config['input_source']['path'],
            case_ids=[row['case_id'] for row in selected])
    root = Path(output).resolve()
    if root.is_relative_to(Path(prepared['manifest']['data_root']).resolve()):
        raise ValueError('预测输出不能位于原始数据目录内')
    root.mkdir(parents=True, exist_ok=True)
    from ..prediction.log_cursor import start_event_range,finish_event_range
    log_dir = Path(config['run_dir'])/'prediction'
    event_cursor = start_event_range(log_dir)
    run_path = root/'prediction-run.json'
    if world>1 and rank!=0:
        all_states(None)
    from .contracts import inference_settings,frozen_inference_config
    task = dict(source={key:value for key,value in prepared.get('storage',{}).items() if key!='cases'}, source_plan=prepared['plan'],
        inference_settings=inference_settings(config),
        available_cases=sorted(row['case_id'] for row in prepared['manifest']['cases']),
        selection_source=str(Path(checkpoint).resolve()), prompts=prompts,
        protocol=dict(prompt_mode=prompt_mode, label_classes=label_classes, box_seed=box_seed,
                      box_max_shift=box_max_shift, test_set=test_set, test_group=test_group))
    legacy_source_cases = {}
    if q3_experiment is not None:
        task['protocol']['q3_experiment'] = q3_experiment
    if 'q3' in config:
        from .q3.lesions import READOUT_VERSION
        task['lesion_readout'] = READOUT_VERSION
        task['geometry_registration'] = digest({r['case_id']:r.get('patient_geometry') for r in prepared['manifest']['cases']})
    if run_path.exists():
        run = read_json(run_path)
        if run['model'] != config['model'] or run['dataset'] != prepared['dataset']:
            raise ValueError('预测运行的数据集或模型不同，请使用新的输出目录')
        recorded_task = deepcopy(run.get('task'))
        if not isinstance(recorded_task,dict):
            raise ValueError('已有预测缺少实际来源记录')
        if isinstance(recorded_task.get('source'),dict):
            legacy_source_cases = recorded_task['source'].pop('cases',{})
        if 'inference_settings' not in recorded_task:
            legacy_state = load_state(run['checkpoint'])
            if 'config' not in legacy_state:
                raise ValueError('历史预测缺少可核对的科学设置，请使用新的预测目录')
            frozen_inference_config(config,legacy_state['config'])
            recorded_task['inference_settings'] = inference_settings(config)
            del legacy_state
        elif 'q3' in config and 'numerical_policy' not in recorded_task['inference_settings']:
            legacy_state = load_state(run['checkpoint'])
            frozen_inference_config(config,legacy_state['config'])
            from .contracts import numerical_settings
            recorded_task['inference_settings']['numerical_policy'] = numerical_settings(legacy_state['config'])
            del legacy_state
        if recorded_task != task:
            raise ValueError('预测来源、几何、提示或模型选择不同，请使用新的输出目录')
        checkpoint = run['checkpoint']
        official_weights = run['official_weights']
        # 核验可用规范化视图，提交摘要仍使用已固定的原任务表示。
        task = deepcopy(run['task'])
    rows = prediction_rows(config, prepared, case_ids, test_set, test_group)
    global_progress = root/'completed-cases.json'
    completed = read_json(global_progress)['cases'] if global_progress.exists() else {}
    if not completed and (root/'summary.json').exists():
        completed = {item['case_id']:item for item in read_json(root/'summary.json')['cases']}
    from ..prediction.commit import CaseCommit
    if rank==0:
        recover_prediction_shards(root,digest(task),completed)
    known_completed = dict(completed)
    all_rows = rows
    rows = all_rows[rank::world]
    progress_path = root/f'completed-cases.rank{rank}.json' if world>1 else global_progress
    if world>1:
        completed = {row['case_id']:completed[row['case_id']] for row in rows if row['case_id'] in completed}
    def save_completed(records):
        value = dict(cases=records)
        if world>1:
            value['task'] = digest(task)
        write_json(progress_path,value)
    commits = CaseCommit(root,digest(task),journal=f'pending-case.rank{rank}.json' if world>1 else 'pending-case.json')
    commits.recover(completed,save_completed)
    metadata_only = run_path.exists() and (root/'summary.json').exists() and all(
        row['case_id'] in completed and Path(completed[row['case_id']]['file']).is_file() for row in rows)
    bundle = None
    if metadata_only:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError('预测固定模型文件不存在')
        initialization = read_json(root/'summary.json')['initialization']
    else:
        state = load_state(checkpoint,config.get('q3_check'))
        if official_weights:
            if run_path.exists():
                initialization = run['initialization']
            else:
                from .medsam2.weights import configured_weight
                initialization = dict(kind='configured_pretrained',weight=configured_weight(checkpoint),
                    training_updates='unverified',requested_official_weights=True)
            bundle = adapter(config,prepared,'sequence',initialize=False)
        else:
            from .q3.check_protocol import scope as checkpoint_scope
            if state['config']['model']!=config['model'] or state['scope']!=checkpoint_scope(config,prepared):
                raise ValueError('预测模型或范围与检查点不同')
            trained = state['prepared']
            if prepared['dataset']!=trained['dataset'] or prepared['dataset_json']!=trained['dataset_json']:
                raise ValueError('预测输入的数据集语义与模型不同')
            model_config = frozen_inference_config(config,state['config'])
            if 'q3' in config:
                from .q3.config import require_prediction_contract
                require_prediction_contract(state,model_config,prepared)
            bundle = adapter(model_config,trained,state['stage'],initialize=False,parent_states=state.get('parent_models'))
            if 'q3' in config:
                cleanup.callback(bundle.clear_frozen)
                from .q3.dataset import case_rows
                bundle.rows = case_rows(prepared)
            initialization = dict(kind='initialized_checkpoint' if state.get('update')==0 else 'trained_checkpoint',
                                  identity=state['identity'])
            if 'update' in state:
                initialization['training_updates'] = state['update']
        bundle.model.load_state_dict(state['model'],strict=True)
        if not run_path.exists():
            if config.get('q3_check') is not None:
                from ..artifacts.store import file_digest
                write_json(run_path,dict(model=config['model'],dataset=prepared['dataset'],checkpoint=str(checkpoint),
                    source_checkpoint=str(checkpoint),source_sha256=file_digest(checkpoint),q3_check=config['q3_check'],
                    official_weights=False,task=task,initialization=initialization))
            else:
                snapshot = root/'selected-model.pt'
                snapshot_state = {key:state[key] for key in (
                    'model','config','prepared','stage','scope','identity','initialization_sha256','spec',
                    'update','initialization') if key in state}
                if config['model']=='q_route1':
                    snapshot_state['parent_models'] = bundle.parent_models
                if 'q3' in config:
                    snapshot_state['q3_contract'] = state['q3_contract']
                save_state(snapshot,snapshot_state)
                write_json(run_path,dict(model=config['model'],dataset=prepared['dataset'],checkpoint=str(snapshot),
                    source_checkpoint=str(checkpoint),official_weights=official_weights,task=task,initialization=initialization))
                checkpoint = str(snapshot)
        del state
        bundle.model.to(config['device']).eval()
        if config['model']=='q_route1':
            bundle.training_guard = memory
            if 'q3' in config:
                bundle.guard = memory
    if world>1 and rank==0:
        all_states(None)
    dataset_prepared = selected_prepared(prepared,[row['case_id'] for row in rows])
    label_mode = prompt_mode == 'label-box'
    dataset = None
    if not metadata_only and config['model'] == 'medsam2':
        from .cases import ModelCases
        dataset = ModelCases(dataset_prepared,config,with_label=label_mode)
    elif not metadata_only:
        dataset = dataset_for(dataset_prepared,False,dict(reserve_ram_bytes=config['execution']['reserve_ram_bytes'],
            cache_bytes=config['execution']['cache_bytes']),Path(config['run_dir'])/'prediction',config['logging'])
    results, reused = [], 0
    classes = len(prepared['dataset_json']['labels'])
    from ..observability.progress import Progress
    feedback_config = dict(memory.config,run_dir=str(log_dir/f'rank{rank}')) if world>1 else memory.config
    feedback = Progress(feedback_config, 'predict', total=len(rows), unit='cases')
    for row in rows:
        mark = perf_counter()
        name = row['case_id']
        if name in completed and Path(completed[name]['file']).is_file():
            if 'q3' in config:
                diagnostics = completed[name]['diagnostics']
                required = [diagnostics['evidence_file']]
                if 'baseline_file' in diagnostics:
                    required.append(diagnostics['baseline_file'])
                if any(not commits.path(filename).is_file() for filename in required):
                    raise FileNotFoundError('复用病例的配套结果文件缺失')
            previous_source = completed[name].get('source_case',legacy_source_cases.get(name))
            if previous_source != prepared['storage']['cases'][name]:
                raise ValueError('已完成病例对应的实际预处理来源不同，请使用新的预测目录')
            if 'source_case' not in completed[name]:
                completed[name] = dict(completed[name],source_case=previous_source)
                save_completed(completed)
            reused += 1
            reuse_timing = dict(receipt_and_file_check_seconds=perf_counter()-mark)
            results.append(dict(completed[name],reused=True,reuse_timing=reuse_timing))
            event(log_dir, 'model_case_reused', case_id=name, file=completed[name]['file'],reuse_timing=reuse_timing)
            feedback.update(done=len(results),new=len(results)-reused,reused=reused,
                current_case=name,pending=len(rows)-len(results),active=0)
            feedback.snapshot(force=True)
            continue
        event(log_dir, 'model_case_started', case_id=name, model=config['model'], prompt_mode=prompt_mode)
        feedback.update(done=len(results),new=len(results)-reused,reused=reused,
            current_case=name,pending=len(rows)-len(results),active=1)
        feedback.snapshot()
        with memory.client.case(config['prediction_case_estimates'][name],purpose='prediction_read:'+name):
            read_started = perf_counter()
            entry = dataset.get(name)
            read_seconds = perf_counter()-read_started
        preprocessing_timing,preprocessing_timing_source = preprocessing_history(entry)
        case_prompts, protocol = prompts, None
        truth = entry['label'] if label_mode else None
        if label_mode:
            from .medsam2.prompts import label_box_prompts
            case_prompts, protocol = label_box_prompts(entry, row.get('sha256', {}).get('label'), classes,
                label_classes, box_seed, box_max_shift)
            event(log_dir, 'label_box_generated', case_id=name, protocol=protocol)
        # 传播模型只接收图像与显式提示；参考标签只用于生成框和计算指标。
        inference_entry = dict(entry, label=None)
        inference_started = perf_counter()
        workspace_context = nullcontext()
        if 'q3' in config:
            from ..prediction.workspace import PredictionWorkspace
            workspace_context = PredictionWorkspace(memory.config,dict(route='Q3-A',case_id=name,
                task=digest(task),output=str(root)),16*2**20,memory)
            # 2026-11-29｜GPT-6｜代码助手2｜L1使用受控连续映射工作区。
            if config.get('localizer',{}).get('mode')=='landmark_l1':
                workspace_context = bundle.workspace(inference_entry,'prediction',dict(task=digest(task),output=str(root)))
        baseline_native = None
        bounded = config['model']=='q_route1' and 'q3' not in config and config.get('localizer',{}).get('mode')!='landmark_l1'
        with workspace_context as workspace,ExitStack() as extra, torch.inference_mode():
            if bounded:
                from .q_route1.prediction import predict_source
                native,diagnostics = extra.enter_context(predict_source(bundle,inference_entry))
                probability = None
                inference_seconds = perf_counter()-inference_started
            elif workspace is not None:
                from ..prediction.blocks import restore_blocks
                extra.enter_context(bundle.case_scope(inference_entry,workspace,'prediction',2 if q3_experiment else 1))
                probability,diagnostics = bundle.predict_admitted(inference_entry,workspace)
                inference_seconds = perf_counter()-inference_started
                native = restore_blocks(probability,entry,workspace)
                if q3_experiment is not None:
                    from .q3.experiment import candidates_for,resolve_correction,native_difference
                    baseline_native,baseline_evidence = native,diagnostics
                    correction = resolve_correction(q3_experiment,baseline_evidence,config['q3'])
                    fixed = candidates_for(q3_experiment,baseline_evidence,entry,row,config['max_candidates'])
                    revised_context = PredictionWorkspace(memory.config,dict(route='Q3-A',case_id=name,
                        task=digest(task),output=str(root),mechanism=q3_experiment['kind']),16*2**20,memory)
                    if config.get('localizer',{}).get('mode')=='landmark_l1':
                        revised_context = bundle.workspace(inference_entry,'intervention',dict(task=digest(task),
                            output=str(root),mechanism=q3_experiment['kind']))
                    revised = extra.enter_context(revised_context)
                    probability,diagnostics = bundle.predict_admitted(inference_entry,revised,correction=correction,
                                                             fixed_candidates=fixed)
                    native = restore_blocks(probability,entry,revised)
                    diagnostics['experiment'] = q3_experiment
                    diagnostics['baseline'] = baseline_evidence
                    if correction is not None:
                        from .q3.space import source_affine_mm
                        diagnostics['difference'] = native_difference(baseline_native,native,source_affine_mm(entry,row),
                                                                       correction,revised)
                    inference_seconds = perf_counter()-inference_started
            else:
                if config['model'] == 'medsam2':
                    probability, diagnostics = bundle.predict(inference_entry, case_prompts, label_box=label_mode)
                else:
                    probability, diagnostics = bundle.predict(inference_entry, case_prompts)
                inference_seconds = perf_counter()-inference_started
                if probability.shape!=(classes,*entry['image'].shape[1:]) or not np.isfinite(probability).all():
                    raise ValueError('模型概率的类别、网格或有限性无效')
                from ..prediction.geometry import restore_source
                native = restore_source(probability, entry)
            prediction_seconds = perf_counter()-inference_started
            metrics = supervised_dice(probability.argmax(0), truth, classes, entry['unknown_classes'],
                protocol['prompted_classes']) if label_mode else None
            path = root/(name+'.nii.gz')
            if path.exists() and name not in completed:
                raise FileExistsError('预测文件没有完成记录：'+str(path))
            image = nib.Nifti1Image(native, np.asarray(entry['source_affine']))
            image.header.set_xyzt_units(entry['source_units'])
            pending = root/(name+'.pending.nii.gz')
            receipt = dict(case_id=name, file=str(path), diagnostics=diagnostics,
                reused=False,
                source_case=prepared['storage']['cases'][name],
                seconds=perf_counter()-mark, inference_seconds=inference_seconds, shape=list(native.shape),
                timing=dict(load_seconds=read_seconds,prediction_seconds=prediction_seconds),
                timing_scope='load opens cached input; prediction includes deferred reads and native restoration',
                preprocessing_timing=preprocessing_timing,preprocessing_timing_source=preprocessing_timing_source,
                roi_xyz=entry['roi_xyz'], prompt_protocol=protocol, classes=metrics,
                test_set=row.get('test_set'), test_group=row.get('test_group'))
            companions = []
            if 'q3' in config:
                import json
                evidence_file = name+'.evidence.json'
                evidence_pending = name+'.evidence.pending.json'
                companions.append((evidence_file,evidence_pending))
                if baseline_native is not None:
                    companions.append((name+'.baseline.nii.gz',name+'.baseline.pending.nii.gz'))
                receipt['diagnostics'] = dict(route='Q3-A',evidence_file=evidence_file)
                if baseline_native is not None:
                    receipt['diagnostics']['baseline_file'] = companions[1][0]
            write_started = perf_counter()
            commits.begin(name,receipt,path.name,pending.name,companions)
            if companions:
                if baseline_native is not None:
                    baseline_image = nib.Nifti1Image(baseline_native,np.asarray(entry['source_affine']))
                    baseline_image.header.set_xyzt_units(entry['source_units'])
                    nib.save(baseline_image,commits.path(companions[1][1]))
                with commits.path(evidence_pending).open('x',encoding='utf-8') as stream:
                    json.dump(diagnostics,stream,ensure_ascii=False,allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
            nib.save(image,pending)
            receipt['timing']['write_seconds'] = perf_counter()-write_started
            native_shape = list(native.shape)
            del probability,native,image
            if bounded:
                receipt['seconds'] = perf_counter()-mark
                commits.ready(receipt)
                commits.recover(completed,save_completed)
        if not bounded:
            receipt['seconds'] = perf_counter()-mark
            commits.ready(receipt)
            commits.recover(completed,save_completed)
        results.append(receipt)
        event(log_dir, 'model_case_completed', case_id=name, seconds=perf_counter()-mark,
              inference_seconds=inference_seconds, shape=native_shape, classes=metrics)
        dataset.clear()
        del entry, inference_entry, truth
        feedback.update(done=len(results),new=len(results)-reused,reused=reused,
            pending=len(rows)-len(results),active=0)
        feedback.snapshot(force=True)
    feedback.close()
    if world>1:
        gathered = all_states(dict(completed=completed,results=results,reused=reused))
        if rank!=0:
            return None
        selected_names = {row['case_id'] for row in all_rows}
        completed,ordered,reused = {name:record for name,record in known_completed.items()
                                  if name not in selected_names},{},0
        for index,part in enumerate(gathered):
            expected = [row['case_id'] for row in all_rows[index::world]]
            if [row['case_id'] for row in part['results']] != expected or set(part['completed'])!=set(expected):
                raise ValueError('多进程预测病例分片的完成记录不完整')
            merge_completed(completed,part['completed'])
            ordered.update({row['case_id']:row for row in part['results']})
            reused += part['reused']
        results = [ordered[row['case_id']] for row in all_rows]
        write_json(global_progress,dict(cases=completed))
    summary = dict(model=config['model'], scope=prepared['scope'], checkpoint=str(checkpoint),
        initialization=initialization, prompt_mode=prompt_mode, test_set=test_set, test_group=test_group,
        cases=results,new=len(results)-reused,reused=reused,model_compute_cases=len(results)-reused,
        seconds=perf_counter()-started)
    if config.get('q3_check') is not None:
        from .q3.check_protocol import SCOPE
        summary.update(scope=SCOPE,q3_check=config['q3_check'],independent_effect=False)
    if label_mode:
        aggregates = {}
        for class_id in range(1, classes):
            values = [r['classes'][str(class_id)]['dice'] for r in completed.values() if str(class_id) in r['classes']]
            if values:
                aggregates[str(class_id)] = dict(cases=len(values), mean_dice=float(np.mean(values)))
        evaluation = dict(scope=prepared['scope'], metric='prompted_known_present_class_dice',
            interpretation='参考标签框提示下的分割结果；不代表自动定位效果',
            case_classes={name:r['classes'] for name,r in completed.items()}, aggregate=aggregates)
        write_json(root/'evaluation.json', evaluation)
        summary['evaluation'] = evaluation
    else:
        records = evaluation_records(completed,prepared,summary['checkpoint'],config.get('q3_check'))
        write_json(root/'predictions.json',dict(model=config['model'],prompt_mode='external',cases=records))
    event(log_dir,'model_prediction_completed',model=config['model'],cases=len(results),new=len(results)-reused,reused=reused)
    summary.update(finish_event_range(event_cursor))
    write_json(root/'summary.json', summary)
    if config['model']=='q_route1':
        from .q_route1.cache_lifecycle import complete_prediction
        complete_prediction(config)
    return summary
