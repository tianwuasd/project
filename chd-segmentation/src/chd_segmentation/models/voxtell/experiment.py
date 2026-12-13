# 2026-12-04，模型未提供，代码助手3：ImageCHD冻结实验配置和内存输入合同。
from copy import deepcopy
import math
import json
from pathlib import Path
import random
from time import monotonic

import yaml

from ...artifacts.store import digest, file_digest, read_json, require_output, write_json
from ...datasets.manifest import load_manifest
from ...datasets.splits import apply_split
from .backend import contract_module, inspect_backend, python_executable
from .targets import target_spec


PROTOCOL = 'cht-voxtell-imagechd-v1'
PROMPTS = ('left ventricular cavity', 'right ventricular cavity', 'left atrium', 'right atrium',
           'myocardium', 'aorta', 'pulmonary artery and branches')


def sampling_order(pairs, seed, epoch):
    order = list(pairs)
    random.Random(seed + epoch).shuffle(order)
    return order


def checkpoint_pointer(path, contract, *, kind='latest'):
    path = Path(path).resolve(strict=True)
    catalog = read_json(path)
    if (set(catalog) != {'protocol','contract','latest','best'} or catalog['protocol'] != PROTOCOL or
            catalog['contract'] != contract or kind not in ('latest','best')):
        raise ValueError('完整检查点指针与当前实验合同不同')
    pointer = catalog[kind]
    if not isinstance(pointer,dict) or set(pointer) != {'file','sha256','bytes','updates','attempts'}:
        raise ValueError('所需latest/best检查点尚未完整提交')
    relative = Path(pointer['file'])
    declared = path.parent/relative
    if declared.is_symlink() or (path.parent/'checkpoints').is_symlink():
        raise ValueError('检查点指针不得通过链接越出本运行')
    actual = declared.resolve(strict=True)
    if (relative.is_absolute() or actual.parent != (path.parent/'checkpoints').resolve() or
            actual.suffix != '.pt' or not actual.name.startswith('checkpoint-') or actual.is_symlink() or
            actual.stat().st_size != pointer['bytes']):
        raise ValueError('完整检查点文件越界或大小不同')
    return dict(pointer,path=str(actual))


def experiment_spec(value):
    required = {'protocol', 'source_sha256', 'updates', 'max_attempts', 'checkpoint_every',
                'checkpoint_seconds', 'validate_every', 'sampling', 'validation', 'early_stopping', 'recipe_status'}
    if not isinstance(value, dict) or not required <= set(value) or set(value)-required-{'technical','execution','distributed'} or value['protocol'] != PROTOCOL:
        raise ValueError('ImageCHD实验协议字段缺失或未知')
    for key in ('updates', 'max_attempts', 'checkpoint_every', 'validate_every'):
        if type(value[key]) is not int or value[key] <= 0:
            raise ValueError('实验步数和间隔必须为正整数：'+key)
    if value['max_attempts'] < value['updates']:
        raise ValueError('最大尝试数不能小于目标更新数')
    if (type(value['checkpoint_seconds']) not in (int, float) or
            not math.isfinite(value['checkpoint_seconds']) or value['checkpoint_seconds'] <= 0):
        raise ValueError('检查点时间间隔必须为正秒数')
    distributed = value.get('distributed')
    if distributed is not None and distributed != dict(protocol='voxtell-ddp2-v1',world_size=2,
            local_batch=1,global_batch=2,gradient_reduction='mean-case-query-loss',
            rank_seed='seed-plus-rank',sampling='continuous-global-pair-stream'):
        raise ValueError('双卡合同必须完整声明world/batch/归约/采样和rank随机种子')
    sampling = 'seeded-known-case-query-stream-ddp2-v1' if distributed is not None else 'seeded-known-case-query-permutation-v1'
    if value['sampling'] != sampling or value['validation'] != 'full-volume-known-class-macro-dice-v1':
        raise ValueError('训练抽样或开发选模定义不同')
    if value['early_stopping'] is not None:
        raise ValueError('本配方未启用早停；不得隐式改变正式更新目标')
    if set(value['source_sha256']) != {'manifest', 'cohort'}:
        raise ValueError('实验必须固定原清单和划分摘要')
    if value['recipe_status'] != 'project_finetune_not_author_training_reproduction':
        raise ValueError('必须如实声明项目微调配方来源')
    if 'execution' in value:
        policy = value['execution']
        if (not isinstance(policy,dict) or set(policy) != {'matmul_tf32','cudnn_tf32','cudnn_benchmark',
                'inference_precision','accumulation_policy'} or
                any(type(policy[key]) is not bool for key in ('matmul_tf32','cudnn_tf32','cudnn_benchmark')) or
                policy['inference_precision'] not in ('author','fp32','bf16') or
                policy['accumulation_policy'] not in ('auto','cpu','cuda')):
            raise ValueError('执行政策须显式声明TF32/benchmark与预测精度/累加设备')
    if 'technical' in value:
        technical_spec(value['technical'],value['max_attempts'])
    return value


def technical_spec(technical, max_attempts):
    if (not isinstance(technical,dict) or set(technical) not in ({'case_ids','data_root','trainable'},
            {'case_ids','data_root','trainable','roi'}) or
            not isinstance(technical['case_ids'],list) or not 1 <= len(technical['case_ids']) <= 2 or
            len(set(technical['case_ids'])) != len(technical['case_ids']) or
            technical['trainable'] not in ('decoders','final_mask_projection') or max_attempts > 2 or
            not Path(technical['data_root']).is_absolute()):
        raise ValueError('技术合同仅允许1至2个原病例、最多2尝试和显式原数据根/参数范围')
    if 'roi' in technical:
        roi = technical['roi']
        if (not isinstance(roi,dict) or set(roi) != {'policy','width_xy','source_data_root','derived_sha256'} or
                roi['policy'] != 'central-xy-full-z-v1' or type(roi['width_xy']) is not int or
                roi['width_xy'] not in (192,256,320) or not Path(roi['source_data_root']).is_absolute() or
                set(roi['derived_sha256']) != set(technical['case_ids']) or any(
                    set(hashes) != {'image','label'} or any(not isinstance(value,str) or len(value) != 64 or
                        any(character not in '0123456789abcdef' for character in value) for value in hashes.values())
                    for hashes in roi['derived_sha256'].values())):
            raise ValueError('技术ROI须声明固定中心XY/全Z、原数据根及两类派生文件摘要')


def bind_technical_roi(row, technical):
    import nibabel as nib
    import numpy as np

    roi = technical['roi']
    source_root = Path(roi['source_data_root']).resolve(strict=True)
    provenance = dict(policy=roi['policy'],width_xy=roi['width_xy'],
        original_sha256=deepcopy(row['sha256']),original_paths={},original_headers={},
        input_domain='original_reader_values_uncorrected',physical_registration_verified=False)
    original_shape = None
    for kind in ('image','label'):
        original = (source_root/row['preferred_files'][kind]).resolve(strict=True)
        if not original.is_relative_to(source_root) or file_digest(original) != row['sha256'][kind]:
            raise ValueError('技术ROI的原始来源路径或摘要不同')
        source,derived = nib.load(original),nib.load(row[kind])
        shape = tuple(source.shape)
        if len(shape) != 3 or min(shape[:2]) < roi['width_xy'] or original_shape not in (None,shape):
            raise ValueError('技术ROI原CT/GT形状或中心XY范围不同')
        original_shape = shape
        start = [(size-roi['width_xy'])//2 for size in shape[:2]]+[0]
        bounds = [[begin,begin+roi['width_xy']] for begin in start[:2]]+[[0,shape[2]]]
        transform = np.eye(4)
        transform[:3,3] = start
        affine = source.affine@transform
        if (tuple(derived.shape) != (roi['width_xy'],roi['width_xy'],shape[2]) or
                not np.allclose(derived.affine,affine,atol=1e-6,rtol=0) or
                (source.dataobj.slope,source.dataobj.inter) != (1.,0.) or
                (derived.dataobj.slope,derived.dataobj.inter) != (1.,0.) or
                file_digest(row[kind]) != roi['derived_sha256'][row['case_id']][kind]):
            raise ValueError('技术ROI形状/索引平移/原值域或派生内容身份不同')
        provenance['original_paths'][kind] = str(original)
        provenance['original_headers'][kind] = dict(shape=list(shape),affine=source.affine.tolist())
        provenance['roi_xyz'] = bounds
    row['sha256'] = deepcopy(roi['derived_sha256'][row['case_id']])
    row['technical_source'] = provenance


def imagechd_inputs(manifest, cohort, fold, *, technical=None):
    if technical is None:
        source = load_manifest(manifest, 'imagechd', 'formal', allow_unassigned=True)
    else:
        from ...datasets.manifest import load_manifest_value
        source = read_json(manifest)
        original = {row['case_id']:row for row in source['cases']}
        if len(original) != len(source['cases']) or not set(technical['case_ids']) <= set(original):
            raise ValueError('技术病例不属于原冻结ImageCHD清单')
        data_root = Path(technical['data_root']).resolve(strict=True)
        view = deepcopy(source)
        view['cases'] = []
        for name in technical['case_ids']:
            row = deepcopy(original[name])
            for kind in ('image','label'):
                source_path = (data_root/row['preferred_files'][kind]).resolve(strict=True)
                if not source_path.is_relative_to(data_root) or not source_path.is_file():
                    raise ValueError('技术原件路径越界或不是文件')
                if 'roi' not in technical and not source.get('binding_required') and source_path != (Path(source['data_root'])/row[kind]).resolve(strict=True):
                    raise ValueError('技术输入与已绑定原件路径不同')
                row[kind] = str(source_path)
            if 'roi' in technical:
                bind_technical_roi(row,technical)
            view['cases'].append(row)
        view.update(data_root=str(data_root),binding_required=False)
        source = load_manifest_value(view,'imagechd','formal',allow_unassigned=True)
    source = apply_split(source, dict(fold=fold, split=dict(path=str(cohort), format='auto',
                         id_field='case_id', unit='case')),allow_subset=technical is not None)
    rows = source['cases']
    groups = {role: [row for row in rows if row['roles'] == [role]]
              for role in ('train', 'validation', 'test')}
    required_groups = groups.values() if technical is None else (groups['train'],groups['validation'])
    if not all(required_groups) or sum(map(len, groups.values())) != len(rows):
        raise ValueError('冻结实验需要互斥且非空的训练/验证/测试角色')
    if any(not row.get('image') or not row.get('label') for row in rows):
        raise ValueError('ImageCHD实验清单必须保留原CT/GT文件来源')
    if any(any(type(index) is not int or index < 8 for index in row.get('ignore_label_ids',[])) for row in rows):
        raise ValueError('冻结忽略标号不能与ImageCHD背景或七个目标混淆')
    return source, groups


def prepare(root, *, backend_root, model_dir, embedding_bank, python, output,
            manifest=None, cohort=None, fold=0, updates=1000, learning_rate=0.001,
            seed=20261204, ram_bytes=32*2**30, vram_bytes=20*2**30, cpu_threads=8,
            technical_cases=None,data_root=None,trainable='decoders', precision='fp32', tf32=True,
            cudnn_benchmark=True, inference_precision='author', accumulation_policy='auto',technical_roi=None,
            world_size=1):
    started = monotonic()
    root = Path(root).resolve(strict=True)
    course = root/'course/chd-segmentation'
    manifest = Path(manifest or course/'inputs/imagechd_manifest.json').resolve(strict=True)
    cohort = Path(cohort or course/'inputs/imagechd_splits.json').resolve(strict=True)
    backend_root, model_dir = Path(backend_root).resolve(strict=True), Path(model_dir).resolve(strict=True)
    bank, executable = Path(embedding_bank).resolve(strict=True), python_executable(python)
    if type(fold) is not int or fold < 0 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('fold或seed无效')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate必须为正')
    if any(type(value) is not int or value <= 0 for value in (ram_bytes, vram_bytes, cpu_threads)):
        raise ValueError('资源估计必须为明确正整数，不能以组件下界代替实测峰值')
    if precision not in ('fp32','bf16') or type(tf32) is not bool or type(cudnn_benchmark) is not bool:
        raise ValueError('精度或CUDA运算政策无效')
    if type(world_size) is not int or world_size not in (1,2):
        raise ValueError('world_size仅支持1或2，双卡须用独立实验目录')
    technical = None
    if technical_cases is not None:
        technical = dict(case_ids=list(technical_cases),data_root=str(Path(data_root).resolve(strict=True)),trainable=trainable)
        if technical_roi is not None:
            technical['roi'] = deepcopy(technical_roi)
        technical_spec(technical,updates)
    elif data_root is not None or trainable != 'decoders' or technical_roi is not None:
        raise ValueError('原件重定位和局部参数范围必须使用显式技术合同')
    source, groups = imagechd_inputs(manifest, cohort, fold,technical=technical)
    import nibabel as nib
    volumes = {role:sum(math.prod(nib.load(row['image']).shape) for row in rows) for role,rows in groups.items()}
    prediction_bounds = {role:7*(amount+max(2**20,amount//100)) for role,amount in volumes.items()}
    backend = inspect_backend(backend_root, model_dir, bank)
    assets = dict(plans=backend['model']['plans'], checkpoint=backend['model']['weights'], bank=backend['embedding_bank'])
    assets = {key: dict(path=value['path'], sha256=file_digest(value['path'])) for key, value in assets.items()}
    experiment = dict(protocol=PROTOCOL, source_sha256=dict(manifest=file_digest(manifest), cohort=file_digest(cohort)),
        updates=updates, max_attempts=updates, checkpoint_every=100, checkpoint_seconds=600,
        validate_every=200, sampling='seeded-known-case-query-permutation-v1',
        validation='full-volume-known-class-macro-dice-v1', early_stopping=None,
        recipe_status='project_finetune_not_author_training_reproduction',
        execution=dict(matmul_tf32=tf32,cudnn_tf32=tf32,cudnn_benchmark=cudnn_benchmark,
                       inference_precision=inference_precision,accumulation_policy=accumulation_policy))
    if technical is not None:
        experiment.update(technical=technical,checkpoint_every=1,validate_every=1)
    if world_size == 2:
        experiment.update(sampling='seeded-known-case-query-stream-ddp2-v1',
            distributed=dict(protocol='voxtell-ddp2-v1',world_size=2,local_batch=1,global_batch=2,
                gradient_reduction='mean-case-query-loss',rank_seed='seed-plus-rank',
                sampling='continuous-global-pair-stream'))
    experiment_spec(experiment)
    target = require_output(output, course, [source['data_root'], manifest, cohort, backend_root, model_dir])
    paths = [target/'voxtell_imagechd.yaml', target/'voxtell_imagechd_native.json']
    if any(path.exists() for path in paths):
        raise FileExistsError('实验配置已存在，保留已有内容')
    source_contract = contract_module(backend_root,'imagechd_contract').imagechd_source_contract()
    native = dict(api_version='hc06-native-v1', model_dir=str(model_dir), assets=assets, source_contract=source_contract,
        training=dict(device='cuda:0', trainable=trainable, precision=precision, learning_rate=learning_rate,
                      max_updates=updates, max_attempts=updates, time_limit_seconds=None))
    config = dict(model='voxtell', dataset='imagechd', manifest=str(manifest), cohort=str(cohort), fold=fold,
        backend_root=str(backend_root), python=str(executable), native_manifest=str(paths[1]), work_root=str(course),
        targets=[dict(class_id=i, prompt=text) for i, text in enumerate(PROMPTS, 1)],
        resources=dict(device='cuda', cpu_threads=cpu_threads, cpu_fraction=.95, ram_fraction=.95,
            memory_policy='shared_host_95', reserve_ram_bytes=0, vram_reserve_bytes=1024**3,
            vram_reserve_fraction=.1, memory_limit_bytes=ram_bytes, max_wait=None,
            host_max_wait=None, memory_wait_seconds=None, share=False),
        fixed_ram_bytes=ram_bytes//2, workspace_bytes=ram_bytes-ram_bytes//2,
        estimated_vram_bytes=vram_bytes, seed=seed, experiment=experiment)
    target.mkdir(parents=True, exist_ok=True)
    with paths[0].open('x', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    with paths[1].open('x', encoding='utf-8') as stream:
        json.dump(native, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return dict(status='configured', files=[str(path) for path in paths],
        counts={key:len(value) for key,value in groups.items()},
        split_unit='case',scope='technical' if technical is not None else 'formal',
        patient_level_verified=False, model_loaded=False, image_voxels_read=False,
        updates=0, resource_estimates_measured=False, training_execution_authorized=False,
        seconds=monotonic()-started, source_voxels_by_role=volumes,
        prediction_bytes_upper_estimate=prediction_bounds,
        normal_peak_disk_bytes_estimate=2*(prediction_bounds['validation']+prediction_bounds['test'])+
            prediction_bounds['validation']+12*2**30+512*2**20,
        disk_estimate_basis='binary uint8 NIfTI upper estimate; baseline+finetune val/test, one validation cache, latest/best/pending <=4GiB each; failures need separate diagnosis')


def check(config, *, action='inspect', names=None, role=None):
    specification = experiment_spec(config['experiment'])
    if config['dataset'] != 'imagechd':
        raise ValueError('正式原生实验当前仅定义ImageCHD')
    for kind, expected in specification['source_sha256'].items():
        if file_digest(config[kind]) != expected:
            raise ValueError('冻结实验来源摘要变化：'+kind)
    technical = specification.get('technical')
    source, groups = imagechd_inputs(config['manifest'], config['cohort'], config['fold'],technical=technical)
    native = read_json(config['native_manifest'])
    if set(native) != {'api_version','model_dir','assets','training','source_contract'}:
        raise ValueError('实验模型材料配置字段缺失或未知；逐例输入由冻结清单自动编译')
    if set(native['assets']) != {'plans', 'checkpoint', 'bank'}:
        raise ValueError('模型材料必须为plans/checkpoint/bank')
    required_training = {'device','trainable','precision','learning_rate','max_updates','max_attempts','time_limit_seconds'}
    if set(native['training']) != required_training:
        raise ValueError('正式训练字段缺失或未知')
    rate, limit = native['training']['learning_rate'], native['training']['time_limit_seconds']
    if type(rate) not in (int,float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('正式学习率必须为有限正数')
    if limit is not None and (type(limit) not in (int,float) or not math.isfinite(limit) or limit <= 0):
        raise ValueError('正式时限必须为正秒数或null')
    from .backend import training_spec
    contract_module(config['backend_root'],'imagechd_contract').validate_imagechd_source_contract(native['source_contract'])
    training_spec(config['backend_root'], native['training'])
    expected_trainable = technical['trainable'] if technical is not None else 'decoders'
    if (native['api_version'] != 'hc06-native-v1' or native['training']['trainable'] != expected_trainable or
            native['training']['precision'] not in ('fp32','bf16') or
            (config['resources']['device'] == 'cpu' and native['training']['precision'] != 'fp32') or
            native['training']['max_updates'] != specification['updates'] or
            native['training']['max_attempts'] != specification['max_attempts']):
        raise ValueError('微调参数范围、精度或更新数与显式科学/技术合同不同')
    expected_device = 'cuda:0' if config['resources']['device'] == 'cuda' else 'cpu'
    if native['training']['device'] != expected_device:
        raise ValueError('实验设备与公共准入不同')
    backend = inspect_backend(config['backend_root'], native['model_dir'], native['assets']['bank']['path'],
                              checkpoint_path=native['assets']['checkpoint']['path'])
    if action == 'evaluate':
        native_environment = dict(checked=False, cuda_runtime_precheck_executed=False,
            reason='cpu_metric_evaluation_without_model_execution', evaluation_device='cpu',
            model_loaded=False)
    else:
        from .backend import check_native_environment
        native_environment = check_native_environment(config, native['training'])
    if Path(native['assets']['plans']['path']).resolve() != (Path(native['model_dir'])/'plans.json').resolve():
        raise ValueError('实际模型目录的plans与合同不同')
    targets = target_spec('imagechd', [dict(class_id=item['class_id'],prompt=item['prompt']) for item in config['targets']])
    if [item['class_id'] for item in targets] != list(range(1,8)) or tuple(item['prompt'] for item in targets) != PROMPTS:
        raise ValueError('ImageCHD实验必须定义全部七类并保持作者query与标签顺序')
    rows = sorted(source['cases'], key=lambda row:row['case_id'])
    bound, cases = [], []
    for row in rows:
        known = [item['class_id'] not in row['unknown_classes'] for item in targets]
        identity = dict(patient=row['case_id'], patient_namespace='imagechd-frozen-case-id-not-patient-verified')
        bound.append(dict(row, **identity, dataset='imagechd', role=row['roles'][0], targets=targets,
            known=known, known_absent_classes=row.get('known_absent_classes', []),
            native_geometry_policy='imagechd_author_lps_hu', source_contract=native['source_contract'],
            geometry_source=dict(policy='imagechd_author_lps_hu', source_contract=native['source_contract'],
                                 output='original array index and original placeholder header; physical scanner position unverified'),
            intensity_source='reader-scaled original HU+1024; one -1024 correction before author crop/ZScore',
            label=row['label'] if action in ('train','evaluate') else None))
        cases.append(dict(case_id=row['case_id'], **identity, role=row['roles'][0],
            image=row['image'], label=row['label'], image_sha256=row['sha256']['image'], label_sha256=row['sha256']['label'],
            targets=[dict(label_id=item['class_id'], prompt=item['prompt'], known=flag,
                          supervision_source='frozen ImageCHD known/unknown class metadata') for item,flag in zip(targets,known)],
            annotation_coverage='whole_volume_for_known_targets', geometry_policy='imagechd_author_lps_hu',
            dataset='imagechd', spacing_xyz=row['spacing_xyz'],
            spacing_source=json.dumps(row['spacing_evidence'],sort_keys=True,ensure_ascii=False,separators=(',',':')),
            source_contract=native['source_contract'],ignore_label_ids=row.get('ignore_label_ids',[])))
        if 'technical_source' in row:
            cases[-1]['technical_source'] = deepcopy(row['technical_source'])
            bound[-1]['geometry_source'].update(input_extent='source_array_roi',
                output='derived ROI input grid; source array offsets recorded in technical_source; no full source volume restoration')
    if names is not None:
        if not names or len(set(names)) != len(names) or not set(names) <= {case['case_id'] for case in cases}:
            raise ValueError('实验病例选择不属于冻结清单')
        if action == 'train':
            raise ValueError('正式训练不得裁减冻结训练成员；容量确认使用stop_after绝对更新数')
        bound = [case for case in bound if case['case_id'] in names]
    validation_cases = [case for case in bound if case['role'] == 'validation']
    if role is not None and (action not in ('predict','evaluate') or role not in ('validation','test')):
        raise ValueError('完整预测/评价角色必须是validation或test')
    selected_role = 'train' if action == 'train' else role or 'test'
    if action in ('train', 'predict', 'evaluate'):
        bound = [case for case in bound if case['role'] == selected_role]
        if not bound:
            raise ValueError('当前所选阶段没有冻结成员')
    native = deepcopy(native)
    native['cases'] = cases
    scientific = dict(protocol=PROTOCOL, source_sha256=specification['source_sha256'], fold=config['fold'],
        targets=targets, recipe=specification, training=native['training'], seed=config['seed'],
        assets=native['assets'], source_contract=native['source_contract'], backend=backend['api_files'],
        split_unit='case', patient_level_verified=False)
    return dict(config=config, native=native, backend=backend, cases=bound, all_cases=cases, validation_cases=validation_cases,
        contract=digest(scientific), data_root=source['data_root'], data_roots=[source['data_root']]+(
            [technical['roi']['source_data_root']] if technical is not None and 'roi' in technical else []),
        counts={key:len(value) for key,value in groups.items()}, identity=digest(scientific),
        model_loaded=False, image_voxels_read=False, runtime_verified=False, native_environment=native_environment)
