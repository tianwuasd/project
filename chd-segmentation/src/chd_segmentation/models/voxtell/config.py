# 2026-12-02，模型未提供，代码助手3：复用CHT清单/划分并绑定N4原生输入合同。
from pathlib import Path

import yaml

from ...artifacts.store import digest, read_json
from ...config import DEFAULTS, _merge, validate_resources
from ...datasets.splits import apply_split
from .backend import annotation_spec, geometry_spec, inspect_backend, training_spec, python_executable
from .binding import bind_source_view
from .targets import bind_case, geometry_arguments, target_spec
from .patients import patient_contract, project_case


def load_config(path):
    path = Path(path).resolve(strict=True)
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    config = config_value(raw)
    for key in ('manifest', 'cohort', 'backend_root', 'native_manifest', 'work_root'):
        config[key] = str((path.parent/str(config[key])).resolve(strict=True))
    config['python'] = str(python_executable(config['python'],base=path.parent))
    return config


def config_value(raw):
    required = {'model', 'dataset', 'manifest', 'cohort', 'fold', 'backend_root', 'python',
                'native_manifest', 'work_root', 'targets', 'resources', 'fixed_ram_bytes',
                'workspace_bytes', 'estimated_vram_bytes', 'seed'}
    if not isinstance(raw, dict) or set(raw) not in (required, required | {'experiment'}) or raw['model'] != 'voxtell':
        raise ValueError('VoxTell配置字段缺失、未知或模型名称不同')
    config = dict(raw)
    if type(config['fold']) is not int or config['fold'] < 0:
        raise ValueError('fold必须为非负整数')
    if type(config['seed']) is not int or not 0 <= config['seed'] < 2**32:
        raise ValueError('seed必须为32位非负整数')
    for key in ('fixed_ram_bytes', 'workspace_bytes'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(key+'必须为本批明确的正整数字节数')
    config['targets'] = target_spec(config['dataset'], config['targets'])
    resources = _merge(DEFAULTS['resources'], config['resources'])
    device = raw['resources'].get('device', 'cuda')
    world = raw.get('experiment',{}).get('distributed',{}).get('world_size',1)
    resources.update(device=device, gpu_count=world, min_gpus=world, cpu_processes=world,
                     workers=0, batch_layout=[1]*world)
    if world == 2 and device != 'cuda':
        raise ValueError('正式ddp2要求两个实际CUDA设备；CPU组件不作为正式训练入口')
    if world == 2 and resources['cpu_threads'] < 2:
        raise ValueError('双rank至少需要两个实际CPU线程额度')
    vram = config['estimated_vram_bytes']
    if type(vram) is not int or vram < 0 or (device == 'cuda' and vram == 0) or (device == 'cpu' and vram != 0):
        raise ValueError('显存工作集在CUDA时须为正整数，在CPU时须明确为0')
    validate_resources(resources, world)
    config['resources'] = resources
    config['identity'] = digest(raw)
    if 'experiment' in config:
        from .experiment import experiment_spec
        experiment_spec(config['experiment'])
    return config


def check(config, *, action='inspect', names=None, role=None):
    if 'experiment' in config:
        from .experiment import check as check_experiment
        return check_experiment(config, action=action, names=names, role=role)
    if role is not None:
        raise ValueError('显式完整队列角色仅用于ImageCHD实验协议')
    from ...datasets.manifest import load_manifest_value

    native = read_json(config['native_manifest'])
    training_spec(config['backend_root'], native['training'])
    device = config['resources']['device']
    if native['training']['device'] != ('cuda:0' if device == 'cuda' else 'cpu'):
        raise ValueError('原生执行设备与公共资源设备不同')
    if device == 'cpu' and native['training']['precision'] != 'fp32':
        raise ValueError('CPU路径要求显式FP32模型参数与输入')
    if native['api_version'] != 'hc06-native-v1':
        raise ValueError('原生输入API版本不同')
    if set(native['assets']) != {'plans', 'checkpoint', 'bank'}:
        raise ValueError('原生模型材料必须明确为plans/checkpoint/bank')
    for path in (native['model_dir'], *(asset['path'] for asset in native['assets'].values())):
        if not Path(path).is_absolute():
            raise ValueError('原生模型材料须使用明确绝对路径')
    backend = inspect_backend(config['backend_root'], native['model_dir'], native['assets']['bank']['path'],
                              checkpoint_path=native['assets']['checkpoint']['path'])
    if Path(native['assets']['plans']['path']).resolve() != (Path(native['model_dir'])/'plans.json').resolve():
        raise ValueError('模型配套plans与实际模型目录不同')
    cases = native['cases']
    if not 1 <= len(cases) <= 2 or len({case['case_id'] for case in cases}) != len(cases):
        raise ValueError('当前适配仅接受本批1至2个显式真实病例')
    if names is not None and (not names or len(set(names)) != len(names) or not set(names) <= {c['case_id'] for c in cases}):
        raise ValueError('所选病例不属于本批原生输入合同')
    patient_policy = patient_contract(native, config['dataset'])
    frozen_manifest = native['patient_contract']['source_references']['manifest']['path']
    if Path(config['manifest']).resolve(strict=True) != Path(frozen_manifest).resolve(strict=True):
        raise ValueError('实际绑定清单必须是患者合同核定的原位manifest')
    source = yaml.safe_load(Path(config['manifest']).read_text(encoding='utf-8'))
    view, data_roots = bind_source_view(source, native, with_label=action == 'train')
    manifest = load_manifest_value(view, config['dataset'], source['scope'], allow_unassigned=True)
    manifest = apply_split(manifest, dict(fold=config['fold'], split=dict(path=config['cohort'],
                           format='auto', id_field='case_id', unit='auto')), allow_subset=True)
    rows = {row['case_id']: row for row in manifest['cases']}
    excluded = native['excluded_patient_ids']
    bound = []
    requested = {item['class_id']: item for item in config['targets']}
    for case in cases:
        row = project_case(rows[case['case_id']], patient_policy)
        if not Path(case['image']).is_absolute() or action == 'train' and not Path(case['label']).is_absolute():
            raise ValueError('原生病例输入必须为绝对路径')
        if action == 'train' and case['role'] != 'train':
            raise ValueError('训练不能消费验证或测试病例')
        binding = bind_case(row, config['dataset'], [dict(class_id=x['class_id'], prompt=x['prompt'])
                            for x in config['targets']], role=case['role'],
                            excluded_patients=excluded if action == 'train' else [], with_label=action == 'train')
        if case['patient_id'] != binding['patient']:
            raise ValueError('原生输入患者与CHT冻结患者身份不同')
        if Path(case['image']).resolve(strict=True) != Path(binding['image']).resolve(strict=True):
            raise ValueError('原生CT来源与CHT清单不同，派生影像需先登记来源合同')
        if case['image_sha256'] != row['sha256']['image']:
            raise ValueError('原生CT声明摘要与冻结病例原件不同')
        if action == 'train' and Path(case['label']).resolve(strict=True) != Path(binding['label']).resolve(strict=True):
            raise ValueError('原生标签来源与CHT清单不同')
        if action == 'train' and case['label_sha256'] != row['sha256']['label']:
            raise ValueError('原生标签声明摘要与冻结病例原件不同')
        if case['input_values'] != 'raw_reader_values' or not case['geometry_source'] or not case['intensity_source']:
            raise ValueError('必须声明原读取值以及实际几何/强度来源')
        coverage = None
        if action == 'train':
            arguments = geometry_arguments(case, binding)
            geometry_spec(config['backend_root'], arguments)
            case.update(arguments)
            coverage = annotation_spec(config['backend_root'], case)
            if coverage is not None and (config['dataset'] != 'chd1282' or native['training']['precision'] != 'fp32'):
                raise ValueError('当前AO5/LA3局部C1仅定义CHD1282的FP32有限诊断')
            if binding['ignore_label_ids'] and (coverage is None or
                    set(binding['ignore_label_ids']) & {5, 3}):
                raise ValueError('标注忽略区域与本次有效监督合同冲突')
        known = dict(zip(requested, binding['known']))
        if not case['targets'] or len({target['label_id'] for target in case['targets']}) != len(case['targets']):
            raise ValueError('原生病例的目标类别为空或重复')
        for target in case['targets']:
            if type(target['label_id']) is not int:
                raise ValueError('原生目标编号必须为整数')
            item = requested[target['label_id']]
            if target['prompt'].lower() != item['prompt'] or type(target['known']) is not bool:
                raise ValueError('原生文字目标与CHT类别或已知性类型不同')
            if target['known'] and not known[target['label_id']] and coverage is None:
                raise ValueError('未知标注不能改为已知监督')
        bound.append(dict(binding, label=binding['label'] if action == 'train' else None,
                          geometry_source=case['geometry_source'], intensity_source=case['intensity_source'],
                          patient_contract=native['patient_contract']))
    if len({item['patient'] for item in bound}) != len(bound):
        raise ValueError('短流程须为1至2名不同患者，不能以同源扫描充数')
    if names is not None:
        selected = set(names)
        bound = [case for case in bound if case['case_id'] in selected]
    return dict(config=config, native=native, backend=backend, cases=bound,
                data_root=manifest['data_root'], data_roots=data_roots,
                identity=digest(dict(config=config['identity'], native=native, cases=bound, backend=backend['api_files'])),
                model_loaded=False, image_voxels_read=False, runtime_verified=False)
