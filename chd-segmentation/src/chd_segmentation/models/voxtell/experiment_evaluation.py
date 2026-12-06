# 2026-12-04，模型未提供，代码助手3：冻结test的独立二值目标评价，预测过程不读取GT。
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import nibabel as nib
import numpy as np

from ...artifacts.store import digest, file_digest, operation_lock, read_json, require_output, write_json
from ...preprocessing.validation import SourceReader
from .config import check, load_config
from .experiment import PROTOCOL


def verify_file(path, expected, verified, boundary):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    stamp = (stat.st_size,stat.st_mtime_ns,expected)
    if str(path) in verified:
        if verified[str(path)] != stamp:
            raise ValueError('已核验文件在评价期间发生变化')
    else:
        if file_digest(path,boundary=boundary) != expected:
            raise ValueError('评价文件与冻结内容摘要不同')
        verified[str(path)] = stamp


def case_counts(case, receipt, directory, *, max_bytes, boundary, verified_files=None):
    boundary()
    reader = SourceReader(dict(technical=dict(roi_xyz=None)), 0)
    image, reference, _, _ = reader.read_metadata(case)
    if int(np.prod(image.shape))*40 > max_bytes:
        raise MemoryError('完整体积二值评价工作集超过明确容量，不截取评价区域')
    verified = {} if verified_files is None else verified_files
    verify_file(case['label'],case['sha256']['label'],verified,boundary)
    truth = np.asanyarray(reference.dataobj)
    valid = ~np.isin(truth,case.get('ignore_label_ids',[]))
    if (not np.isfinite(truth).all() or not np.equal(truth, np.rint(truth)).all() or
            not (((truth >= 0) & (truth <= 7)) | ~valid).all()):
        raise ValueError('ImageCHD标签须为有限0至7整数或冻结忽略标号')
    counts = {}
    for item in receipt['targets']:
        boundary()
        class_id = item['class_id']
        if class_id in case['unknown_classes']:
            continue
        path = (Path(directory)/item['file']).resolve(strict=True)
        if path.parent != Path(directory).resolve():
            raise ValueError('二值预测文件越界')
        verify_file(path,item['sha256'],verified,boundary)
        predicted_image = nib.load(path)
        if predicted_image.shape != image.shape or not np.allclose(predicted_image.affine, image.affine, atol=1e-6, rtol=0):
            raise ValueError('二值掩膜与原CT评价网格不同')
        predicted = np.asanyarray(predicted_image.dataobj)
        if not ((predicted == 0) | (predicted == 1)).all():
            raise ValueError('独立目标预测必须为二值')
        positive = (truth == class_id) & valid
        reference_count = int(np.count_nonzero(positive))
        predicted_count = int(np.count_nonzero((predicted == 1) & valid))
        overlap = int(np.count_nonzero(positive & (predicted == 1)))
        counts[str(class_id)] = dict(known=True, reference_absent=reference_count == 0,
            valid_voxels=int(np.count_nonzero(valid)), ignored_voxels=int(valid.size-np.count_nonzero(valid)),
            reference_voxels=reference_count, predicted_voxels=predicted_count,
            intersection=overlap, dice=2*overlap/(reference_count+predicted_count) if reference_count+predicted_count else None)
        del predicted, positive, predicted_image
    return counts


def aggregate(results):
    classes = {}
    for index in range(1,8):
        values = [item['classes'][str(index)]['dice'] for item in results
                  if str(index) in item['classes'] and item['classes'][str(index)]['dice'] is not None]
        classes[str(index)] = dict(cases=len(values), mean_dice=float(np.mean(values)) if values else None)
    valid = [item['mean_dice'] for item in classes.values() if item['mean_dice'] is not None]
    return classes, float(np.mean(valid)) if valid else None


def prediction_records(checked, directory, role, *, assets=None, expected_identity=None):
    summary = read_json(directory/'summary.json')
    if (summary['action'] != 'predict' or summary['native_model_loaded'] is not True or
            summary['experiment_contract'] != checked['contract'] or
            expected_identity is not None and summary['identity'] != expected_identity or
            len(summary['cases']) != len(checked['cases']) or
            {case['case_id'] for case in summary['cases']} != {case['case_id'] for case in checked['cases']}):
        raise ValueError('预测汇总与当前实验角色的全部病例不同')
    records, model_identity = [], None
    for case in checked['cases']:
        receipt = read_json(directory/case['case_id']/'prediction.json')
        if receipt['identity'] != digest({key:value for key,value in receipt.items() if key != 'identity'}):
            raise ValueError('预测冻结记录内容摘要不同')
        if (receipt['input_sha256'] != case['sha256']['image'] or receipt['case_id'] != case['case_id'] or
                receipt['source_role'] != role or receipt['patient_level_verified'] is not False or
                receipt['query_coverage']['complete_class_set'] is not True or
                [item['class_id'] for item in receipt['targets']] != list(range(1,8)) or
                [item['prompt'] for item in receipt['targets']] != [item['prompt'] for item in case['targets']] or
                receipt['recipe'].get('cht_identity') != summary['identity'] or
                receipt['recipe'].get('experiment_contract') != checked['contract']):
            raise ValueError('预测记录与完整七类输入、query或冻结角色不同')
        current = receipt['model_identity']
        if (current.get('backend') != checked['backend']['api_files'] or
                any(current.get('assets',{}).get(key) != checked['native']['assets'][key] for key in ('plans','bank')) or
                assets is not None and current.get('assets') != assets):
            raise ValueError('预测模型材料或后端与当前实验不同')
        if model_identity is not None and current != model_identity:
            raise ValueError('同一预测队列包含不同模型')
        model_identity = current
        records.append((case,receipt))
    return records, model_identity


def verify_predictions(config_path, prediction_dir, *, role='test', names=None, checkpoint=None):
    config = load_config(config_path)
    if 'experiment' not in config:
        raise ValueError('预测复用核对要求显式ImageCHD实验')
    checked = check(config,action='predict',role=role,names=names)
    assets = deepcopy(checked['native']['assets'])
    identity = checked['identity']
    if checkpoint is not None:
        from .experiment import checkpoint_pointer
        selected = checkpoint_pointer(checkpoint,checked['contract'],kind='best')
        verify_file(selected['path'],selected['sha256'],{},None)
        assets['checkpoint'] = dict(path=selected['path'],sha256=selected['sha256'])
        identity = digest([identity,assets['checkpoint']])
    directory = Path(prediction_dir).resolve(strict=True)
    records, _ = prediction_records(checked,directory,role,assets=assets,expected_identity=identity)
    reader = SourceReader(dict(technical=dict(roi_xyz=None)),0)
    verified = {}
    for case,receipt in records:
        verify_file(case['image'],case['sha256']['image'],verified,None)
        image, _, _, _ = reader.read_metadata(dict(case,label=None))
        if list(image.shape) != receipt['input_shape'] or not np.allclose(image.affine,receipt['input_affine'],atol=1e-6,rtol=0):
            raise ValueError('复用预测与原CT网格不同')
        for item in receipt['targets']:
            mask = (directory/case['case_id']/item['file']).resolve(strict=True)
            if mask.parent != (directory/case['case_id']).resolve():
                raise ValueError('复用掩膜路径越界')
            verify_file(mask,item['sha256'],verified,None)
    return dict(verified=True,experiment_contract=checked['contract'],cases=len(records),
                model_loaded=False,image_voxels_read=False,reused_prediction=True)


def evaluate(config_path, prediction_dir, output, *, role='test', names=None):
    from ...acceleration import ResourceDemand, ResourceSession, RuntimeRequest
    from ...acceleration.legacy import SessionGuard

    started = monotonic()
    config = load_config(config_path)
    if 'experiment' not in config:
        raise ValueError('独立七类二值评价需要显式ImageCHD实验配置')
    checked = check(config, action='evaluate', role=role, names=names)
    directory = Path(prediction_dir).resolve(strict=True)
    target = require_output(output, config['work_root'],
        [directory, checked['data_root'], config['manifest'], config['cohort'], config['backend_root']])
    if target.suffix != '.json':
        raise ValueError('评价输出必须为独立JSON文件')
    reader = SourceReader(dict(technical=dict(roi_xyz=None)), 0)
    records, model_identity = prediction_records(checked,directory,role)
    voxels = 0
    for case,receipt in records:
        image, label, _, _ = reader.read_metadata(case)
        if list(image.shape) != receipt['input_shape'] or not np.allclose(image.affine, receipt['input_affine'], atol=1e-6, rtol=0):
            raise ValueError('预测与评价原CT网格不同')
        voxels = max(voxels, int(np.prod(image.shape)))
    identity = digest(dict(contract=checked['contract'],
        receipts=[item['identity'] for _,item in records], metric='independent-binary-known-dice-v1'))
    resources = deepcopy(config['resources'])
    resources.update(device='cpu', gpu_count=0, min_gpus=0, batch_layout=[1], workers=0, cpu_processes=1)
    workers = min(len(records),resources['cpu_threads'],max(1,config['workspace_bytes']//(voxels*40)))
    demand = ResourceDemand(fixed_bytes=256*2**20, workspace_bytes=voxels*40*workers,
        cpu_slots=resources['cpu_threads'], gpu_count=0, local_batches=[1])
    request = RuntimeRequest(str(target), 'voxtell_evaluate', Path(config['work_root'])/'resources',
                             target.parent, resources, demand)
    with operation_lock(target.parent), ResourceSession(request) as session:
        with SessionGuard(session.handle) as guard:
            verified = {}
            for case, receipt in records:
                verify_file(case['image'],case['sha256']['image'],verified,guard.checkpoint)
                verify_file(case['label'],case['sha256']['label'],verified,guard.checkpoint)
                for item in receipt['targets']:
                    mask = (directory/case['case_id']/item['file']).resolve(strict=True)
                    if mask.parent != (directory/case['case_id']).resolve():
                        raise ValueError('二值预测文件越界')
                    verify_file(mask,item['sha256'],verified,guard.checkpoint)
            if target.exists():
                previous = read_json(target)
                if previous['identity'] != identity:
                    raise FileExistsError('已有评价对应不同输入，保留原文件')
                return dict(previous, reused=True)
            def evaluate_case(record):
                case,receipt = record
                mark = monotonic()
                image, reference, _, _ = reader.read_metadata(case)
                with guard.admit(int(np.prod(image.shape))*40, label='voxtell_independent_binary_dice') as ticket:
                    if ticket is None:
                        raise InterruptedError('评价资源已取消')
                    counts = case_counts(case, receipt, directory/case['case_id'],
                                        max_bytes=session.capacity, boundary=guard.checkpoint,verified_files=verified)
                return dict(case_id=case['case_id'], classes=counts,
                    skipped_unknown_classes=case['unknown_classes'], seconds=monotonic()-mark)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(evaluate_case,records))
            aggregates, macro = aggregate(results)
            technical = 'technical' in config['experiment']
            result = dict(protocol=PROTOCOL, identity=identity, cases=results, aggregate=aggregates,
                seconds=monotonic()-started, reused=False, split_unit='case', patient_level_verified=False,
                model_identity=model_identity, metric='independent-binary-known-dice-v1',
                empty_both='null_excluded_from_mean', label_access='independent_evaluation_only',
                physical_registration_verified=False,
                scope=('technical_roi_' if technical and 'roi' in config['experiment']['technical'] else
                       'technical_' if technical else 'frozen_')+('full_' if names is None else 'subset_')+role,
                input_extent='source_array_roi' if technical and 'roi' in config['experiment']['technical'] else 'source_full_volume',
                technical=technical, cohort_scope='selected_technical_cases' if technical else 'formal_frozen_cohort',
                role_selection='full' if names is None else 'subset', source_role=role, macro_mean_dice=macro)
            write_json(target, result)
            return result
