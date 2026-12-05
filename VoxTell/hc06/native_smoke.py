import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from hc06.supervision_contract import ANNOTATED_VOXELS, validate_annotation_coverage
from hc06.geometry_contract import SHARED_INDEX_EXCEL, STRICT_AFFINE, validate_geometry_contract
from hc06.execution_contract import validate_training_device, validate_training_scope

# 2026-12-02；模型未提供；先心代码助手5；默认仅元数据审计，--execute才进入真实训练。
# 2026-12-03；模型未提供；先心代码助手5；共同校验局部监督合同并记录实际分母。
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(manifest):
    if manifest['api_version'] != 'hc06-native-v1':
        raise ValueError('输入API版本不匹配')
    cases = manifest['cases']
    if any(not case['case_id'] or not case['patient_id'] for case in cases):
        raise ValueError('病例和患者研究键不得为空')
    if not 1 <= len(cases) <= 2 or len({case['patient_id'] for case in cases}) != len(cases):
        raise ValueError('短流程仅允许1–2位不同患者')
    if any(case['patient_id'] in manifest['excluded_patient_ids'] for case in cases):
        raise ValueError('训练病例与已观察患者排除集相交')
    if not manifest['split_contract_reference'] or not manifest['authorization_reference']:
        raise ValueError('必须提供冻结划分和本批实际运行许可的来源')
    for case in cases:
        if case['role'] != 'train':
            raise ValueError('短流程病例必须为经核训练角色')
        policy = case.get('geometry_policy', STRICT_AFFINE)
        validate_geometry_contract(
            geometry_policy=policy, dataset=case.get('dataset'),
            spacing_xyz=case.get('spacing_xyz'), spacing_source=case.get('spacing_source'))
        expected_grid = SHARED_INDEX_EXCEL if policy == SHARED_INDEX_EXCEL else 'verified'
        if case['image_label_grid'] != expected_grid:
            raise ValueError('输入空间声明与显式几何政策不同')
        if not case['geometry_source'] or not case['intensity_source']:
            raise ValueError('需保留几何与强度来源，未知HU应明确记录unknown')
        if case['input_values'] != 'raw_reader_values':
            raise ValueError('只接受原读取值，不将既有标准化载荷二次归一化')
        if not case['targets'] or not any(target['known'] for target in case['targets']):
            raise ValueError('病例没有来源明确的已知目标')
        for target in case['targets']:
            if type(target['known']) is not bool or not target['supervision_source']:
                raise ValueError('逐目标known和监督来源必须明确')
            if not isinstance(target['label_id'], int) or target['label_id'] <= 0:
                raise ValueError('目标须绑定明确的前景label_id')
        if case['annotation_coverage'] == ANNOTATED_VOXELS and len(case['targets']) != 1:
            raise ValueError('局部诊断仅接受batch1单query，不混入其他目标')
        selected = [target for target in case['targets'] if target['known']]
        validate_annotation_coverage(
            [target['label_id'] for target in selected], [True] * len(selected),
            annotation_coverage=case['annotation_coverage'], annotated_voxels=case.get('annotated_voxels'))
        for name in ('image', 'label'):
            if sha256(case[name]) != case[name + '_sha256']:
                raise ValueError(f'{name}文件SHA256不匹配')
    for name in ('plans', 'checkpoint', 'bank'):
        asset = manifest['assets'][name]
        if sha256(asset['path']) != asset['sha256']:
            raise ValueError(f'{name}模型配套SHA256不匹配')
    if Path(manifest['assets']['plans']['path']).resolve() != (Path(manifest['model_dir']) / 'plans.json').resolve():
        raise ValueError('受核plans必须与实际模型目录中的plans为同一文件')
    config = manifest['training']
    if type(config['max_attempts']) is not int or not len(cases) <= config['max_attempts'] <= 2:
        raise ValueError('尝试次数须覆盖实际病例，累计最多2次')
    if type(config['max_updates']) is not int or not 1 <= config['max_updates'] <= config['max_attempts']:
        raise ValueError('成功更新累计最多2次且不超过尝试数')
    if config['max_updates'] < len(cases):
        raise ValueError('目标更新数不可小于病例数，以保证两例均有真实训练尝试')
    if not 0 < config['time_limit_seconds'] <= 1200:
        raise ValueError('本短流程时间上限最多1200秒')
    validate_training_scope(config['trainable'])
    validate_training_device(config['device'], config['precision'])
    if Path(manifest['report_path']).exists():
        raise FileExistsError('正式检查记录已存在，不覆盖')
    return dict(cases=len(cases), patients=len(cases), model_loads=0,
                image_voxel_reads=0, updates=0, status='metadata audit only')


def execute(manifest):
    import psutil
    import torch
    from hc06.native import load_native_model, load_prompt_embeddings
    from hc06.native_io import prepare_native_patch
    from hc06.native_training import NativeTrainingSession

    config = manifest['training']
    started = perf_counter()
    device = torch.device(config['device'])

    def budget():
        memory = psutil.virtual_memory()
        if memory.available < memory.total * 0.05:
            raise MemoryError('整机空闲RAM低于用户允许的5%下限')
        if perf_counter() - started > config['time_limit_seconds']:
            raise TimeoutError('本批短流程到达时间上限')
        return memory

    # GPU资源及中间产物仍需本批实际许可，manifest中的来源不能替代人类许可。
    budget()
    report = Path(manifest['report_path'])
    with report.open('x', encoding='utf-8') as handle:
        def emit(item):
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')
            handle.flush()

        emit(dict(event='start', api_version=manifest['api_version'],
                  authorization_reference=manifest['authorization_reference'],
                  precision=config['precision'], trainable=config['trainable'],
                  manifest=manifest, metadata_model='模型未提供', identity='先心代码助手5',
                  date=datetime.now(timezone(timedelta(hours=8))).isoformat()))
        load_started = perf_counter()
        model = load_native_model(manifest['model_dir'], device=device,
                                  trainable=config['trainable'],
                                  checkpoint_path=manifest['assets']['checkpoint']['path'])
        emit(dict(event='model_loaded', seconds=perf_counter() - load_started,
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        session = NativeTrainingSession(
            model, learning_rate=config['learning_rate'], precision=config['precision'],
            max_updates=config['max_updates'], max_attempts=config['max_attempts'])
        sampled = set()
        try:
            for index in range(config['max_attempts']):
                if session.updates == config['max_updates']:
                    break
                budget()
                case = manifest['cases'][index % len(manifest['cases'])]
                selected = [target for target in case['targets'] if target['known']]
                data_started = perf_counter()
                batch, geometry = prepare_native_patch(
                    case['image'], case['label'],
                    label_ids=[target['label_id'] for target in selected],
                    known=[True] * len(selected), annotation_coverage=case['annotation_coverage'],
                    crop_start=case.get('crop_start'), annotated_voxels=case.get('annotated_voxels'),
                    geometry_policy=case.get('geometry_policy', STRICT_AFFINE), dataset=case.get('dataset'),
                    spacing_xyz=case.get('spacing_xyz'), spacing_source=case.get('spacing_source'))
                batch = {name: value.to(device) for name, value in batch.items()}
                embeddings = load_prompt_embeddings(
                    manifest['assets']['bank']['path'], [target['prompt'] for target in selected], device=device)
                emit(dict(event='batch_ready', case_id=case['case_id'],
                          prompts=[target['prompt'] for target in selected],
                          data_seconds=perf_counter() - data_started,
                          crop_bbox=geometry['crop_bbox'], patch_start=geometry['patch_start'],
                          patch_shape=geometry['patch_shape'],
                          target_voxels=batch['targets'].sum(dim=(2, 3, 4)).tolist(),
                          annotation_coverage=geometry['annotation_coverage'],
                          supervision=geometry['supervision'],
                          geometry_policy=geometry['geometry_policy'], source_geometry=geometry['source_geometry'],
                          known_absent_not_inferred_from_empty_patch=True))
                sampled.add(case['case_id'])
                result = session.step(text_embeddings=embeddings, **batch)
                emit(dict(event='step', case_id=case['case_id'], **result))
                del batch, embeddings
                budget()
            complete = (session.updates == config['max_updates'] and
                        sampled == {case['case_id'] for case in manifest['cases']})
            memory = psutil.virtual_memory()
            emit(dict(event='completed', success=complete, attempts=session.attempts,
                      updates=session.updates, sampled_cases=sorted(sampled),
                      seconds=perf_counter() - started, ram_available_bytes=memory.available,
                      rss_bytes=psutil.Process().memory_info().rss,
                      ram_peak='not measured', driver_vram_peak='not measured',
                      validation_cases=0, prediction_files=0, checkpoint_files=0))
            if not complete:
                raise RuntimeError('短流程未完成所有获准病例及目标更新，不补额外更新')
        finally:
            session.close()


def main():
    parser = argparse.ArgumentParser(description='原生VoxTell 1–2病例/最多2更新短流程；默认零模型元数据核对')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='实际本批许可后执行；需要CUDA、真实CT/标签')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    print(json.dumps(audit_manifest(manifest), ensure_ascii=False))
    if args.worker:
        execute(manifest)
    elif args.execute:
        environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           PYTHONDONTWRITEBYTECODE='1', nnUNet_compile='false', CUDA_CACHE_DISABLE='1')
        subprocess.run(
            [sys.executable, '-B', '-m', 'hc06.native_smoke', '--manifest',
             str(args.manifest.resolve()), '--worker'],
            check=True, timeout=manifest['training']['time_limit_seconds'], env=environment)


if __name__ == '__main__':
    main()
