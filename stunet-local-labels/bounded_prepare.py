import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
from time import perf_counter

from predict import DOMAIN, RUN_SHA256, ResourceStats, digest, install_source, read_json
from prepare_inputs import sha256


# 2026-12-17｜STUNet本机工程代码助手：原生产ResourceSession、分块插值及离线文件合同。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vendor', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append', required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--ram-bytes', type=int, required=True)
    parser.add_argument('--block-bytes', type=int, default=64 * 1024 ** 2)
    parser.add_argument('--compare-whole', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    began = perf_counter()
    if (args.threads < 1 or args.ram_bytes < 2 * 1024 ** 3 or args.block_bytes < 1024 ** 2 or
            len(set(args.case)) != len(args.case)):
        raise ValueError('预处理资源或病例参数无效')
    if args.compare_whole and not set(args.case) <= {'ct_1002', 'ct_1081'}:
        raise ValueError('整例数值比较仅允许原两例，不能自动扩大到大体积病例')
    source_record = install_source(args.vendor)
    if sha256(args.assets / 'run.json') != RUN_SHA256:
        raise ValueError('原训练记录摘要不同')
    run = read_json(args.assets / 'run.json')
    inputs = read_json(args.inputs)
    if inputs['reader_domain'] != DOMAIN or inputs['applied_intensity_offset'] != 0:
        raise ValueError('输入强度合同不同')
    by_id = {row['case_id']: row for row in inputs['cases']}
    if not set(args.case) <= by_id.keys():
        raise ValueError('输入合同缺少本次病例')
    work, data = args.work.resolve(), args.data.resolve()
    if work == data or work.is_relative_to(data) or data.is_relative_to(work):
        raise ValueError('course工作目录与data缓存目录必须独立')
    if not args.output.resolve().is_relative_to(work) or not args.report.resolve().is_relative_to(work):
        raise ValueError('准备描述和比较报告必须位于本次工作目录')
    if args.report.exists():
        raise FileExistsError('本次报告已存在，拒绝覆盖')
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.artifacts.store import operation_lock, write_json
    from chd_segmentation.config import config_source, load_config_value
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.stunet.preprocess import StunetTransform
    from chd_segmentation.preprocessing.offline import preprocess
    from chd_segmentation.preprocessing.offline_store import storage_lease
    from chd_segmentation.training.host import host_capacity

    torch.set_num_threads(args.threads)
    statistics = ResourceStats(psutil)
    work.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.case:
        row = by_id[name]
        image = Path(row['image']).resolve(strict=True)
        if sha256(image) != row['image_sha256']:
            raise ValueError('本次原CT与输入合同内容不同：' + name)
        for target in (work, data):
            if image.is_relative_to(target) or target == image:
                raise ValueError('原件不能位于本次可写工作区')
        rows.append(dict(case_id=name, image=str(image), label=None, roles=['predict'],
                         spacing_xyz=row['spacing_xyz'], geometry_policy=row['geometry_policy'],
                         unknown_classes=[], sha256=dict(image=row['image_sha256'])))
    prepared = dict(schema=1, scope='formal', dataset='chd1282', input_dataset='ImageCHD', fold=0,
        plan=deepcopy(run['prepared']['plan']), dataset_json=deepcopy(run['prepared']['dataset_json']),
        technical=dict(roi_xyz=None, allow_role_overlap=False),
        manifest=dict(dataset='imagechd', input_dataset='ImageCHD', data_root=str(Path(rows[0]['image']).parent),
                      split_source=dict(unit='case', source='explicit_local_inference_only'), cases=rows),
        model_source=dict(run_sha256=RUN_SHA256, identity=run['identity']),
        input_contract_sha256=sha256(args.inputs))
    prepared['identity'] = digest(prepared)
    source_path, config_path = work / 'source.json', work / 'config.json'
    content = config_source(run['config'])
    content.update(work_root=str(work), run_dir=str(work / 'run'), manifest=str(source_path),
                   pretrained=str(args.assets / 'state-000050000-e1a9163f.pt'), plan=str(source_path),
                   result_root=str(work / 'unused-results'), split=dict(path=None, format='auto', id_field='case_id', unit='auto'))
    facts = host_capacity()
    content['resources'].update(device='cpu', gpu_count=1, gpu_ids=None, min_gpus=None, batch_layout=None,
        workers=1, max_workers=1, readers=1, max_readers=1, cpu_threads=args.threads, cache_bytes=0,
        cpu_fraction=min(.8, args.threads / max(1, facts['cores'])),
        memory_policy='project_limit', memory_limit_bytes=args.ram_bytes, memory_margin_fraction=0.,
        reserve_ram_bytes=max(1024 ** 3, math.ceil(psutil.virtual_memory().total * .05)),
        host_max_wait=30., memory_wait_seconds=30.)
    content['preprocessing'].update(root=str(data), storage_format='npy', execution='blocks',
        statistics_source='frozen_chd1282_run:' + run['identity'],
        auto_blocks=True, block_bytes=args.block_bytes, read_block_bytes=args.block_bytes,
        max_block_bytes=args.block_bytes, max_case_threads=args.threads)
    configuration = load_config_value(content, config_path)
    with operation_lock(work / 'controller'):
        if source_path.exists():
            if read_json(source_path) != prepared:
                raise ValueError('已有准备源合同不同')
        else:
            write_json(source_path, prepared)
        write_json(config_path, content)
        before = perf_counter()
        offline = preprocess(configuration, source_path, args.output)
        preprocess_seconds = perf_counter() - before
        comparisons = []
        with storage_lease(offline, configuration):
            dataset = CaseDataset(offline, dict(cache_bytes=0, cache_entries=1), with_label=False)
            for row in rows:
                entry = dataset.get(row['case_id'])
                record = dict(case_id=row['case_id'], shape_czyx=list(entry['image'].shape),
                              output_dtype=str(entry['image'].dtype), array_bytes=entry['image'].nbytes)
                if args.compare_whole:
                    before = perf_counter()
                    reference = StunetTransform(prepared, configuration['resources']['reserve_ram_bytes'],
                                               with_label=False, log_dir=None)(row)
                    if entry['image'].shape != reference['image'].shape:
                        raise ValueError('分块与原whole预处理形状不同')
                    max_abs, equal = 0., True
                    step = max(1, args.block_bytes // max(1, math.prod(entry['image'].shape[2:]) * 12))
                    for start in range(0, entry['image'].shape[1], step):
                        block = np.asarray(entry['image'][:, start:start + step])
                        old = reference['image'][:, start:start + step]
                        max_abs = max(max_abs, float(np.max(np.abs(block - old))))
                        equal = equal and bool(np.array_equal(block, old))
                    for key in ('source_shape_xyz', 'source_affine', 'working_affine', 'spacing_xyz', 'roi_xyz'):
                        np.testing.assert_equal(entry[key], reference[key])
                    for key in ('shape_before_cropping', 'shape_after_cropping_and_before_resampling', 'bbox_used_for_cropping'):
                        np.testing.assert_equal(entry['properties'][key], reference['properties'][key])
                    record.update(image_bitwise_equal=equal, max_abs_difference=max_abs,
                                  geometry_equal=True, comparison_seconds=perf_counter() - before)
                    if not equal:
                        raise ValueError('分块与原whole预处理未达到原验收的逐值相等：' + json.dumps(record))
                    del reference
                comparisons.append(record)
                del entry
                dataset.clear()
        statistics.stop.set()
        statistics.thread.join()
        result = dict(date=datetime.now().astimezone().isoformat(), operator='STUNet本机工程代码助手',
            state='passed', cases=comparisons, training_updates=0, model_forwards=0, gpu_used=False,
            numeric_contract='原冻结计划；无GT；原CPU blocks预处理', comparison_performed=args.compare_whole,
            preprocess_seconds=preprocess_seconds, total_seconds=perf_counter() - began,
            resources=statistics.snapshot(torch, torch.device('cpu')), resources_scope='main_process_only',
            source_revision=source_record['revision'], source_tree=source_record['source_tree'],
            input_contract_sha256=sha256(args.inputs), prepared=str(args.output),
            cache_format=offline['storage']['format'], cache_root=offline['storage']['root'])
        write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
