import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
from time import perf_counter
from zipfile import ZipFile

if __name__ == '__main__' and sys.flags.safe_path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_vendor import REVISION, TREE
from prepare_inputs import (DOMAIN, NATIVE, NATIVE_XY, XY_TRANSFORM, native_header,
                            native_rows, original_labels, sha256, xy_affine)


# 调用固定公开模型、预处理、分块滑窗和原图恢复。
CHECKPOINT_SHA256 = 'e0d15e8a6b71da370c11292840131d10b7b9132eb367efc193b16b795c38cb82'
RUN_SHA256 = 'f9459a74020d49d7f449ef23458d77f3cde1778399f3e0390e8e8e5de7716312'
LABELS = ['background', 'LV', 'RV', 'LA', 'RA', 'AO', 'PA', 'Myo', 'SVC', 'IVC', 'PV']


class ResourceStats:
    def __init__(self, psutil):
        self.psutil = psutil
        self.process = psutil.Process()
        self.started = perf_counter()
        self.initial_cpu = self.process.cpu_times()
        self.peak_rss = self.process.memory_info().rss
        self.low_available = psutil.virtual_memory().available
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        while not self.stop.wait(.5):
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            self.low_available = min(self.low_available, self.psutil.virtual_memory().available)

    def snapshot(self, torch, device):
        memory = self.process.memory_info()
        cpu = self.process.cpu_times()
        elapsed = perf_counter() - self.started
        seconds = (cpu.user - self.initial_cpu.user) + (cpu.system - self.initial_cpu.system)
        self.peak_rss = max(self.peak_rss, memory.rss)
        return dict(sample_interval_seconds=.5, sampled_peak_rss_bytes=self.peak_rss,
                    torch_threads=torch.get_num_threads(), process_cpu_seconds=seconds,
                    monitored_seconds=elapsed, mean_cpu_cores=seconds / elapsed,
                    os_peak_working_set_bytes=getattr(memory, 'peak_wset', None),
                    minimum_host_available_bytes=self.low_available,
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                    gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def install_source(directory, verify=True):
    record = read_json(directory / 'source.json')
    if record['file'] != 'cht-src.zip' or record['sha256'] != '6d6edce17776d2685ec46022b88526ddc8f0dc90c99784cd251a47de5669d509':
        raise ValueError('需要经过核验的固定 3272 源码归档')
    archive_path = directory / record['file']
    if record['revision'] != REVISION or record['source_tree'] != TREE or sha256(archive_path) != record['sha256']:
        raise ValueError('固定公开源码来源校验失败')
    if verify:
        with ZipFile(archive_path) as archive:
            members = {name: hashlib.sha256(archive.read(name)).hexdigest()
                       for name in archive.namelist() if not name.endswith('/')}
        if members != record['members']:
            raise ValueError('源码成员校验失败')
    if (directory / 'code_runtime.py').exists():
        raise ValueError('启动目录含额外代码')
    sys.path.insert(0, str(archive_path.resolve()))
    return record


def checked_image(name, row, verify=True):
    import nibabel as nib
    import numpy as np
    image_path = Path(row['image'])
    if verify and sha256(image_path) != row['image_sha256']:
        raise ValueError('CT内容与输入合同不同：' + name)
    image = nib.load(image_path)
    if row['geometry_policy'] == 'native_lps':
        if image_path.stat().st_size != row['image_bytes']:
            raise ValueError('影像大小发生变化')
        native_header(image, row)
    if (list(image.shape) != row['shape_xyz'] or not np.array_equal(image.affine, row['affine']) or
            image.dataobj.slope != row['reader_slope'] or image.dataobj.inter != row['reader_inter']):
        raise ValueError('CT几何或reader缩放发生变化')
    source = dict(case_id=name, image=str(image_path), label=None,
                  spacing_xyz=row['spacing_xyz'], geometry_policy=row['geometry_policy'], unknown_classes=[])
    if row['geometry_policy'] == 'native_lps' and row.get('native_xy'):
        xy_affine(image.affine, image.shape)
        source['native_xy'] = True
    return image, source


def prefetch_cases(names, rows, prepared, config, guard):
    from server_cpu import prepare
    slots = config['prefetch']
    pending = {}
    remaining = iter(enumerate(names))

    def load(index, name, temporary):
        started = perf_counter()
        guard.check_active()
        image, source = checked_image(name, rows[name])
        root = Path(config['work_root']) / f'prefetch-{index}'
        root.mkdir()
        temporary.callback(root.rmdir)
        entry = prepare(prepared, source, dict(config, work_root=str(root)), guard, temporary)
        seconds = perf_counter() - started
        print(json.dumps(dict(prepared=name, seconds=seconds)), flush=True)
        return image, source, entry, seconds

    # 先等工作线程退出，再关闭其映射。已消费的病例在原图写出后立即释放。
    with ExitStack() as cleanup, ThreadPoolExecutor(slots, thread_name_prefix='image') as pool:
        def fill():
            while len(pending) < slots:
                item = next(remaining, None)
                if item is None:
                    break
                index, name = item
                temporary = cleanup.enter_context(ExitStack())
                pending[name] = pool.submit(load, index, name, temporary), temporary

        try:
            fill()
            for name in names:
                future, temporary = pending.pop(name)
                result = future.result()
                for other, _ in pending.values():
                    if other.done():
                        other.result()
                fill()
                yield name, temporary, result
                del result, future
        finally:
            if pending:
                # 主循环异常退出时，唤醒本任务中等待资源的工作线程。
                guard.client.handle.cancel.set()
                for outstanding, _ in pending.values():
                    outstanding.cancel()


def xy_inputs(path, images, manifests):
    """正式队列只取清单中的相对路径，其他目录约定只含原始 HU CT。"""
    from prepare_inputs import HU
    datasets = ('TAPVC', 'AAOCA')
    if path.is_file() and path.suffix.lower() == '.json':
        doc = read_json(path)
        if doc['protocol'] != NATIVE_XY or doc['input_dataset'] not in datasets:
            raise ValueError('请选择原 XY 清单')
        return doc, images / doc['input_dataset']
    for dataset in datasets:
        root = images / dataset
        if not path.is_relative_to(root):
            continue
        rows = {}
        for file in sorted(manifests.glob(dataset + '-[0-9][0-9].json')):
            part = read_json(file)
            if not isinstance(part, dict) or part.get('protocol') != NATIVE_XY or part.get('input_dataset') != dataset:
                continue
            if (part.get('orientation_transform') != XY_TRANSFORM or part['reader_domain'] != HU
                    or part['previous_hu_correction'] is not False or part['applied_intensity_offset'] != 1024):
                raise ValueError('分片强度域或方向不同')
            for row in part['cases']:
                image = root / row['image']
                if image == path or image.is_relative_to(path):
                    if rows.setdefault(row['case_id'], row) != row:
                        raise ValueError('同一编号的分片记录不同')
        if not rows:
            raise ValueError('此路径未匹配原 XY 分片中的 CT')
        break
    else:
        import nibabel as nib
        if (path == images or any((images / d).is_relative_to(path) for d in datasets)
                or any(part.upper() in datasets for part in path.parts)):
            raise ValueError('请选择单个队列目录')
        dataset = 'CT'
        root = path.parent if path.is_file() else path
        files = [path] if path.is_file() else sorted(root.rglob('*.nii*'))
        rows = {}
        for file in files:
            if not file.name.endswith(('.nii', '.nii.gz')):
                continue
            if file.resolve(strict=True) != file:
                raise ValueError('请直接使用原始 CT 文件')
            image = nib.load(file)
            key = sha256(file)
            name = 'CT_' + key[:12]
            if name in rows:
                raise ValueError('纯 CT 输入内容重复')
            rows[name] = dict(case_id=name, image=file.relative_to(root).as_posix(), image_sha256=key,
                              image_bytes=file.stat().st_size, shape_xyz=list(image.shape), affine=image.affine.tolist(),
                              spacing_xyz=list(map(float, image.header.get_zooms())),
                              reader_slope=float(image.dataobj.slope), reader_inter=float(image.dataobj.inter),
                              source_units=list(image.header.get_xyzt_units()), geometry_policy='native_lps')
        if not rows:
            raise ValueError('未发现 NIfTI CT')
    return dict(protocol=NATIVE_XY, input_dataset=dataset, orientation_transform=XY_TRANSFORM,
                reader_domain=HU, previous_hu_correction=False, applied_intensity_offset=1024,
                source='explicit CT' if dataset == 'CT' else 'XY manifests',
                cases=[rows[k] for k in sorted(rows)]), root


def simple_options():
    import yaml
    command = argparse.ArgumentParser(allow_abbrev=False, description='STU-Net 十类分割')
    command.add_argument('--input', type=Path, required=True, help='原始 HU CT、纯 CT 目录或 XY 清单')
    command.add_argument('--output', type=Path, required=True, help='十类标签和收据目录')
    command.add_argument('--config', type=Path, default=Path(__file__).with_suffix('.yaml'), help='默认读取 predict.yaml')
    command.add_argument('--check', action='store_true', help='仅检查输入，不执行推理')
    command.add_argument('--verify', action='store_true', help='复核原图内容摘要，推理时另核源码包内各文件')
    opt = command.parse_args()
    config = opt.config.resolve(strict=True)
    cfg = yaml.safe_load(config.read_text(encoding='utf-8-sig'))
    def location(key):
        return (config.parent / cfg[key]).resolve()
    path, output = opt.input.resolve(strict=True), opt.output.resolve()
    doc, root = xy_inputs(path, location('image_root'), location('manifest_root'))
    names = [r['case_id'] for r in doc['cases']]
    if doc['input_dataset'] == 'CT':
        rows = {r['case_id']: dict(r, relative_image=r['image'], image=str(root/r['image']),
                                   native_xy=True) for r in doc['cases']}
    else:
        rows = native_rows(doc, root, names)
    if output == root or root.is_relative_to(output) or (path.is_dir() and output.is_relative_to(path)):
        raise ValueError('请将标签目录与输入目录分开')
    if opt.check:
        for name, row in rows.items():
            checked_image(name, row, opt.verify)
        print(json.dumps(dict(check=True, dataset=doc['input_dataset'], cases=len(rows), transform=XY_TRANSFORM)))
        return None
    if cfg['device'] not in ('cpu', 'cuda'):
        raise ValueError('device 需要 cpu 或 cuda')
    return argparse.Namespace(vendor=location('vendor'), assets=location('assets'), registry=location('registry'),
        inputs=path, inputs_sha256=digest(doc), xy_doc=doc, xy_rows=rows, image_root=root,
        work=location('work_root') / digest(str(output))[:16], output=output, device=cfg['device'],
        threads=int(cfg['threads']), ram_bytes=int(cfg['ram_gib'] * 2**30), block_bytes=int(cfg['block_mib'] * 2**20),
        case=names, verify=opt.verify, xy_resident=cfg['xy_resident'], xy_shard=True, prefetch=0, preprocessed=None,
        compare_image=False, reference_label=None, trusted_server_checkpoint=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vendor', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--registry', type=Path, help='服务器原项目 resources 目录')
    parser.add_argument('--image-root', type=Path, help='按已核清单的原文件名定位服务器影像')
    parser.add_argument('--inputs-sha256', help='已在本机核定来源和作者间距的完整输入清单摘要')
    parser.add_argument('--compare-image', action='store_true', help='单例对照原整图变换')
    parser.add_argument('--reference-label', type=Path, help='单例验收时逐体素核对已有CPU标签')
    parser.add_argument('--preprocessed', type=Path, help='原CPU分块准备生成的离线描述；仅复用已核同计划缓存')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--prefetch', type=int, choices=(0, 1, 2), default=0,
                        help='服务器单卡预测并行准备病例数，0 表示顺序处理')
    parser.add_argument('--block-bytes', type=int, default=64 * 1024 ** 2)
    parser.add_argument('--ram-bytes', type=int, help='已批准的本进程主存预算，用于Windows工作集回收触发')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--case', action='append')
    selection.add_argument('--xy-shard', action='store_true', help='处理指定 SHA256 的整份 XY 清单')
    parser.add_argument('--xy-resident', action='store_true',
                        help='单例 XY 分片在已登记主存中保留重采样图像和滑窗权重计数')
    parser.add_argument('--trusted-server-checkpoint', action='store_true', required=True,
                        help='明确允许加载固定SHA256的本服务器完整检查点及其NumPy训练状态')
    simple = sys.argv[1:] in (['-h'], ['--help']) or any(k == '--input' or k.startswith('--input=') for k in sys.argv[1:])
    args = simple_options() if simple else parser.parse_args()
    if args is None:
        return
    if args.xy_shard and not simple:
        if (not args.registry or sha256(args.inputs) != args.inputs_sha256 or
                args.compare_image or args.reference_label):
            parser.error('整份 XY 清单须核实摘要并使用共享调度')
        shard = read_json(args.inputs)
        if shard['protocol'] != NATIVE_XY or not shard['cases']:
            parser.error('要求非空 XY 清单')
        args.case = [r['case_id'] for r in shard['cases']]
    if args.xy_resident and (not args.xy_shard or len(args.case) != 1 or args.prefetch):
        parser.error('常驻数组仅用于逐例处理的单份 XY 清单')
    if args.prefetch and (not args.registry or args.device != 'cuda'):
        raise ValueError('预取需要服务器单卡和共享资源登记')
    if args.reference_label and (not args.registry or len(args.case) != 1 or
                                 args.reference_label.name != args.case[0]+'.nii.gz' or
                                 not args.reference_label.is_file()):
        raise ValueError('对照需提供同一例已有的服务器CPU标签')
    if args.registry is not None:
        if args.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        if (args.preprocessed or not args.image_root or not args.registry.is_dir()
                or args.registry.name != 'resources' or not args.ram_bytes or args.ram_bytes < 2**31
                or (not simple and sha256(args.inputs) != args.inputs_sha256) or (args.compare_image and len(args.case) != 1)):
            raise ValueError('服务器需要原资源目录、主存额度、原图根目录及已核定清单摘要')
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            os.environ[key] = '1'
    elif args.image_root or args.inputs_sha256 or args.compare_image:
        raise ValueError('服务器路径和校验参数需要 --registry')
    started = perf_counter()
    if args.threads < 1 or args.block_bytes < 1024 ** 2 or len(set(args.case)) != len(args.case):
        raise ValueError('线程、块容量或病例名单无效')
    verify = not simple or args.verify
    source = install_source(args.vendor, verify)
    if sha256(args.assets / 'run.json') != RUN_SHA256:
        raise ValueError('下载的完整训练记录摘要不一致')
    run = read_json(args.assets / 'run.json')
    pointer = read_json(args.assets / 'latest.json')
    checkpoint = args.assets / pointer['file']
    if pointer['file'] != 'state-000050000-e1a9163f.pt' or sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('下载的50000步模型摘要不一致')
    labels = run['prepared']['dataset_json']['labels']
    if labels != {name: index for index, name in enumerate(LABELS)} or pointer['updates'] != 50000:
        raise ValueError('模型标签或训练进度不符')
    inputs = dict(args.xy_doc) if simple else read_json(args.inputs)
    xy = inputs['protocol'] == NATIVE_XY
    native = inputs['protocol'] in (NATIVE, NATIVE_XY)
    if native:
        if (not args.registry or (not xy and args.device != 'cpu') or args.preprocessed or args.prefetch
                or (xy and args.compare_image)
                or (not simple and sha256(args.inputs) != args.inputs_sha256)):
            raise ValueError('原生 HU 需要登记和清单摘要，XY 使用逐例分块，旧版仅支持 CPU')
        inputs['cases'] = list((args.xy_rows if simple else native_rows(inputs, args.image_root, args.case)).values())
    elif (inputs['protocol'] != 'stunet-imagechd-local-input-v1' or inputs['reader_domain'] != DOMAIN or
            any(r.get('geometry_policy') == 'native_lps' for r in inputs['cases']) or
            inputs['applied_intensity_offset'] != 0 or inputs['previous_hu_correction'] is not False):
        raise ValueError('本机输入强度合同不符；拒绝自动偏移')
    if args.registry is None:
        for field in ('intensity_evidence', 'spacing_evidence'):
            if sha256(Path(inputs[field]['path'])) != inputs[field]['sha256']:
                raise ValueError('输入来源记录发生变化')
    elif not native:
        from pathlib import PureWindowsPath
        root = args.image_root.resolve(strict=True)
        for row in inputs['cases']:
            name = row['case_id']
            if not name.replace('_','').isalnum() or not row['archival_evidence']:
                raise ValueError('非法病例名称')
            path = root / PureWindowsPath(row['image']).name
            if path.resolve() != path or path.parent != root:
                raise ValueError('原图路径越界')
            row['image'] = str(path)
    by_id = {row['case_id']: row for row in inputs['cases']}
    if len(by_id) != len(inputs['cases']) or not set(args.case) <= by_id.keys():
        raise ValueError('病例未包含在真实输入合同中')
    protected = [args.vendor.resolve(), args.assets.resolve(), args.inputs.resolve(),
                 *[Path(by_id[name]['image']).resolve() for name in args.case]]
    if native and not simple:
        protected.append(args.image_root.resolve())
    for target in (args.output.resolve(), args.work.resolve()):
        if any(target == path or target.is_relative_to(path) or path.is_relative_to(target) for path in protected):
            raise ValueError('输出与原始来源位置重叠')
    if args.work.resolve() == args.output.resolve() or args.work.resolve().is_relative_to(args.output.resolve()) or args.output.resolve().is_relative_to(args.work.resolve()):
        raise ValueError('工作目录与正式标签目录必须独立')
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.artifacts.store import operation_lock, write_json
    from chd_segmentation.models.stunet.adapter import StunetAdapter
    from chd_segmentation.models.stunet.preprocess import StunetTransform
    from chd_segmentation.prediction.blocks import window_probabilities, restore_blocks
    from local_workspace import LocalPredictionWorkspace
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.preprocessing.offline_store import storage_lease

    torch.set_num_threads(1 if args.registry else args.threads)
    if args.registry:
        torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = deepcopy(run['prepared']['plan'])
    prepared = dict(plan=plan, dataset_json=deepcopy(run['prepared']['dataset_json']), technical=dict(roi_xyz=None))
    options = deepcopy(run['config']['prediction'])
    if (options['overlap'], options['window_batch'], options['blend'], options['export_space']) != (.5, 1, 'gaussian', 'source'):
        raise ValueError('原始滑窗参数不符合本次冻结来源')
    options.update(adaptive=False)
    configuration = dict(model='stunet', work_root=str(args.work.resolve()), run_dir=str((args.work / 'run').resolve()),
                         logging=dict(heartbeat_seconds=15))
    identity = dict(checkpoint_sha256=CHECKPOINT_SHA256, source_revision=REVISION,
                    source_tree=TREE, plan_sha256=digest(plan),
                    inference_precision='fp32', labels=labels, reader_domain=inputs['reader_domain'],
                    applied_intensity_offset=inputs['applied_intensity_offset'],
                    spacing_evidence='native_lps' if native else inputs['spacing_evidence'])
    if native:
        identity.update(protocol=inputs['protocol'], input_dataset=inputs['input_dataset'],
                        source=inputs['source'], model_domain=DOMAIN)
    receipt_path = args.output / 'predictions.json'
    with operation_lock(args.work), operation_lock(args.output), ExitStack() as cleanup:
        statistics = ResourceStats(psutil)
        cleanup.callback(statistics.thread.join)
        cleanup.callback(statistics.stop.set)
        guard = None
        if args.registry:
            from server_cpu import admitted, prepare
            guard = cleanup.enter_context(admitted(args, run, configuration))
            identity.update(input_manifest_sha256=args.inputs_sha256,
                            transform='native-hu-plus1024-v1' if native else 'image-only-v1')
            if xy:
                identity.update(transform=XY_TRANSFORM, label_ids_unchanged=True, device=args.device)
                if args.xy_resident:
                    configuration['xy_resident'] = True
                    identity['xy_resident'] = True
        if device.type == 'cuda':
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise ValueError('预测需要恰好一张可见 CUDA 设备')
            torch.cuda.set_device(0)
            if args.registry:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats(device)
        dataset = None
        if args.preprocessed is not None:
            cached = read_json(args.preprocessed)
            if (cached['dataset_json']['labels'] != labels or digest(cached['plan']) != digest(plan) or
                    cached['technical']['roi_xyz'] is not None or cached['model_source']['identity'] != run['identity']):
                raise ValueError('离线缓存的模型、类别、计划或原图范围不同')
            cache_rows = {row['case_id']: row for row in cached['manifest']['cases']}
            for name in args.case:
                expected, observed = by_id[name], cache_rows[name]
                if (observed['sha256']['image'] != expected['image_sha256'] or
                        observed['spacing_xyz'] != expected['spacing_xyz'] or
                        observed['geometry_policy'] != expected['geometry_policy']):
                    raise ValueError('离线缓存病例与本机输入合同不同')
            cleanup.enter_context(storage_lease(cached, configuration))
            dataset = CaseDataset(cached, dict(cache_bytes=0, cache_entries=1), with_label=False)
        completed = read_json(receipt_path) if receipt_path.exists() else dict(identity=identity, cases={})
        if completed['identity'] != identity:
            raise ValueError('已有结果的来源或输入合同不同')
        input_hash = args.inputs_sha256 if simple else sha256(args.inputs)
        if simple:
            completed['xy_manifest'] = args.xy_doc
            if inputs['input_dataset'] == 'CT':
                completed['ct_root'] = str(args.image_root)
        completed.setdefault('input_manifest_history', [])
        if input_hash not in completed['input_manifest_history']:
            completed['input_manifest_history'].append(input_hash)
        # 此文件已核固定SHA256，完整训练状态含NumPy对象；显式采用可信原检查点加载。
        state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        if (state['identity'] != run['identity'] or pointer['writer_identity'] != run['identity'] or
                digest(state['spec']) != digest(run['scientific']['spec']) or state['updates'] != 50000):
            raise ValueError('完整权重与训练模型合同不同')
        model = StunetAdapter.build(state['spec'])
        model.load_state_dict(state['model'], strict=True)
        spec = deepcopy(state['spec'])
        model.to(device=device, dtype=torch.float32).eval()
        del state
        queue = None
        if configuration.get('prefetch'):
            names = [n for n in args.case if n not in completed['cases']]
            queue = prefetch_cases(names, by_id, prepared, configuration, guard)
            cleanup.callback(queue.close)
        for name in args.case:
            began = perf_counter()
            row = by_id[name]
            image_path = Path(row['image'])
            path = args.output / (name + '.nii.gz')
            if name in completed['cases']:
                if sha256(image_path) != row['image_sha256']:
                    raise ValueError('CT内容与输入合同不同：' + name)
                if args.reference_label:
                    raise ValueError('逐体素对照须使用新的输出目录')
                if (completed['cases'][name]['input_row_identity'] != digest(row) or
                        sha256(path) != completed['cases'][name]['sha256']):
                    raise ValueError('已有标签的本病例输入身份或文件内容不同')
                print(json.dumps(dict(case_id=name, reused=True)), flush=True)
                continue
            pending = args.output / (name + '.pending.nii.gz')
            if path.exists() or pending.exists():
                raise FileExistsError('已有标签或未完成文件，拒绝覆盖')
            if queue is not None:
                current, temporary, (image, source_row, entry, prepare_time) = next(queue)
                if current != name or entry['case_id'] != name:
                    raise RuntimeError('预取病例顺序不一致')
            else:
                image, source_row = checked_image(name, row, verify)
            wait_for_input = perf_counter() - began
            reserve = max(1024 ** 3, int(psutil.virtual_memory().total * .05))
            if guard is not None:
                guard.check_active()
                if queue is None:
                    temporary = cleanup.enter_context(ExitStack())
                    entry = prepare(prepared, source_row, configuration, guard, temporary)
                if args.compare_image:
                    transform_cls = StunetTransform
                    if native:
                        from server_cpu import NativeWhole
                        transform_cls = NativeWhole
                    original = transform_cls(prepared, reserve, with_label=False, log_dir=None)(source_row)
                    np.testing.assert_array_equal(entry['image'], original['image'])
                    for key in ('source_shape_xyz','source_affine','working_affine','spacing_xyz','roi_xyz'):
                        np.testing.assert_equal(entry[key], original[key])
                    for key,value in entry['properties'].items():
                        np.testing.assert_equal(value, original['properties'][key])
                    del original
                    print('image_and_geometry_equal=true', flush=True)
            elif dataset is None:
                transform = StunetTransform(prepared, reserve, with_label=False, log_dir=None)
                entry = transform(source_row)
            else:
                entry = dataset.get(name)
            entry.update(source_plan=deepcopy(plan),
                         processed_spacing=plan['configurations']['3d_fullres']['spacing'])
            preprocess_seconds = prepare_time if queue is not None else perf_counter() - began
            with LocalPredictionWorkspace(configuration, dict(route='STUNet-local', case_id=name, **identity),
                                          args.block_bytes, guard=guard, memory_budget_bytes=args.ram_bytes) as workspace, \
                    workspace.buffers(entry['image'].shape[1:], spec, image.shape):
                prediction_started = perf_counter()
                with torch.inference_mode():
                    probabilities = window_probabilities(entry['image'], model, tuple(spec['patch']),
                                                         spec['num_classes'], options, device, workspace)
                    prediction_seconds = perf_counter() - prediction_started
                    restore_started = perf_counter()
                    restored = restore_blocks(probabilities, entry, workspace)
                    if xy:
                        restored, counts = original_labels(restored, image.shape)
                    restore_seconds = perf_counter() - restore_started
                    del probabilities
                reference_sha = None
                if args.reference_label:
                    reference = nib.load(args.reference_label)
                    if (reference.shape != image.shape or not np.array_equal(reference.affine, image.affine)
                            or not np.array_equal(np.asanyarray(reference.dataobj), restored)):
                        raise ValueError('原CPU标签与本次还原结果几何或体素不同')
                    reference_sha = sha256(args.reference_label)
                    del reference
                header = image.header.copy()
                header.set_data_dtype(np.uint8)
                output_image = nib.Nifti1Image(restored, image.affine, header)
                output_image.header.set_xyzt_units(*image.header.get_xyzt_units())
                nib.save(output_image, pending)
                verified = nib.load(pending)
                if native and (verified.header.get_xyzt_units() != image.header.get_xyzt_units()
                               or nib.aff2axcodes(verified.affine) != ('L', 'P', 'S')
                               or not np.allclose(verified.header.get_zooms(), image.header.get_zooms(),
                                                  rtol=1e-5, atol=1e-6)):
                    raise ValueError('标签单位、方向或间距与原网格不同')
                if (verified.shape != image.shape or not np.allclose(verified.affine, image.affine, rtol=0, atol=1e-5) or
                        not np.array_equal(np.asanyarray(verified.dataobj), restored) or
                        not set(np.unique(restored)) <= set(range(11))):
                    raise ValueError('原图标签独立读回不一致')
                del verified, output_image, restored
                working_set = dict(workspace.trim_statistics)
            os.replace(pending, path)
            completed['cases'][name] = dict(case_id=name, file=path.name, sha256=sha256(path),
                input_row_identity=digest(row), input_image_sha256=row['image_sha256'],
                input_hash_source='verified' if verify else ('computed' if inputs['input_dataset']=='CT' else 'manifest'),
                input_dataset=inputs['input_dataset'] if native else 'ImageCHD', model_dataset='CHD1282',
                preprocessed_cache_reused=dataset is not None,
                windows_working_set=working_set,
                reference_label_equal_sha256=reference_sha,
                reader_domain=inputs['reader_domain'], applied_intensity_offset=inputs['applied_intensity_offset'],
                shape_xyz=row['shape_xyz'],
                affine=row['affine'], spacing_xyz=row['spacing_xyz'],
                timing=dict(preprocessing_seconds=preprocess_seconds, prediction_seconds=prediction_seconds,
                            prefetch_wait_seconds=wait_for_input if queue is not None else None,
                            restore_seconds=restore_seconds,
                            total_seconds=perf_counter() - began), bytes=path.stat().st_size)
            if native:
                completed['cases'][name].update(image_bytes=row['image_bytes'], geometry_policy='native_lps',
                                              source_units=row['source_units'], model_domain=DOMAIN,
                                              reader_min_max_hu=entry['reader_min_max_hu'])
            if xy:
                completed['cases'][name].update(geometry_policy='native_lps_xy_ras_inverse',
                    model_affine=entry['working_affine'], voxel_counts=counts, full_readback=True,
                    prepared_crop=entry['properties']['bbox_used_for_cropping'])
            completed.update(date=datetime.now().astimezone().isoformat(), operator='predict.py',
                             source_zip_sha256=source['sha256'], total_seconds=perf_counter() - started,
                             resources=statistics.snapshot(torch, device))
            write_json(receipt_path, completed)
            print(json.dumps(completed['cases'][name], ensure_ascii=False), flush=True)
            del entry
            if guard is not None:
                temporary.close()
            if dataset is not None:
                dataset.clear()
        print(json.dumps(dict(total_seconds=perf_counter() - started, resources=statistics.snapshot(torch, device)),
                         ensure_ascii=False), flush=True)


def inspect_inputs():
    from pathlib import PureWindowsPath
    import shutil
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--inspect', action='store_true', required=True)
    for key in ('vendor','assets','inputs'):
        parser.add_argument('--'+key, type=Path, required=True)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument('--image-root', type=Path)
    location.add_argument('--prepared', type=Path)
    parser.add_argument('--inputs-sha256', required=True)
    parser.add_argument('--case', required=True)
    args = parser.parse_args()
    if sha256(args.inputs) != args.inputs_sha256 or sha256(args.assets/'run.json') != RUN_SHA256:
        raise ValueError('清单或模型来源变化')
    install_source(args.vendor)
    import nibabel as nib
    import numpy as np
    from chd_segmentation.acceleration.host import host_capacity
    run = read_json(args.assets/'run.json')
    pointer = read_json(args.assets/'latest.json')
    if pointer['file'] != 'state-000050000-e1a9163f.pt' or pointer['updates'] != 50000:
        raise ValueError('检查点指针不匹配')
    inputs = read_json(args.inputs)
    native = inputs['protocol'] in (NATIVE, NATIVE_XY)
    if native:
        if not args.image_root or sha256(args.inputs) != args.inputs_sha256:
            raise ValueError('原生 HU 需原图根目录及已核清单')
        row = native_rows(inputs, args.image_root, [args.case])[args.case]
        image = Path(row['image'])
        header, _ = checked_image(args.case, row)
    else:
        row, = (r for r in inputs['cases'] if r['case_id'] == args.case)
        filename = PureWindowsPath(row['image']).name
    if native and args.prepared:
        raise ValueError('原始 HU 影像不使用另一份准备清单')
    if args.prepared:
        manifest = read_json(args.prepared)['manifest']
        source, = (item for item in manifest['cases'] if item['case_id'] == args.case)
        image = Path(source['image'])
        if not image.is_absolute():
            image = Path(manifest['data_root'])/image
        if image.name != filename or not image.is_absolute():
            raise ValueError('原图路径与核定文件名不一致')
    elif not native:
        image = args.image_root.resolve(strict=True)/filename
    if image.resolve(strict=True) != image or not image.name.endswith(('.nii.gz','.nii') if native else '.nii.gz'):
        raise ValueError('影像路径异常')
    if not native:
        header = nib.load(image)
    if list(header.shape) != row['shape_xyz'] or not np.array_equal(header.affine, row['affine']):
        raise ValueError('原图头与输入记录不一致')
    plan = run['prepared']['plan']
    order = plan['transpose_forward']
    target = plan['configurations']['3d_fullres']['spacing']
    scale = np.asarray(row['spacing_xyz'],np.float32).astype(float)[::-1][order]/target
    shape = np.ceil(np.array(header.shape[::-1])[order]*scale).astype(int).tolist()
    padded = np.maximum(shape, run['scientific']['spec']['patch']).tolist()
    print(json.dumps(dict(host=host_capacity(), image_root=str(args.image_root.resolve() if native else image.parent),
          manifest_volume_free_bytes=shutil.disk_usage(args.inputs.parent).free,
          source_shape_xyz=header.shape, spacing_xyz=row['spacing_xyz'],
          uncropped_upper_shape=shape, padded_logits_counts_bytes=48*math.prod(padded),
          checkpoint_bytes=(args.assets/pointer['file']).stat().st_size, image_bytes=image.stat().st_size,
          image_volume_free_bytes=shutil.disk_usage(image.parent).free)), flush=True)


# 只收集已完成的独立分片，保留各自运行记录。
def collect():
    import shutil
    from pathlib import PureWindowsPath

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--collect', action='store_true', required=True)
    parser.add_argument('--check-pair', action='store_true')
    for key in ('vendor', 'assets', 'inputs', 'image-root', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--inputs-sha256', required=True)
    parser.add_argument('--part', type=Path, action='append', required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    import nibabel as nib
    import numpy as np
    source = install_source(args.vendor)
    from chd_segmentation.artifacts.store import operation_lock, write_json

    if sha256(args.inputs) != args.inputs_sha256 or sha256(args.assets/'run.json') != RUN_SHA256:
        raise ValueError('清单或训练来源摘要不符')
    inputs, run = read_json(args.inputs), read_json(args.assets/'run.json')
    rows = {row['case_id']: row for row in inputs['cases']}
    if len(rows) != 110 or len(inputs['cases']) != 110 or inputs['reader_domain'] != DOMAIN:
        raise ValueError('需要原始110例清单')
    expected = set(rows)
    identity = dict(checkpoint_sha256=CHECKPOINT_SHA256, source_revision=REVISION,
                    source_tree=TREE, plan_sha256=digest(run['prepared']['plan']),
                    inference_precision='fp32', labels={v:i for i,v in enumerate(LABELS)},
                    reader_domain=DOMAIN, applied_intensity_offset=0,
                    spacing_evidence=inputs['spacing_evidence'],
                    input_manifest_sha256=args.inputs_sha256, transform='image-only-v1')
    images = args.image_root.resolve(strict=True)
    target = args.output.resolve()
    if target != args.output or any(p == target or p in target.parents or target in p.parents
            for p in (images, args.vendor.resolve(), args.assets.resolve(), args.inputs.resolve(), *args.part)):
        raise ValueError('汇总目录须独立且使用真实绝对路径')

    def regular(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError('缺少普通文件：'+str(path))
        return path

    def receipt(path):
        record = read_json(regular(path))
        if record['identity'] != identity or record['source_zip_sha256'] != source['sha256']:
            raise ValueError('分片来源不符：'+str(path))
        return record['cases']

    cases, files, parts = {}, {}, {}
    for part in args.part:
        if part.resolve(strict=True) != part or str(part) in parts:
            raise ValueError('分片路径重复或不规范')
        path = part/'predictions.json'
        parts[str(part)] = sha256(regular(path))
        entries = receipt(path)
        if not entries or not entries.keys() <= expected or entries.keys() & cases.keys():
            raise ValueError('分片病例为空、重复或超出范围')
        for name, item in entries.items():
            row = dict(rows[name])
            if not name.replace('_', '').isalnum() or item['file'] != name+'.nii.gz':
                raise ValueError('标签文件名不符')
            image = images/PureWindowsPath(row['image']).name
            row['image'] = str(image)
            label = regular(part/item['file'])
            if (item['case_id'] != name or item['input_row_identity'] != digest(row)
                    or item['input_image_sha256'] != row['image_sha256'] or sha256(regular(image)) != row['image_sha256']
                    or item['bytes'] != label.stat().st_size or sha256(label) != item['sha256']
                    or any(item[k] != row[k] for k in ('shape_xyz','affine','spacing_xyz'))):
                raise ValueError('病例来源或标签摘要不符：'+name)
            original, result = nib.load(image), nib.load(label)
            if (list(original.shape) != row['shape_xyz'] or result.shape != original.shape
                    or not np.array_equal(original.affine, row['affine'])
                    or not np.array_equal(result.affine, original.affine) or result.get_data_dtype() != np.uint8
                    or result.dataobj.slope != 1 or result.dataobj.inter != 0
                    or np.max(np.asanyarray(result.dataobj)) >= len(LABELS)):
                raise ValueError('标签几何、类型或类别不符：'+name)
            cases[name], files[name] = item, label
    if len(cases) != (2 if args.check_pair else len(expected)):
        raise ValueError('分片未覆盖批准的全部病例')
    lock = target/'.run.lock'
    if lock.is_symlink() or (lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1)):
        raise ValueError('汇总目录锁异常')
    with operation_lock(target):
        path = target/'predictions.json'
        allowed = {p.name for p in files.values()} | {'.run.lock', path.name}
        if any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in target.iterdir()):
            raise ValueError('汇总目录有未登记项')
        previous = receipt(path) if path.exists() else {}
        if not previous.keys() <= cases.keys():
            raise ValueError('既有结果超出范围')
        copy = []
        for name, label in files.items():
            dst = target/label.name
            if name in previous and any(previous[name][k] != cases[name][k]
                                        for k in ('file','input_row_identity','sha256')):
                raise ValueError('既有收据冲突：'+name)
            if dst.exists() or name in previous:
                if sha256(regular(dst)) != cases[name]['sha256']:
                    raise ValueError('既有标签冲突：'+name)
            else:
                copy.append(name)
        if any(sha256(Path(p)/'predictions.json') != h for p,h in parts.items()):
            raise ValueError('核验期间分片收据发生变化')
        for name in copy:
            label = files[name]
            dst = target/label.name
            with label.open('rb') as src, dst.open('xb') as out:
                shutil.copyfileobj(src, out, 1024**2)
                out.flush()
                os.fsync(out.fileno())
            if sha256(dst) != cases[name]['sha256']:
                raise ValueError('写入标签校验失败：'+name)
        write_json(path, dict(identity=identity, cases=cases, source_zip_sha256=source['sha256'],
                              input_manifest_history=[args.inputs_sha256], parts=parts,
                              date=datetime.now().astimezone().isoformat(), operator='STUNet CPU 分片汇总'))
        print(json.dumps(dict(count=len(cases), copied=len(copy), reused=len(cases)-len(copy),
                              bytes=sum(item['bytes'] for item in cases.values()), receipt_sha256=sha256(path))))


if __name__ == '__main__':
    if '--collect' in sys.argv[1:]:
        collect()
    elif '--inspect' in sys.argv[1:]:
        inspect_inputs()
    else:
        main()
