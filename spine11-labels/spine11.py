# 已核原图上的椎骨推理及心脏优先合并。
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter, process_time


VENDOR_SHA = '6d6edce17776d2685ec46022b88526ddc8f0dc90c99784cd251a47de5669d509'
WEIGHTS = ('291_TotalSegmentator_part1_organs_1559subj', '292_TotalSegmentator_part2_vertebrae_1532subj',
           '293_TotalSegmentator_part3_cardiac_1559subj', '294_TotalSegmentator_part4_muscles_1559subj',
           '295_TotalSegmentator_part5_ribs_1559subj', '298_TotalSegmentator_total_6mm_1559subj')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# 用同一份私有清单和完整十类收据建立逐例配对。
def native_batch(args):
    embedded = getattr(args, 'embedded', False)
    image_root = args.image_root.resolve(strict=True)
    heart_root = args.heart_root.resolve(strict=True)
    dest = args.output_root.resolve() if args.output_root else None
    if (image_root != args.image_root or heart_root != args.heart_root
            or (dest and (dest != args.output_root or any(
                dest.is_relative_to(p) or p.is_relative_to(dest)
                for p in (heart_root, args.work.resolve()))))):
        raise ValueError('要求互相独立的原图、十类、十一类及工作目录')
    receipt = heart_root / 'predictions.json'
    if receipt.is_symlink():
        raise ValueError('十类收据不可为链接')
    prior = json.loads(receipt.read_bytes())
    identity, cases = prior['identity'], prior['cases']
    if embedded:
        src = prior['xy_manifest']
        content = json.dumps(src, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        if hashlib.sha256(content).hexdigest() != args.manifest_sha256:
            raise ValueError('内嵌输入清单摘要不同')
    else:
        if sha(args.manifest) != args.manifest_sha256:
            raise ValueError('清单摘要不同')
        src = json.loads(args.manifest.read_bytes())
    names = [r['case_id'] for r in src['cases']]
    dataset = src['input_dataset']
    standalone = embedded and dataset == 'CT'
    if dest and (image_root.is_relative_to(dest) or
                 (dest.is_relative_to(image_root) and not (standalone and len(names) == 1))):
        raise ValueError('请将输出与原图目录分开')
    if ((not standalone and (dataset not in ('AAOCA','TAPVC') or image_root.name != dataset))
            or src['protocol'] != 'stunet-native-hu-xy-v2'
            or src['orientation_transform'] != 'native-LPS-flip-XY-to-RAS-HU-plus1024-restore-XY-to-LPS-v1'
            or src['reader_domain'] != 'nifti_reader_scaled_hu' or src['previous_hu_correction'] is not False
            or src['applied_intensity_offset'] != 1024 or not names or len(set(names)) != len(names)
            or set(names) != set(cases) or identity['input_manifest_sha256'] != args.manifest_sha256
            or identity['transform'] != src['orientation_transform'] or identity['label_ids_unchanged'] is not True
            or identity['protocol'] != src['protocol'] or identity['input_dataset'] != dataset
            or identity['checkpoint_sha256'] != 'e0d15e8a6b71da370c11292840131d10b7b9132eb367efc193b16b795c38cb82'
            or identity['labels'] != dict(zip('background LV RV LA RA AO PA Myo SVC IVC PV'.split(),range(11)))):
        raise ValueError('十类收据缺项或与 XY 清单不符')
    result = []
    for item in src['cases']:
        name = item['case_id']
        row = cases[name]
        image = image_root / item['image']
        heart = heart_root / (name + '.nii.gz')
        if ((dest and image.is_relative_to(dest)) or Path(item['image']).is_absolute() or '..' in Path(item['image']).parts
                or not re.fullmatch('[A-Za-z0-9_]+',name) or row['file'] != heart.name or row['case_id'] != name
                or row['input_dataset'] != dataset or row['input_image_sha256'] != item['image_sha256']
                or not image.is_relative_to(image_root) or image.resolve(strict=True) != image
                or heart.resolve(strict=True) != heart or heart.stat().st_size != row['bytes']
                or image.stat().st_size != item['image_bytes'] or row['full_readback'] is not True
                or row['geometry_policy'] != 'native_lps_xy_ras_inverse'
                or any(row[k] != item[k] for k in ('shape_xyz','spacing_xyz','affine','source_units'))
                or len(row['voxel_counts']) != 11 or sum(row['voxel_counts'][1:]) <= 0):
            raise ValueError('十类标签身份、几何或前景核验失败')
        result.append(dict(image=str(image),heart=str(heart),output=str(dest / heart.name) if dest else None,
                           image_sha256=item['image_sha256'],heart_sha256=row['sha256'],
                           spacing_xyz=item['spacing_xyz']))
        if not getattr(args, 'verify', True):
            import nibabel as nib
            ct = nib.load(image)
            if (ct.dataobj.slope, ct.dataobj.inter) != (item['reader_slope'], item['reader_inter']):
                raise ValueError('原图灰度缩放与清单不符')
    args.xy_source = dict(dataset=dataset,manifest_sha256=args.manifest_sha256,
                          predictions_sha256=sha(receipt),transform=identity['transform'])
    if not getattr(args, 'check', False):
        dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    return result


def resolve_inputs(heart_root, image_root, manifest_root):
    """读取十类收据并定位原始 CT 和清单，默认只读。"""
    heart = Path(heart_root).resolve(strict=True)
    receipt = heart / 'predictions.json'
    prior = json.loads(receipt.read_bytes())
    ident = prior['identity']
    dataset, checksum = ident['input_dataset'], ident['input_manifest_sha256']
    embedded = 'xy_manifest' in prior
    if dataset not in ('TAPVC', 'AAOCA') and not (embedded and dataset == 'CT'):
        raise ValueError('十类收据来源不受支持')
    manifest = receipt
    if not embedded:
        files = Path(manifest_root).glob(dataset + '-[0-9][0-9].json')
        manifest = next((p for p in sorted(files)
                         if sha(p) == checksum), None)
        if manifest is None:
            raise ValueError('manifest_root 下没有与十类收据摘要相同的 XY 清单')
    images = Path(prior['ct_root']) if dataset == 'CT' else Path(image_root)
    if dataset != 'CT' and images.name != dataset:
        images = images / dataset
    return argparse.Namespace(heart_root=heart, image_root=images.resolve(strict=True),
                              manifest=manifest, manifest_sha256=checksum, embedded=embedded,
                              check=True, verify=True, output_root=None)


def simple_options(parser):
    import yaml
    command = argparse.ArgumentParser(allow_abbrev=False, description='在十类结果的背景中添加椎骨')
    command.add_argument('--input', type=Path, required=True, help='含 predictions.json 的十类目录')
    command.add_argument('--output', type=Path, required=True, help='十一类标签和收据目录')
    command.add_argument('--config', type=Path, default=Path(__file__).with_suffix('.yaml'), help='默认读取 spine11.yaml')
    command.add_argument('--check', action='store_true', help='只检查 CT 和标签配对')
    command.add_argument('--verify', action='store_true', help='另核原始 CT 全文件摘要')
    opt = command.parse_args()
    config = opt.config.resolve(strict=True)
    cfg = yaml.safe_load(config.read_text(encoding='utf-8-sig'))
    def location(key):
        return (config.parent / cfg[key]).resolve()
    src = resolve_inputs(opt.input, location('image_root'), location('manifest_root'))
    work = location('work_root') / ('run-' + str(os.getpid()) + '-' + str(int(perf_counter()*1000)))
    args = parser.parse_args([
        '--geometry', 'native-lps-xy', '--reader-domain', 'hu', '--manifest', str(src.manifest),
        '--manifest-sha256', src.manifest_sha256, '--image-root', str(src.image_root),
        '--heart-root', str(src.heart_root), '--output-root', str(opt.output.resolve()),
        '--device', cfg['device'], '--threads', str(cfg['threads']), '--cpu-offset', str(cfg['cpu_offset']),
        '--ram-bytes', str(int(cfg['ram_gib'] * 2**30)), '--registry', str(location('registry')),
        '--work', str(work), '--vendor', str(location('vendor')), '--weights', str(location('weights'))])
    args.embedded, args.check, args.verify = src.embedded, opt.check, opt.verify
    return args


def check_pair(image, heart, row, verify):
    if sha(heart) != row['heart_sha256'] or (verify and sha(image) != row['image_sha256']):
        raise ValueError('原图或十类标签摘要不符')


def check_inputs(args):
    import nibabel as nib
    import numpy as np
    rows = native_batch(args)
    for row in rows:
        image, heart = Path(row['image']), Path(row['heart'])
        check_pair(image, heart, row, args.verify)
        ct, label = nib.load(image), nib.load(heart)
        if (len(ct.shape) != 3 or ct.shape != label.shape or nib.aff2axcodes(ct.affine) != ('L','P','S')
                or not np.allclose(ct.affine, label.affine, atol=1e-5, rtol=0)
                or not np.allclose(nib.affines.voxel_sizes(ct.affine), row['spacing_xyz'], atol=1e-5, rtol=0)
                or ct.header.get_xyzt_units()[0] != 'mm'
                or ct.header.get_xyzt_units() != label.header.get_xyzt_units()
                or label.get_data_dtype() != np.uint8 or (label.dataobj.slope,label.dataobj.inter) != (1.,0.)):
            raise ValueError('原图与十类标签网格或类型不符')
    return dict(check=True, cases=len(rows), dataset=args.xy_source['dataset'],
                source='embedded' if args.embedded else 'manifest_sha256')


def check_pairing(heart_root, image_root, manifest_root):
    return check_inputs(resolve_inputs(heart_root, image_root, manifest_root))


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--prefetch', type=int, choices=(0,1,2), default=0)
    for key in ('image','heart','output'):
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--image-sha256')
    parser.add_argument('--heart-sha256')
    parser.add_argument('--spacing-xyz', type=float, nargs=3)
    parser.add_argument('--geometry', choices=('imagechd-author-lps','chd1282-native','chd1282-author-ras','native-lps-xy'), required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--heart-root', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--reader-domain', choices=('hu','hu-plus-1024'), required=True)
    parser.add_argument('--threads', required=True, type=int)
    parser.add_argument('--binary-spine', type=Path, help='同例原网格椎骨二值标签，提供时不调用模型')
    parser.add_argument('--registry', type=Path, help='服务器原 CHT resources 目录')
    parser.add_argument('--vendor', type=Path, help='固定 3272 归档所在目录')
    parser.add_argument('--work', type=Path, help='每个进程各自使用的新目录')
    parser.add_argument('--weights', type=Path, help='预先核验的只读 TotalSegmentator 权重目录')
    parser.add_argument('--ram-bytes', type=int)
    parser.add_argument('--cpu-offset', type=int, default=0, help='在获准 CPU 列表中的起始位置')
    parser.add_argument('--reference-label', type=Path, help='同例串行十一类标签')
    parser.add_argument('--reference-spine-sha256', help='同例串行合并前椎骨二值数组摘要')
    simple = sys.argv[1:] in (['-h'], ['--help']) or any(k == '--input' or k.startswith('--input=') for k in sys.argv[1:])
    args = simple_options(parser) if simple else parser.parse_args()
    native_args = (args.manifest_sha256,args.image_root,args.heart_root,args.output_root)
    if args.geometry == 'native-lps-xy':
        if not all(native_args) or not args.manifest or args.reader_domain != 'hu':
            parser.error('XY 批次须指定原清单和摘要、原图与标签根目录，读取原 HU')
    elif any(native_args):
        parser.error('仅 XY 批次接受原清单和三个根目录')
    if args.geometry == 'chd1282-author-ras' and (not args.manifest or args.reader_domain != 'hu-plus-1024'):
        parser.error('作者间距模式要求已核清单和 HU 加 1024 的读取域')
    keys = ('image','heart','output','spacing_xyz','image_sha256','heart_sha256')
    if args.manifest:
        if any(getattr(args,k) is not None for k in keys) or args.binary_spine or args.reference_label:
            parser.error('批次清单与单例路径不能混用')
    elif any(getattr(args,k) is None for k in keys) or args.prefetch:
        parser.error('单例须提供完整输入、摘要、间距、输出，预取需要清单')
    if (args.device == 'cuda' or args.manifest) and (not args.registry or args.binary_spine):
        parser.error('单卡或清单预测要求共享调度与离线模型')
    return args


def request(args):
    archive = args.vendor/'cht-src.zip'
    if sha(archive) != VENDOR_SHA or args.registry.name != 'resources' or not args.registry.is_dir():
        raise ValueError('共享调度来源或登记目录不符')
    sys.path.insert(0, str(archive.resolve(strict=True)))
    from chd_segmentation.acceleration import ResourceDemand, ResourceSession, RuntimeRequest
    from chd_segmentation.acceleration.host import host_capacity
    facts = host_capacity()
    if args.threads > max(1, int(facts['cores']*.95)):
        raise ValueError('申请线程超过可用 CPU 范围')
    resources = dict(device='cpu', cpu_threads=args.threads, cpu_processes=1, cpu_fraction=.95,
                     memory_policy='host_fraction', ram_fraction=.95, memory_margin_fraction=0.,
                     reserve_ram_bytes=max(2**30, int(facts['total_bytes']*.05)), max_wait=None,
                     gpu_ids=None, gpu_count=1, min_gpus=None, precision='fp32')
    gpu = args.device == 'cuda'
    if gpu:
        resources.update(device='cuda', share=False, batch_layout=None, wait_seconds=None,
                         vram_reserve_bytes=4*2**30, vram_reserve_fraction=.1, peak_margin=1.2,
                         share_window_seconds=30, gpu_query_timeout_seconds=30,
                         gpu_query_retries=2, gpu_query_retry_seconds=2)
    demand = ResourceDemand(workspace_bytes=args.ram_bytes, cpu_slots=args.threads, gpu_count=int(gpu),
                            local_batches=[1] if gpu else None)
    return ResourceSession(RuntimeRequest(str(args.work), 'prediction', args.registry.resolve(strict=True),
                                          str(args.work), resources, demand))


def main():
    args = arguments()
    if getattr(args, 'check', False):
        print(json.dumps(check_inputs(args)))
        return
    if (args.threads < 1 or args.cpu_offset < 0 or
            (not args.manifest and (not args.output.name.endswith('.nii.gz') or os.path.lexists(args.output)))):
        raise ValueError('需合法 CPU 额度及全新 .nii.gz 目标')
    if (args.reference_label is None) != (args.reference_spine_sha256 is None):
        raise ValueError('同时提供串行标签和合并前椎骨摘要')
    cpus = sorted(os.sched_getaffinity(0))[args.cpu_offset:args.cpu_offset+args.threads]
    if len(cpus) != args.threads:
        raise ValueError('进程可用 CPU 不足')
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS',
                'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    if args.registry is None:
        if any((args.vendor, args.work, args.weights, args.ram_bytes is not None, args.cpu_offset)):
            raise ValueError('服务器参数需要 --registry')
        return predict(args, prepare(args))
    if not args.work or not args.vendor or not args.ram_bytes or args.ram_bytes < 1:
        raise ValueError('共享调度需要独立工作目录、源码归档和主存申请量')
    if not args.binary_spine:
        if not args.weights or not args.weights.is_dir() or {p.name for p in args.weights.iterdir()} != {
                'Dataset'+name for name in WEIGHTS}:
            raise ValueError('需独立离线权重目录，仅含完整的 Dataset291–295 和 298')
        for folder in args.weights.iterdir():
            if folder.is_symlink() or not any(folder.glob('*/fold_0/checkpoint_final.pth')):
                raise ValueError('缺少固定模型文件：'+folder.name)
        os.environ['TOTALSEG_WEIGHTS_PATH'] = str(args.weights.resolve(strict=True))
    os.environ['OMP_THREAD_LIMIT'] = str(args.threads)
    args.work = args.work.resolve()
    args.work.mkdir(mode=0o700, parents=hasattr(args, 'embedded'))
    os.environ['TOTALSEG_HOME_DIR'] = str(args.work)
    with request(args) as session:
        from chd_segmentation.acceleration.legacy import SessionGuard
        with SessionGuard(session.handle) as guard:
            if session.allocation.cpu_threads != len(cpus):
                raise RuntimeError('实获线程与独立 CPU 范围不符')
            # 固定库会自行重设 Torch 线程数，子进程继承本任务的可用 CPU。
            os.sched_setaffinity(0, cpus)
            if os.sched_getaffinity(0) != set(cpus):
                raise RuntimeError('进程 CPU 绑定未生效')
            print(json.dumps(dict(cpu_ids=cpus, ram_bytes=session.capacity)), flush=True)
            guard.check_active()
            if args.device == 'cuda':
                gpu, = session.allocation.gpus
                os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
                print(json.dumps(dict(gpu=gpu['uuid'])), flush=True)
            if not args.binary_spine:
                import torch
                if args.device == 'cuda':
                    if torch.cuda.is_initialized() or torch.cuda.device_count() != 1:
                        raise RuntimeError('无法核定单张调度显卡')
                    torch.cuda.set_device(0)
                torch.set_num_interop_threads(1)
                from totalsegmentator.config import setup_totalseg, set_config_key
                setup_totalseg()
                set_config_key('send_usage_stats', False)
            if args.manifest:
                return batch(args, guard)
            predict(args, prepare(args), guard)


def prepare(args):
    started, cpu_start = perf_counter(), process_time()
    check_pair(args.image, args.heart, vars(args), getattr(args, 'verify', True))
    import numpy as np
    import nibabel as nib
    image = nib.load(args.image)
    reference = image
    spacing = np.array(args.spacing_xyz)
    if (len(image.shape) != 3 or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('要求三维原图和经核定的毫米间距')
    if args.geometry == 'imagechd-author-lps':
        if args.reader_domain != 'hu-plus-1024' or (image.dataobj.slope, image.dataobj.inter) != (1.,0.):
            raise ValueError('ImageCHD 强度域或读取缩放与合同不符')
        affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.])
    elif args.geometry == 'chd1282-author-ras':
        # 作者按相同数组索引标注，推理使用作者毫米间距，输出保留原标签网格。
        reference = nib.load(args.heart)
        for volume, origin in ((image, args.image_origin), (reference, args.label_origin)):
            expected = np.eye(4)
            expected[:3, 3] = origin
            if (volume.shape != tuple(args.shape_xyz)
                    or volume.header.get_xyzt_units()[0] != 'unknown'
                    or not np.array_equal(volume.affine, expected)
                    or (volume.dataobj.slope, volume.dataobj.inter) != (1., 0.)):
                raise ValueError('原始数组网格、单位或读取缩放与来源记录不符')
        affine = np.diag([*spacing, 1.])
    else:
        affine = image.affine.copy()
        if args.geometry == 'native-lps-xy' and nib.aff2axcodes(affine) != ('L','P','S'):
            raise ValueError('脊柱输入必须为原 LPS 网格')
        if (image.header.get_xyzt_units()[0] != 'mm' or not np.isfinite(affine).all()
                or not np.allclose(nib.affines.voxel_sizes(affine), spacing, atol=1e-5, rtol=0)):
            raise ValueError('需核实 CHD1282 原头方向、毫米单位和实际间距')

    def read_label(path, maximum):
        label = nib.load(path)
        if args.geometry == 'native-lps-xy' and (
                label.header.get_xyzt_units() != reference.header.get_xyzt_units()
                or label.get_data_dtype() != np.uint8 or (label.dataobj.slope,label.dataobj.inter) != (1.,0.)):
            raise ValueError('要求原网格及无缩放的字节型标签')
        if label.shape != reference.shape or not np.allclose(label.affine, reference.affine, atol=1e-5, rtol=0):
            raise ValueError('标签尺寸或方向与原图不一致')
        a = np.asanyarray(label.dataobj)
        if a.dtype.kind in 'ui':
            valid = a.min() >= 0 and a.max() <= maximum
        else:
            valid = np.isin(a, np.arange(maximum+1)).all()
        if not valid:
            raise ValueError('标签包含未知类别')
        return a.astype(np.uint8, copy=False)

    heart = read_label(args.heart, 10)
    if args.geometry == 'native-lps-xy' and not heart.any():
        raise ValueError('十类前景为空')
    ct = None
    if not args.binary_spine and not (args.manifest and os.path.lexists(args.output)):
        hu = image.get_fdata(dtype=np.float32, caching='unchanged')
        if args.reader_domain == 'hu-plus-1024':
            hu -= 1024
        if not np.isfinite(hu).all():
            raise ValueError('原图包含非有限值')
        ct = nib.Nifti1Image(hu, affine)
        ct.header.set_xyzt_units('mm')
    return started, cpu_start, reference, affine, read_label, heart, ct


# 区分模型未检出和心脏优先规则造成的全重叠。
def spine_status(added, overlap):
    if any(type(n) is not int or n < 0 for n in (added, overlap)):
        raise ValueError('椎骨体素计数无效')
    if added:
        return 'merged'
    return 'fully_overlapped' if overlap else 'not_detected'


def predict(args, prepared, guard=None):
    import numpy as np
    import nibabel as nib
    started, cpu_start, image, affine, read_label, heart, ct = prepared
    if args.binary_spine:
        spine = read_label(args.binary_spine, 1).astype(bool)
    else:
        from importlib.metadata import version
        if version('TotalSegmentator') != '2.10.0':
            raise ValueError('椎骨模型入口要求 TotalSegmentator 2.10.0')
        import torch
        from totalsegmentator.map_to_binary import class_map
        from totalsegmentator.python_api import totalsegmentator
        if guard is None:
            torch.set_num_interop_threads(1)
        torch.set_num_threads(args.threads)
        names = [f'vertebrae_{prefix}{i}' for prefix,count in [('C',7),('T',12),('L',5),('S',1)]
                 for i in range(1,count+1)]
        ids = {v:k for k,v in class_map['total'].items()}
        selected = [ids[name] for name in names]
        if selected != list(range(50,25,-1)):
            raise ValueError('椎骨编号与固定版本不一致')
        if guard is not None:
            guard.check_active()
        result = totalsegmentator(ct, task='total', device='gpu' if args.device=='cuda' else 'cpu', ml=True, roi_subset=names,
                                  nr_thr_resamp=1, nr_thr_saving=1)
        if result.shape != image.shape or not np.allclose(result.affine, affine, rtol=0, atol=1e-5):
            raise ValueError('椎骨预测未恢复至输入几何')
        values = np.asanyarray(result.dataobj)
        if values.dtype.kind in 'ui':
            valid = values.max() <= 50 and values.min() >= 0 and not np.any((values > 0) & (values < 26))
        else:
            valid = np.isin(values,[0,*selected]).all()
        if not valid:
            raise ValueError('椎骨输出类别与预期不一致')
        spine = values != 0
        del result, values, ct
    if guard is not None:
        guard.check_active()
    inferred = perf_counter()
    spine_sha = hashlib.sha256(spine.ravel(order='F')).hexdigest()
    total = int(np.count_nonzero(spine))
    np.logical_and(spine, heart == 0, out=spine)
    added = int(np.count_nonzero(spine))
    status = spine_status(added, total-added)
    if added:
        if not heart.flags.writeable:
            heart = heart.copy()
        heart[spine] = 11
    del spine
    if args.geometry in ('chd1282-author-ras','native-lps-xy'):
        np.testing.assert_array_equal(np.where(heart == 11, 0, heart), read_label(args.heart, 10))
    if args.reference_label:
        if spine_sha != args.reference_spine_sha256:
            raise ValueError('合并前椎骨掩膜与串行基准不同')
        np.testing.assert_array_equal(read_label(args.reference_label, 11), heart)
        # 验收时独立读回十类原件，确认全部心脏体素未改变。
        original = read_label(args.heart, 10)
        if not np.array_equal(np.where(heart == 11, 0, heart), original):
            raise ValueError('合并后原十类标签发生变化')
        del original
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    output = nib.Nifti1Image(heart, image.affine, header)
    import gzip
    with args.output.open('xb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb',
                                                        mtime=0, compresslevel=3) as compressed:
        output.to_file_map({'image':nib.FileHolder(fileobj=compressed)})
    np.testing.assert_array_equal(read_label(args.output, 11), heart)
    if not added:
        np.testing.assert_array_equal(heart, read_label(args.heart, 10))
    record = dict(geometry=args.geometry, working_affine=affine.tolist(),
                          spine_status=status, detected_voxels=total, needs_review=not added,
                          input_hash_source='verified' if getattr(args, 'verify', True) else 'manifest',
                          heart_priority_overlap=total-added, vertebrae_voxels=added,
                          spine_sha256=spine_sha, reference_equal=True if args.reference_label else None,
                          image_sha256=args.image_sha256, heart_sha256=args.heart_sha256,
                          input_and_prediction_seconds=inferred-started, total_seconds=perf_counter()-started,
                          process_cpu_seconds=process_time()-cpu_start,
                          output_sha256=sha(args.output), reused_spine=bool(args.binary_spine))
    print(json.dumps(record), flush=True)
    return record


def batch(args, guard):
    import nibabel as nib
    import numpy as np
    from importlib.metadata import version

    if version('TotalSegmentator') != '2.10.0':
        raise ValueError('需要 TotalSegmentator 2.10.0')
    rows = (native_batch(args) if args.geometry == 'native-lps-xy'
            else json.loads(args.manifest.read_text(encoding='utf8')))
    if not isinstance(rows, list) or not rows:
        raise ValueError('清单须为非空数组')
    weights = sorted(p for p in args.weights.rglob('*') if p.is_file())
    model = hashlib.sha256(json.dumps([(str(p.relative_to(args.weights)),sha(p))
                                        for p in weights]).encode()).hexdigest()
    slots = min(args.prefetch, args.threads-1, len(rows)) if len(rows)>1 else 0
    cases, seen = [], set()
    fields = {'image','heart','output','image_sha256','heart_sha256','spacing_xyz'}
    if args.geometry == 'chd1282-author-ras':
        fields.update(('shape_xyz','image_origin','label_origin','scan_id'))
    for row in rows:
        if set(row) != fields:
            raise ValueError('清单字段错误')
        case = copy(args)
        case.threads -= slots
        case.image, case.heart, case.output = (Path(row[k]) for k in ('image','heart','output'))
        case.image_sha256, case.heart_sha256 = row['image_sha256'], row['heart_sha256']
        case.spacing_xyz = row['spacing_xyz']
        if args.geometry == 'chd1282-author-ras':
            key = case.image.name.removesuffix('_image.nii.gz')
            scan = 'CHD_' + hashlib.sha256(key.encode()).hexdigest()[:16]
            if (not key or case.image.name != key + '_image.nii.gz'
                    or case.heart.name != key + '_label.nii.gz'
                    or row['scan_id'] != scan or case.output.name != scan + '.nii.gz'
                    or len(row['shape_xyz']) != 3
                    or not all(type(n) is int and n > 0 for n in row['shape_xyz'])
                    or not all(type(s) in (int, float) for s in case.spacing_xyz)
                    or any(row[k] not in ([0,0,0], [1,1,1]) for k in ('image_origin','label_origin'))):
                raise ValueError('作者清单病例、形状、原点或路径不匹配')
            case.shape_xyz = row['shape_xyz']
            case.image_origin, case.label_origin = row['image_origin'], row['label_origin']
        if (not all(p.is_absolute() for p in (case.image, case.heart, case.output))
                or not case.output.name.endswith('.nii.gz') or len(case.spacing_xyz) != 3
                or case.output.is_symlink() or not case.output.parent.is_dir()):
            raise ValueError('需要绝对路径、已有输出父目录和三轴间距')
        keys = {p.resolve() for p in (case.image,case.heart,case.output)}
        if len(keys)!=3 or keys & seen:
            raise ValueError('重复病例路径或输入输出冲突')
        seen.update(keys)
        receipt = case.output.with_suffix('.receipt.json')
        case.verify = getattr(args, 'verify', True) or receipt.exists()
        if receipt.is_symlink() or os.path.lexists(receipt) != os.path.lexists(case.output):
            raise ValueError('输出和收据不完整，保留现场')
        contract = dict(row=row, geometry=args.geometry, domain=args.reader_domain, model=model,
                        version='2.10.0', device=args.device, recipe='total-C1-S1-heart-first-v1')
        if args.geometry == 'native-lps-xy':
            contract['source'] = args.xy_source
        cases.append((case, receipt, contract))

    # 提前读取只使用本次分配的余量。队列不足时主线程直接处理当前病例。
    pending = deque()
    review = {'not_detected': [], 'fully_overlapped': []}
    with ExitStack() as leases, ThreadPoolExecutor(max(1,slots), thread_name_prefix='spine-input') as pool:
        review_file = None
        def fill(start):
            while len(pending) < slots and start+len(pending) < len(cases):
                upcoming = cases[start+len(pending)][0]
                size = 16 * int(np.prod(nib.load(upcoming.image).shape))
                ticket = leases.enter_context(ExitStack())
                if ticket.enter_context(guard.admit(size, label='spine_input', wait=False)) is None:
                    ticket.close()
                    break
                pending.append((pool.submit(prepare, upcoming), ticket))

        fill(0)
        for i,(case, receipt, contract) in enumerate(cases):
            guard.check_active()
            if pending:
                future, ticket = pending.popleft()
                prepared = future.result()
                ticket.close()
                del future
            else:
                prepared = prepare(case)
            fill(i+1)
            reused = receipt.exists()
            if reused:
                saved = json.loads(receipt.read_text(encoding='utf8'))
                record = saved['result']
                if (saved['contract'] != contract or sha(case.output) != record['output_sha256']
                        or record['image_sha256'] != case.image_sha256 or record['heart_sha256'] != case.heart_sha256
                        or record['geometry'] != case.geometry or record['working_affine'] != prepared[3].tolist()
                        or record['reused_spine'] is not False):
                    raise ValueError('既有十一类标签来源或摘要不一致')
                result = prepared[4](case.output, 11)
                original = prepared[5]
                added, overlap = record['vertebrae_voxels'], record['heart_priority_overlap']
                status = spine_status(added, overlap)
                fields = {'spine_status','detected_voxels','needs_review'}
                # 旧版只会保存新增体素大于零的结果。缺少新版状态的空收据一律拒绝。
                if not added or fields.intersection(record):
                    if (record.get('spine_status') != status or record.get('needs_review') is not (added == 0)
                            or record.get('detected_voxels') != added + overlap):
                        raise ValueError('收据缺少有效的椎骨检出状态')
                if (not np.array_equal(np.where(result==11,0,result), original)
                        or np.count_nonzero(result==11) != added or overlap > np.count_nonzero(original)):
                    raise ValueError('心脏原件或椎骨数量不一致')
                if not added:
                    np.testing.assert_array_equal(result, original)
                    empty_sha = hashlib.sha256()
                    for start in range(0, result.size, 1048576):
                        empty_sha.update(bytes(min(1048576, result.size-start)))
                    if (record['spine_sha256'] == empty_sha.hexdigest()) != (status == 'not_detected'):
                        raise ValueError('空掩膜摘要与椎骨检出状态不一致')
                del original, result
                print(json.dumps(dict(index=i, reused=True, spine_status=status)), flush=True)
            else:
                record = predict(case, prepared, guard)
                status = record['spine_status']
                with receipt.open('x',encoding='utf8') as stream:
                    json.dump(dict(contract=contract,result=record),stream,allow_nan=False)
            if status != 'merged':
                review[status].append(case.output.name)
                line = json.dumps(dict(event='spine_review', index=i, output=case.output.name,
                                       receipt=receipt.name, status=status, reused=reused,
                                       detected_voxels=record['detected_voxels'], output_sha256=record['output_sha256']))
                if review_file is None:
                    review_file = leases.enter_context((args.work/'spine-review.jsonl').open('xb'))
                data = (line+'\n').encode('utf8')
                if review_file.tell()+len(data) > 2*1024**2:
                    raise ValueError('复核清单超出2 MiB，保留已完成的收据')
                review_file.write(data)
                review_file.flush()
                print(line, flush=True)
            del prepared
    print(json.dumps(dict(event='spine_summary', cases=len(cases),
                          merged=len(cases)-sum(map(len,review.values())), review=review)), flush=True)


if __name__ == '__main__':
    main()
