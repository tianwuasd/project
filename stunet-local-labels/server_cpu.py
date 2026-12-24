# 2026-12-17 先心代码助手1-2，服务器单次准入，逐例只处理图像。
from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from chd_segmentation.acceleration import ResourceDemand, ResourceSession, RuntimeRequest
from chd_segmentation.acceleration.host import host_capacity
from chd_segmentation.acceleration.legacy import SessionGuard
from chd_segmentation.models.stunet.preprocess import StunetTransform
from chd_segmentation.models.stunet.streaming import (
    BlockWorkspace, SourceReader, compute_new_shape, local_image, resample,
)


@contextmanager
def admitted(args, run, config):
    facts = host_capacity()
    threads = min(args.threads, max(1, int(facts['cores']*.95)))
    resources = dict(run['config']['resources'])
    cuda = args.device == 'cuda'
    resources.update(device=args.device, gpu_ids=None, gpu_count=1, min_gpus=None, batch_layout=None,
                     cpu_processes=1, cpu_threads=threads, cpu_fraction=.95, cache_bytes=0,
                     workers=1, readers=1, memory_policy='host_fraction', ram_fraction=.95,
                     memory_margin_fraction=0., reserve_ram_bytes=max(2**30, int(facts['total_bytes']*.05)))
    if cuda:
        resources.update(precision='fp32', share=False, wait_seconds=None, max_wait=None)
    request = RuntimeRequest(config['run_dir'], 'prediction', args.registry.resolve(strict=True),
                             config['run_dir'], resources, ResourceDemand(workspace_bytes=args.ram_bytes,
                             cpu_slots=threads, allow_partial_cpu=True, gpu_count=int(cuda),
                             local_batches=[1] if cuda else None))
    with ResourceSession(request) as session, SessionGuard(session.handle) as guard:
        if cuda:
            gpu, = session.allocation.gpus
            if torch.cuda.is_initialized():
                raise RuntimeError('准入前已初始化 CUDA，不能安全选择设备')
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
            print(dict(gpu_uuid=gpu['uuid'], physical_index=gpu['index']), flush=True)
        actual = session.allocation.cpu_threads
        # 预取与推理共用一个资源会话。给主线程留出计算和还原空间。
        limit = min(actual // 2, int(session.capacity) // (4 * args.block_bytes))
        slots = min(args.prefetch, len(args.case), limit) if cuda else 0
        per_case = max(1, limit // slots) if slots else actual
        foreground = actual - slots * per_case
        torch.set_num_threads(foreground)
        session.handle.state.update(cpu_slots=actual, case_slots=max(1, slots))
        settings = dict(run['config']['preprocessing'])
        settings.update(auto_blocks=True, block_bytes=args.block_bytes, read_block_bytes=args.block_bytes,
                        max_block_bytes=args.block_bytes, max_case_threads=per_case)
        config.update(resource_handle=session.handle, resources=resources, preprocessing=settings,
                      technical=dict(roi_xyz=None))
        config['prefetch'] = slots
        print(dict(cpu_threads=actual, ram_bytes=session.capacity, device=args.device,
                   prefetch=slots, per_case=per_case, foreground=foreground), flush=True)
        yield guard


class NativeWhole(StunetTransform):
    """仅供显式 --compare-image 使用，整图与分块都在非零裁剪前转换。"""
    def read_case(self, row):
        data, seg, image, spacing, roi, seconds = super().read_case(row)
        if row['geometry_policy'] != 'native_lps' or seg is not None:
            raise ValueError('原生 HU 整图对照仅允许无标签输入')
        return np.asarray(data, dtype=np.float32) + 1024., seg, image, spacing, roi, seconds


def prepare(prepared, row, config, guard, cleanup):
    began = perf_counter()
    ws = BlockWorkspace(Path(config['work_root'])/'image-work', config, guard, row['case_id'])
    cleanup.callback(ws.close)
    reader = SourceReader(prepared, config['resources']['reserve_ram_bytes'], with_label=False,
                          log_dir=config['run_dir'], logging=config['logging'])
    with ws.allocation(65536, 'metadata'):
        native, _, spacing, roi = reader.read_metadata(row)
    image = local_image(native, Path(row['image']), 'image', ws)
    plan = prepared['plan']
    cfg = plan['configurations']['3d_fullres']
    if cfg['normalization_schemes'] != ['CTNormalization']:
        raise ValueError('模型需要原始 CTNormalization 计划')
    order = plan['transpose_forward']
    xyz = tuple(end-start for start,end in roi)
    shape = np.asarray(xyz[::-1])[order]
    data = ws.create('source', tuple(shape), np.float32)
    lower, upper = shape.copy(), np.zeros(3, dtype=int)
    lo, hi = np.inf, -np.inf
    native_hu = row['geometry_policy'] == 'native_lps'
    xy = row.get('native_xy', False)
    if xy:
        from prepare_inputs import xy_block, xy_affine
        if not native_hu or tuple(native.shape) != xyz or any(a != 0 for a, _ in roi):
            raise ValueError('XY 推理要求完整原始 HU 网格')
    # 填充内部孔洞不改变非零外接框；原CT标准化不使用孔洞掩膜。
    for part in ws.blocks(xyz, 40, label='read_decompress'):
        src = tuple(slice(s.start+a, s.stop+a) for s,(a,_) in zip(part, roi))
        tile = np.asarray(image.dataobj[src], dtype=np.float32)
        if xy:
            tile, part = xy_block(tile, part, xyz)
        tile = tile.transpose(2,1,0).transpose(order)
        if not np.isfinite(tile).all():
            raise ValueError('原图含非有限值')
        lo, hi = min(lo, float(tile.min())), max(hi, float(tile.max()))
        if native_hu:
            # NIfTI 代理已应用 slope/inter。仅补训练域偏置，不变更原始文件。
            tile = tile + np.float32(1024.)
        target = tuple(part[::-1][i] for i in order)
        data[target] = tile
        for axis in range(3):
            indexes = np.flatnonzero(tile.any(axis=tuple(i for i in range(3) if i != axis)))
            if indexes.size:
                lower[axis] = min(lower[axis], target[axis].start+indexes[0])
                upper[axis] = max(upper[axis], target[axis].start+indexes[-1]+1)
        del tile
    if native_hu and lo >= 0:
        raise ValueError('全图无负 HU，需复核是否已偏移，禁止自动重复转换')
    if lo == hi or np.any(lower >= upper):
        raise ValueError('原图无灰度变化或裁剪为空')
    ws.release_raw_pages()
    read_seconds = perf_counter()-began
    stats = plan['foreground_intensity_properties_per_channel']['0']
    normalized = ws.create('normalized', tuple(upper-lower), np.float32)
    for part in ws.blocks(normalized.shape, 24, label='normalize'):
        src = tuple(slice(s.start+b, s.stop+b) for s,b in zip(part,lower))
        block = np.array(data[src], copy=True)
        np.clip(block, stats['percentile_00_5'], stats['percentile_99_5'], out=block)
        block -= stats['mean']
        block /= max(stats['std'], 1e-8)
        normalized[part] = block
        del block
    ws.drop('source')
    current = spacing[::-1][order]
    target_shape = compute_new_shape(normalized.shape, current, cfg['spacing'])
    if config.get('xy_resident'):
        # 2026-12-24 科研助手1-2。重采样结果跨越预处理和预测，按病例持有主存额度。
        if not xy or config['prefetch']:
            raise ValueError('常驻图像需要单例 XY 输入')
        size = 4 * int(np.prod(target_shape, dtype=np.int64))
        ticket = cleanup.enter_context(guard.admit(size, label='xy_image', wait=False))
        if ticket is None:
            raise MemoryError('未获得重采样图像的主存额度')
        values = np.empty((1,*target_shape), dtype=np.float32)
    else:
        values = ws.create('result-image', (1,*target_shape), np.float32)
    resample(normalized, values[0], current, cfg['spacing'], cfg['resampling_fn_data_kwargs'], False, ws)
    ws.drop('normalized')
    ws.execution.close()
    ws.execution = None
    affine = native.affine.copy()
    if xy:
        affine = xy_affine(affine, xyz)
    if row['geometry_policy'] == 'shared_index_excel':
        affine = np.diag([*spacing,1.])
    else:
        affine[:3,:3] *= spacing/np.linalg.norm(affine[:3,:3],axis=0)
    properties = dict(spacing=spacing[::-1].tolist(), shape_before_cropping=shape.tolist(),
                      bbox_used_for_cropping=np.column_stack((lower,upper)).tolist(),
                      shape_after_cropping_and_before_resampling=(upper-lower).tolist())
    return dict(case_id=row['case_id'], image=values, label=None, unknown_classes=[], properties=properties,
                source_shape_xyz=list(native.shape), source_affine=native.affine.tolist(),
                source_units=native.header.get_xyzt_units()[0], working_affine=affine.tolist(),
                spacing_xyz=spacing.tolist(), roi_xyz=roi,
                **({'reader_min_max_hu': [lo, hi]} if native_hu else {}),
                timing=dict(read_decompress_seconds=read_seconds,
                deterministic_transform_seconds=perf_counter()-began-read_seconds))
