from monai.data.utils import compute_importance_map, dense_patch_slices
import numpy as np
import torch

from ..models.stunet.streaming import tiles
from .blocks import window_inputs
from .frozen_windows import batch_diagnostics, weighted_windows


def candidate_window_plan(shape, patch, starts, size, overlap):
    # 2026-12-03｜模型未提供｜代码助手1-2｜候选始终筛选完整原图窗口。
    shape, patch = tuple(map(int, shape)), tuple(map(int, patch))
    if len(shape) != 3 or len(patch) != 3 or min(*shape, *patch) < 1 or not 0 <= overlap < 1:
        raise ValueError('候选概率需要有效三维网格及重叠比例')
    if size != 128 or not 0 <= len(starts) <= 24 or any(len(start) != 3 for start in starts):
        raise ValueError('候选概率需要至多24个128立方区域')
    padded = tuple(max(n, p) for n, p in zip(shape, patch))
    before = tuple((p-n)//2 for n, p in zip(shape, padded))
    intervals = tuple(p if p == n else max(1, int(p*(1-overlap))) for p, n in zip(patch, padded))
    windows = dense_patch_slices(padded, patch, intervals)
    regions = []
    for start in starts:
        low = tuple(max(0, int(s)) for s in start)
        high = tuple(min(n, int(s)+size) for s, n in zip(start, shape))
        if any(b <= a for a, b in zip(low, high)):
            raise ValueError('候选有效区域不与影像相交')
        regions.append((tuple(a+b for a, b in zip(low, before)),
                        tuple(a+b for a, b in zip(high, before))))
    return dict(shape=shape, padded=padded, before=before, patch=patch,
                intervals=intervals, windows=windows, regions=regions)


def intersection(window, region, start, before):
    low, high = region
    left = tuple(max(w.start, a) for w, a in zip(window, low))
    right = tuple(min(w.stop, b) for w, b in zip(window, high))
    if any(b <= a for a, b in zip(left, right)):
        return None
    source = tuple(slice(a-w.start, b-w.start) for a, b, w in zip(left, right, window))
    target = tuple(slice(a-s-pad, b-s-pad) for a, b, s, pad in zip(left, right, start, before))
    return source, target


def candidate_probabilities(image, model, patch, starts, options, device, workspace, consume, *, group_size):
    size, classes = 128, 11
    plan = candidate_window_plan(image.shape[1:], patch, starts, size, options['overlap'])
    if not starts:
        return dict(original_windows=len(plan['windows']), evaluated_windows=0, selected_windows=0,
                    source_read_voxels=0, window_input_bytes=0, repeated_window_evaluations=0, group_size=0)
    if type(group_size) is not int or not 1 <= group_size <= len(starts):
        raise ValueError('候选概率分组数量无效')
    batch = options['window_batch']
    state, report = batch_diagnostics(workspace, device, batch)
    weight = compute_importance_map(tuple(patch), mode=options['blend'], device=device, dtype=torch.float32)
    cpu_weight = weight.cpu().numpy()
    evaluated = selected_count = source_read_voxels = window_input_bytes = 0
    unique_windows = set()
    input_seconds = network_seconds = merge_seconds = 0.
    for first in range(0, len(starts), group_size):
        indices = list(range(first, min(first+group_size, len(starts))))
        selected = [window for window in plan['windows'] if any(
            intersection(window, plan['regions'][i], starts[i], plan['before']) is not None for i in indices)]
        selected_count += len(selected)
        unique_windows.update(tuple(s.start for s in window) for window in selected)
        sums = workspace.create('logits', (len(indices), classes, size, size, size), np.float32)
        counts = workspace.create('counts', (len(indices), size, size, size), np.float32)
        safe_batch = state['safe_window_batch']
        for offset in range(0, len(selected), batch):
            sections = selected[offset:offset+batch]
            with workspace.boundary(), torch.inference_mode():
                began = perf_counter()
                array = window_inputs(image, sections, plan['before'], plan['shape'])
                input_seconds += perf_counter()-began
                window_input_bytes += array.nbytes
                source_read_voxels += sum(math.prod(max(0, min(n,s.stop-b)-max(0,s.start-b))
                    for s,b,n in zip(window,plan['before'],plan['shape'])) for window in sections)
                began = perf_counter()
                for cursor, weighted, safe_batch in weighted_windows(array, model, weight, device, classes,
                        tuple(patch), safe_batch, retry_oom=options.get('adaptive', False), report=report):
                    network_seconds += perf_counter()-began
                    began = perf_counter()
                    for section, values in zip(sections[cursor:cursor+len(weighted)], weighted):
                        for local, index in enumerate(indices):
                            overlap = intersection(section, plan['regions'][index], starts[index], plan['before'])
                            if overlap is not None:
                                source, target = overlap
                                sums[(local, slice(None), *target)] += values[(slice(None), *source)]
                                counts[(local, *target)] += cpu_weight[source]
                        evaluated += 1
                    merge_seconds += perf_counter()-began
                    began = perf_counter()
                del array, weighted, values
            workspace.progress('sparse_windows', offset+len(sections), len(selected),
                candidate_group=first//group_size, original_windows=len(plan['windows']), **state)
        voxels = max(1, workspace.block_bytes//(classes*16+32))
        for local, index in enumerate(indices):
            for section in tiles((size,)*3, voxels):
                with workspace.boundary():
                    coords = np.ix_(*(np.arange(s.start, s.stop)+a for s, a in zip(section, starts[index])))
                    valid = np.ones(tuple(s.stop-s.start for s in section), dtype=bool)
                    for coord, n in zip(coords, plan['shape']):
                        valid &= (coord >= 0) & (coord < n)
                    denominator = np.array(counts[(local, *section)], copy=True)
                    if not np.all(denominator[valid] > 0):
                        raise ValueError('原滑窗未覆盖全部候选有效体素')
                    values = np.array(sums[(local, slice(None), *section)], copy=True)
                    values /= np.where(valid, denominator, 1)
                    if not np.isfinite(values).all():
                        raise FloatingPointError('候选概率累积出现非有限值')
                    result = torch.from_numpy(values).softmax(0).numpy()
                    result *= valid[None]
                    result[0] += ~valid
                    consume(index, section, result)
                    del result, values, denominator, valid, coords
            workspace.progress('sparse_candidates', index+1, len(starts), **state)
        workspace.drop(counts)
        workspace.drop(sums)
        del counts, sums
    return dict(original_windows=len(plan['windows']), evaluated_windows=evaluated,
                selected_windows=selected_count, group_size=group_size,
                repeated_window_evaluations=evaluated-len(unique_windows), source_read_voxels=source_read_voxels,
                window_input_bytes=window_input_bytes, input_seconds=input_seconds,
                network_seconds=network_seconds, merge_seconds=merge_seconds,
                padded=list(plan['padded']), before=list(plan['before']), intervals=list(plan['intervals']),
                **state)
import math
from time import perf_counter

