from pathlib import Path
from copy import deepcopy

import nibabel as nib
import numpy as np
import psutil
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

from hc06.native import PATCH_SIZE
from hc06.geometry_contract import (STRICT_AFFINE, MATCHING_AFFINE_AUTHOR_SPACING,
                                   inspect_native_geometry, validate_geometry_contract)
from hc06.supervision_contract import validate_annotation_coverage, validate_ignore_label_ids
from hc06.patch_sampling import select_patch_start
from hc06.imagechd_contract import AUTHOR_LPS_HU

# 2026-12-02；模型未提供；先心代码助手5；作者读取器/非零裁剪/ZScore，无重采样。
# 2026-12-03；模型未提供；先心代码助手5；显式局部监督与原/patch体素分母。
# 2026-12-05；模型未提供；先心代码助手5；ImageCHD原始LPS/HU政策与忽略标号有效域。
def inspect_native_volume_bytes(image_path, label_path):
    image, label = nib.load(image_path), nib.load(label_path)
    if len(image.shape) != 3 or image.shape != label.shape:
        raise ValueError('CT与GT必须为同shape三维原卷')
    resident = int(np.prod([max(axis, size) for axis, size in zip(image.shape, PATCH_SIZE)])) * 9
    return dict(original_shape_xyz=tuple(image.shape), resident_upper_bound_bytes=resident,
                load_workspace_upper_bound_bytes=int(np.prod(image.shape)) * 64 + resident)


# 2026-12-06；模型未提供；先心代码助手5；整卷仅预处理一次，只读数组可由有界LRU复用。
def load_native_volume(image_path, label_path, *, geometry_policy=STRICT_AFFINE, dataset=None,
                       spacing_xyz=None, spacing_source=None, source_contract=None):
    validate_geometry_contract(geometry_policy=geometry_policy, dataset=dataset, spacing_xyz=spacing_xyz,
                               spacing_source=spacing_source, source_contract=source_contract)
    budget = inspect_native_volume_bytes(image_path, label_path)
    memory = psutil.virtual_memory()
    if memory.available - budget['load_workspace_upper_bound_bytes'] < memory.total * .05:
        raise MemoryError('整卷读取预计工作区会侵占整机5%主存保留量')
    geometry_spec = validate_geometry_contract(
        geometry_policy=geometry_policy, dataset=dataset, spacing_xyz=spacing_xyz, spacing_source=spacing_source,
        source_contract=source_contract)
    shared_geometry = None
    if geometry_spec is not None:
        shared_geometry = inspect_native_geometry(
            image_path, label_path, geometry_policy=geometry_policy, dataset=dataset,
            spacing_xyz=spacing_xyz, spacing_source=spacing_source, source_contract=source_contract)
    reader = NibabelIOWithReorient()
    if geometry_policy == AUTHOR_LPS_HU:
        from hc06.imagechd_reader import ImageCHDAuthorReader
        reader = ImageCHDAuthorReader(spacing_xyz=spacing_xyz, spacing_source=spacing_source,
                                     source_contract=source_contract)
    image, image_props = reader.read_images([str(Path(image_path).resolve(strict=True))])
    label, label_props = reader.read_seg(str(Path(label_path).resolve(strict=True)))
    if label.shape != image.shape:
        raise ValueError('CT与标签经同一作者读取器处理后shape不一致')
    for key in ('original_affine', 'reoriented_affine'):
        image_affine = image_props['nibabel_stuff'][key]
        label_affine = label_props['nibabel_stuff'][key]
        if shared_geometry is None:
            if not np.allclose(image_affine, label_affine, atol=1e-6, rtol=0):
                raise ValueError(f'CT与标签的{key}不匹配；不自动修正')
        elif geometry_policy in (MATCHING_AFFINE_AUTHOR_SPACING, AUTHOR_LPS_HU):
            # SourceReader已核原affine和相同方向变换；翻转后的原点误差不另设更严门槛。
            continue
        elif not np.array_equal(image_affine[:3, :3], label_affine[:3, :3]):
            raise ValueError(f'共享索引的{key}轴矩阵不一致')
    if not np.isfinite(image).all() or not np.isfinite(label).all():
        raise ValueError('CT或标注出现非有限体素')
    values, counts = np.unique(label, return_counts=True)
    label_counts_original = dict(zip(values.tolist(), counts.tolist()))
    original_voxels = label.size
    original_shape = image.shape[1:]
    image, _, bbox = crop_to_nonzero(image, None)
    label = label[(slice(None), *(slice(start, stop) for start, stop in bbox))]
    image = ZScoreNormalization(intensityproperties={}).run(image.astype(np.float32), None)
    cropped_shape = image.shape[1:]
    padding = [(0, max(0, size - actual)) for actual, size in zip(cropped_shape, PATCH_SIZE)]
    image_valid = np.pad(np.ones((1, *cropped_shape), dtype=bool), [(0, 0), *padding])
    image = np.pad(image, [(0, 0), *padding])
    label = np.pad(label, [(0, 0), *padding], constant_values=-1)
    arrays = dict(image=np.ascontiguousarray(image), label=np.ascontiguousarray(label),
                  image_valid=np.ascontiguousarray(image_valid))
    for array in arrays.values():
        array.setflags(write=False)
    resident_bytes = sum(array.nbytes for array in arrays.values())
    if resident_bytes > budget['resident_upper_bound_bytes']:
        raise MemoryError('整卷实际驻留超出头信息准入上界')
    geometry = dict(
        reader='NibabelIOWithReorient', tensor_axes='C,reverse-of-RAS-spatial-order',
        original_reader_shape=tuple(original_shape), crop_bbox=bbox,
        cropped_shape=tuple(cropped_shape), pad_after=tuple(pair[1] for pair in padding),
        props=image_props, normalization='crop_to_nonzero then ZScoreNormalization; no resampling',
        geometry_policy=geometry_policy, source_geometry=shared_geometry)
    return dict(**arrays, geometry=geometry, label_counts_original=label_counts_original,
                original_voxels=original_voxels, resident_bytes=resident_bytes, budget=budget)


def sample_native_patch(volume_record, *, label_ids, known, annotation_coverage, annotated_voxels=None,
                        crop_start=None, crop_seed=None, ignore_label_ids=()):
    supervision = validate_annotation_coverage(
        label_ids, known, annotation_coverage=annotation_coverage, annotated_voxels=annotated_voxels)
    ignore_label_ids = validate_ignore_label_ids(ignore_label_ids, label_ids=label_ids, supervision=supervision)
    image, label, image_valid = (volume_record[key] for key in ('image', 'label', 'image_valid'))
    if any(array.flags.writeable or not array.flags.c_contiguous for array in (image, label, image_valid)):
        raise ValueError('整卷缓存必须是只读连续数组')
    histogram = volume_record['label_counts_original']
    ignored_original_voxels = sum(histogram.get(index, 0) for index in ignore_label_ids)
    original_counts = None
    if supervision is not None:
        original_positive = histogram.get(label_ids[0], 0)
        original_negative = sum(histogram.get(index, 0) for index in supervision['negative_label_ids'])
        original_counts = dict(
            total_voxels=volume_record['original_voxels'], positive_voxels=original_positive,
            negative_voxels=original_negative,
            ignored_voxels=volume_record['original_voxels'] - original_positive - original_negative,
            padding_voxels=0, image_valid_voxels=volume_record['original_voxels'])
    crop_start = select_patch_start(image.shape[1:], PATCH_SIZE, crop_start=crop_start, crop_seed=crop_seed)
    selection = (slice(None), *(slice(start, start + size) for start, size in zip(crop_start, PATCH_SIZE)))
    patch_label = label[selection][0]
    patch_image_valid = image_valid[selection]
    loss_valid = patch_image_valid
    ignored_patch_voxels = 0
    if ignore_label_ids:
        ignored = np.isin(label[selection], ignore_label_ids)
        ignored_patch_voxels = int(np.count_nonzero(ignored & patch_image_valid))
        loss_valid = loss_valid & ~ignored
    patch_counts = None
    if supervision is not None:
        supervision_valid = np.isin(label[selection], [label_ids[0], *supervision['negative_label_ids']])
        loss_valid = loss_valid & supervision_valid
        positive = int(np.count_nonzero((patch_label == label_ids[0]) & loss_valid[0]))
        negative = int(np.count_nonzero(np.isin(patch_label, supervision['negative_label_ids']) & loss_valid[0]))
        actual = int(np.count_nonzero(patch_image_valid))
        patch_counts = dict(
            total_voxels=patch_label.size, positive_voxels=positive, negative_voxels=negative,
            ignored_voxels=actual - positive - negative,
            padding_voxels=patch_label.size - actual, image_valid_voxels=actual,
        )
        if not positive or not negative:
            raise ValueError(f'局部监督patch必须包含有效正负体素：original={original_counts}; patch={patch_counts}')
    targets = np.stack([patch_label == index for index in label_ids])
    batch = dict(
        image=torch.from_numpy(np.array(image[selection][None], copy=True, order='C')),
        targets=torch.from_numpy(targets[None]),
        known=torch.tensor([known], dtype=torch.bool),
        valid_voxels=torch.from_numpy(np.array(loss_valid[None], copy=True, order='C')),
    )
    geometry = deepcopy(volume_record['geometry'])
    geometry.update(
        patch_start=tuple(crop_start), crop_seed=crop_seed, patch_shape=PATCH_SIZE,
        annotation_coverage=annotation_coverage,
        supervision=dict(
            specification=supervision, original_counts=original_counts, patch_counts=patch_counts,
            ignore_label_ids=ignore_label_ids, ignored_original_voxels=ignored_original_voxels,
            ignored_patch_voxels=ignored_patch_voxels, loss_valid_voxels=int(np.count_nonzero(loss_valid)),
            image_valid_definition='real image voxels, excluding padding',
            loss_valid_definition=('image_valid AND label not ignored' if supervision is None else
                                   'image_valid AND label not ignored AND trusted positive-or-negative annotated voxels'),
        ),
    )
    return batch, geometry


def prepare_native_patch(image_path, label_path, *, label_ids, known,
                         annotation_coverage, crop_start=None, annotated_voxels=None,
                         geometry_policy=STRICT_AFFINE, dataset=None, spacing_xyz=None, spacing_source=None,
                         crop_seed=None, source_contract=None, ignore_label_ids=()):
    if crop_start is not None and crop_seed is not None:
        raise ValueError('crop_start与crop_seed互斥')
    supervision = validate_annotation_coverage(label_ids, known, annotation_coverage=annotation_coverage,
                                               annotated_voxels=annotated_voxels)
    validate_ignore_label_ids(ignore_label_ids, label_ids=label_ids, supervision=supervision)
    record = load_native_volume(image_path, label_path, geometry_policy=geometry_policy, dataset=dataset,
                                spacing_xyz=spacing_xyz, spacing_source=spacing_source, source_contract=source_contract)
    return sample_native_patch(record, label_ids=label_ids, known=known, annotation_coverage=annotation_coverage,
        annotated_voxels=annotated_voxels, crop_start=crop_start, crop_seed=crop_seed, ignore_label_ids=ignore_label_ids)
