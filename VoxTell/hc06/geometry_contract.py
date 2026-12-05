import hashlib
import inspect
import json
from math import isfinite
import os
from pathlib import Path
import sys
from hc06.imagechd_contract import AUTHOR_LPS_HU, validate_imagechd_source_contract

# 2026-12-03；模型未提供；先心代码助手5；共享索引实际复用CHT SourceReader，不修改头或像素。
# 2026-12-05；模型未提供；先心代码助手5；ImageCHD原头匹配与明确LPS/HU来源政策。
STRICT_AFFINE = 'strict_affine'
SHARED_INDEX_EXCEL = 'shared_index_excel'
MATCHING_AFFINE_AUTHOR_SPACING = 'matching_affine_author_spacing'


def validate_geometry_contract(*, geometry_policy=STRICT_AFFINE, dataset=None,
                               spacing_xyz=None, spacing_source=None, source_contract=None):
    if geometry_policy == AUTHOR_LPS_HU:
        validate_imagechd_source_contract(source_contract)
    elif source_contract is not None:
        raise ValueError('source_contract仅供显式ImageCHD LPS/HU政策消费')
    if geometry_policy == STRICT_AFFINE:
        if spacing_xyz is not None or spacing_source is not None:
            raise ValueError('作者间距字段只供显式数据集几何合同消费')
        return None
    if (geometry_policy, dataset) not in (
            (SHARED_INDEX_EXCEL, 'chd1282'), (MATCHING_AFFINE_AUTHOR_SPACING, 'imagechd'),
            (AUTHOR_LPS_HU, 'imagechd')):
        raise ValueError('数据集与显式几何政策不匹配')
    if not isinstance(spacing_xyz, (list, tuple)) or len(spacing_xyz) != 3:
        raise ValueError('共享索引需要冻结行的三个作者spacing_xyz')
    if any(type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in spacing_xyz):
        raise ValueError('作者间距必须为有限正数')
    if not isinstance(spacing_source, str) or not spacing_source.strip():
        raise ValueError('共享索引需要作者间距的原位来源引用')
    result = dict(dataset=dataset, geometry_policy=geometry_policy,
                  spacing_xyz=list(spacing_xyz), spacing_source=spacing_source)
    if geometry_policy == AUTHOR_LPS_HU:
        result['source_contract'] = source_contract
    return result


def require_cht_snapshot():
    package = sys.modules.get('chd_segmentation')
    selected = os.environ.get('CHD_CODE_SNAPSHOT')
    if package is None or not selected:
        raise RuntimeError('数据集几何模式需要CHT父入口已初始化的获准代码快照；本入口不创建快照')
    root = Path(selected).resolve(strict=True)
    if Path(package.__file__).resolve(strict=True) != root / 'src/chd_segmentation/__init__.py':
        raise ValueError('已导入CHT与继承的代码快照路径不同')
    record = json.loads((root / '.snapshot.json').read_text(encoding='utf-8'))
    return root, record


def inspect_native_geometry(image_path, label_path, *, geometry_policy=STRICT_AFFINE,
                            dataset=None, spacing_xyz=None, spacing_source=None, source_contract=None):
    specification = validate_geometry_contract(
        geometry_policy=geometry_policy, dataset=dataset,
        spacing_xyz=spacing_xyz, spacing_source=spacing_source, source_contract=source_contract)
    snapshot = require_cht_snapshot() if specification is not None else None
    import nibabel as nib
    import numpy as np

    validator = None
    if specification is None:
        image, label = nib.load(image_path), nib.load(label_path)
        if len(image.shape) != 3 or image.shape != label.shape:
            raise ValueError('CT与标签必须为相同shape的三维影像')
        if not np.allclose(image.affine, label.affine, atol=1e-6, rtol=0):
            raise ValueError('严格模式下CT与标签原affine不匹配')
    else:
        from chd_segmentation.preprocessing.validation import SourceReader

        source = Path(inspect.getsourcefile(SourceReader)).resolve(strict=True)
        root, record = snapshot
        name = source.relative_to(root).as_posix()
        source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        if record['files'][name] != source_sha256:
            raise ValueError('共享索引校验源码与CHT快照摘要不一致')
        validator = dict(
            name='chd_segmentation.preprocessing.validation.SourceReader.read_metadata',
            source_sha256=source_sha256, snapshot_sha=record['sha'], snapshot_digest=record['digest'],
        )
        reader = SourceReader(dict(technical=dict(roi_xyz=None)), reserve_ram_bytes=0, with_label=True)
        image, label, _, _ = reader.read_metadata(dict(
            image=str(image_path), label=str(label_path),
            geometry_policy=(MATCHING_AFFINE_AUTHOR_SPACING if geometry_policy == AUTHOR_LPS_HU else geometry_policy),
            spacing_xyz=spacing_xyz))
        if geometry_policy in (MATCHING_AFFINE_AUTHOR_SPACING, AUTHOR_LPS_HU) and not np.array_equal(
                nib.orientations.io_orientation(image.affine), nib.orientations.io_orientation(label.affine)):
            raise ValueError('ImageCHD的CT与GT读取器方向变换不同')
    delta = label.affine[:3, 3] - image.affine[:3, 3]
    return dict(
        geometry_policy=geometry_policy, specification=specification, validator=validator,
        original_shape_xyz=list(image.shape),
        original_image_affine=image.affine.tolist(), original_label_affine=label.affine.tolist(),
        header_origin_delta=delta.tolist(),
        origin_delta_in_image_basis=np.linalg.solve(image.affine[:3, :3], delta).tolist(),
        header_image_spacing_xyz=[float(value) for value in image.header.get_zooms()],
        header_label_spacing_xyz=[float(value) for value in label.header.get_zooms()],
        image_header_units=list(image.header.get_xyzt_units()),
        label_header_units=list(label.header.get_xyzt_units()),
        alignment_basis=('matching original affine' if specification is None else
                         ('CHT matching original affine atol=1e-5 and author spacing evidence'
                          if geometry_policy in (MATCHING_AFFINE_AUTHOR_SPACING, AUTHOR_LPS_HU) else
                          'CHT approved placeholder heads and shared original array index')),
        original_headers_modified=False, resampling=False, physical_registration_verified=False,
    )
