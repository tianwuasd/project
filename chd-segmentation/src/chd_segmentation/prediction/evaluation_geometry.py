from pathlib import Path

import nibabel as nib
import numpy as np

from ..artifacts.store import file_digest
from ..preprocessing.validation import validate_source_geometry


def require_evaluation_geometry(prediction, reference, reference_path, source, export_space, boundary):
    if len(prediction.shape) != 3 or len(reference.shape) != 3:
        raise ValueError('评价预测与标签必须是三维')
    if prediction.shape != reference.shape:
        raise ValueError('评价标签与预测原图尺寸不同')
    if source is None or source['geometry_policy'] == 'matching_affine_author_spacing':
        if not np.allclose(prediction.affine, reference.affine, rtol=0, atol=1e-5):
            raise ValueError('评价标签与预测空间不同：'
                             + str(dict(prediction_affine=prediction.affine.tolist(),
                                        reference_affine=reference.affine.tolist())))
        return dict(geometry_policy='matching_affine_author_spacing',alignment='matching_affine')
    if source['geometry_policy'] != 'shared_index_excel':
        raise ValueError('评价缺少已确认的空间对应规则')
    if Path(source['label']).resolve() != Path(reference_path).resolve():
        raise ValueError('评价标签路径与来源合同不同')
    fingerprints = source.get('sha256', {})
    for kind in ('image', 'label'):
        expected = fingerprints.get(kind)
        if not expected or file_digest(source[kind], boundary=boundary) != expected:
            raise ValueError('共享索引评价的原始文件与冻结SHA不同：' + kind)
    image = nib.load(source['image'])
    delta = validate_source_geometry(image, reference, source['geometry_policy'])
    if prediction.shape != image.shape:
        raise ValueError('评价预测与原始CT网格尺寸不同')
    if export_space == 'source':
        expected_affine = image.affine
    elif export_space == 'working':
        spacing = np.asarray(source['spacing_xyz'], dtype=np.float32).astype(float)
        expected_affine = np.diag([*spacing, 1.])
    else:
        raise ValueError('评价预测未声明已支持的输出空间')
    if not np.allclose(prediction.affine, expected_affine, rtol=0, atol=1e-5):
        raise ValueError('评价预测不在已声明的原CT数组网格：'
                         + str(dict(export_space=export_space,prediction_affine=prediction.affine.tolist(),
                                    expected_affine=expected_affine.tolist())))
    return dict(geometry_policy='shared_index_excel',alignment='shared_voxel_index',
                export_space=export_space,source_reference_origin_delta=delta,
                source_sha256=fingerprints,source_affine=image.affine.tolist(),
                reference_affine=reference.affine.tolist(),prediction_affine=prediction.affine.tolist())
