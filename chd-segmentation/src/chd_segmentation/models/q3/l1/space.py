# 2026-11-30｜GPT-6｜代码助手2｜复用统一预处理的工作坐标及原数组映射。
import numpy as np

from ..space import patient_affine,source_index_affine


VERSION = 'q3-l1-working-affine-v1'
SUPERVISION = 'imagechd-annotation-aware-fields-v1'


def working_source(entry,row):
    if row['geometry_policy']!='matching_affine_author_spacing':
        raise ValueError('L1工作坐标需要ImageCHD既有统一预处理合同')
    matrix = np.asarray(entry['working_affine'],dtype=np.float64)
    spacing = np.asarray(entry['spacing_xyz'],dtype=np.float64)
    if matrix.shape!=(4,4) or spacing.shape!=(3,) or not np.isfinite(matrix).all() or not np.isfinite(spacing).all() or (
            (spacing<=0).any() or not np.allclose(matrix[3],[0,0,0,1]) or
            abs(np.linalg.det(matrix[:3,:3]))<1e-12 or
            not np.allclose(np.linalg.norm(matrix[:3,:3],axis=0),spacing,rtol=.001,atol=1e-6)):
        raise ValueError('统一预处理工作矩阵与逐例毫米间距不一致')
    return matrix


def local_affine(entry,start,row):
    if row['geometry_policy']=='matching_affine_author_spacing':
        return working_source(entry,row) @ source_index_affine(entry,start)
    return patient_affine(entry,start,row)


def coordinate_contract(config,prepared):
    if prepared['dataset']=='imagechd' and config.get('localizer',{}).get('mode')=='landmark_l1':
        return dict(version=VERSION,space='author_local_mm',units='mm',source='unified_preprocessing.working_affine',
                    origin='working_affine_translation',spacing='manifest.spacing_xyz',patient_ras_verified=False)
    return {}
