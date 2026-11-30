import numpy as np
import torch
from torch.nn import functional as F

from ..q_route1.events import CLASSES


LABELS = ('background','LV','RV','LA','RA','AO','PA','Myo','SVC','IVC','PV')
VESSELS = ('AO','PA','PV','SVC','IVC')


def channel_order(dataset_json):
    labels = dataset_json['labels']
    if set(labels) != set(LABELS) or set(labels.values()) != set(range(11)):
        raise ValueError('Q3-A 需要具名的十类全心标签与背景')
    order = sorted(labels, key=labels.get)
    return order, [CLASSES.index(name) for name in order]


def source_index_affine(entry, start):
    plan = entry['source_plan']
    props = entry['properties']
    forward = np.asarray(plan['transpose_forward'])
    if sorted(forward.tolist()) != [0,1,2]:
        raise ValueError('来源轴序无效')
    # prepared 的第 i 轴对应 native ZYX 的 forward[i] 轴。
    permute = np.eye(3)[::-1] @ np.eye(3)[forward].T
    before = np.asarray(props['shape_after_cropping_and_before_resampling'])
    scale = before / np.asarray(entry['image'].shape[1:])
    crop = np.asarray(props['bbox_used_for_cropping'])[:,0]
    roi = np.asarray(entry['roi_xyz'])[:,0]
    local = np.eye(4)
    local[:3,:3] = permute @ np.diag(scale)
    local[:3,3] = roi + permute @ (crop + (np.asarray(start)+.5)*scale-.5)
    return local


def patient_affine(entry, start, row):
    matrix = source_affine_mm(entry,row) @ source_index_affine(entry,start)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3,:3]))<1e-12:
        raise ValueError('局部至患者毫米的仿射无效')
    return matrix


def source_affine_mm(entry,row):
    if row['geometry_policy']=='shared_index_excel':
        registered = row.get('patient_geometry') or {}
        if not registered.get('source') or registered.get('space')!='NIfTI_RAS_mm':
            raise ValueError('方案A缺少可核实的患者方向及原点：'+entry['case_id'])
        physical = np.asarray(registered['source_xyz_to_mm'],dtype=np.float64)
        if physical.shape!=(4,4) or not np.allclose(physical[3],[0,0,0,1]) or not np.allclose(
                np.linalg.norm(physical[:3,:3],axis=0),entry['spacing_xyz'],rtol=.001):
            raise ValueError('患者毫米配准与原图索引或登记间距不符')
    else:
        units = {'mm':1.,'meter':1000.,'micron':.001}
        if entry['source_units'] not in units:
            raise ValueError('独立RAS毫米参考需要明确的源单位及患者坐标登记；当前单位：'+str(entry['source_units']))
        physical = np.asarray(entry['source_affine'], dtype=np.float64).copy()
        physical[:3] *= units[entry['source_units']]
    if physical.shape!=(4,4) or not np.isfinite(physical).all() or abs(np.linalg.det(physical[:3,:3])) < 1e-12:
        raise ValueError('原图至患者毫米的仿射无效')
    return physical


def to_mm(points, matrix):
    return points @ matrix[:3,:3].T + matrix[:3,3]


def sample(feature, points, affine, valid):
    if not len(points):
        return feature.new_empty((0,feature.shape[1])), points.new_empty(0,dtype=torch.bool)
    voxel = torch.linalg.solve(affine[:3,:3],(points-affine[:3,3]).T).T
    size = voxel.new_tensor(feature.shape[-3:])
    grid = ((2*voxel+1)/size-1).flip(-1).reshape(1,-1,1,1,3)
    values = F.grid_sample(feature.float(),grid.float(),align_corners=False)[0,:,:,0,0].T
    coverage = F.grid_sample(valid.float(),grid.float(),align_corners=False)[0,0,:,0,0]
    return values, ((voxel>=-1e-4)&(voxel<=size-1+1e-4)).all(-1) & (coverage>.999)
