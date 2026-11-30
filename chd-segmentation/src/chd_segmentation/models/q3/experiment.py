import numpy as np
from scipy.spatial import cKDTree
from ..stunet.streaming import tiles
from ..q_route1.candidates import Candidate,_candidate
from .space import patient_affine


def candidates_for(experiment,baseline,entry,row,budget):
    if experiment['kind']=='manual_candidate_upper_bound':
        matrix = patient_affine(entry,(0,0,0),row)
        points = np.asarray(experiment['centers_mm'],dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or not 1<=len(points)<=budget or not np.isfinite(points).all():
            raise ValueError('人工机制对照中心或数量无效')
        indices = np.linalg.solve(matrix[:3,:3],(points-matrix[:3,3]).T).T
        if (indices<0).any() or (indices>np.array(entry['image'].shape[1:])-1).any():
            raise ValueError('人工候选超出实际视野')
        return [_candidate(p,'independent_manual_upper_bound') for p in indices]
    return [Candidate(tuple(r['candidate_start']),r['source'],r['task'],r['candidate_score']) for r in baseline['rois']]


def resolve_correction(request,evidence,settings):
    if evidence.get('coordinates',{}).get('space')=='author_local_mm':
        raise ValueError('作者工作坐标预测不能直接应用独立RAS毫米机制参考')
    corrected = dict(request,branch_ids=[],edge_ids=[],edge_changes={},zone_points=[],zone_radii=[])
    if request['kind']=='manual_candidate_upper_bound':
        return None
    margin = settings['tail_tau']*settings['tau_mm']
    if 'branch_id' in request:
        if 'edge_id' in request or not np.isfinite(request['radius_mm']) or request['radius_mm']<=0:
            raise ValueError('半径干预字段无效')
        key = evidence['branch_ids'].get(request['branch_id'])
        for b in evidence['branches']:
            if evidence['branch_ids'][b['id']]!=key:
                continue
            distance,i = cKDTree(b['points_mm']).query(request['point_mm'])
            if distance<=settings['match_mm']:
                corrected['branch_ids'].append(b['id'])
                corrected['zone_points'].append(b['points_mm'][i])
                corrected['zone_radii'].append(max(request['radius_mm'],b['radius_mm'][i])+margin)
    else:
        if not 0<=request['probability']<=1:
            raise ValueError('开口干预概率范围无效')
        prior = next((e for e in evidence['edges'] if e['id']==request['edge_id']),None)
        if prior is None:
            return corrected
        if np.linalg.norm(np.subtract(prior['opening_mm'],request['opening_mm']))>settings['match_mm']:
            raise ValueError('独立开口与待纠正实例不符')
        changes = {prior['canonical_id']:request['probability']}
        if 'replacement_edge_id' in request:
            alternative = next((e for e in evidence['edges'] if e['id']==request['replacement_edge_id']),None)
            if alternative is None or alternative['branch_id']!=prior['branch_id'] or alternative['canonical_id']==prior['canonical_id']:
                return corrected
            if np.linalg.norm(np.subtract(alternative['opening_mm'],request['replacement_opening_mm']))>settings['match_mm']:
                return corrected
            changes.update({prior['canonical_id']:0.,alternative['canonical_id']:request['probability']})
        for e in evidence['edges']:
            if e['canonical_id'] in changes:
                corrected['edge_ids'].append(e['id'])
                corrected['edge_changes'][e['id']] = changes[e['canonical_id']]
                corrected['zone_points'].extend(e['path_mm'])
                corrected['zone_radii'].extend([r+margin for r in e['path_radius_mm']])
    return corrected


def native_difference(before,after,matrix,change,workspace):
    zone = np.asarray(change['zone_points'])
    radii = np.asarray(change['zone_radii'])
    related = unrelated = 0
    for section in tiles(before.shape,workspace.block_bytes//128):
        with workspace.boundary():
            changed = np.argwhere(before[section]!=after[section])
            if not len(changed):
                continue
            xyz = changed + np.array([s.start for s in section])
            points = xyz@matrix[:3,:3].T+matrix[:3,3]
            near = np.zeros(len(points),bool)
            for start in range(0,len(zone),32):
                from scipy.spatial.distance import cdist
                near |= (cdist(points,zone[start:start+32])<=radii[start:start+32]).any(1)
            related += int(near.sum())
            unrelated += int((~near).sum())
    return dict(related_changed_native_voxels=related,unrelated_changed_native_voxels=unrelated,
                total_native_voxels=int(before.size))
