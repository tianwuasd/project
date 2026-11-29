import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .space import sample,to_mm


RULE_FIELDS = {
    '01':('septal_channel_LV_RV','septal_defect_two_planes'),
    '02':('both_av_inlets_to_dominant_chamber','rudimentary_chamber_assessed'),
    '03':('atrial_septal_defect_two_planes','interatrial_channel'),
    '04':('absent_interatrial_septum','common_atrial_chamber'),
    '05':('septal_channel_LV_RV','aortic_override','RV_outflow_obstruction'),
    '06':('morphologic_RV_identity','aortic_annulus_RV_support','pulmonary_annulus_RV_support'),
    '07':('morphologic_RV_identity','morphologic_LV_identity'),
    '08':('single_truncal_root','pulmonary_branches_from_trunk','common_valve'),
    '09':('atretic_pulmonary_segment','distal_pulmonary_supply'),
    '10':('arch_lumen_interruption','proximal_arch_verified','distal_arch_verified'),
    '11':('long_segment_small_arch','qualified_arch_reference'),
    '12':('focal_isthmus_narrowing','qualified_isthmus_reference'),
    '13':('arch_crosses_right_bronchus','arch_branch_pattern_verified'),
    '15':('pulmonary_lumen_narrowing','qualified_pulmonary_reference'),
    '16':('bilateral_caval_paths','right_caval_outlet','left_caval_outlet'),
    '17':('ductal_lumen','ductal_aortic_opening','ductal_pulmonary_opening'),
    '18':('coronary_identity','coronary_origin_wrong_sinus','qualified_coronary_ostium'),
}
TERRITORIES = ('right_upper','right_middle','right_lower','left_upper','left_lower')
FIELDS = tuple(sorted({v for values in RULE_FIELDS.values() for v in values}
    | {'all_pulmonary_territories_assessable','all_pulmonary_exits_assessable'}
    | {'pulmonary_source_'+t for t in TERRITORIES}
    | {'coverage_'+key for key in RULE_FIELDS}))

SUPPORT_KEYS = tuple('anchor_'+f for f in FIELDS)+tuple(f'plane_{axis}_{f}' for axis in range(3) for f in FIELDS)


def plane_kernel(axis,width):
    return tuple(1 if i==axis else width for i in range(3))


class AnatomyFields(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv3d(24,len(FIELDS),1)
        self.global_context = nn.Linear(64,len(FIELDS))
        self.register_buffer('trained',torch.zeros(len(FIELDS)+5,dtype=torch.long))
        self.anchor = nn.Conv3d(24,3*len(FIELDS),1)
        self.plane = nn.ModuleList(nn.Sequential(
            nn.Conv3d(1,16,plane_kernel(axis,3),padding=tuple(v//2 for v in plane_kernel(axis,3))),
            nn.SiLU(),nn.Conv3d(16,len(FIELDS),1)) for axis in range(3))
        self.register_buffer('support_trained',torch.zeros(len(SUPPORT_KEYS),dtype=torch.long))

    def forward(self,features,global_context,editable,affine,roi,ct,cut):
        reduced = F.avg_pool3d(features,4)
        logits = self.local(reduced)+self.global_context(global_context)[...,None,None,None]
        field_affine = affine.clone()
        field_affine[:3,3] = to_mm(affine.new_full((3,),1.5),affine)
        field_affine[:3,:3] *= 4
        eligible = F.avg_pool3d(editable.float(),4)==1
        anchors = self.anchor(reduced).reshape(1,len(FIELDS),3,*reduced.shape[2:])
        views = []
        for axis,head in enumerate(self.plane):
            slab = ct.narrow(axis+2,2,ct.shape[axis+2]-2)
            maps = head(F.avg_pool3d(slab,plane_kernel(axis,4),stride=4))
            transform = field_affine.clone()
            transform[:3,3] += .5*affine[:3,axis]
            normal = F.normalize(torch.linalg.inv(transform[:3,:3])[axis],dim=0)
            views.append((maps,transform,normal))
        outputs = (logits,eligible,field_affine,anchors,views)
        records = []
        if self.training or not eligible.any():
            return outputs,records
        for i,name in enumerate(FIELDS):
            if not self.trained[i]:
                continue
            z = logits[0,i].masked_fill(~eligible[0,0],-torch.inf)
            peaks = (z==F.max_pool3d(z[None,None],3,1,1)[0,0]) & eligible[0,0] & (z.sigmoid()>=cut)
            indices = peaks.nonzero()
            if not len(indices):
                indices = torch.stack(torch.unravel_index(z.argmax(),z.shape))[None]
            scores = z[tuple(indices.T)]
            for number,u in enumerate(torch.argsort(scores,descending=True,stable=True)[:8]):
                point = indices[u]
                loc = tuple(point)
                xyz = to_mm(point.to(affine),field_affine)
                center = xyz+anchors[(0,i,slice(None),*loc)] if self.support_trained[i] else None
                planes = []
                for axis,(v,m,normal) in enumerate(views):
                    steps = int(self.support_trained[len(FIELDS)*(axis+1)+i])
                    if steps:
                        planes.append(dict(axis=axis,normal=normal,point_mm=to_mm(point.to(m),m),
                            score=v[(0,i,*loc)].sigmoid(),supervised_patient_steps=steps))
                records.append(dict(id=f'{roi}/{name}/{number}',field=name,score=scores[u].sigmoid(),
                    point_mm=xyz,instance_center_mm=center,support_planes=planes,
                    roi=roi,source='trained_image_field',supervised_patient_steps=int(self.trained[i])))
        return outputs,records


def anatomy_losses(out,ref,accumulate):
    logits,eligible,affine,anchors,views = out['field_maps']
    instances = {}
    for item in ref.get('anatomy_fields',[]):
        k = FIELDS.index(item['field'])
        if not item.get('reference_source') or type(item['present'])!=bool:
            raise ValueError('具名解剖字段需要带来源的明确判断')
        point = affine.new_tensor([item['point_mm']])
        z,valid = sample(logits[:,k:k+1],point,affine,eligible)
        if valid.item():
            accumulate('field_'+FIELDS[k],F.binary_cross_entropy_with_logits(z[0,0],z.new_tensor(float(item['present']))),1)
            if item.get('instance_center_mm') is not None and item.get('instance_id') not in (None,''):
                instance = item.get('instance_id')
                center = tuple(item['instance_center_mm'])
                if instance in (None,'') or len(center)!=3 or not np.isfinite(center).all() or (
                        instance in instances and instances[instance]!=center):
                    raise ValueError('具名病变实例需要一致的独立毫米中心')
                instances[instance] = center
                offset,_ = sample(anchors[:,k],point,affine,eligible)
                accumulate('anchor_'+FIELDS[k],F.smooth_l1_loss(offset[0],affine.new_tensor(center)-point[0]),1)
        for p in item.get('support_planes',[]):
            normal = affine.new_tensor(p['normal'])
            where = affine.new_tensor([p['point_mm']])
            if not p.get('reference_source') or type(p['present'])!=bool or normal.shape!=(3,) or not (
                    torch.isfinite(normal).all() and normal.norm()>0 and torch.isfinite(where).all()):
                raise ValueError('支持平面需要独立来源、有效的法线和位置')
            n = F.normalize(normal,dim=0)
            for axis,(v,m,direction) in enumerate(views):
                if abs(n@direction)<.9659 or torch.linalg.vector_norm(where-point)>out['match_mm']:
                    continue
                score,ok = sample(v[:,k:k+1],point,m,eligible)
                if ok.item():
                    accumulate(f'plane_{axis}_{FIELDS[k]}',F.binary_cross_entropy_with_logits(
                        score[0,0],score.new_tensor(float(p['present']))),1)


def inventory(branches,fields,edges,settings):
    accepted = [f for f in fields if f['score']>=settings['field_cut']]
    result = []
    for t in TERRITORIES:
        keys = set()
        evidence = []
        for f in accepted:
            if f['field']!='pulmonary_source_'+t:
                continue
            for b in branches:
                if b['structure']!='PV':
                    continue
                points = np.asarray(b['points_mm'])
                distance = np.linalg.norm(points-np.asarray(f['point_mm']),axis=1)
                if distance.min()<=settings['field_path_mm'] and b['visible'][distance.argmin()] is True:
                    keys.add(b['id'])
                    evidence.append(f)
        result.append(dict(territory=t,branches=sorted(keys),evidence=evidence))
    identified = {k for r in result for k in r['branches']}
    all_ids = {b['id'] for b in branches if b['structure']=='PV'}
    outlets = [dict(id=e['id'],branch=e['branch_id'],target=e['target'],opening_mm=e['opening_mm'],
        status='verified' if e['visible'] is True and e.get('identity_verified') else 'unresolved',
        reason=None if e['visible'] is True else 'invisible_path' if e['visible'] is False else 'unknown_visibility')
        for e in edges if e['branch_id'] in all_ids and e['canonical_id']==e['id'] and e['score']>=settings['edge_cut']]
    missing = sorted(all_ids-{e['branch'] for e in outlets})
    unresolved = [e for e in outlets if e['status']=='unresolved']
    return dict(territories=result,coverage_verified=bool(all_ids and identified==all_ids and
        any(f['field']=='all_pulmonary_territories_assessable' for f in accepted)),
        outlets=outlets,blocking_outlets=unresolved,branches_without_outlet=missing,
        all_outlets_reviewed=bool(all_ids and not missing and not unresolved and
        any(f['field']=='all_pulmonary_exits_assessable' for f in accepted)),
        image_evidence=[f for f in accepted if f['field'].startswith('all_pulmonary_')])
