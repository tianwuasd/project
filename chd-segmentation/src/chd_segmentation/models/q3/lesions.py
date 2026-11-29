from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist


READOUT_VERSION = 'q3-a-compatible-lesions-v3'


def supporting_planes(record,cut,tolerance):
    point = np.asarray(record['point_mm'])
    return [p for p in record['support_planes'] if p['score']>=cut and
            abs((point-np.asarray(p['point_mm']))@p['normal'])<=tolerance]


def verified_crossing(planes,sites,tolerance):
    for a,b in combinations(planes,2):
        if abs(np.dot(a['normal'],b['normal']))>.866:
            continue
        if all(np.max(np.abs((sites-p['point_mm'])@p['normal']))<=tolerance for p in (a,b)):
            return [a,b]
    return []


def best_compatible(rule,required,anchor,options,supports,openings,settings,branches):
    tol,cut = settings['match_mm'],settings['field_cut']
    if anchor['field']!=required[0]:
        return None
    choices = []
    for k in required:
        source = [anchor] if k==required[0] else options[k]
        candidates = [f for f in source if f['score']>=cut and supports[f['id']] and
                      (f['id'] not in openings or openings[f['id']])]
        if not candidates:
            return None
        choices.append(sorted(candidates,key=lambda f:(-f['score'],f['id'])))
    remaining = [sum(c[0]['score'] for c in choices[i:]) for i in range(len(choices)+1)]
    best_score,best = -1.,None
    measured_rule = rule in ('11','12','15')
    supported_branches = set()
    unresolved_measure = None

    def visit(records,score):
        nonlocal best_score,best,unresolved_measure
        depth = len(records)
        if depth==len(choices):
            crossing = []
            if rule in ('01','03'):
                defect = next(f for f in records if f['field'].endswith('_two_planes'))
                crossing = verified_crossing(supports[defect['id']],np.asarray([f['point_mm'] for f in records]),tol)
                if not crossing:
                    return
            selected = {f['field']:f for f in records}
            measurement = None
            if measured_rule:
                measurement = lesion_caliber(rule,required,selected,branches,settings)
                supported_branches.update(measurement.get('candidate_branch_ids',[]))
                if measurement['status']=='unknown':
                    if measurement.get('candidate_branch_ids'):
                        unresolved_measure = (selected,crossing,measurement)
                    return
                supported_branches.add(measurement['branch'])
            if score>best_score:
                best_score,best = score,(selected,crossing,measurement)
            return
        for f in choices[depth]:
            new_score = score+f['score']
            if not measured_rule and new_score+remaining[depth+1]<=best_score:
                break
            if any(np.linalg.norm(np.subtract(f['instance_center_mm'],r['instance_center_mm']))>tol for r in records):
                continue
            if rule in ('01','03') and any(np.linalg.norm(np.subtract(f['point_mm'],r['point_mm']))>tol for r in records):
                continue
            visit([*records,f],new_score)
    visit([],0.)
    if len(supported_branches)>1:
        selected,crossing,_ = best or unresolved_measure
        return selected,crossing,dict(status='unknown',reason='ambiguous_same_lesion_branches',
                                    candidate_branch_ids=sorted(supported_branches))
    return best


def lesion_interval(branch,field,eligible,settings,minimum):
    points = np.asarray(branch['points_mm'])
    tol = settings['match_mm']
    planes = supporting_planes(field,settings['field_cut'],tol)
    if not planes:
        return [],'unverified_measurement_plane'
    distance = np.linalg.norm(points-field['point_mm'],axis=1)
    on_plane = np.logical_or.reduce([abs((points-p['point_mm'])@p['normal'])<=tol for p in planes])
    indices = np.flatnonzero(np.asarray(eligible)&(distance<=tol)&on_plane)
    groups = [g for g in np.split(indices,np.flatnonzero(np.diff(indices)!=1)+1) if len(g)>1 and
              np.linalg.norm(np.diff(points[g],axis=0),axis=1).sum()>=minimum]
    if not groups:
        return [],'no_contiguous_qualified_interval_at_plane'
    groups.sort(key=lambda g:distance[g].min())
    if len(groups)>1 and np.isclose(distance[groups[0]].min(),distance[groups[1]].min(),atol=1e-6):
        return [],'ambiguous_intersections_at_measurement_plane'
    return groups[0],None


def local_quantile(branch,indices,q):
    radii = np.asarray(branch['radius_mm'])[indices]
    order = np.argsort(radii,kind='stable')
    rank = q*(len(order)-1)
    i,j = indices[order[int(np.floor(rank))]],indices[order[int(np.ceil(rank))]]
    t = rank-np.floor(rank)
    points = np.asarray(branch['points_mm'])
    representative = int(i if t<=.5 else j)
    support = [dict(index=int(k),point_mm=points[k].tolist(),radius_mm=float(branch['radius_mm'][k]),
                    sources=branch['point_sources'][k],weight=float(w)) for k,w in ((i,1-t),(j,t))]
    return dict(radius_mm=float(np.quantile(radii,q)),point_mm=points[representative].tolist(),
        representative_index=representative,quantile_support=support,
        interval_indices=indices.tolist(),quantile_indices=[int(i),int(j)],point_sources=[branch['point_sources'][k] for k in indices],
        quantile_sources=[branch['point_sources'][k] for k in (i,j)])


def lesion_caliber(rule,required,selected,branches,settings):
    structure = {'11':'AO','12':'AO','15':'PA'}[rule]
    protocol = settings['caliber_protocol'].get(rule)
    candidates = []
    nearby = []
    if all(k in selected for k in required):
        site = np.asarray(selected[required[0]]['point_mm'])
        for branch in branches:
            if branch['structure']!=structure:
                continue
            points = np.asarray(branch['points_mm'])
            if np.linalg.norm(points-site,axis=1).min()>settings['match_mm']:
                continue
            low,why = lesion_interval(branch,selected[required[0]],[v is True for v in branch['visible']],settings,0.)
            ref,why_ref = lesion_interval(branch,selected[required[1]],[v is True for v in branch['visible']],settings,
                                           settings['reference_length_mm'])
            if why or why_ref or np.intersect1d(low,ref).size:
                nearby.append(dict(branch=branch['id'],reason=why or why_ref or 'overlapping_lesion_and_reference_intervals'))
                continue
            l,r = local_quantile(branch,low,settings['low_quantile']),local_quantile(branch,ref,.5)
            value = dict(status='qualified',low=l,reference=r,ratio=l['radius_mm']/r['radius_mm'],
                low_radius_mm=l['radius_mm'],reference_radius_mm=r['radius_mm'],low_point_mm=l['point_mm'],
                reference_point_mm=r['point_mm'],lesion_field=selected[required[0]]['id'],reference_field=selected[required[1]]['id'])
            nearby.append(dict(branch=branch['id'],measurement=value))
            candidates.append(nearby[-1])
    if len(candidates)!=1:
        return dict(status='unknown',reason='ambiguous_same_lesion_branches' if candidates else
                    'no_qualified_same_lesion_measurement',nearby=nearby,
                    candidate_branch_ids=[b['branch'] for b in candidates])
    evidence = candidates[0]
    if not protocol:
        return dict(evidence,status='measured',reason='missing_development_ratio_threshold')
    narrowed = evidence['measurement']['ratio']<protocol['ratio_below']
    return dict(evidence,status='narrowed' if narrowed else 'within_protocol',protocol=protocol)


def read_lesions(rule,required,fields,origins,settings,branches):
    tol,cut = settings['match_mm'],settings['field_cut']
    coverage = 'coverage_'+rule
    relevant = {k:[f for f in fields if f['field']==k] for k in (*required,coverage)}
    supports = {f['id']:supporting_planes(f,cut,tol) for k in required for f in relevant[k]}
    expected = {'06':(('AO','RV','aortic_annulus_RV_support'),('PA','RV','pulmonary_annulus_RV_support')),
                '07':(('AO','RV','morphologic_RV_identity'),('PA','LV','morphologic_LV_identity'))}.get(rule,())
    openings = {f['id']:[r for r in origins if r['artery']==artery and r['ventricle']==ventricle and
        np.linalg.norm(np.subtract(r['position_mm'],f['point_mm']))<=settings['field_path_mm']]
        for artery,ventricle,k in expected for f in relevant[k]}
    # 病变中心由同一独立实例内多个字段的标注监督；每个图像候选保留自己的位置和切面。
    anchors = [f for k in (required[0],coverage) for f in relevant[k] if f['instance_center_mm'] is not None]
    instances,seen = [],set()
    for anchor in anchors:
        center = np.asarray(anchor['instance_center_mm'])
        options = {k:[f for f in values if f['instance_center_mm'] is not None and
            np.linalg.norm(np.subtract(f['instance_center_mm'],center))<=tol] for k,values in relevant.items()}
        if anchor['field']==coverage and options[required[0]]:
            continue
        match = best_compatible(rule,required,anchor,options,supports,openings,settings,branches)
        measurement = None
        if match is None:
            selected = {k:max(options[k],key=lambda f:f['score']) for k in required if options[k]}
            if anchor['field'] in required:
                selected[anchor['field']] = anchor
            crossing = []
        else:
            selected,crossing,measurement = match
        coverage_candidates = [f for f in options[coverage] if all(
            np.linalg.norm(np.subtract(f['instance_center_mm'],r['instance_center_mm']))<=tol for r in selected.values())]
        if coverage_candidates:
            selected[coverage] = max(coverage_candidates,key=lambda f:f['score'])
        if not selected:
            continue
        ids = tuple(sorted(f['id'] for f in selected.values()))
        identity = (ids,match is not None)
        if identity in seen:
            continue
        seen.add(identity)
        centers = [f['instance_center_mm'] for f in selected.values()]
        if cdist(centers,centers).max()>tol:
            continue
        known = [selected[k] for k in required if k in selected]
        planes = {f['id']:supports[f['id']] for f in known}
        complete = coverage in selected and selected[coverage]['score']>=cut and len(known)==len(required)
        positive = match is not None
        observed = [r for f in known for r in openings.get(f['id'],[])]
        negative = complete and any(max(f['score'] for f in options[k])<=1-cut for k in required)
        if rule in ('11','12','15'):
            if measurement is None:
                measurement = lesion_caliber(rule,required,selected,branches,settings)
            positive = positive and measurement['status']=='narrowed'
            negative = negative and measurement['status']=='within_protocol'
        instances.append(dict(instance=rule+'/'+anchor['id'],center_mm=center.tolist(),fields=selected,
            planes=planes,crossing=crossing,origins=observed,coverage=complete,caliber=measurement,
            status='positive' if positive else 'negative' if negative else 'insufficient_evidence'))
    assigned = {f['id'] for i in instances for f in i['fields'].values()}
    unresolved = [f['id'] for k in required for f in relevant[k] if f['score']>=cut and f['id'] not in assigned]
    positive = any(i['status']=='positive' for i in instances)
    negative = bool(instances and not unresolved and all(i['status']=='negative' for i in instances))
    return dict(rule=rule,status='positive' if positive else 'negative' if negative else 'insufficient_evidence',
        instances=instances,unassigned_positive_fields=unresolved,missing=[k for k in required if not relevant[k]])
