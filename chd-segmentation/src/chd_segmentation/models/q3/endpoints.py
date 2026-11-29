import numpy as np
from .references import abnormal_source_fact,reviewed_edge
from scipy.optimize import linear_sum_assignment
from .receivers import receiver_contains


def valid_point(value):
    coordinates = np.asarray(value)
    return coordinates.shape==(3,) and coordinates.dtype.kind in 'fiu' and np.isfinite(coordinates).all()


def resample(points,step):
    distance = np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    keep = np.r_[True,np.diff(distance)>1e-6]
    if keep.sum()<2:
        return np.asarray(points[:1])
    grid = np.linspace(0,distance[-1],int(np.ceil(distance[-1]/step))+1)
    return np.column_stack([np.interp(grid,distance[keep],np.asarray(points)[keep,i]) for i in range(3)])


def full_path(branch,edge,reference,tolerance):
    if len(reference)<2:
        return False
    points = np.asarray(branch['points_mm'])
    visible = np.array([v is True for v in branch['visible']])
    corridor = np.asarray(edge['path_mm'])
    if np.linalg.norm(points[0]-reference[0])>np.linalg.norm(points[-1]-reference[0]):
        points = points[::-1]
        visible = visible[::-1]
    join = int(np.linalg.norm(points-corridor[0],axis=1).argmin())
    if np.linalg.norm(points[join]-corridor[0])>tolerance or not visible[:join+1].all() or not all(
            v is True for v in edge['path_visible']):
        return False
    predicted = resample(np.concatenate([points[:join+1],corridor]),tolerance/2)
    truth = resample(reference,tolerance/2)
    if len(predicted)<2 or len(truth)<2 or max(np.linalg.norm(truth[0]-predicted[0]),
                                                np.linalg.norm(truth[-1]-predicted[-1]))>tolerance:
        return False
    # 离散 Fréchet 可达性同时约束路径顺序、全程距离和两端，滚动两行控制内存。
    previous = np.zeros(len(predicted),bool)
    for i,point in enumerate(truth):
        inside = np.linalg.norm(predicted-point,axis=1)<=tolerance
        current = np.zeros_like(previous)
        for j in np.flatnonzero(inside):
            current[j] = previous[j] or (i==0 and j==0) or (j>0 and (previous[j-1] or current[j-1]))
        previous = current
        if not current.any():
            return False
    return bool(previous[-1])


def branch_readout(matched,total,incomplete,limited=0):
    complete = total-incomplete
    evaluated = complete-limited
    if not 0<=matched<=evaluated<=complete<=total:
        raise ValueError('独立异常分支计数无效')
    verified = dict(numerator=matched,denominator=evaluated,value=matched/evaluated if evaluated else None,
        interval95=None,reason=None if evaluated else 'no_evaluated_independent_endpoint')
    return dict(numerator=matched,denominator=total,reference_complete=complete,reference_incomplete=incomplete,
        resource_unassessed=limited,prediction_failed=evaluated-matched,value=matched/total if total and not incomplete+limited else None,
        identification_bounds=[matched/total,(matched+incomplete+limited)/total] if total else None,
        reason='resource_limited' if limited else 'partial_independent_reference' if incomplete else None if total else 'no_independent_abnormal_branch',
        independently_verified_recall=verified)


def independent_inventory(reference,refs):
    checked = {b['id']:b for b in reference.get('branches',[])}
    if len(checked)!=len(reference.get('branches',[])):
        raise ValueError('独立参考分支编号重复')
    ids = {b['id'] for b in checked.values() if b.get('reference_source') and b.get('abnormal') is True and b.get('structure')=='PV'}
    outlets,unverified,unassigned = {},{},[]
    for j,r in enumerate(refs):
        if abnormal_source_fact(r):
            missing = [k for k in ('branch_id','receiver_id') if not r.get(k)]
            missing.extend(k for k in ('receiver_point_mm','opening_mm') if not valid_point(r.get(k)))
            if r.get('target') in (None,'','unknown'):
                missing.append('independent_receiver_identity')
            if r.get('source_path_mm') is not None and (len(r['source_path_mm'])<2 or
                    not all(valid_point(p) for p in r['source_path_mm'])):
                missing.append('source_path_mm')
            if not r.get('branch_id'):
                unassigned.append(dict(reference_index=j,missing=missing))
                continue
            ids.add(r['branch_id'])
            outlets.setdefault(r['branch_id'],[]).append(j)
            if missing or not r.get('receiver_id'):
                unverified.setdefault(r['branch_id'],[]).append(dict(reference_index=j,missing=missing))
    ids = sorted(ids)
    for key in ids:
        branch = checked.get(key,{})
        incomplete = [k for k in ('points_mm','visible','reference_source') if not branch.get(k)]
        if branch.get('points_mm') and len(branch['points_mm'])<2:
            incomplete.append('complete_source_path')
        if not outlets.get(key):
            incomplete.append('abnormal_outlet_reference')
        if branch.get('visible') and not all(branch['visible']):
            incomplete.append('visible_source_path')
        if branch.get('truncated') is True:
            incomplete.append('truncated_reference_path')
        if incomplete:
            unverified.setdefault(key,[]).append(dict(missing=incomplete))
    return ids,outlets,checked,unverified,unassigned


def primary_endpoint(evidence,reference,edges,refs,tolerance):
    from .evidence import ambiguous_outlets
    ids,outlets,checked,unverified,unassigned = independent_inventory(reference,refs)
    prediction_limits = {}
    predicted = [b for b in evidence['merged_branches'] if b['structure']=='PV']
    matches = np.zeros((len(ids),len(predicted)),bool)
    for i,key in enumerate(ids):
        if key in unverified:
            continue
        branch = checked[key]
        for k,pred in enumerate(predicted):
            candidates = [e for e in edges if e['branch_id']==pred['id']]
            pairs = np.zeros((len(outlets[key]),len(candidates)),bool)
            for u,idx in enumerate(outlets[key]):
                r = refs[idx]
                path = np.asarray(r['source_path_mm'] if r.get('source_path_mm') is not None else branch['points_mm'])
                for v,e in enumerate(candidates):
                    if e['target']!=r['target'] or e['visible'] is not True or np.linalg.norm(
                            np.subtract(e['opening_mm'],r['opening_mm']))>tolerance:
                        continue
                    if not full_path(pred,e,path,tolerance):
                        continue
                    competitors = [other['receiver_point_mm'] for other in refs if reviewed_edge(other) and other.get('receiver_id')
                        and valid_point(other.get('receiver_point_mm')) and other['target']==r['target']
                        and other['receiver_id']!=r['receiver_id']]
                    if 'receiver_atlas' not in evidence:
                        prediction_limits.setdefault(key,[]).append(dict(reference_index=idx,edge_id=e['id'],
                            reasons=['missing_case_receiver_atlas']))
                        continue
                    inside = receiver_contains(evidence['receiver_atlas'],e['receiver_ref'],[r['receiver_point_mm'],*competitors],tolerance)
                    unknown = [s['reason'] for s in inside if s['contains'] is None]
                    if unknown:
                        prediction_limits.setdefault(key,[]).append(dict(reference_index=idx,edge_id=e['id'],reasons=unknown))
                    pairs[u,v] = inside[0]['contains'] is True and all(s['contains'] is False for s in inside[1:])
            rows,cols = linear_sum_assignment(~pairs)
            chosen = [(int(u),int(v)) for u,v in zip(rows,cols) if pairs[u,v]]
            disputed = ambiguous_outlets(np.where(pairs,0.,np.inf),chosen)
            if disputed:
                prediction_limits.setdefault(key,[]).append(dict(reason='ambiguous_openings',candidates={
                    str(outlets[key][u]):[candidates[v]['id'] for v in vs] for u,vs in disputed.items()}))
            matches[i,k] = len(chosen)==len(outlets[key]) and not disputed
    rows,cols = linear_sum_assignment(~matches)
    chosen = [(int(i),int(j)) for i,j in zip(rows,cols) if matches[i,j]]
    disputed = ambiguous_outlets(np.where(matches,0.,np.inf),chosen)
    for i,options in disputed.items():
        prediction_limits.setdefault(ids[i],[]).append(dict(reason='ambiguous_branch_assignment',
            candidates=[predicted[j]['id'] for j in options]))
    matched = {ids[i]:predicted[j]['id'] for i,j in chosen if i not in disputed}
    for key in ids:
        if key not in matched and key not in unverified and key not in prediction_limits:
            reason = 'no_predicted_pulmonary_branch' if not predicted else (
                'no_accepted_abnormal_outlet' if not any(e['structure']=='PV' and e['target']!='LA' for e in edges)
                else 'full_visible_path_unique_receiver_or_one_to_one_assignment_unverified')
            prediction_limits[key] = [dict(reasons=[reason])]
    return dict(**branch_readout(len(matched),len(ids),len(unverified)),
        matched=matched,missed=[k for k in ids if k not in matched and k not in unverified],
        unverified=unverified,unassigned_reference_outlets=unassigned,
        prediction_limits={k:v for k,v in prediction_limits.items() if k not in matched})
