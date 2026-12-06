import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import csgraph_from_dense, shortest_path
from scipy.spatial.distance import cdist
import torch
from .anatomy import inventory,RULE_FIELDS
from .stitch import stitch
from .endpoints import branch_readout,primary_endpoint,valid_point
from .lesions import read_lesions
from .receivers import receiver_contains
from .safety import connection_safety


def export_value(value):
    if isinstance(value,torch.Tensor):
        return value.detach().float().cpu().tolist()
    if isinstance(value,dict):
        return {k:export_value(v) for k,v in value.items()}
    if isinstance(value,list):
        return [export_value(v) for v in value]
    return value


def aggregate(case_id, rois, branches, edges, settings,fields):
    canonical,associations = stitch(branches,edges,settings)
    evidence = dict(case_id=case_id,route='Q3-A',evidence_schema='q3-a-mm-3',rules_version=settings['rules_version'],
        space='NIfTI RAS+ mm',rois=rois,branches=branches,branch_ids=associations,edges=edges,
        merged_branches=canonical,anatomy_fields=fields,pulmonary_inventory=inventory(canonical,fields,edges,settings))
    evidence['findings'] = read_rules(evidence,settings)
    return evidence


def read_rules(evidence,settings):
    pulmonary = {b['id'] for b in evidence['branches'] if b['structure']=='PV'}
    findings = []
    destinations = {}
    for e in evidence['edges']:
        if e['source'] not in pulmonary or e['canonical_id']!=e['id'] or e['score']<settings['edge_cut']:
            continue
        if e['visible'] is True and e.get('identity_verified'):
            destinations.setdefault(e['branch_id'],set()).add((e['target'],e['receiver_id'],e['canonical_id']))
        findings.append(dict(rule='14-PV-connection',status='candidate',visibility=e['visible'],description=(
            'unresolved_receiver' if not e.get('identity_verified') else
            'direct_left_atrial_connection' if e['target']=='LA' else 'possible_anomalous_venous_connection'),
            branch=e['branch_id'],edge=e['id'],target=e['target'],position_mm=e['opening_mm']))
    dual = sorted(branch for branch,targets in destinations.items() if len(targets)>1)
    inventory = evidence.get('pulmonary_inventory',{})
    complete = bool(inventory.get('coverage_verified') and inventory.get('territories')
                    and inventory.get('image_evidence') and inventory.get('all_outlets_reviewed'))
    territory_paths = [item.get('branches',[]) for item in inventory.get('territories',[])]
    complete = complete and all(ids and all(k in destinations for k in ids) for ids in territory_paths)
    if complete and not dual:
        outcomes = {target for ids in territory_paths for key in ids for target,_,_ in destinations[key]}
        phenotype = 'PAPVC' if 'LA' in outcomes and len(outcomes)>1 else 'TAPVC' if 'LA' not in outcomes else 'normal_return'
        findings.append(dict(rule='14-APVC-case',status='negative' if phenotype=='normal_return' else 'positive',
            phenotype=phenotype,inventory=inventory,edges=[f['edge'] for f in findings if 'edge' in f]))
    else:
        findings.append(dict(rule='14-APVC-case',status='insufficient_evidence',possible_dual_drainage=dual,
            blocking_outlets=inventory.get('blocking_outlets',[]),branches_without_outlet=inventory.get('branches_without_outlet',[]),
            outlets=inventory.get('outlets',[]),reason='dual_outlet' if dual else 'pulmonary_territory_inventory_and_complete_outlet_coverage_unverified'))
    origins = []
    for e in evidence['edges']:
        name = e['source'].split('/')[-2]
        if name in ('AO','PA') and e['target'] in ('LV','RV') and (
                e['canonical_id']==e['id'] and e['score']>=settings['edge_cut'] and e['visible'] is True):
            origins.append(dict(artery=name,ventricle=e['target'],edge=e['id'],position_mm=e['opening_mm']))
    fields = evidence['anatomy_fields']
    for rule,required in RULE_FIELDS.items():
        findings.append(read_lesions(rule,required,fields,origins,settings,evidence['merged_branches']))
    verified = [f for f in findings if f['rule'] in RULE_FIELDS or f['rule']=='14-APVC-case']
    findings.append(dict(rule='N',status='candidate' if all(f['status']=='negative' for f in verified)
                         else 'insufficient_evidence',scope='covered_rules_only'))
    return findings


def missing_outlet_positions(record):
    fields = [k for k in ('opening_mm','corridor_start_mm') if not valid_point(record.get(k))]
    if record.get('target') in (None,'','unknown'):
        fields.append('independent_receiver_identity')
    return fields


def outlet_distances(edges, references, tolerance,identify=False):
    opening = cdist([export_value(e['opening_mm']) for e in edges],[r['opening_mm'] for r in references])
    origin = cdist([export_value(e['path_mm'][0]) for e in edges],[r['corridor_start_mm'] for r in references])
    valid = (opening<=tolerance)&(origin<=tolerance)
    valid &= np.array([[(identify or (e.get('identity_verified') and e['target']==r['target'])) and e['structure']==r['structure']
                        for r in references] for e in edges])
    return np.where(valid,opening+origin,np.inf)


def minimum_cost_pairs(cost, unmatched_cost):
    rows,cols = linear_sum_assignment(np.where(np.isfinite(cost),cost,unmatched_cost))
    return [(int(i),int(j)) for i,j in zip(rows,cols) if np.isfinite(cost[i,j])]


def matched_edges(edges, references, tolerance):
    indices = [j for j,r in enumerate(references) if not missing_outlet_positions(r)]
    if not edges or not indices:
        return []
    assignment = assign_outlets(edges,references,indices,tolerance,None,identify=True)
    ids = {edge['id']:i for i,edge in enumerate(edges)}
    return [(ids[m['edge_id']],m['reference_index']) for m in assignment['matches']]


def constrain_outlet_receivers(cost, edges, refs, atlas, tolerance):
    if atlas is None:
        return
    for edge,row in zip(edges,cost):
        candidates = np.flatnonzero(np.isfinite(row))
        if 'receiver_ref' not in edge or len({refs[j].get('receiver_id') for j in candidates})<2:
            continue
        located = [j for j in candidates if refs[j].get('receiver_id') and valid_point(refs[j].get('receiver_point_mm'))]
        if not located:
            continue
        points = [refs[j]['receiver_point_mm'] for j in located]
        checks = receiver_contains(atlas,edge['receiver_ref'],points,tolerance)
        by_receiver = {}
        for j,check in zip(located,checks):
            by_receiver.setdefault(refs[j]['receiver_id'],[]).append(check['contains'])
        excluded = {key for key,states in by_receiver.items() if all(state is False for state in states)}
        for j in candidates:
            if refs[j].get('receiver_id') in excluded:
                row[j] = np.inf


def ambiguous_outlets(cost, pairs):
    valid = np.isfinite(cost)
    if not ((valid.sum(axis=1)>1).any() or (valid.sum(axis=0)>1).any()):
        return {}
    # 每个已配对的出口占一个顶点，另设未配对预测和未配对参考两个顶点。
    count = len(pairs)
    free_edge,free_ref = count,count+1
    edge_slot = np.full(cost.shape[0],free_edge,dtype=int)
    ref_slot = np.full(cost.shape[1],free_ref,dtype=int)
    previous = np.zeros(count+2)
    for slot,(i,j) in enumerate(pairs):
        edge_slot[i] = ref_slot[j] = slot
        previous[slot] = cost[i,j]
    exchange = np.full((count+2,count+2),np.inf)
    exchange[:count,free_edge] = 0
    exchange[free_ref,:count] = -previous[:count]
    rows,cols = np.nonzero(valid)
    starts,ends = edge_slot[rows],ref_slot[cols]
    change = cost[rows,cols]-previous[ends]
    np.minimum.at(exchange,(starts,ends),change)
    # 改配弧和返回起点的最短路径总代价为零时，该归属也属于整体最优解。
    paths = shortest_path(csgraph_from_dense(exchange,null_value=np.inf),method='FW')
    equivalent = change+paths[ends,starts]==0
    possible = {}
    for i,j in zip(rows[equivalent],cols[equivalent]):
        possible.setdefault(int(i),[]).append(int(j))
    columns = {}
    for i,options in possible.items():
        for j in options:
            columns.setdefault(j,[]).append(i)
    disputed = {j for options in possible.values() if len(options)>1 for j in options}
    disputed.update(j for j,rows in columns.items() if len(rows)>1)
    return {i:options for i,options in possible.items() if disputed.intersection(options)}


def assign_outlets(edges, refs, eligible, tolerance, atlas,identify=False):
    result = dict(matches=[],ambiguities=[])
    if not edges or not eligible:
        return result
    references = [refs[j] for j in eligible]
    cost = outlet_distances(edges,references,tolerance,identify)
    constrain_outlet_receivers(cost,edges,references,atlas,tolerance)
    active = np.flatnonzero(np.isfinite(cost).any(axis=0))
    if not len(active):
        return result
    indices = [eligible[j] for j in active]
    cost = cost[:,active]
    # 按总成本的浮点精度换算为整数单位，等价交换环的加减可以精确复现。
    penalty = (min(cost.shape)+1)*(2*tolerance+1)
    unit = np.spacing(4*(min(cost.shape)+1)*penalty)
    cost = np.rint(cost/unit)
    penalty = np.rint(penalty/unit)
    pairs = minimum_cost_pairs(cost,penalty)
    ambiguous = ambiguous_outlets(cost,pairs)
    for i,options in ambiguous.items():
        associated = []
        for k in options:
            j = indices[k]
            ref = refs[j]
            associated.append(dict(reference_index=j,reference_id=ref.get('id'),branch_id=ref.get('branch_id'),
                                   receiver_id=ref.get('receiver_id'),connected=ref['connected']))
        result['ambiguities'].append(dict(edge_id=edges[i]['id'],references=associated,
                                          reason='indistinguishable_outlet_assignments'))
    result['matches'] = [dict(edge_id=edges[i]['id'],reference_index=indices[j]) for i,j in pairs if i not in ambiguous]
    return result


def outlet_readout(confirmed,missing,assignment):
    eligible = [j for j in sorted(confirmed) if not missing[j]]
    incomplete = [dict(reference_index=j,missing=missing[j]) for j in sorted(confirmed) if missing[j]]
    matched = sorted(m['reference_index'] for m in assignment['matches'] if m['reference_index'] in confirmed)
    ambiguous = {r['reference_index'] for a in assignment['ambiguities'] for r in a['references']}
    return dict(confirmed=len(confirmed),denominator=len(eligible),numerator=len(matched),
        value=len(matched)/len(eligible) if eligible else None,evaluable_reference_indices=eligible,
        matched_reference_indices=matched,ambiguous_reference_indices=sorted(confirmed & ambiguous),incomplete_references=incomplete,
        reason=None if eligible else 'missing_independent_outlet_positions' if confirmed else 'no_independent_reference')


def patient_summary(cases,rows,seed):
    by_patient = {}
    keys = ('numerator','denominator','reference_incomplete','resource_unassessed')
    for row in rows:
        case = cases.get(row['case_id'])
        if case is None:
            continue
        pid = row['patient']
        if not pid:
            raise ValueError('配对重采样缺少患者标识')
        m = case['anomalous_branch_recall']
        values = [m[k] for k in keys]
        by_patient.setdefault(pid,np.zeros(4,dtype=int))[:] += values
    counts = np.asarray(list(by_patient.values()),dtype=int).reshape(-1,4)
    estimate = dict(**branch_readout(*map(int,counts.sum(0))),patients=len(counts),interval95=None)
    included = counts[counts[:,1]>0]
    known = included[:,1]-included[:,2]-included[:,3]
    eligible = included[known>0]
    available = known[known>0]
    ratios = eligible[:,0]/available
    verified = estimate['independently_verified_recall']
    verified['patients_with_verifiable_endpoints'] = len(eligible)
    verified['interval_reason'] = None if len(eligible)>1 else 'fewer_than_two_independently_evaluable_patients'
    macro_interval = None
    if len(eligible)>1:
        rng = np.random.default_rng(seed)
        micro,macro = [],[]
        for _ in range(2000):
            ix = rng.integers(len(eligible),size=len(eligible))
            micro.append(float(eligible[ix,0].sum()/available[ix].sum()))
            macro.append(float(ratios[ix].mean()))
        verified['interval95'] = np.quantile(micro,[.025,.975]).tolist()
        macro_interval = np.quantile(macro,[.025,.975]).tolist()
    fully_evaluated = len(included)>0 and not included[:,2:].any()
    estimate['interval95'] = verified['interval95'] if fully_evaluated else None
    bounds = [float((included[:,0]/included[:,1]).mean()),float(((included[:,0]+included[:,2]+included[:,3])/included[:,1]).mean())] if len(included) else None
    estimate['patients_with_abnormal_branches'] = len(included)
    estimate['patients_with_incomplete_reference'] = int((included[:,2]>0).sum())
    estimate['patients_with_resource_limits'] = int((included[:,3]>0).sum())
    estimate['patient_equal_mean'] = dict(patients=len(included),numerator=estimate['numerator'],denominator=estimate['denominator'],
        value=float(ratios.mean()) if fully_evaluated else None,interval95=macro_interval if fully_evaluated else None,
        identification_bounds=bounds,independently_verified_recall=dict(value=float(ratios.mean()) if len(ratios) else None,
            interval95=macro_interval,interval_reason=verified['interval_reason'],patients=len(ratios)))
    estimate['branch_micro_mean'] = dict(value=estimate['value'],interval95=estimate['interval95'],patients=len(included),
        branches=estimate['denominator'],numerator=estimate['numerator'],denominator=estimate['denominator'],
        identification_bounds=estimate['identification_bounds'],independently_verified_recall=verified)
    return estimate


def evaluate_evidence(evidence, reference, settings):
    if reference and evidence.get('coordinates',{}).get('space')=='author_local_mm':
        raise ValueError('作者工作坐标预测不能直接与独立RAS毫米参考评价')
    if 'experiment' in evidence:
        standard = evaluate_evidence(evidence['baseline'],reference,settings)
        mechanism = {k:v for k,v in evidence.items() if k not in ('baseline','experiment')}
        standard['mechanism'] = dict(kind=evidence['experiment']['kind'],
            metrics=evaluate_evidence(mechanism,reference,settings),difference=evidence.get('difference'))
        return standard
    refs = reference.get('edges',[])
    from .references import reviewed_edge,abnormal_source_fact
    edges = [e for e in evidence['edges'] if e['canonical_id']==e['id'] and e['score']>=settings['edge_cut']]
    abnormal = {i for i,r in enumerate(refs) if abnormal_source_fact(r)}
    reviewed_negatives = {i for i,r in enumerate(refs) if reviewed_edge(r) and not r['connected']}
    missing = [missing_outlet_positions(r) for r in refs]
    eligible = [j for j,fields in enumerate(missing) if not fields and reviewed_edge(refs[j])]
    assignment = assign_outlets(edges,refs,eligible,settings['match_mm'],evidence.get('receiver_atlas'))
    negatives = outlet_readout(reviewed_negatives,missing,assignment)
    def coverage(rois):
        hit = set()
        low,high = evidence['core_interval']
        expected = {refs[j]['branch_id'] for j in abnormal if refs[j].get('branch_id')}
        expected.update(b['id'] for b in reference.get('branches',[]) if b.get('reference_source') and b.get('abnormal') and b.get('structure')=='PV')
        for b in reference.get('branches',[]):
            if b['id'] not in expected:
                continue
            exits = [refs[i] for i in abnormal if refs[i].get('branch_id')==b['id']]
            if not b.get('points_mm') or not exits or any(not valid_point(e.get('opening_mm')) for e in exits):
                continue
            parts = b['points_mm']+[e['opening_mm'] for e in exits]
            points = np.asarray(parts)
            covered = np.zeros(len(points),bool)
            for roi in rois:
                inv = np.linalg.inv(roi['affine'])
                ijk = points@inv[:3,:3].T+inv[:3,3]
                covered |= ((ijk>=low)&(ijk<=high-1)).all(1)
            if covered.all():
                hit.add(b['id'])
        return dict(numerator=len(hit),denominator=len(expected),value=len(hit)/len(expected) if expected else None,
                    missed=sorted(expected-hit))
    branches = evidence['merged_branches']
    from scipy.spatial import cKDTree
    measures = []
    for item in reference.get('branches',[]):
        if not all(item.get(k) for k in ('reference_source','points_mm','visible','structure')):
            measures.append(dict(id=item['id'],visible_points=0,covered_points=0,reason='missing_independent_visible_path'))
            continue
        xyz = np.asarray(item['points_mm'])
        good = np.asarray(item['visible'],dtype=bool)
        if good.shape!=(len(xyz),) or xyz.shape!=(len(good),3):
            raise ValueError('参考分支坐标或可见范围不一致')
        options = []
        for b in branches:
            if b['structure']==item['structure'] and good.any():
                distance,nearest = cKDTree(b['points_mm']).query(xyz[good])
                options.append((float(np.mean(distance)),b,distance,nearest))
        result = dict(id=item['id'],visible_points=int(good.sum()),covered_points=0,radius_abs_error_mm=[])
        if options:
            _,b,distance,nearest = min(options,key=lambda value:value[0])
            close = distance<=settings['match_mm']
            result['geometrically_covered_points'] = int(close.sum())
            close &= np.asarray([v is True for v in b['visible']])[nearest]
            result.update(predicted=b['id'],covered_points=int(close.sum()))
            if 'radius_mm' in item:
                radii = np.asarray(item['radius_mm'],dtype=float)[good]
                close &= np.isfinite(radii)&(radii>0)
                errors = np.abs(radii[close]-np.asarray(b['radius_mm'])[nearest[close]])
                result['radius_abs_error_mm'] = errors.tolist()
        measures.append(result)
    diseases = reference.get('diseases',[])
    if any(not d.get('reference_source') or type(d.get('positive'))!=bool for d in diseases):
        raise ValueError('病例疾病评价需要独立阳性或阴性参考')
    disease_results = list(reference.get('unresolved_diseases',[]))
    for d in diseases:
        known = [f for f in evidence['findings'] if f['rule']==d['rule'] and f['status'] in ('positive','negative')]
        disease_results.append(dict(rule=d['rule'],reference=d['positive'],
            prediction=known[0]['status']=='positive' if len(known)==1 else None))
    return dict(anomalous_branch_recall=primary_endpoint(evidence,reference,edges,refs,settings['match_mm']),
        anomalous_outlet_recall=outlet_readout(abnormal,missing,assignment),reviewed_false_connections=negatives,
        outlet_assignment=assignment,missing_reference_fields=reference.get('missing_reference_fields',[]),
        false_connections_per_case=connection_safety(reference,evidence,edges,refs,assignment,negatives,settings['match_mm']),
        original_candidate_coverage=coverage(evidence['original_candidates']),selected_candidate_coverage=coverage(evidence['rois']),
        branch_measures=measures,disease_results=disease_results,
        input_branch_count=reference.get('input_branch_count',len(measures)),
        independent_branch_count=reference.get('independent_branch_count',len(measures)),independent_disease_count=len(diseases),
        candidate_edges=len(edges),unknown_case_rules=sum(f['status']=='insufficient_evidence' for f in evidence['findings']))
