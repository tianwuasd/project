from pathlib import Path

import numpy as np

from ..artifacts.store import read_json


def evaluation_cohort(rows, explicit, scope):
    table = {r['case_id']:r for r in rows}
    if len(table)!=len(rows):
        raise ValueError('评价清单包含重复病例')
    frozen = [n for n,r in table.items() if r.get('q_group')=='D']
    names = explicit if explicit is not None else list(table) if scope=='technical' else frozen
    if not names or len(names)!=len(set(names)) or set(names)-table.keys():
        raise ValueError('评价需要有效的显式病例名单或冻结 D 组')
    return [table[n] for n in names],dict(cases=names,mode='explicit' if explicit is not None else scope,
        patients={n:table[n]['patient'] for n in names})


def surface_registry(path, labels):
    if path is None:
        return {}
    raw = read_json(Path(path))
    if raw['schema']!='q3-structure-retest-mm-1' or set(raw['structures'])-(set(labels)-{'background'}):
        raise ValueError('结构表面复测协议或类别名称无效')
    result = {}
    for name,item in raw['structures'].items():
        tolerance,source = item.get('tolerance_mm'),item.get('reference_source')
        if tolerance is not None and (type(tolerance) not in (int,float) or not np.isfinite(tolerance) or tolerance<0):
            raise ValueError('结构复测容差必须是有限非负毫米数')
        if source is not None and not isinstance(source,str):
            raise ValueError('结构复测来源须为文本')
        if tolerance is not None and source and source.strip():
            result[labels[name]] = dict(tolerance_mm=tolerance,reference_source=source,structure=name)
    return result


def paired_and_safety(cases, rows):
    by_kind,safety = {},{}
    for row in rows:
        pid = row['patient']
        case = cases[row['case_id']]
        observed = safety.setdefault(pid,[])
        observed.extend(case.get('disease_results',[]))
        arm = case.get('mechanism')
        if arm:
            pair = by_kind.setdefault(arm['kind'],{}).setdefault(pid,np.zeros((2,2),dtype=int))
            for i,metrics in enumerate((case,arm['metrics'])):
                m = metrics['anomalous_branch_recall']
                pair[i] += (m['numerator'],m['denominator']-m['reference_incomplete']-m.get('resource_unassessed',0))
    comparisons = {}
    for kind,patients in by_kind.items():
        pairs = np.stack(list(patients.values()))
        usable = pairs[(pairs[:,:,1]>0).all(1)]
        diff = np.diff(usable[:,:,0]/usable[:,:,1],axis=1).ravel()
        interval = None
        if len(diff)>1:
            rng = np.random.default_rng(20261120)
            interval = np.quantile([rng.choice(diff,len(diff),replace=True).mean() for _ in range(2000)],[.025,.975]).tolist()
        comparisons[kind] = dict(paired_patients=len(diff),observed_patients=len(patients),
            numerator_by_arm=usable[:,:,0].sum(0).tolist(),denominator_by_arm=usable[:,:,1].sum(0).tolist(),
            patient_mean_difference=float(diff.mean()) if len(diff) else None,interval95=interval)
    counts = dict(error=0,correct=0,unknown=0)
    disease = dict(reference_positive=0,reference_negative=0,reference_unknown=0,predicted_positive=0,predicted_negative=0,unknown=0)
    true_negative = known_negative = 0
    for records in safety.values():
        errors = []
        for d in records:
            ref,pred = d['reference'],d['prediction']
            disease['reference_unknown' if ref is None else 'reference_positive' if ref else 'reference_negative'] += 1
            disease['unknown' if pred is None else 'predicted_positive' if pred else 'predicted_negative'] += 1
            errors.append(None if pred is None or ref is None else pred!=ref)
            if ref is False and pred is not None:
                known_negative += 1
                true_negative += int(pred is False)
        counts['error' if True in errors else 'correct' if errors and None not in errors else 'unknown'] += 1
    n = counts['error']+counts['correct']
    return dict(paired=comparisons,patient_safety=dict(**counts,denominator=n,patients=len(safety),
        any_error_rate=counts['error']/n if n else None,coverage=n/len(safety) if safety else None),
        disease=dict(**disease,specificity=true_negative/known_negative if known_negative else None,
            specificity_numerator=true_negative,specificity_denominator=known_negative))
