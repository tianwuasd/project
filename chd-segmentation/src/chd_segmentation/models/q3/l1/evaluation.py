# 2026-11-29｜GPT-6｜代码助手2｜包含漏检分母的地标与编辑核心评价。
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ....artifacts.store import read_json,write_json
from .config import NAMES


def points(value):
    result = np.asarray(value,dtype=np.float64)
    if not result.size:
        return np.empty((0,3))
    if result.ndim!=2 or result.shape[1]!=3 or not np.isfinite(result).all():
        raise ValueError('定位参考必须是有限的RAS毫米点')
    return result


def covered(group,rois):
    source = points(group)
    if not len(source):
        raise ValueError('完整关键结构覆盖需要明确的参考点或血管段')
    coverage = np.zeros(len(source),bool)
    for roi in rois:
        affine = np.asarray(roi['affine'],dtype=float)
        if affine.shape!=(4,4) or not np.isfinite(affine).all() or not np.allclose(affine[3],[0,0,0,1]) or abs(np.linalg.det(affine[:3,:3]))<1e-12:
            raise ValueError('候选编辑区仿射无效')
        index = np.linalg.solve(affine[:3,:3],(source-affine[:3,3]).T).T
        coverage |= ((index>=15.5)&(index<111.5)).all(1)
    return bool(coverage.all())


def evaluate(references,predictions,threshold_mm=10.):
    if references.get('schema')!='q3-a-l1-landmarks-v1' or references.get('space')!='RAS_mm' or (
            not isinstance(references.get('cases'),dict) or not references['cases'] or not math.isfinite(threshold_mm) or threshold_mm<=0):
        raise ValueError('定位评价需要冻结参考病例清单及RAS毫米协议')
    rows = []
    for name,case in references['cases'].items():
        evidence = predictions.get(name,{})
        if evidence.get('coordinates',{}).get('space')=='author_local_mm':
            raise ValueError('作者工作坐标预测不能直接与RAS毫米地标参考比较')
        if evidence and evidence.get('localizer',{}).get('mode')!='landmark_l1':
            raise ValueError('L1评价收到其他定位器的预测')
        for task,channel in enumerate(NAMES):
            reference = case.get(channel,dict(state='unknown'))
            state = reference.get('state')
            if state not in ('present','known_absent','unknown'):
                raise ValueError('地标评价状态无效')
            if state=='unknown':
                continue
            if not reference.get('source') or reference.get('kind') not in ('independent','weak_proxy'):
                raise ValueError('已知参考需明确独立标注或弱代理及来源')
            truth = points(reference.get('points_mm',[]))
            if (state=='present')!=bool(len(truth)):
                raise ValueError('阳性或阴性参考与地标数量不符')
            predicted = points([c['center_mm'] for c in evidence.get('original_candidates',[]) if c['task']==task])
            distances = np.linalg.norm(truth[:,None]-predicted[None],axis=2)
            assignment = {}
            if distances.size:
                a,b = linear_sum_assignment(np.where(distances<=threshold_mm,distances,1e9+distances))
                assignment = {int(i):float(distances[i,j]) for i,j in zip(a,b)}
            if not len(truth):
                rows.append(dict(case_id=name,task=channel,kind=reference['kind'],state=state,point=None,
                    detected=False,error_mm=None,false_positive_candidates=len(predicted),core_covered=None,
                    diseases=case.get('diseases',[])))
            for i,point in enumerate(truth):
                groups = reference.get('critical_structures_mm')
                if groups is not None and len(groups)!=len(truth):
                    raise ValueError('关键结构参考必须逐地标对应')
                rows.append(dict(case_id=name,task=channel,kind=reference['kind'],state=state,point=i,
                    detected=i in assignment and assignment[i]<=threshold_mm,error_mm=assignment.get(i),false_positive_candidates=None,
                    core_covered=covered(groups[i],evidence.get('rois',[])) if groups is not None else None,
                    diseases=case.get('diseases',[])))
    summaries = {}
    diseases = sorted({d for row in rows for d in row['diseases']})
    for kind in ('independent','weak_proxy'):
        for task in NAMES:
            for disease in (None,*diseases):
                subset = [r for r in rows if r['kind']==kind and r['task']==task and r['state']=='present'
                          and (disease is None or disease in r['diseases'])]
                found = [r['error_mm'] for r in subset if r['detected']]
                assigned = [r['error_mm'] for r in subset if r['error_mm'] is not None]
                cores = [r['core_covered'] for r in subset if r['core_covered'] is not None]
                total = len(subset)
                summaries[f'{kind}/{task}/{disease or "all"}'] = dict(denominator=total,detected=len(found),
                    recall=len(found)/total if total else None,failed_including_missing=total-len(found),
                    failure_fraction=(total-len(found))/total if total else None,
                    detected_error_median_mm=float(np.median(found)) if found else None,
                    detected_error_p95_mm=float(np.quantile(found,.95)) if found else None,
                    assigned_error_median_mm=float(np.median(assigned)) if assigned else None,
                    assigned_error_p95_mm=float(np.quantile(assigned,.95)) if assigned else None,
                    missing_unassigned=total-len(assigned),observed_above_threshold=sum(d>threshold_mm for d in assigned),
                    complete_core_denominator=len(cores),complete_core_numerator=sum(cores),
                    complete_core_fraction=sum(cores)/len(cores) if cores else None)
    return dict(schema='q3-a-l1-evaluation-v1',date='2026-11-29',model='GPT-6',identity='代码助手2',
        threshold_mm=threshold_mm,case_denominator=len(references['cases']),
        missing_prediction_cases=sorted(set(references['cases'])-set(predictions)),
        unknown_channels_excluded=sum(case.get(n,{}).get('state','unknown')=='unknown'
            for case in references['cases'].values() for n in NAMES),summaries=summaries,rows=rows,
        error_statistics='分别报告有候选配对及成功定位的条件误差；缺失与超阈值误差均计入失败分母',
        downstream='十类Dice、假连接与AUPRC由同一冻结局部模型的配对完整预测单独评价')


def run(reference_path,prediction_root,output):
    reference = read_json(reference_path)
    root,output = Path(prediction_root).resolve(strict=True),Path(output).resolve()
    predictions = {}
    for name in reference['cases']:
        path = root/(name+'.evidence.json')
        if path.parent!=root:
            raise ValueError('参考病例名称不能包含目录')
        if path.exists():
            value = read_json(path)
            if value.get('case_id')!=name:
                raise ValueError('预测病例身份不同')
            predictions[name] = value
    result = evaluate(reference,predictions)
    if output.exists():
        raise FileExistsError('评价输出目录已存在：'+str(output))
    output.mkdir(parents=True)
    write_json(output/'localizer.json',result)
    with (output/'localizer.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['case_id','task','kind','state','point','detected','error_mm',
            'false_positive_candidates','core_covered','diseases'])
        writer.writeheader()
        writer.writerows(dict(r,diseases=json.dumps(r['diseases'],ensure_ascii=False)) for r in result['rows'])
    return result
