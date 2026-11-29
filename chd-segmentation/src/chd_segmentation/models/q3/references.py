import numpy as np


def review_reference(case):
    result = dict(case)
    missing = []
    result['unresolved_diseases'] = []
    branches = case.get('branches',[])
    result['input_branch_count'] = len(branches)
    result['independent_branch_count'] = sum(bool(b.get('reference_source')) for b in branches)
    required = dict(edges=('structure','target','connected','reference_source'),diseases=('rule','positive','reference_source'),
        visibility=('structure','point_mm','visible','reference_source'),
        branches=('id',),anatomy_fields=('field','present','point_mm','reference_source'))
    for key,fields in required.items():
        rows = []
        for index,row in enumerate(case.get(key,[])):
            row = {name:value for name,value in row.items() if value is not None}
            for name in ('connected','abnormal','directed','truncated','continues','positive','present'):
                if row.get(name) is not None and type(row[name]) is not bool:
                    raise ValueError('独立参考判断类型无效：'+name)
            for name in ('point_mm','instance_center_mm','opening_mm','corridor_start_mm','receiver_point_mm'):
                if row.get(name) is not None:
                    validate_xyz(row[name],name)
            for name in ('points_mm','source_path_mm','corridor_path_mm'):
                if row.get(name) is not None:
                    for point in row[name]:
                        validate_xyz(point,name)
            if key=='branches':
                n = len(row.get('points_mm') or [])
                for name in ('visible','endpoint_known','reference_segment','smooth','acute_bend','stenosis'):
                    values = row.get(name)
                    if values is not None and ((n and len(values)!=n) or any(
                            v is not None and type(v) is not bool for v in values)):
                        raise ValueError('独立逐点参考类型或长度无效：'+name)
                values = row.get('radius_mm')
                if values is not None and ((n and len(values)!=n) or any(r is not None and
                        (type(r) not in (float,int) or not np.isfinite(r) or r<=0) for r in values)):
                    raise ValueError('独立逐点内切半径无效')
            if key=='visibility' and row.get('visible') is not None and type(row['visible']) is not bool:
                raise ValueError('独立可见性判断类型无效')
            absent = [name for name in fields if row.get(name) is None or row.get(name)=='']
            if absent:
                missing.append(dict(collection=key,index=index,id=row.get('id'),missing=absent))
                if key=='diseases':
                    result['unresolved_diseases'].append(dict(rule=row.get('rule'),reference=None,prediction=None,
                        missing=absent,reference_index=index))
                if key!='edges':
                    continue
            if key=='branches' and not row.get('reference_source'):
                missing.append(dict(collection=key,index=index,id=row['id'],missing=['reference_source']))
                continue
            if key=='branches' and not row.get('structure'):
                missing.append(dict(collection=key,index=index,id=row['id'],missing=['structure']))
            if key=='anatomy_fields':
                if 'instance_id' in row and type(row['instance_id']) not in (str,int):
                    raise ValueError('解剖实例编号类型无效')
                if 'instance_center_mm' in row and row.get('instance_id') in (None,''):
                    missing.append(dict(collection=key,index=index,field=row['field'],missing=['instance_id'],
                                        excluded_supervision='instance_center_mm'))
                planes = []
                for j,p in enumerate(row.get('support_planes',[])):
                    for name in ('normal','point_mm'):
                        if p.get(name) is not None:
                            validate_xyz(p[name],name)
                    if p.get('present') is not None and type(p['present']) is not bool:
                        raise ValueError('支持切面判断类型无效')
                    if p.get('normal') is not None and not np.linalg.norm(p['normal']):
                        raise ValueError('支持切面法线无效')
                    absent = [k for k in ('reference_source','normal','point_mm','present') if p.get(k) is None or p.get(k)=='']
                    if absent:
                        missing.append(dict(collection=key,index=index,plane=j,missing=absent))
                    else:
                        planes.append(p)
                row = dict(row,support_planes=planes)
            rows.append(row)
        result[key] = rows
    result['missing_reference_fields'] = missing
    review = case.get('negative_review',{})
    if not isinstance(review,dict) or ('whole_case_complete' in review and type(review['whole_case_complete']) is not bool):
        raise ValueError('阴性审核范围无效')
    return result


def validate_xyz(value,name):
    point = np.asarray(value)
    if point.shape!=(3,) or point.dtype.kind not in 'fiu' or not np.isfinite(point).all():
        raise ValueError('独立毫米坐标无效：'+name)


def reviewed_edge(row):
    return bool(row.get('reference_source') and row.get('structure') and row.get('target')
                and type(row.get('connected')) is bool)


def abnormal_source_fact(r):
    return bool(r.get('reference_source') and r.get('structure')=='PV' and r.get('connected') is True and (
        r.get('abnormal') is True or r.get('target') in ('RA','SVC','IVC','coronary_sinus','portal_vein','azygos_vein')))
