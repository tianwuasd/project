# 2026-12-03，模型未提供，代码助手3：原位编译科研患者角色与观察排除合同。
from pathlib import Path
from time import monotonic

from ...artifacts.store import digest, file_digest, read_json


PROJECTION_VERSION = 'chd1282-qindex-observed-closure-v1'
ROLE_DEFINITION = dict(train=['A', 'B'], validation=['C'], test=['D'], excluded='predict')
H_SOURCE = dict(source='formal_summary', selector='formal_included', closure='cohort.patient')


def compile_sources(reference, dataset):
    if reference['projection_version'] != PROJECTION_VERSION or dataset != 'chd1282':
        raise ValueError('原位分组来源编译目前仅定义CHD1282科研合同')
    if reference['role_definition'] != ROLE_DEFINITION or reference['h_source'] != H_SOURCE:
        raise ValueError('患者投影或H闭包定义不同')
    sources = reference['source_references']
    required = {'q_groups', 'q_split', 'manifest', 'cohort', 'policy', 'formal_summary'}
    if set(sources) != required:
        raise ValueError('患者原位来源不完整')
    values = {}
    for name, source in sources.items():
        if not Path(source['path']).is_absolute() or file_digest(source['path']) != source['sha256']:
            raise ValueError('科研原位来源摘要不同：'+name)
        values[name] = read_json(source['path'])
    split, cohort = values['q_split'], values['cohort']['cases']
    if split['protocol'] != 'chd1282-q-scheme-a-v1' or values['manifest']['dataset'] != dataset:
        raise ValueError('原位来源协议或数据集不同')
    groups = split['groups']
    if groups != values['q_groups'] or set(groups) != set('ABCD'):
        raise ValueError('Q组别与固定分组原件不同')
    index = [name for names in groups.values() for name in names]
    if len(set(index)) != len(index) or set(index) != set(split['cases']):
        raise ValueError('索引扫描跨组重复或成员不完整')
    formal = {row['case_id']: row for row in values['manifest']['cases']}
    if len(formal) != len(values['manifest']['cases']):
        raise ValueError('正式清单病例编号重复')
    observed = [row['case_id'] for row in values['formal_summary']['cases'] if row['formal_included']]
    if not observed or len(set(observed)) != len(observed):
        raise ValueError('正式已观察集合为空或重复')
    excluded = set()
    for name in observed:
        patient = cohort[name]['patient']
        if not patient or formal[name]['patient'] != patient:
            raise ValueError('已观察集合缺少一致的冻结患者映射')
        excluded.add(patient)
    cases, patient_roles = {}, {}
    for group, names in groups.items():
        for name in names:
            entry = split['cases'][name]
            patient = entry['patient']
            if (not patient or formal[name]['patient'] != patient or cohort[name]['patient'] != patient
                    or entry['q_group'] != group or not entry['included'] or not entry['index_scan']
                    or cohort[name]['role'] != entry['source_role']):
                raise ValueError('原位索引/正式输入/患者映射不一致')
            role = 'predict' if patient in excluded else ('train' if group in 'AB' else
                                                         'validation' if group == 'C' else 'test')
            if group in 'AB' and entry['source_role'] != 'train':
                raise ValueError('原A/B病例未保留原始训练角色')
            if patient in patient_roles and patient_roles[patient] != role:
                raise ValueError('同患者在原位编译结果跨越科研角色')
            patient_roles[patient] = role
            cases[name] = dict(patient_id=patient, role=role, source_key=formal[name]['source_key'],
                                source_sha256=formal[name]['sha256'])
    closure = sorted(name for name, row in cohort.items() if row['patient'] in excluded)
    denominators = {role: dict(cases=sum(row['role'] == role for row in cases.values()),
                               patients=len({row['patient_id'] for row in cases.values() if row['role'] == role}))
                    for role in ('train', 'validation', 'test', 'predict')}
    return dict(protocol='cht-voxtell-patients-v1', dataset=dataset,
                projection_version=PROJECTION_VERSION, patient_namespace=reference['patient_namespace'],
                excluded_patient_ids=sorted(excluded), excluded_case_ids=closure, cases=cases,
                source_sha256={name:source['sha256'] for name, source in sources.items()},
                closure_scans=len(closure), denominators=denominators,
                role_definition=ROLE_DEFINITION, h_source=H_SOURCE)


def patient_contract(native, dataset):
    reference = native['patient_contract']
    value = compile_sources(reference, dataset)
    compiled = digest(value)
    if compiled != reference['expected_compiled_sha256'] or value['denominators'] != reference['expected_denominators']:
        raise ValueError('内存患者合同摘要或分母与负责人固定证据不同')
    if 'excluded_patient_ids' in native and set(native['excluded_patient_ids']) != set(value['excluded_patient_ids']):
        raise ValueError('手填观察排除集与固定原位来源计算结果不同')
    native['excluded_patient_ids'] = value['excluded_patient_ids']
    value['compiled_sha256'] = compiled
    value['approval_reference'] = reference['approval_reference']
    if value['protocol'] != 'cht-voxtell-patients-v1' or value['dataset'] != dataset:
        raise ValueError('患者合同协议或数据集不同')
    if not value['approval_reference'] or not value['patient_namespace']:
        raise ValueError('缺少科研审签来源或患者键命名空间')
    excluded = value['excluded_patient_ids']
    if not excluded or len(set(excluded)) != len(excluded) or set(excluded) != set(native['excluded_patient_ids']):
        raise ValueError('原生输入未完整继承科研侧已观察患者排除集')
    roles = {}
    for item in value['cases'].values():
        patient, role = item['patient_id'], item['role']
        if not patient or role not in ('train', 'validation', 'test', 'predict'):
            raise ValueError('科研患者身份或角色无效')
        if patient in roles and roles[patient] != role:
            raise ValueError('同一患者不能分属不同科研角色')
        if role in ('train', 'validation') and patient in excluded:
            raise ValueError('已观察患者不能参与优化器训练或选参验证')
        roles[patient] = role
    return value


def audit_patient_sources(source_root, formal_summary, patient_namespace):
    started = monotonic()
    root = Path(source_root).resolve(strict=True)
    names = dict(q_groups='q_groups.json', q_split='q1282_split.json', manifest='chd1282_manifest.json',
                 cohort='chd1282_cohort.json', policy='chd1282_policy.json')
    paths = {name:root/file for name, file in names.items()}
    paths['formal_summary'] = Path(formal_summary).resolve(strict=True)
    reference = dict(projection_version=PROJECTION_VERSION, patient_namespace=patient_namespace,
        source_references={name:dict(path=str(path), sha256=file_digest(path)) for name,path in paths.items()},
        role_definition=ROLE_DEFINITION, h_source=H_SOURCE)
    value = compile_sources(reference, 'chd1282')
    return dict(compiled_sha256=digest(value), denominators=value['denominators'],
        observed_patients=len(value['excluded_patient_ids']), closure_scans=value['closure_scans'],
        source_sha256=value['source_sha256'], projection_version=PROJECTION_VERSION,
        patient_namespace=patient_namespace, approval_verified=False,
        patient_roster_written=False, image_reads=0, updates=0,
        indexed_cases=len(value['cases']), source_files=len(paths),
        source_bytes=sum(path.stat().st_size for path in paths.values()), seconds=monotonic()-started)


def project_case(row, contract):
    entry = contract['cases'][row['case_id']]
    if entry['patient_id'] != row.get('patient'):
        raise ValueError('CHT患者键与科研冻结患者键不同')
    if entry['source_key'] != row.get('source_key') or entry['source_sha256'] != row['sha256']:
        raise ValueError('实际绑定source_key或原文件摘要与冻结索引不同')
    role = entry['role']
    if role != row['roles'][0]:
        # VoxTell训练含原Q的A/B，原B的predict仅是Q路径内的含义。
        if not (role == 'train' and row.get('q_group') == 'B' and
                row.get('source_role') == 'train' and row['roles'] == ['predict']):
            if not (role == 'predict' and entry['patient_id'] in contract['excluded_patient_ids']):
                raise ValueError('科研角色投影未对应核定的原始分组来源')
    if role == 'train' and row.get('q_group') is not None and row['q_group'] not in ('A', 'B'):
        raise ValueError('VoxTell训练患者必须来自核定原A/B集合')
    return dict(row, roles=[role], patient_namespace=contract['patient_namespace'])
