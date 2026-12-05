# 2026-12-02，模型未提供，代码助手3：双数据集文字目标与监督已知性。
from pathlib import Path
import json

from ...datasets.manifest import LABELS


def target_spec(dataset, targets):
    labels = LABELS[dataset]
    if not isinstance(targets, list) or not targets:
        raise ValueError('需要显式的类别编号及目标文字列表')
    result, ids, prompts = [], set(), set()
    for target in targets:
        if not isinstance(target, dict) or set(target) != {'class_id', 'prompt'}:
            raise ValueError('每个目标必须含class_id与prompt')
        index, text = target['class_id'], target['prompt']
        if type(index) is not int or not 0 < index < len(labels) or index in ids:
            raise ValueError('目标类别编号超出数据集或重复')
        if not isinstance(text, str) or not text.strip() or text != text.strip():
            raise ValueError('目标文字为空或含首尾空白')
        normalized = text.lower()
        if normalized in prompts:
            raise ValueError('目标文字转小写后重复')
        result.append(dict(class_id=index, label=labels[index], prompt=normalized))
        ids.add(index)
        prompts.add(normalized)
    return result


def bind_case(row, dataset, targets, *, role, excluded_patients, with_label=True):
    spec = target_spec(dataset, targets)
    if role not in ('train', 'validation', 'test', 'predict') or role not in row['roles']:
        raise ValueError('病例没有本次所需的冻结角色')
    name, patient = row['case_id'], row.get('patient')
    if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
        raise ValueError('病例编号不是有效文件名')
    if not isinstance(patient, str) or not patient.strip():
        raise ValueError('需要明确患者身份，不能从病例文件名猜测')
    if role == 'train' and patient in excluded_patients:
        raise ValueError('已观察或排除患者不能进入新训练')
    unknown = row['unknown_classes']
    if not isinstance(unknown, list) or any(type(i) is not int or not 0 < i < len(LABELS[dataset]) for i in unknown):
        raise ValueError('缺少合法的逐类未知标注声明')
    absent = set(row.get('known_absent_classes', []))
    if absent & set(unknown):
        raise ValueError('已知缺如与未知监督不能重叠')
    if with_label and role in ('train', 'validation') and not row.get('label'):
        raise ValueError('训练和验证必须有对应标签来源')
    return dict(case_id=name, patient=patient, patient_namespace=row['patient_namespace'],
                dataset=dataset, role=role, image=row['image'],
                label=row.get('label') if with_label and role in ('train', 'validation') else None,
                targets=spec, known=[item['class_id'] not in unknown for item in spec],
                unknown_classes=sorted(set(unknown)), known_absent_classes=sorted(absent),
                ignore_label_ids=list(row.get('ignore_label_ids', [])),
                geometry_policy=row['geometry_policy'], spacing_xyz=list(row['spacing_xyz']),
                spacing_evidence=row.get('spacing_evidence'), source_stamp=row.get('source_stamp'))


def geometry_arguments(case, binding):
    # 2026-12-03，模型未提供，代码助手3：共享索引的间距与来源只能取冻结清单。
    policy = case.get('geometry_policy', 'strict_affine')
    arguments = dict(geometry_policy=policy, dataset=case.get('dataset'),
                     spacing_xyz=case.get('spacing_xyz'), spacing_source=case.get('spacing_source'))
    if policy == 'shared_index_excel':
        if binding['dataset'] != 'chd1282' or binding['geometry_policy'] != policy:
            raise ValueError('共享索引模式与冻结数据集或空间政策不同')
        evidence = binding['spacing_evidence']
        if (not isinstance(evidence, dict) or set(evidence) != {'source', 'row', 'sha256'}
                or not isinstance(evidence['source'], str) or not evidence['source']
                or type(evidence['row']) is not int or evidence['row'] < 1
                or not isinstance(evidence['sha256'], str) or len(evidence['sha256']) != 64):
            raise ValueError('共享索引缺少冻结作者间距的原位来源、行号或摘要')
        fixed = dict(dataset=binding['dataset'], spacing_xyz=binding['spacing_xyz'],
                     spacing_source=json.dumps(evidence, sort_keys=True, ensure_ascii=False, separators=(',', ':')))
        for name, value in fixed.items():
            if name in case and case[name] != value:
                raise ValueError('原生空间字段与冻结来源不同：'+name)
        arguments.update(fixed)
    expected = 'shared_index_excel' if policy == 'shared_index_excel' else 'verified'
    if case['image_label_grid'] != expected:
        raise ValueError('原生网格声明与显式空间政策不同')
    return arguments
