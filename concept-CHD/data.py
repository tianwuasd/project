# 2026-12-18｜先心代码助手3｜概念分类数据与监督合同。
import csv
import json
import math
from collections import Counter
from pathlib import Path

import torch


M_IDS = [f"M{i:02d}" for i in range(1, 38)]
Y_IDS = "VSD SV ASD SA AVSD ToF DORV TGA TAC PuA PS PAS IAA AAH CoA RAA DAA APVC DSVC PDA AAOCA".split()
M_EXCLUDED = {"M12", "M13", "M14", "M32", "M33", "M34", "M35"}


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"CSV 列名为空或重复：{path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"CSV 行宽不一致：{path}")
    return rows, reader.fieldnames


def _index(rows, fields, name):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if any(not part for part in key) or key in result:
            raise ValueError(f"{name} 联合键为空或重复")
        result[key] = row
    return result


def _matrix(path, sources, targets):
    rows, columns = _rows(path)
    if columns != ["source_id", *targets] or [row["source_id"] for row in rows] != sources:
        raise ValueError(f"关系矩阵轴顺序不一致：{path}")
    result = torch.tensor([[float(row[key]) for key in targets] for row in rows], dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise ValueError(f"关系矩阵含非有限值：{path}")
    nonempty = result.abs().sum(0)
    if not torch.allclose(nonempty[nonempty > 0], torch.ones_like(nonempty[nonempty > 0]), atol=1e-6):
        raise ValueError(f"关系矩阵非零目标列未归一化：{path}")
    return result


def _splits(cases, manifest, *, complete=False):
    frozen = _index(manifest, ["case_id"], "运行清单")
    known = {row["scan_id"] for row in cases}
    if not set(key[0] for key in frozen).issubset(known):
        raise ValueError("冻结运行清单存在标签表缺失的扫描")
    fixed = {}
    for (scan_id,), row in frozen.items():
        roles = row["roles"]
        if not isinstance(roles, list) or len(roles) != 1 or roles[0] not in {"train", "validation", "test"}:
            raise ValueError("冻结扫描必须具有唯一训练、验证或测试角色")
        fixed[scan_id] = roles[0]
    held = {row["subject_group"] for row in cases if fixed.get(row["scan_id"]) in {"validation", "test"}}
    selected, split, excluded = [], [], Counter()
    group_roles = {}
    for row in sorted(cases, key=lambda item: item["scan_id"]):
        scan_id, group = row["scan_id"], row["subject_group"]
        if not group:
            raise ValueError("subject_group 为空")
        role = fixed.get(scan_id)
        if role is None:
            if group in held:
                excluded["held_out_subject"] += 1
                continue
            if row["scale_status"] == "slice_count_conflict":
                excluded["slice_count_conflict"] += 1
                continue
            if complete:
                raise ValueError("完整划分遗漏了未排除的扫描")
            role = "train"
        if row["scale_status"] != "author_spacing":
            raise ValueError("纳入扫描缺少合格的作者间距记录")
        if group in group_roles and group_roles[group] != role:
            raise ValueError("同一 subject_group 跨训练、验证或测试组")
        group_roles[group] = role
        selected.append(row)
        split.append(role)
    return selected, split, dict(excluded)


def _features(labels, features, ids, train, patient_weight, train_targets=False, hidden=()):
    if not features:
        return torch.empty((len(ids), 0)), torch.empty((len(ids), 0)), torch.empty(0), torch.empty(0)
    if len(set(features)) != len(features) or any(key == "F257" or key not in {f"F{i:03d}" for i in range(1, 371)} for key in features):
        raise ValueError("连续特征白名单包含重复项、非 F 编号或类别字段 F257")
    rows, columns = _rows(labels / "auxiliary_features.csv")
    lookup = _index(rows, ["scan_id"], "连续特征")
    if any(key not in columns for key in features):
        raise ValueError("连续特征白名单含不存在的列")
    values = []
    for i, scan_id in enumerate(ids):
        if (train_targets and not train[i]) or i in hidden:
            values.append([math.nan] * len(features))
            continue
        row = lookup[(scan_id,)]
        values.append([float(row[key]) if row[key].strip() else math.nan for key in features])
    raw = torch.tensor(values, dtype=torch.float64)
    valid = torch.isfinite(raw)
    if not torch.all(valid[train].double().mean(0) >= .9):
        raise ValueError("审核白名单存在训练有效率低于 90% 的特征")
    weight = patient_weight[train, None].double() * valid[train]
    observed = raw[train].nan_to_num(nan=0., posinf=0., neginf=0.)
    mean = (observed * weight).sum(0) / weight.sum(0)
    variance = ((observed - mean).square() * weight).sum(0) / weight.sum(0)
    if not torch.all(variance > 0):
        raise ValueError("审核白名单存在训练常量特征")
    std = variance.sqrt()
    normalized = torch.where(valid, (raw - mean) / std, 0.).float()
    if not torch.isfinite(normalized).all():
        raise ValueError("连续特征标准化产生非有限值")
    return normalized, valid.float(), mean.float(), std.float()


def _v2_supervision(labels, spec, cases, selected, records, covered):
    accepted = spec['accepted_links']
    strong = spec['version'] in ('2026-12-19_v2.1','2026-12-19_v2.2')
    pairs = spec.get('strong_negative_pairs', [])
    if strong:
        if pairs != [['PuA','PS'],['DORV','TGA'],['IAA','CoA']] or spec['strong_negative_weight'] != 1.:
            raise ValueError('互斥疾病对或强阴性权重不符')
    elif 'strong_negative_pairs' in spec or 'strong_negative_weight' in spec:
        raise ValueError('v2.0 不接受强阴性配置')
    opposite = {k:v for a,b in pairs for k,v in ((a,b),(b,a))}
    policy = 'target_positive_with_project_exclusions' if strong else 'assumed_complete_with_target_positive'
    if (not isinstance(accepted, list) or len(set(accepted)) != len(accepted)
            or set(accepted) != {'candidate_exact_key','candidate_duplicate_agree',
                                'candidate_missing_patient_id','joint_key_review','merged_identical_ct',
                                'project_group_only','unique_patient_blank_ct'}
            or spec['require_positive'] is not True or spec['weak_negative_weight'] != .2
            or spec['unknown_weight'] != 0 or spec['weights'] != 'disease_labels_weak_negative.csv'):
        raise ValueError('新版疾病监督规则不匹配')
    rows, columns = _rows(labels / spec['weights'])
    if columns[1:43] != Y_IDS + [k+'_weight' for k in Y_IDS]:
        raise ValueError('新版疾病目标或权重轴顺序不匹配')
    lookup = _index(rows, ['scan_id'], '疾病监督权重')
    if lookup.keys() != records.keys():
        raise ValueError('新版疾病权重扫描集合不完整')
    ids = {row['scan_id'] for row in selected}
    eligible_ids = set()
    rule_counts = Counter()
    for case in cases:
        key = case['scan_id']
        record, row = records[(key,)], lookup[(key,)]
        link = case['diagnosis_link']
        eligible = key in ids and link in accepted and any(record[k]=='present' for k in Y_IDS)
        if (link != record['association_status'] or link != row['association_status']
                or row['policy'] != policy or row['label_version'] != spec['version'].split('_')[-1]
                or row['concept_chd_eligible'] != str(eligible).lower()):
            raise ValueError('诊断来源、阳性条件或监督资格冲突')
        if eligible:
            eligible_ids.add(key)
        for k in Y_IDS:
            present = record[k]=='present'
            weak = eligible and not present
            expected = '1' if present else '0' if weak else 'unknown'
            # 研究规则仅提高另一侧未提及项的权重，原始双阳性保持不变。
            by_rule = weak and k in opposite and record[opposite[k]]=='present'
            if by_rule:
                rule_counts[key] += 1
            weight = 1. if by_rule or (eligible and present) else .2 if weak else 0.
            if (record[k] not in {'present','unknown'} or ((key,k) in covered) != weak
                    or row[k] != expected or float(row[k+'_weight']) != weight):
                raise ValueError('疾病原始标签、研究假设覆盖和权重相互矛盾')
    return eligible_ids, lookup, rule_counts


def load_data(labels: Path, run: Path, features: list[str], coverage: Path | None = None,
              *, train_targets=False, hide_test=False) -> dict:
    labels = Path(labels)
    cases, _ = _rows(labels / "cases.csv")
    _index(cases, ["scan_id"], "扫描表")
    with Path(run).open(encoding="utf-8") as stream:
        spec = json.load(stream)
    manifest = spec["prepared"]["manifest"]["cases"]
    ordinary = spec.get('version') == '2026-12-19_v2.2'
    v2 = ordinary or spec.get('version') in ('2026-12-19_v2.0','2026-12-19_v2.1')
    if ordinary and (type(spec.get('medical_positive_weight')) not in (int,float)
                     or spec['medical_positive_weight'] != 1.):
        raise ValueError('v2.2 医学概念阳性系数必须为 1')
    if not ordinary and 'medical_positive_weight' in spec:
        raise ValueError('旧版划分不允许替换医学概念权重')
    if not v2 and ('accepted_links' in spec or (labels/'disease_labels_weak_negative.csv').exists()):
        raise ValueError('输入标签与划分版本不一致')
    if v2 and (coverage is None or spec['coverage'] != 'concept_CHD_assumed_coverage.csv'
               or Path(coverage).resolve(strict=True) != (labels/spec['coverage']).resolve(strict=True)
               or Path(run).resolve(strict=True) != (labels/'split.json').resolve(strict=True)):
        raise ValueError('新版标签要求同目录的 split.json 和研究假设覆盖表')
    selected, split, excluded = _splits(cases, manifest, complete=v2)
    ids = [row["scan_id"] for row in selected]
    groups = [row["subject_group"] for row in selected]
    train = torch.tensor([role == "train" for role in split], dtype=torch.bool)
    if not train.any():
        raise ValueError("训练组为空")
    counts = Counter(zip(split, groups))
    patient_weight = torch.tensor([1. / counts[(role, group)] for role, group in zip(split, groups)])
    _, axis = _rows(labels / "Q3_agent_02_CC.csv")
    concepts = axis[1:]
    c_ids = concepts[:-37]
    if len(c_ids) != 134 or len(set(concepts)) != 171 or concepts[-37:] != M_IDS or any(not key.startswith("C") for key in c_ids):
        raise ValueError("概念轴必须为 134 个唯一 C 编号及 M01–M37")
    priors = {
        "CC": _matrix(labels / "Q3_agent_02_CC.csv", concepts, concepts),
        "CY": _matrix(labels / "Q3_agent_02_CY.csv", concepts, Y_IDS),
        "YY": _matrix(labels / "Q3_agent_02_YY.csv", Y_IDS, Y_IDS),
    }
    if priors["CC"].diagonal().any() or priors["YY"].diagonal().any():
        raise ValueError("CC、YY 对角线必须为零")
    c_rows, _ = _rows(labels / "imaging_concepts.csv")
    m_rows, _ = _rows(labels / "mathematical_concepts.csv")
    y_rows, y_columns = _rows(labels / "disease_labels.csv")
    if y_columns[1:22] != Y_IDS:
        raise ValueError("疾病表轴顺序与既定 21 类不一致")
    c_lookup = _index(c_rows, ["scan_id", "concept_id"], "医学概念")
    m_lookup = _index(m_rows, ["scan_id", "feature_id"], "数学概念")
    y_lookup = _index(y_rows, ["scan_id"], "疾病标签")
    all_ids = {row["scan_id"] for row in cases}
    if set(c_lookup) != {(scan_id, key) for scan_id in all_ids for key in c_ids}:
        raise ValueError("医学概念表扫描及概念集合不完整")
    if set(m_lookup) != {(scan_id, key) for scan_id in all_ids for key in M_IDS} or set(y_lookup) != {(key,) for key in all_ids}:
        raise ValueError("数学概念或疾病表扫描集合不完整")
    covered = set()
    if coverage is not None:
        rows, columns = _rows(coverage)
        if columns != ["scan_id", "disease_id"]:
            raise ValueError("覆盖审核表列必须为 scan_id,disease_id")
        covered = set(_index(rows, columns, "疾病覆盖审核"))
        if any(scan_id not in all_ids or disease not in Y_IDS for scan_id, disease in covered):
            raise ValueError("疾病覆盖审核引用未知扫描或病种")
    if v2:
        eligible_ids, weight_rows, rule_counts = _v2_supervision(labels, spec, cases, selected, y_lookup, covered)
    n = len(ids)
    m, m_mask = torch.zeros((n, 37)), torch.zeros((n, 37))
    weak = torch.zeros((n, 134))
    y, y_weight = torch.zeros((n, 21)), torch.zeros((n, 21))
    weak_types = Counter()
    disease_candidates = 0
    for i, scan_id in enumerate(ids):
        for j, key in enumerate(c_ids):
            row = c_lookup[(scan_id, key)]
            if row["status"] not in {"present", "unknown", "probability"}:
                raise ValueError("未知医学概念状态")
            use = 'positive' if ordinary else 'weak_positive'
            if ordinary and (row['training_use']=='weak_positive' or
                             (row['training_use']=='positive' and
                              (row['source']!='English_GT' or row['status']!='present'))):
                raise ValueError('新版医学概念监督来源或状态冲突')
            if row["source"] == "English_GT" and row["training_use"] == use and row["status"] == "present":
                if row["evidence_type"] not in {"exact_term", "mapped_term"}:
                    raise ValueError("医学概念阳性匹配类型未经允许")
                weak[i, j] = 1.
                if train[i]:
                    weak_types[row["evidence_type"]] += 1
        for j, key in enumerate(M_IDS):
            status = m_lookup[(scan_id, key)]["status"]
            if status not in {"present", "absent", "unknown"}:
                raise ValueError("未知数学概念状态")
            m[i, j] = float(status == "present")
            m_mask[i, j] = float(status != "unknown")
        record = y_lookup[(scan_id,)]
        states = [record[key] for key in Y_IDS]
        if any(state not in {"present", "unknown"} for state in states):
            raise ValueError("未知疾病原始状态")
        y[i] = torch.tensor([float(state == "present") for state in states])
        eligible = (scan_id in eligible_ids if v2 else
                    selected[i]["diagnosis_link"] == "candidate_exact_key" and
                    record["association_status"] == "candidate_exact_key" and "present" in states)
        if train[i] and eligible:
            disease_candidates += 1
        if v2:
            y_weight[i] = torch.tensor([float(weight_rows[(scan_id,)][key+'_weight']) for key in Y_IDS])
        elif eligible:
            for j, key in enumerate(Y_IDS):
                y_weight[i, j] = 1. if states[j] == "present" else .2 if (scan_id, key) in covered else 0.
    # 资格在训练患者内固定，验证和测试的标签不改变前向连接。
    positive_groups, negative_groups = [], []
    for j in range(37):
        positive_groups.append(len({groups[i] for i in range(n) if train[i] and m_mask[i, j] and m[i, j]}))
        negative_groups.append(len({groups[i] for i in range(n) if train[i] and m_mask[i, j] and not m[i, j]}))
    m_eligible = torch.tensor([key not in M_EXCLUDED and pos >= 5 and neg >= 5 for key, pos, neg in zip(M_IDS, positive_groups, negative_groups)])
    weak_targets = weak[train].sum(0) > 0
    disease_positive = ((y[train] == 1) & (y_weight[train] > 0)).any(0)
    disease_negative = ((y[train] == 0) & (y_weight[train] > 0)).any(0)
    disease_eligible = disease_positive & disease_negative
    y_weight *= disease_eligible
    sources = torch.cat((torch.zeros(134, dtype=torch.bool), m_eligible))
    targets = torch.cat((weak_targets, m_eligible))
    masks = {
        "CC": sources[:, None] & targets[None, :],
        "CY": sources[:, None] & disease_eligible[None, :],
        "YY": disease_eligible[:, None] & disease_eligible[None, :],
    }
    masks["CC"].fill_diagonal_(False)
    masks["YY"].fill_diagonal_(False)
    raw_m_valid = int(m_mask[train].sum())
    m_mask *= m_eligible
    hidden = {i for i, role in enumerate(split) if role == "test"} if hide_test else set()
    f, f_mask, mean, std = _features(labels, features, ids, train, patient_weight, train_targets, hidden)
    supervision = {}
    prefix = 'positive' if ordinary else 'weak'
    type_field = prefix + '_training_types'
    if v2:
        by_role = dict(Counter(role for key,role in zip(ids,split) if key in eligible_ids))
        actual = dict(split_counts=dict(Counter(split)), training_groups=len({groups[i] for i in range(n) if train[i]}),
                      disease_candidates=disease_candidates, eligible_by_role=by_role)
        actual[type_field] = dict(weak_types)
        if actual != spec['statistics'] or len(cases)!=1277 or excluded!={'held_out_subject':4,'slice_count_conflict':3}:
            raise ValueError('新版划分、排除或疾病监督计数变化')
        supervision = dict(label_version=spec['version'], eligible_by_role=by_role, supervision_table=spec['weights'])
        if ordinary:
            positives = {role:int(weak[[s==role for s in split]].sum()) for role in by_role}
            if positives != dict(train=373,validation=74,test=233):
                raise ValueError('医学概念普通阳性分组计数变化')
            supervision.update(medical_positive_weight=1., medical_positive_by_role=positives)
        if spec['version'] in ('2026-12-19_v2.1','2026-12-19_v2.2'):
            counts = {role:sum(rule_counts[k] for k,s in zip(ids,split) if s==role) for role in by_role}
            if counts != dict(train=396,validation=64,test=288) or len(rule_counts)!=621:
                raise ValueError('研究规则阴性计数变化')
            supervision.update(rule_negative_by_role=counts, rule_negative_scans=len(rule_counts),
                               assumed_weak_negatives=len(covered)-sum(counts.values()))
    return {
        "ids": ids, "groups": groups, "split": split,
        "concepts": concepts, "diseases": list(Y_IDS),
        "priors": priors, "masks": masks, "mean": mean, "std": std,
        "batch": {"m": m, "m_mask": m_mask, "weak": weak, "y": y, "y_weight": y_weight,
                  "patient_weight": patient_weight, "f": f, "f_mask": f_mask},
        "statistics": {
            **supervision,
            "split_counts": dict(Counter(split)), "excluded": excluded,
            "training_groups": len({groups[i] for i in range(n) if train[i]}),
            prefix+"_training_positions": int(weak[train].sum()),
            type_field: dict(weak_types),
            prefix+"_training_concepts": int(weak_targets.sum()),
            "raw_m_training_valid": raw_m_valid,
            "m_positive_groups": positive_groups, "m_negative_groups": negative_groups,
            "eligible_m": [key for key, enabled in zip(M_IDS, m_eligible) if enabled],
            "disease_candidates": disease_candidates,
            "eligible_diseases": [key for key, enabled in zip(Y_IDS, disease_eligible) if enabled],
            "coverage_rows": len(covered), "features": list(features),
            "patient_level_verified": False,
        },
    }
