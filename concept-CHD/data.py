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


def _splits(cases, manifest):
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
            role = "train"
        if row["scale_status"] != "author_spacing":
            raise ValueError("纳入扫描缺少合格的作者间距记录")
        if group in group_roles and group_roles[group] != role:
            raise ValueError("同一 subject_group 跨训练、验证或测试组")
        group_roles[group] = role
        selected.append(row)
        split.append(role)
    return selected, split, dict(excluded)


def _features(labels, features, ids, train, patient_weight):
    if not features:
        return torch.empty((len(ids), 0)), torch.empty((len(ids), 0)), torch.empty(0), torch.empty(0)
    if len(set(features)) != len(features) or any(key == "F257" or key not in {f"F{i:03d}" for i in range(1, 371)} for key in features):
        raise ValueError("连续特征白名单包含重复项、非 F 编号或类别字段 F257")
    rows, columns = _rows(labels / "auxiliary_features.csv")
    lookup = _index(rows, ["scan_id"], "连续特征")
    if any(key not in columns for key in features):
        raise ValueError("连续特征白名单含不存在的列")
    values = []
    for scan_id in ids:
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


def load_data(labels: Path, run: Path, features: list[str], coverage: Path | None = None) -> dict:
    labels = Path(labels)
    cases, _ = _rows(labels / "cases.csv")
    _index(cases, ["scan_id"], "扫描表")
    with Path(run).open(encoding="utf-8") as stream:
        manifest = json.load(stream)["prepared"]["manifest"]["cases"]
    selected, split, excluded = _splits(cases, manifest)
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
            if row["source"] == "English_GT" and row["training_use"] == "weak_positive" and row["status"] == "present":
                if row["evidence_type"] not in {"exact_term", "mapped_term"}:
                    raise ValueError("弱阳性匹配类型未经允许")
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
        eligible = selected[i]["diagnosis_link"] == "candidate_exact_key" and record["association_status"] == "candidate_exact_key" and "present" in states
        if train[i] and eligible:
            disease_candidates += 1
        if eligible:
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
    f, f_mask, mean, std = _features(labels, features, ids, train, patient_weight)
    return {
        "ids": ids, "groups": groups, "split": split,
        "concepts": concepts, "diseases": list(Y_IDS),
        "priors": priors, "masks": masks, "mean": mean, "std": std,
        "batch": {"m": m, "m_mask": m_mask, "weak": weak, "y": y, "y_weight": y_weight,
                  "patient_weight": patient_weight, "f": f, "f_mask": f_mask},
        "statistics": {
            "split_counts": dict(Counter(split)), "excluded": excluded,
            "training_groups": len({groups[i] for i in range(n) if train[i]}),
            "weak_training_positions": int(weak[train].sum()),
            "weak_training_types": dict(weak_types),
            "weak_training_concepts": int(weak_targets.sum()),
            "raw_m_training_valid": raw_m_valid,
            "m_positive_groups": positive_groups, "m_negative_groups": negative_groups,
            "eligible_m": [key for key, enabled in zip(M_IDS, m_eligible) if enabled],
            "disease_candidates": disease_candidates,
            "eligible_diseases": [key for key, enabled in zip(Y_IDS, disease_eligible) if enabled],
            "coverage_rows": len(covered), "features": list(features),
            "patient_level_verified": False,
        },
    }
