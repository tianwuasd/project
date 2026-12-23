# 2026-12-23 先心代码助手1-2。E3 冻结编码、测量和群体证据的内存加载。
import csv
import json
import math
from collections import Counter
from contextlib import closing
from pathlib import Path

import openpyxl
import torch

from cohort import signature
from data import M_IDS, Y_IDS, _matrix, _splits
from encoding_ct import digest, prompts


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def _selected(path, names, field=None, axis=None):
    # 只保留请求的行，短测取齐即停止。
    result = {}
    count = len(names) * (len(axis) if field else 1)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _check(len(set(reader.fieldnames)) == len(reader.fieldnames), "重复列")
        for row in reader:
            name = row["scan_id"]
            if name not in names:
                continue
            key = (name, row[field]) if field else name
            _check(key not in result and (not field or row[field] in axis)
                   and None not in row and None not in row.values(), "行重复、轴或行宽异常")
            result[key] = row
            if len(names) == 2 and len(result) == count:
                break
    _check(len(result) == count, "所需记录不完整")
    return result


def _axes(path):
    obj = _json(path)
    plan = obj.get("plan", obj)
    c = plan["concepts"]
    _check(len(c) == len(set(c)) == 171 and c[134:] == M_IDS and plan["diseases"] == Y_IDS,
           "概念或疾病轴不符")
    active = set(M_IDS) - {"M11", "M25", "M32", "M33", "M34", "M35"}
    _check(set(plan["active"]) == active and len(plan["active"]) == 31
           and len(set(plan["seen"])) == 48 and set(plan["seen"]) <= set(plan["support"])
           and len(set(plan["support"])) == 128
           and set(c[:134]) - set(plan["support"]) == {"C066", "C135", "C239", "C242", "C246", "C248"},
           "概念启用范围异常")
    for k, shape, count in (("CC", (171, 171), 274), ("CY", (171, 21), 84), ("YY", (21, 21), 88)):
        p, a, w = [torch.tensor(plan[key][k]) for key in ("prior", "allowed", "strength")]
        _check(p.shape == a.shape == w.shape == shape and a.dtype == torch.bool
               and torch.isfinite(p).all() and torch.isfinite(w).all() and (w >= 0).all()
               and p.count_nonzero() == count and not p[~a].count_nonzero(), "三表初值或掩码异常")
    return plan


def _automatic(path, ids, cases, features):
    def table(sheet, columns):
        rows = book[sheet].iter_rows(min_row=4, values_only=True)
        header = next(rows)
        _check(all(header.count(k) == 1 for k in columns), "自动测量列名变化")
        pos = [header.index(k) for k in columns]
        result = {}
        for r in rows:
            _check(r[0] in ids and r[0] not in result, "自动测量扫描轴异常")
            result[r[0]] = [r[j] for j in pos]
        _check(result.keys() == ids, "自动测量缺行")
        return result

    with closing(openpyxl.load_workbook(path, read_only=True, data_only=True)) as book:
        qc = table("逐例质控", ["group", "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "missing_prediction"])
        values = table("辅助特征", ["group", *features])
    for k in ids:
        _check(qc[k][0] == values[k][0] and qc[k][0] in ("source_test", "target_primary", "target_secondary")
               and qc[k][-1] in ("none", "IVC", "SVC")
               and qc[k][1:4] == [float(cases[k][f"spacing_{j}_mm"]) for j in "xyz"],
               "自动测量来源、间距或质控不符")
    return {k: v[1:] for k, v in values.items()}


def _features(labels, auto, parts, cases, features, weights):
    manual = _selected(labels / "auxiliary_features.csv", set(sum(parts[:2], [])))
    values = {k: [row[f] for f in features] for k, row in manual.items()}
    if len(parts) == 3:
        values.update(_automatic(auto, set(parts[2]), cases, features))
    x = torch.tensor([[math.nan if v is None or str(v).strip() == "" else float(v)
                       for v in values[k]] for k in sum(parts, [])], dtype=torch.float64)
    valid = x.isfinite()
    n = len(parts[0])
    tr = x[:n]
    w = valid[:n].double() * weights[:n, None].double()
    mass = w.sum(0)
    observed = torch.where(valid[:n], tr, 0.)
    mu = (observed*w).sum(0)/mass.clamp_min(1.e-12)
    var = ((observed-mu).square()*w).sum(0)/mass.clamp_min(1.e-12)
    constant = tr.masked_fill(~valid[:n], -torch.inf).amax(0) == tr.masked_fill(~valid[:n], torch.inf).amin(0)
    usable = (mass > 0) & (var > 0) & ~constant
    sd = torch.where(usable, var.sqrt(), 1.)
    f = torch.where(valid & usable, (x-mu)/sd, 0.).float()
    _check(torch.isfinite(f).all(), "标准化溢出")
    return f, (valid & (mass > 0)).float()


def _intervals(path, definitions, concepts, ids, cases, records, tr, smoke):
    doc = _json(path)
    rows = doc["tables"]["populations"]["candidates"]
    _check(len(rows) == len(definitions) == 84, "群体记录数异常")
    result = []
    terms = [{s.strip().casefold() for s in records[k]["source_terms"].split("|")} for k in ids]
    for row, definition in zip(rows, definitions, strict=True):
        concept, disease, term = row["concept"], row["disease"], row["required_term"]
        lo, hi = float(row["lower"]), float(row["upper"])
        _check([str(x).strip() for x in definition[:4]] == [concept, disease, row["population_id"], term]
               and [float(x) for x in definition[4:6]] == [lo, hi] and 0 <= lo <= hi <= 1
               and term.strip() and row["category"] in ("影像", "其他"), "群体字典不匹配")
        j = Y_IDS.index(disease)
        col = concepts[:134].index(concept)
        ix = [i for i in range(len(ids)) if tr["y"][i, j] == 1 and term.casefold() in terms[i]]
        groups = [cases[ids[i]]["subject_group"] for i in ix]
        counts = Counter(groups)
        n = len(counts)
        rel = n/(n+10.)*(1.-(hi-lo))*(1. if row["category"] == "影像" else .25)
        if not smoke:
            _check(n == row["patients"] and len(ix) == row["scans"]
                   and math.isclose(rel, row["reliability"], abs_tol=1e-10), "训练群体不一致")
        if n:
            w = torch.zeros(len(ids))
            for i, group in zip(ix, groups):
                w[i] = 1./(n*counts[group])
            result.append((col, w, lo, hi, rel))
    return result


def load(labels: Path, cache: Path, automatic: Path, plan: Path, evidence: Path, *,
         smoke=False, with_features=True):
    """短测仅读取训练偏移 2、1 的样本，按两人重算统计，不能用作全折结果。"""
    plan = _axes(plan)
    concepts = plan["concepts"]
    spec = _json(labels / "split.json")
    _check(spec["version"].endswith("_v2.4") and spec["medical_positive_weight"] == 1
           and spec["strong_negative_pairs"] == [] and spec["strong_negative_count"] == 0
           and spec["conditional_exclusions"] == "None", "要求撤销互斥后的 v2.4")
    manifest = spec["prepared"]["manifest"]["cases"]
    roles = {r["case_id"]: r["roles"][0] for r in manifest if len(r["roles"]) == 1}
    order = sorted(roles)
    _check(len(roles) == len(manifest) == 1270, "冻结名单不完整")
    parts = [[k for k in order if roles[k] == role] for role in ("train", "validation", "test")]
    _check(list(map(len, parts)) == [686, 128, 456], "划分数量异常")
    if smoke:
        parts = [[parts[0][i] for i in (2, 1)]]
    ids = sum(parts, [])
    wanted = set(ids)
    cases = _selected(labels / "cases.csv", wanted)
    if not smoke:
        selected, split, _ = _splits(list(cases.values()), manifest, complete=True)
        _check([r["scan_id"] for r in selected] == order and split == [roles[k] for k in order], "划分错位")
    groups = [cases[k]["subject_group"] for k in ids]
    _check(all(groups) and (not smoke or len(set(groups)) == 2), "患者组无效")
    counts = Counter(groups)
    weights = torch.tensor([1./counts[g] for g in groups], dtype=torch.float32)
    dictionary = labels / "feature_dictionary.xlsx"
    with closing(openpyxl.load_workbook(dictionary, read_only=True, data_only=True)) as book:
        features = [r[0] for r in book["Auxiliary features"].values
                    if len(r) >= 6 and r[5] == "Auxiliary" and r[2] != "category"] if with_features else []
        defs = [r for r in book["Population evidence"].iter_rows(min_row=5, values_only=True)
                if any(v is not None for v in r)]
    if with_features:
        _check(len(features) == len(set(features)) == 323 and "F257" not in features, "测量字段异常")
    elif automatic is not None:
        raise ValueError("纯 CT 输入不接收自动分割测量")
    parent = _matrix(labels / "Q3_agent_02_CC.csv", concepts, concepts)
    _check(parent.count_nonzero() == 32 and (parent >= 0).all(), "父概念矩阵异常")
    index = _json(cache / "index.json")
    _check(index["axis"] == signature([order, concepts, prompts(dictionary, concepts)]), "缓存顺序或提示词变化")

    def read(name):
        path = cache / name
        _check(digest(path) == index["files"][name], "缓存摘要不符")
        return torch.load(path, weights_only=True, map_location="cpu")

    txt = read("text.pt")
    temperature = float(txt["temperature"])
    text = txt["text"]
    _check(txt["identity"] == index["identity"] and text.shape == (171, 2, 512)
           and torch.isfinite(text).all() and math.isfinite(temperature) and temperature > 0, "文本缓存异常")
    position = {key: i for i, key in enumerate(order)}
    v = torch.stack([read(f"{position[k]}.pt") for k in ids])
    _check(v.shape == (len(ids), 512) and torch.allclose(v.norm(dim=1), torch.ones(len(ids)), atol=1e-4),
           "图像缓存异常")
    weak = torch.zeros(len(ids), 134)
    m = torch.zeros(len(ids), 37)
    mm = torch.zeros_like(m)
    y = torch.zeros(len(ids), 21)
    yw = torch.zeros_like(y)
    medical = _selected(labels / "imaging_concepts.csv", wanted, "concept_id", concepts[:134])
    math_rows = _selected(labels / "mathematical_concepts.csv", wanted, "feature_id", M_IDS)
    records = _selected(labels / "disease_labels.csv", wanted)
    supervision = _selected(labels / "disease_labels_weak_negative.csv", wanted)
    for i, k in enumerate(ids):
        for j, concept in enumerate(concepts[:134]):
            r = medical[k, concept]
            _check(r["status"] in ("present", "unknown", "probability")
                   and r["training_use"] != "weak_positive", "医学概念状态异常")
            if r["training_use"] == "positive":
                _check(r["status"] == "present" and r["source"] == "English_GT"
                       and r["evidence_type"] in ("exact_term", "mapped_term"), "阳性来源异常")
                weak[i, j] = 1.
        for j, key in enumerate(M_IDS):
            status = math_rows[k, key]["status"]
            _check(status in ("present", "absent", "unknown"), "数学概念状态异常")
            m[i, j] = float(status == "present")
            mm[i, j] = float(status != "unknown" and key in plan["active"])
        r, w = records[k], supervision[k]
        link = cases[k]["diagnosis_link"]
        eligible = link in spec["accepted_links"] and any(r[key] == "present" for key in Y_IDS)
        _check(link == r["association_status"] == w["association_status"]
               and w["concept_chd_eligible"] == str(eligible).lower(), "疾病监督资格变化")
        for j, key in enumerate(Y_IDS):
            present = r[key] == "present"
            weight = float(w[key + "_weight"])
            _check(r[key] in ("present", "unknown") and weight == ((1. if present else .2) if eligible else 0.),
                   "疾病状态或阴性权重异常")
            y[i, j] = float(present)
            yw[i, j] = 0. if key == "DAA" else weight
    batch = dict(v=v, m=m, m_mask=mm, weak=weak, y=y, y_weight=yw, patient_weight=weights)
    if with_features:
        batch["f"], batch["f_mask"] = _features(labels, automatic, parts, cases, features, weights)
    splits = []
    start = 0
    for part in parts:
        stop = start + len(part)
        b = {key: value[start:stop] for key, value in batch.items()}
        names = groups[start:stop]
        lookup = {g: j for j, g in enumerate(dict.fromkeys(names))}
        b["patient_index"] = torch.tensor([lookup[g] for g in names])
        splits.append(b)
        start = stop
    tr = splits[0]
    if not smoke:
        _check([int(b["y_weight"].any(1).sum()) for b in splits] == [648,123,435]
               and int(tr["m_mask"].sum()) == 19306 and int(tr["weak"].sum()) == 373
               and {k for k, flag in zip(concepts, tr["weak"].any(0)) if flag} == set(plan["seen"]),
               "训练资格或监督计数不符")
    intervals = _intervals(evidence, defs, concepts, parts[0], cases, records, tr, smoke)
    return dict(concepts=concepts, diseases=Y_IDS.copy(), text=text, temperature=temperature,
                plan=plan, cc_parent=parent, splits=tuple(splits), intervals=intervals, features=features)
