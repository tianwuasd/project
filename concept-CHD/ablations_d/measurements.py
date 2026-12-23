# 2026-12-23，先心代码助手4：D33人工测量参照、D34可靠性与D35独立扰动。
import csv
import json
import math
from collections import Counter
from contextlib import closing
from pathlib import Path

import openpyxl
import torch

from e3model import E3, Profile


def _check(flag, message):
    if not flag:
        raise ValueError(message)


def manual_test(data, labels):
    labels = Path(labels)
    with (labels / "split.json").open(encoding="utf-8-sig") as stream:
        spec = json.load(stream)
    _check(spec["version"].endswith("_v2.4"), "D33要求v2.4标签")
    manifest = spec["prepared"]["manifest"]["cases"]
    roles = {}
    for row in manifest:
        _check(row["case_id"] not in roles and len(row["roles"]) == 1, "冻结扫描角色重复或多值")
        roles[row["case_id"]] = row["roles"][0]
    parts = [[k for k in sorted(roles) if roles[k] == role]
             for role in ("train", "validation", "test")]
    _check(list(map(len, parts)) == [686, 128, 456] and len(roles) == 1270, "D33要求完整冻结划分")
    batches = data["splits"]
    _check(len(batches) == 3 and [len(b["v"]) for b in batches] == [686, 128, 456], "输入数据规模不符")
    if "case_ids" in data:
        _check([list(p) for p in data["case_ids"]] == parts, "显式扫描轴与冻结manifest不符")
    with closing(openpyxl.load_workbook(labels / "feature_dictionary.xlsx", read_only=True, data_only=True)) as book:
        fields = [r[0] for r in book["Auxiliary features"].values
                  if len(r) >= 6 and r[5] == "Auxiliary" and r[2] != "category"]
    _check(fields == list(data["features"]) and len(fields) == len(set(fields)) == 323, "323字段轴不符")
    wanted = set(sum(parts, []))
    values = {}
    with (labels / "auxiliary_features.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["scan_id"]
            if name not in wanted:
                continue
            _check(name not in values, "人工测量扫描重复")
            values[name] = [math.nan if row[k].strip() == "" else float(row[k]) for k in fields]
    _check(values.keys() == wanted, "人工测量未覆盖同批冻结扫描")
    patients = {}
    with (labels / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scan_id"] in wanted:
                _check(row["scan_id"] not in patients and row["subject_group"], "患者映射重复或为空")
                patients[row["scan_id"]] = row["subject_group"]
    _check(patients.keys() == wanted, "患者映射缺失")
    patient_sets = [{patients[k] for k in p} for p in parts]
    _check(not any(patient_sets[i] & patient_sets[j] for i in range(3) for j in range(i)), "患者跨组")
    for part, batch in zip(parts, batches):
        groups = [patients[k] for k in part]
        counts = Counter(groups)
        expected = torch.tensor([1 / counts[k] for k in groups], dtype=torch.float32)
        _check(torch.equal(expected, batch["patient_weight"].detach().cpu()), "患者权重或行序不符")
        mapping = {k: i for i, k in enumerate(dict.fromkeys(groups))}
        expected_index = torch.tensor([mapping[k] for k in groups])
        _check(torch.equal(expected_index, batch["patient_index"].detach().cpu()), "患者索引轴不符")
    raw = torch.tensor([values[k] for k in sum(parts, [])], dtype=torch.float64)
    _check(not torch.isinf(raw).any(), "测量包含无穷值")
    valid = raw.isfinite()
    tr = raw[:686]
    w = valid[:686].double() * batches[0]["patient_weight"].detach().cpu().double()[:, None]
    mass = w.sum(0)
    observed = torch.where(valid[:686], tr, 0.)
    mu = (observed * w).sum(0) / mass.clamp_min(1e-12)
    var = ((observed - mu).square() * w).sum(0) / mass.clamp_min(1e-12)
    constant = tr.masked_fill(~valid[:686], -torch.inf).amax(0) == tr.masked_fill(~valid[:686], torch.inf).amin(0)
    usable = (mass > 0) & (var > 0) & ~constant
    sd = torch.where(usable, var.sqrt(), 1.)
    normalized = torch.where(valid & usable, (raw - mu) / sd, 0.).float()
    mask = (valid & (mass > 0)).float()
    _check(torch.isfinite(normalized).all(), "人工测量标准化非有限")
    for start, stop, batch in ((0, 686, batches[0]), (686, 814, batches[1])):
        _check(torch.equal(mask[start:stop], batch["f_mask"].detach().cpu())
               and torch.allclose(normalized[start:stop], batch["f"].detach().cpu(), atol=1e-6, rtol=1e-6),
               "训练或验证测量与原loader统计不符")
    new_test = dict(batches[2], f=normalized[814:].to(batches[2]["f"]),
                    f_mask=mask[814:].to(batches[2]["f_mask"]))
    output = dict(data, splits=(batches[0], batches[1], new_test))
    report = dict(date="2026-12-23", author="先心代码助手4", arm=33, fields=fields,
                  replaced="test.f/test.f_mask only", training_statistics_only=True,
                  roles=[686, 128, 456], manual_test_valid=int(mask[814:].sum()),
                  automatic_test_valid=int(batches[2]["f_mask"].sum()),
                  usable_columns=int(usable.sum()),
                  identity_basis="frozen_e3data.load_sorted_manifest_contract_and_train_validation_replay",
                  explicit_case_axis_checked="case_ids" in data,
                  limitation="Manual segmentation reference uses test anatomy; it is not deployable automatic performance.")
    return output, report


class MeasurementE3(E3):
    def __init__(self, data, cfg, seed, calibrator, smoke):
        _check(isinstance(cfg, Profile), "cfg须为原生e3model.Profile")
        arm = cfg.name
        _check(arm in ("D1-34", "D2-34", "D1-35", "D2-35"), "测量模型仅支持34和35")
        _check(cfg.second == arm.startswith("D2-"), "Profile第二轮身份与编号不符")
        super().__init__(data, cfg, seed, calibrator, smoke)
        self.measurement_arm = arm
        tr = data["splits"][0]
        values, mask, pw = (tr[k].detach().cpu() for k in ("f", "f_mask", "patient_weight"))
        _check(values.shape == mask.shape and values.shape[1] == 323
               and torch.isfinite(values).all() and ((mask == 0) | (mask == 1)).all(), "训练测量无效")
        _check(pw.shape == (len(values),) and torch.isfinite(pw).all()
               and (pw >= 0).all() and pw.sum() > 0, "训练患者权重无效")
        presence = (mask.double() * pw.double()[:, None]).sum(0) / pw.double().sum()
        # 没有独立质量合同，仅固定使用训练缺失率，禁止推断分割准确度。
        self.register_buffer("measurement_reliability", presence.float())
        self.missing, self.noise, self.shift = .2, .1, .1
        _check(math.isfinite(self.missing) and 0 <= self.missing <= 1
               and math.isfinite(self.noise) and 0 <= self.noise <= 1
               and math.isfinite(self.shift) and 0 <= self.shift <= 1, "扰动参数无效")
        blocks = [list(range(i, min(i + 16, 323))) for i in range(0, 323, 16)]
        flat = [j for block in blocks for j in block]
        _check(all(block for block in blocks) and all(type(j) is int for j in flat)
               and sorted(flat) == list(range(323)), "固定特征块须无重复完整覆盖323列")
        block_index = torch.empty(323, dtype=torch.long)
        for i, block in enumerate(blocks):
            block_index[block] = i
        self.register_buffer("measurement_blocks", block_index)
        self.block_count = len(blocks)
        self._measurement_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 230035)
        self.spec.update(arm=arm, measurements=dict(
            reliability=self.measurement_reliability.tolist(),
            quality_scope="missingness_only", quality_reference="training_f_mask",
            limitation="Missingness does not measure segmentation accuracy; no independent quality input supplied.",
            blocks=blocks, missing=self.missing, noise=self.noise, shift=self.shift,
            block_definition="consecutive_numeric_stress_blocks",
            seed=int(seed) + 230035))

    def get_extra_state(self):
        return {"measurement_rng": self._measurement_rng.get_state()}

    def set_extra_state(self, state):
        self._measurement_rng.set_state(state["measurement_rng"].cpu())

    def response(self, out):
        diagnostic = super().response(out)
        return out["r"] if self.second else diagnostic

    def forward(self, batch):
        f, mask = batch["f"], batch["f_mask"]
        if self.measurement_arm.endswith("34"):
            f = f * self.measurement_reliability.to(f)
        elif self.training:
            rng = self._measurement_rng
            shape = (len(f), self.block_count)
            retained = torch.rand(shape, generator=rng) >= self.missing
            shift = torch.randn(shape, generator=rng) * self.shift
            noise = torch.randn(f.shape, generator=rng) * self.noise
            blocks = self.measurement_blocks.detach().cpu()
            mask = mask * retained[:, blocks].to(mask)
            f = (f + shift[:, blocks].to(f) + noise.to(f)) * mask
        return super().forward(dict(batch, f=f, f_mask=mask))


def build(data, cfg, seed, calibrator, smoke):
    return MeasurementE3(data, cfg, seed, calibrator, smoke)


def proximal_status():
    # 本轮只登记既有静态字典边界，不读取影像或生成分割代理。
    return dict(arm=36, available=False,
                existing_labels=["LV", "RV", "LA", "RA", "AO", "PA", "Myo", "SVC", "IVC", "PV"],
                reason="Aggregate chamber/vessel masks do not certify an independent blood-pool or proximal-vessel output.",
                required=["independent_output_definition", "same_CT_grid_and_source_receipt",
                          "proximal_segment_rule", "frozen_feature_axis_and_missingness"],
                new_computation=False)
