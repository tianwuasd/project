# 2026-12-23 科研助手1-2。D 系列的读出、判定和测量扩展。
import json
from dataclasses import replace

import torch

from ablations_d import decisions, interventions, measurements, uncertainty
from e3metrics import common_math, report
from e3model import E3, A4, B2


EXTRA = uncertainty.ARMS | {"D2-21b"} | {f"D{i}-{k}" for i in (1, 2) for k in (22, 26, 27, 28, 29, 30, 31, 32, 34, 35)}
SHARED = ("22", "23", "24", "25", "33")


def build(data, cfg, seed, cal, smoke):
    if cfg.name == "D2-21b":
        net = uncertainty.build(data, replace(cfg, name="D2-21"), seed, cal, smoke)
        net.spec.update(arm=cfg.name, same_direction_quantile=True)
        return net
    if cfg.name in uncertainty.ARMS:
        return uncertainty.build(data, cfg, seed, cal, smoke)
    if cfg.name.endswith(("34", "35")):
        return measurements.build(data, cfg, seed, cal, smoke)
    if cfg.name.endswith("22"):
        return E3(data, B2 if cfg.second else A4, seed, cal, smoke=smoke)
    return interventions.build(data, cfg, seed, cal, smoke)


def _check_metrics(expected, observed, tolerance=1.e-6):
    for key in ("hit", "miss", "tn", "fp", "wrong_subtype", "sensitivity", "specificity", "accuracy", "auc", "f1"):
        if key in expected and abs(expected[key] - observed[key]) > tolerance:
            raise ValueError("主结果核对失配 " + key)


def _verify(old, row):
    for stage in ("warm", "disease", "joint"):
        if stage in old:
            if (row[stage]["best_epoch"] != old[stage]["best_epoch"]
                    or abs(row[stage]["validation_loss"] - old[stage]["validation_loss"]) > 1.e-6):
                raise ValueError("判定对照未复现最佳轮")
    for role in ("validation", "test"):
        for scope in ("full_any", "old_any"):
            for kind in ("overall", "macro"):
                _check_metrics(old[role][scope][kind], row[role][scope][kind])
        if abs(old[role]["concepts"]["active"]["auc"] - row[role]["concepts"]["active"]["auc"]) > 1.e-6:
            raise ValueError("数学概念复现失配")


def prepare(data, arm, args, hashes):
    if args.smoke:
        return {}
    if arm.endswith("22"):
        doc = json.loads((args.output / (arm[:3] + "00.json")).read_bytes())
        if doc["seed"] != args.seed or doc["input_sha256"] != hashes:
            raise ValueError("原基线输入或种子不同")
        manual, check = measurements.manual_test(data, args.labels)
        return dict(reference=doc["group"], manual=manual, check=check)
    if arm in ("D2-21", "D2-21b"):
        from ablations_d.oof import prepare as train_folds
        conditional = arm == "D2-21b"
        if conditional:
            ref = json.loads((args.output / "D2-21.json").read_bytes())
            if ref["seed"] != args.seed or ref["input_sha256"] != hashes:
                raise ValueError("门槛对照的训练来源不同")
        thresholds, records = train_folds(data, args.labels, args.seed, same_direction=conditional)
        if conditional:
            old = ref["group"]["oof"]
            for x, y in zip(old["calibration_folds"]["folds"], records["folds"], strict=True):
                if (any(x[k] != y[k] for k in ("best_epoch", "train_n", "held_n", "updates"))
                        or abs(x["validation_loss"] - y["validation_loss"]) > 1.e-6):
                    raise ValueError("动态门槛的折内模型与原组不一致")
            if records["original_at_floor"] != 256 or not torch.allclose(
                    torch.tensor(records["original_pool"]), torch.tensor(old["thresholds"]["pool"]), atol=1.e-6):
                raise ValueError("原门槛的统计无法复现")
            records["verified_reference"] = "D2-21"
        data["thresholds"] = thresholds
        return dict(calibration_folds=records, thresholds=thresholds)
    return {}


def reconstruct(net, out):
    if isinstance(net, uncertainty.UncertaintyE3):
        return uncertainty.reconstruct(net, out)
    if isinstance(net, interventions.DiseaseStudy) and net.code == 27:
        return net.reconstructed(out)
    raw = out["x"] @ net.relations["CY"]() + net.b_Y
    return raw + net.cfg["yy_scale"] * (raw.sigmoid() @ net.relations["YY"]())


def _measure(net, batch, data, common):
    out = net(batch)
    q = net.predict(out, batch)
    if not torch.allclose(q, reconstruct(net, out)):
        raise ValueError("人工参照前向核对失败")
    score = report(q, dict(batch, common19=common), out, data["concepts"], data["diseases"], net.active, net.seen)
    return score, out, q


def evaluate(inspect, data, arm, smoke, prep, net, row, out, q, batch):
    inspect(net, row, out, q, batch, data, smoke)
    if arm in ("D2-21", "D2-21b") and not smoke:
        row["oof"] = prep
    if not arm.endswith("22"):
        return
    if smoke:
        scores = decisions.evaluate(data, q, q, smoke=True)
        if set(scores) != set(SHARED[:4]):
            raise ValueError("评分短测未覆盖全部规则")
        json.dumps(scores, allow_nan=False)
        return
    _verify(prep["reference"], row)
    val = data["splits"][1]
    val_q = net.predict(net(val), val)
    scoring = decisions.evaluate(data, val_q, q)
    for entries in scoring.values():
        for role in ("test", "validation"):
            for kind in ("overall", "macro"):
                _check_metrics(row[role]["full_any"][kind], entries[role]["default_reference"][kind])
    manual = prep["manual"]
    test = manual["splits"][2]
    common = common_math(val, data["concepts"][134:])
    metrics, output, manual_q = _measure(net, test, manual, common)
    audit = {}
    inspect(net, audit, output, manual_q, test, manual, False)
    row["replay_matched"] = True
    row["decisions"] = scoring
    row["measurement_reference"] = dict(test=metrics, pairs=audit["pairs"], provenance=prep["check"])


def split_scores(row, arm):
    if not arm.endswith("22"):
        return {arm: row}
    rules = row.pop("decisions")
    ref = row.pop("measurement_reference")
    groups = {}
    for code in SHARED:
        item = dict(row)
        item["id"] = item["arm"] = arm[:3] + code
        item["shared_fit"] = arm
        item["additional_fits"] = int(code == "22")
        if code == "33":
            item.update(ref)
            # 自动分割评分的数学风险不能移植到人工分割。
            item["measurement_kind"] = "manual_reference"
        else:
            rule = rules[code]
            for role in ("test", "validation"):
                item[role] = dict(row[role])
                item[role].pop("thresholds")
                item[role].update(rule[role])
            item["decision"] = {k: v for k, v in rule.items() if k not in ("test", "validation")}
        groups[item["id"]] = item
    return groups
