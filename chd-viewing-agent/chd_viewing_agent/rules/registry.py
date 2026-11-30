# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 病种规则注册、真实证据与冲突处理
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from ..knowledge import DISEASE_REQUIREMENTS, SPECS, unmet_requirements


def config_path(name):
    root = Path(__file__).resolve().parents[2]
    return root / "configs" / name if (root / "configs" / name).is_file() else Path(sys.prefix) / "share/chd-viewing-agent/configs" / name


def load_thresholds(path=None):
    source = Path(path) if path else config_path("rules.default.json")
    value = json.loads(source.read_text(encoding="utf-8"))
    if value["certainty_score_source"] != "uncalibrated_rule":
        raise ValueError("规则确定性必须标注未校准")
    return value


@dataclass(frozen=True)
class RuleFinding:
    code: str
    chinese_name: str
    certainty_level: str
    certainty_score: float
    rationale: str
    supporting_evidence: list
    subtype_hint: str | None = None


@dataclass(frozen=True)
class DiseaseRule:
    code: str
    evaluator: object

    @property
    def required_structures(self):
        return SPECS[self.code][0]

    @property
    def needs_orientation(self):
        return DISEASE_REQUIREMENTS[self.code]["needs_orientation"]

    @property
    def needs_absolute_hu(self):
        return DISEASE_REQUIREMENTS[self.code]["needs_absolute_hu"]

    def check_prerequisites(self, profile, calibration):
        missing = set(self.required_structures) - set(profile["available_label_schema"])
        return "缺少结构类别：" + ",".join(sorted(missing)) if missing else ";".join(unmet_requirements(self.code, calibration)) or None

    def evaluate(self, profile, ledger, geom_cache, thresholds):
        return self.evaluator(RuleContext(profile, ledger, geom_cache, thresholds))


class RuleContext:
    def __init__(self, profile, ledger, cache, thresholds):
        self.profile, self.ledger, self.cache, self.t = profile, ledger, cache, thresholds

    def result(self, tool):
        return self.cache.get(tool, {}).get("result")

    def finding(self, code, name, level, reason, *tools, subtype=None):
        evidence = [self.cache[tool] for tool in tools if tool in self.cache]
        if not evidence:
            raise ValueError("规则发现必须引用实际登记的EV")
        support = [{"evidence_id": row["evidence_id"], "tool": row["tool"], "measurements": row["result"]} for row in evidence]
        return RuleFinding(code, name, level, self.t["scores"][level], reason, support, subtype)

    def local_views(self):
        return [row for row in self.ledger if row["tool"] in {"render_local_zoom_strip", "render_slice_view", "render_cpr"}]


class RuleEngine:
    def __init__(self, thresholds=None):
        from .septal_chamber import RULES as chambers
        from .outflow_tract import RULES as outflow
        from .aortic_arch import RULES as arch
        from .systemic_vein import RULES as veins
        from .coronary import RULES as coronary
        self.thresholds = thresholds or load_thresholds()
        self.rules = [DiseaseRule(code, lambda ctx, code=code: legacy_finding(ctx, code)) for code in ("VSD", "ASD", "PDA", "APVC")]
        self.rules += [DiseaseRule(code, evaluate) for code, evaluate in [*chambers, *outflow, *arch, *veins, *coronary]]

    def resolve_conflicts(self, findings):
        codes = {row["code"] for row in findings}
        notes = []
        if {"SA", "ASD"} <= codes:
            findings = [row for row in findings if row["code"] != "ASD"]
            notes.append("SA优先于ASD；原始房间隔接触测量保留在证据账本")
        if {"PuA", "PS"} <= codes:
            findings = [row for row in findings if row["code"] != "PS"]
            notes.append("闭锁与狭窄存在边界关系，保留PuA并要求复核原图")
        if {"ToF", "DORV"} <= codes:
            notes.append("ToF/DORV边界按RV支持比例0.50复核，保留原始测值")
        return findings, notes

    def evaluate(self, profile, ledger):
        from ..prototype_rules import synthesize_legacy_diagnosis
        ledger = expand_observations(ledger)
        legacy = synthesize_legacy_diagnosis(profile, ledger, self.thresholds)
        findings = [row for row in legacy["diagnoses"] if row["code"] != "NO_ABNORMALITY"]
        cache = {row["tool"]: row for row in ledger}
        unavailable = {row["code"]: row["reason"] for row in legacy["unevaluable_diseases"]}
        evaluated = set(legacy["implemented_rule_codes"])
        pending = []
        for rule in self.rules:
            if rule.code in {"VSD", "ASD", "PDA", "APVC"}:
                continue
            reason = rule.check_prerequisites(profile, profile["data_calibration_summary"])
            if reason:
                unavailable[rule.code] = reason
                continue
            if rule.code == "AAOCA" and ("coronary_root_check" not in cache or cache["coronary_root_check"]["result"]["state"] == "unevaluable"):
                unavailable[rule.code] = "全心掩膜缺少冠脉结构；专项起源与走行尚未核实"
                continue
            finding = rule.evaluate(profile, ledger, cache, self.thresholds)
            if finding is not None:
                findings.append(asdict(finding))
                evaluated.add(rule.code)
            else:
                pending.append({"code": rule.code, "reason": "当前已登记测量未满足阳性组合；尚缺完整原图/路径或解剖定位反证"})
        findings, conflicts = self.resolve_conflicts(findings)
        positive = {row["code"] for row in findings}
        return {**legacy, "diagnoses": findings if findings else legacy["diagnoses"],
            "overall_status": "abnormality_detected" if findings else "no_abnormality",
            "unevaluable_diseases": [{"code": code, "reason": reason} for code, reason in unavailable.items() if code not in positive],
            "implemented_rule_codes": sorted({"VSD", "ASD", "PDA", "APVC"} | {rule.code for rule in self.rules}),
            "evaluated_rule_codes": sorted(evaluated), "pending_rule_checks": pending, "conflict_notes": conflicts,
            "thresholds_version": self.thresholds["thresholds_version"], "certainty_score_source": "uncalibrated_rule"}


def expand_observations(ledger):
    result = []
    for entry in ledger:
        observations = entry["result"].get("metrics", {}).get("observations")
        if observations is None:
            result.append(entry)
        else:
            result.extend({**entry, "tool": observation["tool"], "result": observation["result"]} for observation in observations)
    return result


def legacy_finding(ctx, code):
    from ..prototype_rules import synthesize_legacy_diagnosis
    report = synthesize_legacy_diagnosis(ctx.profile, expand_observations(ctx.ledger), ctx.t)
    for row in report["diagnoses"]:
        if row["code"] == code:
            return RuleFinding(code, row["chinese_name"], row["certainty_level"], row["certainty_score"], row["rationale"], row["supporting_evidence"], row.get("subtype_hint"))


def rule_submission(report, ledger):
    diagnoses = []
    for row in report["diagnoses"]:
        identifiers = list(dict.fromkeys(item["evidence_id"] for item in row["supporting_evidence"]))
        if not identifiers:
            identifiers = [ledger[0]["evidence_id"]]
        diagnoses.append({"code": row["code"], "certainty_level": row["certainty_level"], "certainty_score": row["certainty_score"],
            "rationale": row["rationale"], "evidence_ids": identifiers, "subtype_hint": row.get("subtype_hint")})
    return {"overall_status": report["overall_status"], "diagnoses": diagnoses,
        "unevaluable_diseases": [row["code"] for row in report["unevaluable_diseases"]]}
