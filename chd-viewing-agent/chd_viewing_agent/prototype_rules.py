# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 指定demo的确定性诊断公式迁移
from .knowledge import DISEASE_REQUIREMENTS, SPECS
from .rules.registry import load_thresholds

CONTACT_THRESHOLDS_MM2 = load_thresholds()["contact_mm2"]


def synthesize_legacy_diagnosis(profile, entries, thresholds=None):
    from .rules.registry import load_thresholds
    thresholds = thresholds or load_thresholds()
    contact_thresholds = thresholds["contact_mm2"]
    scoring = thresholds["legacy_scores"]
    structures = profile["structures"]
    available = set(structures)
    calibration = profile["data_calibration_summary"]
    interfaces, zooms = {}, {}
    for entry in entries:
        result = entry["result"]
        if entry["tool"] == "render_local_zoom_strip":
            zooms["-".join(result["pair"])] = {"view_ref": entry["evidence_id"], "axial_slices": result["axial_slices"],
                "relative_contrast_diff": result["relative_contrast_diff"], "continuity_hint": result["continuity_hint"],
                "view_hash": result["view_hash"]}
        elif entry["tool"] == "inspect_interface_contact":
            interfaces["-".join(result["pair"])] = {"evidence_id": entry["evidence_id"], "pair": "-".join(result["pair"]),
                "contact_area_mm2": result["contact_area_mm2"], "interface_center_mm": result.get("center_mm"),
                "key_slices_xyz": result.get("key_slices_xyz"), "relative_z_in_heart": result.get("relative_z_in_heart"),
                "local_zoom_check": None}
    for pair, value in interfaces.items():
        value["local_zoom_check"] = zooms.get(pair)
    diagnoses, unevaluable = [], []

    def prerequisite(code):
        missing = set(SPECS[code][0]) - available
        if missing:
            return "当前数据集掩膜缺少结构：" + ",".join(sorted(missing))
        policy = DISEASE_REQUIREMENTS[code]
        if policy["needs_orientation"] and not calibration["patient_orientation_verified"]:
            return "该病种依赖患者真实左右侧别，当前病例方向存疑"
        if policy["needs_absolute_hu"] and not calibration["hu_verified"]:
            return "该病种依赖绝对HU定量，当前图像为非标准HU强度域"
        return None

    def add(code, score, reason, item, subtype=None):
        level = "high" if score >= thresholds["certainty_levels"]["high"] else "medium" if score >= thresholds["certainty_levels"]["medium"] else "low"
        diagnoses.append({"code": code, "chinese_name": {"VSD": "室间隔缺损", "ASD": "房间隔缺损", "PDA": "动脉导管未闭", "APVC": "肺静脉异位连接"}[code],
            "certainty_level": level, "certainty_score": round(score, 2),
            "certainty_rationale": reason, "rationale": reason, "supporting_evidence": [item],
            **({"subtype_hint": subtype} if subtype else {})})

    for code, pair in (("VSD", "LV-RV"), ("ASD", "LA-RA")):
        error = prerequisite(code)
        if error:
            unevaluable.append({"code": code, "reason": error})
            continue
        item = interfaces.get(pair)
        area = float((item or {}).get("contact_area_mm2") or 0.)
        if item and area >= contact_thresholds[code]:
            continuity = (item.get("local_zoom_check") or {}).get("continuity_hint") == "high_blood_pool_continuity"
            score = min(scoring["max"], scoring["septal_base"] + (scoring["continuity_bonus"] if continuity else scoring["boundary_bonus"]) + min(scoring["area_bonus_max"], area / scoring["area_scale"]))
            add(code, score, f"{pair}三维直接接触{area:.2f} mm²（阈值{contact_thresholds[code]:.1f} mm²）", item)
    if {"LA", "RA"} <= available and (not structures["LA"]["present"] or not structures["RA"]["present"]):
        if not any(row["code"] == "ASD" for row in diagnoses):
            item = interfaces.get("LA-RA") or {"evidence_id": entries[0]["evidence_id"], "pair": "LA-RA",
                "contact_area_mm2": None, "interface_center_mm": None, "key_slices_xyz": None, "local_zoom_check": None}
            add("ASD", scoring["single_atrium"], "全心概览显示单侧心房掩膜缺如或融合，提示大房间隔缺损或共同心房", item)

    error = prerequisite("PDA")
    if error:
        unevaluable.append({"code": "PDA", "reason": error})
    else:
        item = interfaces.get("AO-PA")
        area = float((item or {}).get("contact_area_mm2") or 0.)
        relative_z = (item or {}).get("relative_z_in_heart")
        if item and area >= contact_thresholds["PDA"] and (relative_z is None or relative_z >= thresholds["pda_relative_z"]):
            add("PDA", scoring["pda"], f"AO-PA在大血管中上部（相对高度{relative_z}）直接接触{area:.2f} mm²", item)

    error = prerequisite("APVC")
    if error:
        unevaluable.append({"code": "APVC", "reason": error})
    elif not structures["PV"]["present"]:
        unevaluable.append({"code": "APVC", "reason": "掩膜未检出肺静脉结构"})
    else:
        normal_area = float((interfaces.get("PV-LA") or {}).get("contact_area_mm2") or 0.)
        abnormal = [interfaces[pair] for pair in ("PV-RA", "PV-SVC", "PV-IVC") if pair in interfaces]
        best = max(abnormal, key=lambda row: float(row.get("contact_area_mm2") or 0.)) if abnormal else None
        area = float((best or {}).get("contact_area_mm2") or 0.)
        if best and (area >= contact_thresholds["APVC_ABNORMAL"] or (normal_area == 0 and not structures["LA"]["present"])):
            add("APVC", min(scoring["max"], scoring["apvc_base"] + min(scoring["apvc_bonus_max"], area / scoring["apvc_area_scale"])),
                f"异常受纳端{best['pair']}接触{area:.2f} mm²，正常PV-LA接触{normal_area:.2f} mm²", best,
                "TAPVC_like" if normal_area == 0 else "PAPVC_like")

    if not diagnoses:
        score = scoring["normal"] if not unevaluable else scoring["normal_with_unevaluable"]
        diagnoses = [{"code": "NO_ABNORMALITY", "chinese_name": "无异常", "certainty_level": "high" if score >= thresholds["certainty_levels"]["high"] else "medium", "certainty_score": score,
            "certainty_rationale": "全心概览及局部界面核查未发现达到规则标准的异常结构连接",
            "rationale": "全心概览及局部界面核查未发现达到规则标准的异常结构连接", "supporting_evidence": list(interfaces.values())}]
        overall = "no_abnormality"
    else:
        overall = "abnormality_detected"
    return {"overall_status": overall, "diagnoses": diagnoses, "unevaluable_diseases": unevaluable,
            "diagnosis_basis": "deterministic_geometry_rules", "certainty_score_source": "uncalibrated_rule",
            "implemented_rule_codes": ["VSD", "ASD", "PDA", "APVC"], "thresholds_mm2": contact_thresholds,
            "source_algorithm": "doctor_learning_demo_whole_heart_active_local"}


def synthesize_rule_diagnosis(profile, entries):
    from .rules.registry import RuleEngine
    return RuleEngine().evaluate(profile, entries)
