# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 流出道连接与管径研究规则
def evaluate(ctx, code):
    r = ctx.result("measure_outflow_topology")
    if not r:
        return None
    fractions, contacts = r["rv_support_fraction"], r["contacts"]
    ao, pa = fractions["AO"], fractions["PA"]
    local = any(set(row["result"].get("pair", [])) in ({"LV", "AO"}, {"RV", "AO"}, {"LV", "PA"}, {"RV", "PA"}) for row in ctx.local_views())
    reason = None
    level = "medium" if local else "low"
    if code == "TGA" and ao is not None and pa is not None and ao > .5 and pa < .5:
        reason = f"RV-AO占比={ao}，RV-PA占比={pa}；需核实局部连续管腔、两个瓣环及心室身份"
    elif code == "DORV" and ao is not None and pa is not None and min(ao, pa) >= ctx.t["dorv_rv_fraction"]:
        reason = f"AO/PA右室支持占比={ao}/{pa}，均达到0.50；VSD证据及瓣环起源需同时复核"
    elif code == "PuA":
        missing = not ctx.profile["structures"]["PA"]["present"]
        absent_contact = contacts["RV-PA"]["contact_faces"] == 0
        gap = r["rv_pa_surface_distance_mm"]
        if missing or absent_contact and gap is not None and gap > ctx.t["pua_gap_mm"]:
            reason = f"PA缺如={missing}；RV-PA表面体素中心距离={gap}mm，核查AO-PA/PDA供血、低增强及分割遗漏"
    elif code == "PS":
        curve = r["pa_diameter_curve"]
        values = [row["equivalent_diameter_mm"] for row in curve["samples"] if row["state"] == "supported"]
        if curve["state"] == "supported" and len(values) >= 3 and r["pa_reference_range"] and contacts["RV-PA"]["contact_faces"]:
            a, b = r["pa_reference_range"]
            reference = sum(values[a:b]) / (b - a)
            ratio = min(values) / reference if reference else 1
            if ratio < ctx.t["ps_diameter_ratio"]:
                reason = f"已提供PA路径最小/已定位参考段等效直径比={ratio:.3f}；单相CT仅反映管腔形态狭窄"
        automatic = ctx.result("automatic_pa_curve")
        if not reason and automatic and automatic["state"] == "supported" and automatic["diameter_ratio"] < ctx.t["ps_diameter_ratio"] and contacts["RV-PA"]["contact_faces"]:
            reason = f"PA主轴最窄/参考直径比={automatic['diameter_ratio']:.3f}，参考为有效截面75分位；尚需核实瓣上/瓣下/瓣口，单相CT仅反映形态"
            level = "low"
    elif code == "TAC":
        root = r["proximal_root"]
        vsd = any(row["tool"] == "inspect_interface_contact" and row["result"].get("pair") == ["LV", "RV"] and (row["result"].get("contact_area_mm2") or 0) >= ctx.t["contact_mm2"]["VSD"] for row in ctx.ledger)
        if root["state"] == "supported" and root["components"] == 1 and root["direct_fusion_faces"] > 0 and vsd:
            reason = f"带来源的根部区域单连通域，AO-PA融合面数={root['direct_fusion_faces']}且有VSD规则证据；需确认共同动脉瓣与单一心室出口"
            level = "low"
    elif code == "ToF" and ao is not None and ctx.t["tof_override_min"] <= ao < ctx.t["tof_override_max"]:
        vsd = any(row["tool"] == "inspect_interface_contact" and row["result"].get("pair") == ["LV", "RV"] and (row["result"].get("contact_area_mm2") or 0) >= ctx.t["contact_mm2"]["VSD"] for row in ctx.ledger)
        volume_ratio = ctx.profile["volume_ratios"]["PA_to_AO_volume_ratio"]
        threshold = ctx.t["tof_pa_ao_volume_ratio"]
        pa_curve, ao_curve = r["pa_diameter_curve"], r["ao_diameter_curve"]
        diameter_ratio = pa_curve["samples"][0]["equivalent_diameter_mm"] / ao_curve["samples"][0]["equivalent_diameter_mm"] if pa_curve["state"] == ao_curve["state"] == "supported" and ao_curve["samples"][0]["equivalent_diameter_mm"] > 0 else None
        diameter_threshold = ctx.t["tof_pa_ao_diameter_ratio"]
        stenosis = evaluate(ctx, "PS") is not None or threshold is not None and volume_ratio is not None and volume_ratio < threshold or diameter_threshold is not None and diameter_ratio is not None and diameter_ratio < diameter_threshold
        if vsd:
            reason = f"VSD规则证据、AO右室支持占比={ao}；PA狭窄/发育不良条件={stenosis}。需分别复核右室流出道及心室形态"
            level = "medium" if stenosis and local else "low"
    if reason:
        names = {"TGA": "大动脉转位", "DORV": "右室双出口", "ToF": "法洛四联症", "TAC": "共同动脉干", "PuA": "肺动脉闭锁", "PS": "肺动脉狭窄"}
        tools = ["measure_outflow_topology", "get_volume_overview"] + (["automatic_pa_curve"] if code == "PS" and ctx.result("automatic_pa_curve") else [])
        return ctx.finding(code, names[code], level, reason, *tools)


RULES = [(code, lambda ctx, code=code: evaluate(ctx, code)) for code in ("ToF", "DORV", "TGA", "TAC", "PuA", "PS")]
