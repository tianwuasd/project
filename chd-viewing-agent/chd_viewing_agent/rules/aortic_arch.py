# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 有明确解剖定位来源的主动脉弓规则
def evaluate(ctx, code):
    r = ctx.result("analyze_aortic_arch")
    if not r:
        return None
    reason = None
    level = "medium"
    if code == "RAA" and r["right_offset_mm"] is not None and r["right_offset_mm"] > 0:
        reason = f"已核实患者方向，弓顶相对已提供中线右移{r['right_offset_mm']:.2f}mm，定位来源={r['landmark_source']}；需复核降主动脉及分支"
    if code == "IAA" and len(r["components"]) >= 2 and not any(row["touches_scan_boundary"] for row in r["components"][:2]) and r["interruption_endpoints"]:
        local = any(row["tool"] == "render_local_zoom_strip" and any(sum((a - b) ** 2 for a, b in zip(row["result"]["center_vox"], endpoint)) <= 16 for endpoint in r["interruption_endpoints"]) for row in ctx.ledger)
        if local:
            reason = "AO存在至少两个有效分量，指定弓部断裂端不依赖扫描截断；已生成断裂点局部图，需排除分割断裂和极重缩窄"
    automatic = r.get("automatic_curve")
    if not reason and code == "IAA" and r.get("discontinuity_candidate_vox"):
        reason = "AO至少两个分量未触及扫描边界，已在分量间候选区域生成原图；该点为几何代理，需排除分割断裂和重度缩窄"
        level = "low"
    if not reason and code in {"CoA", "AAH"} and automatic and automatic["state"] == "supported" and len(r["components"]) == 1:
        narrow, reference = automatic["narrow_run_length_mm"], automatic["reference_length_mm"]
        if automatic["diameter_ratio"] < ctx.t["arch_diameter_ratio"] and narrow > 0 and (narrow < reference if code == "CoA" else narrow >= reference):
            reason = f"AO主轴管径代理比={automatic['diameter_ratio']:.3f}，连续细小长度={narrow:.2f}mm、参考长度={reference:.2f}mm；尚未确认横弓/峡部身份"
            level = "low"
    if code in {"CoA", "AAH"} and len(r["components"]) == 1 and r["diameter_curve"]["state"] == "supported" and all(r[key] is not None for key in ("arch_range", "isthmus_range", "reference_range")):
        samples = r["diameter_curve"]["samples"]
        values = [row["equivalent_diameter_mm"] for row in samples]
        a, b = r["reference_range"]
        reference = sum(values[a:b]) / (b - a)
        a, b = r["isthmus_range"] if code == "CoA" else r["arch_range"]
        below = [value < ctx.t["arch_diameter_ratio"] * reference for value in values[a:b]]
        lengths = [row["distance"] for row in samples]
        narrow_length = lengths[b - 1] - lengths[a]
        x, y = r["reference_range"]
        reference_length = lengths[y - 1] - lengths[x]
        if reference and (any(below) and narrow_length < reference_length if code == "CoA" else len(below) >= 3 and all(below) and narrow_length >= reference_length):
            reason = f"定位段最小/参考直径比={min(values[a:b])/reference:.3f}；段长={narrow_length:.2f}，参考段长={reference_length:.2f}mm；来源={r['landmark_source']}"
    if reason:
        return ctx.finding(code, {"IAA": "主动脉弓离断", "AAH": "主动脉弓发育不良", "CoA": "主动脉缩窄", "RAA": "右位主动脉弓"}[code], level, reason, "analyze_aortic_arch", "get_volume_overview")


RULES = [(code, lambda ctx, code=code: evaluate(ctx, code)) for code in ("IAA", "AAH", "CoA", "RAA")]
