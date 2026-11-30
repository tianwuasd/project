# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 心房融合与优势心室规则
def sa(ctx):
    result = ctx.result("measure_chamber_balance")
    if not result:
        return None
    s = ctx.profile["structures"]
    single = bool(s["LA"]["present"]) != bool(s["RA"]["present"])
    ratio = result["la_ra_smaller_surface_ratio"]
    if single or ratio is not None and ratio >= ctx.t["sa_surface_fraction"]:
        return ctx.finding("SA", "共同心房", "medium", f"单侧心房掩膜存在={single}；房间接触/较小房表面积={ratio}。需要原图复核融合范围及分割缺失。", "measure_chamber_balance", "get_volume_overview")


def sv(ctx):
    result = ctx.result("measure_chamber_balance")
    if not result:
        return None
    s = ctx.profile["structures"]
    single = bool(s["LV"]["present"]) != bool(s["RV"]["present"])
    ratio = result["ventricular_balance"]
    if not single and (ratio is None or ratio >= ctx.t["sv_volume_ratio"]):
        return None
    dominant = result["dominant_ventricle"]
    both = all((result["contacts"][a + "-" + dominant]["contact_faces"] or 0) > 0 for a in ("LA", "RA"))
    return ctx.finding("SV", "单心室", "medium" if both or single else "low",
        f"双室体积比={ratio}；优势心室={dominant}；双房接触同一心室={both}。接触代理需要房室入口及节段复核。", "measure_chamber_balance", "get_volume_overview")


RULES = [("SA", sa), ("SV", sv)]
