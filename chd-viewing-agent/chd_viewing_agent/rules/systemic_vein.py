# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 双上腔静脉几何候选
def dsvc(ctx):
    r = ctx.result("count_superior_venous_trunks")
    if r and len(r["trunks"]) >= 2:
        verified = r["vertical_pv_exclusion_verified"] and r["receptor_assignment_per_trunk_verified"]
        return ctx.finding("DSVC", "双上腔静脉", "medium" if verified else "low",
            f"原生Z轴上部检出{len(r['trunks'])}条分离SVC分量；逐支受纳端及PV垂直静脉排除已核实={verified}，需追踪原图路径", "count_superior_venous_trunks", "get_volume_overview")


RULES = [("DSVC", dsvc)]
