# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 冠脉专项入口
def aaoca(ctx):
    r = ctx.result("coronary_root_check")
    if not r or r["state"] != "supported":
        return None
    actual = {row["evidence_id"] for row in ctx.local_views()}
    if not r["source_evidence_ids"] or not set(r["source_evidence_ids"]) <= actual:
        raise ValueError("冠脉起源判断必须引用实际局部原图EV")
    abnormal = [name for name, sinus in r["sinus_identity"].items() if sinus != "unknown" and sinus != {"LCA": "left", "RCA": "right"}[name]]
    if abnormal:
        return ctx.finding("AAOCA", "冠脉主动脉起源异常", "medium", f"实际观察异常起源={abnormal}，近段走行={r['proximal_course']}；壁内段需专项或手术核实", "coronary_root_check")


RULES = [("AAOCA", aaoca)]
