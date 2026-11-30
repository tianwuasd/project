# 2026-11-29 | GPT-6 / 先心agent项目助手1 | Q-3-agent-01/02的18类研究核查清单
from .contracts import DATASET_LABELS

# 规则描述核查条件；疾病结论需要逐项原图证据和可评价范围。
SPECS = {
    "VSD": (("LV", "RV"), "室间隔开口及跨隔连续管腔"),
    "ASD": (("LA", "RA"), "房间隔开口及跨隔连续管腔"),
    "SV": (("LV", "RV", "LA", "RA"), "房室连接与有效心室腔数"),
    "SA": (("LA", "RA"), "共同心房及房间隔覆盖"),
    "ToF": (("LV", "RV", "AO", "PA"), "室间隔缺损、主动脉骑跨、右室流出道梗阻与右室形态分别核查"),
    "DORV": (("LV", "RV", "AO", "PA"), "两个动脉瓣环与心室起源及跨瓣环比例"),
    "TGA": (("LV", "RV", "AO", "PA"), "房室连接和心室动脉连接，分别定位两个瓣环"),
    "TAC": (("AO", "PA", "LV", "RV"), "共同动脉干、共同瓣及肺动脉分支起源"),
    "PuA": (("RV", "PA", "AO"), "肺动脉瓣/流出道闭锁范围及远端肺动脉连续性"),
    "IAA": (("AO",), "全主动脉弓覆盖、真正管腔中断及分支关系"),
    "AAH": (("AO",), "主动脉弓分段正交口径及年龄体型参照"),
    "CoA": (("AO",), "峡部与参考段的正交管腔口径、分支和局部连续性"),
    "RAA": (("AO",), "主动脉弓相对气道/脊柱侧别及可信患者方向"),
    "APVC": (("PV", "LA", "RA", "SVC", "IVC"), "逐支肺静脉连续路径、受纳端及全部回流范围；区分TAPVC/PAPVC"),
    "PS": (("RV", "PA", "AO"), "肺动脉瓣与瓣上/瓣下分段正交口径，CT功能限制单列"),
    "DSVC": (("SVC", "RA"), "两条上腔静脉完整路径及左右受纳端，连通分量仅作候选"),
    "PDA": (("AO", "PA"), "弓峡部至肺动脉分叉的独立导管管腔与两个开口，排除根部相贴"),
    "AAOCA": (("AO",), "冠脉开口、起源窦与近端走行；普通结构掩膜缺少冠脉"),
}
NON_CT_LABELS = {"mitral regurgitation", "tricuspid regurgitation", "aortic regurgitation", "pulmonary regurgitation", "pulmonary hypertension"}
PAIRS = (("LV", "RV"), ("LA", "RA"), ("AO", "PA"), ("PV", "LA"), ("PV", "RA"), ("PV", "SVC"), ("PV", "IVC"), ("RV", "AO"), ("LV", "PA"), ("LV", "AO"), ("RV", "PA"))
DEFINITIONS = {
    "VSD": ("房室间隔", "心室间隔存在交通开口"), "ASD": ("房室间隔", "心房间隔存在交通开口"),
    "SV": ("房室连接", "功能性单心室类形态，需进一步确定房室连接"),
    "SA": ("房室间隔", "共同心房类形态，需核实房间隔范围"),
    "ToF": ("流出道", "室间隔缺损、主动脉骑跨、右室流出道梗阻及右室肥厚组成的形态组合"),
    "DORV": ("心室动脉连接", "两个大动脉主要起自右心室"),
    "TGA": ("心室动脉连接", "大动脉与心室连接异常；需分别描述房室和心室动脉关系"),
    "TAC": ("流出道", "共同动脉干供给体循环、肺循环及冠脉循环"),
    "PuA": ("右室流出道", "肺动脉瓣或右室肺动脉通路闭锁"),
    "IAA": ("主动脉弓", "主动脉弓连续性中断"), "AAH": ("主动脉弓", "主动脉弓发育不良"),
    "CoA": ("主动脉弓", "主动脉局限性缩窄"), "RAA": ("主动脉弓", "主动脉弓位于气道右侧"),
    "APVC": ("肺静脉回流", "部分或全部肺静脉连接至异常受纳端"),
    "PS": ("右室流出道", "肺动脉瓣或相关流出道狭窄，需区分解剖与功能评价"),
    "DSVC": ("体静脉回流", "双上腔静脉类形态，需确定完整路径与受纳端"),
    "PDA": ("大动脉交通", "动脉导管持续开放形成主动脉至肺动脉交通"),
    "AAOCA": ("冠状动脉", "冠脉主动脉起源异常，需定位开口和近端走行"),
}
APVC_SUBTYPES = {
    "supracardiac": "追踪肺静脉共同通路至上方体静脉受纳端",
    "cardiac": "追踪肺静脉至冠状窦或右心房受纳端",
    "infracardiac": "追踪肺静脉至膈下受纳通路，核实扫描覆盖",
    "mixed": "逐支登记两种及以上不同回流通路",
}

# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 沿用原型的逐病种形态检查前提
DISEASE_REQUIREMENTS = {code: {"needs_orientation": code == "RAA", "needs_absolute_hu": False} for code in SPECS}
SCREENING_PAIRS = (("LV", "RV"), ("LA", "RA"), ("AO", "PA"), ("PV", "LA"),
                   ("PV", "RA"), ("PV", "SVC"), ("PV", "IVC"))


def unmet_requirements(code, calibration):
    policy = DISEASE_REQUIREMENTS[code]
    reasons = []
    if policy["needs_orientation"] and not calibration.get("patient_orientation_verified"):
        reasons.append("该病种侧别判断需要已核实的患者方向")
    if policy["needs_absolute_hu"] and not calibration.get("hu_verified"):
        reasons.append("该定量判断需要已核实的绝对HU")
    return reasons


def textbook() -> dict:
    return {code: {"category": DEFINITIONS[code][0], "definition": DEFINITIONS[code][1],
                   "required_structures": list(req), "required_observation": condition,
                   **DISEASE_REQUIREMENTS[code],
                   **({"subtype_checks": APVC_SUBTYPES} if code == "APVC" else {})}
            for code, (req, condition) in SPECS.items()}


def baseline_judgments(dataset: str, present: set[str]) -> list[dict]:
    schema = set(DATASET_LABELS[dataset])
    return [{"code": code,
             "state": "unknown" if set(req) <= present else "unevaluable",
             "evidence_ids": [], "probability": None,
             "reason": condition if set(req) <= present else "所需结构缺失或未识别：" + ",".join(sorted(set(req) - (present & schema)))}
            for code, (req, condition) in SPECS.items()]


def read_private_atlas(path) -> list[dict]:
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    records = [{"sheet": sheet.title, "rows": list(sheet.iter_rows(values_only=True))}
               for sheet in workbook.worksheets if sheet.title in {"疾病清单", "APVC分型"}]
    workbook.close()
    return records
