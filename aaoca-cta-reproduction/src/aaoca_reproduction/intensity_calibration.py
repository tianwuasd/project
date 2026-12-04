import math
from pathlib import Path

from .records import read_json, signature


CALIBRATED_RECIPE = "canonical_ras_explicit_HU_v1"


# 2026-12-03，GPT-6，先心代码助手4：只消费有实际来源的逐输入换算。
def calibration_for_case(case, value):
    if value is None:
        raise ValueError("校准作者重试缺少实际强度来源合同，禁止猜测偏移")
    if value["input_domain"] != "nifti_reader_scaled" or value["output_unit"] != "HU":
        raise ValueError("换算合同须明确读取器缩放后数值到HU，不能重复应用头缩放")
    if value["status"] not in {"source_supported", "research_approved"}:
        raise ValueError("强度来源未知或待核，不能执行校准重试")
    if value["input"] != signature(case["image"]):
        raise ValueError("强度换算依据与当前具体源影像不符")
    for key in ("scale", "offset"):
        if type(value[key]) not in {int, float} or not math.isfinite(value[key]):
            raise ValueError("强度换算须有明确有限数值参数")
    if value["scale"] <= 0:
        raise ValueError("强度scale须为正数")
    reader = value.get("reader_scaling", {})
    if set(reader) != {"slope", "intercept"} or any(type(v) not in {int, float} or not math.isfinite(v) for v in reader.values()):
        raise ValueError("校准合同须有当前读取器有限slope/intercept")
    expected = {"HU": (1, 0), "HU_plus_1024": (1, -1024)}
    if value.get("source_value_state") not in expected or (value["scale"], value["offset"]) != expected[value["source_value_state"]]:
        raise ValueError("明确原读取域与一次HU换算参数不一致")
    references = value["reference"]
    if not isinstance(references, list) or not references or any(not isinstance(item, dict) or not item for item in references):
        raise ValueError("强度换算须保留非空来源对象数组")
    return value


def read_calibrations(path, cases):
    path = Path(path).resolve(strict=True)
    value = read_json(path)
    if value["schema"] != "reader-to-HU-v1":
        raise ValueError("强度来源合同版本不符")
    return {case["case_id"]: calibration_for_case(case, value["cases"].get(case["case_id"])) for case in cases}


def configured_calibration(case, config):
    if config.get("classification_recipe") != CALIBRATED_RECIPE:
        return None
    if "_reader_to_HU" not in config:
        config["_reader_to_HU"] = read_json(config["intensity_calibration_file"])
    registry = config["_reader_to_HU"]
    if registry["schema"] != "reader-to-HU-v1":
        raise ValueError("强度来源合同版本不符")
    return calibration_for_case(case, registry["cases"].get(case["case_id"]))


def apply_calibration(crop, image, value):
    import numpy as np

    # dataobj已处理头缩放；显式合同绑定当前读取域，避免再次转换已校正文件。
    if value.get("reader_scaling") != {"slope": float(image.dataobj.slope), "intercept": float(image.dataobj.inter)}:
        raise ValueError("校准合同须明确当前读取器slope/intercept")
    result = np.asarray(crop * value["scale"] + value["offset"], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("HU换算后包含非有限值")
    return result
