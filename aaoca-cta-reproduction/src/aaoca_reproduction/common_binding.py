from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .common_cohort import validate_common
from .intensity_calibration import CALIBRATED_RECIPE, calibration_for_case
from .records import identity, read_json, signature


def source_path(value):
    return PureWindowsPath(value) if PureWindowsPath(value).drive else PurePosixPath(value)


def relative_source(value, root):
    path = source_path(value)
    relative = path.relative_to(source_path(root)) if path.is_absolute() else path
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("原件相对路径超出登记根")
    return Path(*relative.parts)


def header_pair(image, mask, case, prediction):
    from .prepare import ascii_label, effective_affine

    if prediction["format"] == "nifti":
        label = nib.load(mask)
        expected = effective_affine(image, case) if prediction["space"] == "shared_index_excel_mm" else image.affine
        if label.shape != image.shape or not np.allclose(label.affine, expected, atol=1e-5, rtol=0):
            raise ValueError("绑定模型mask头与原CT/共享索引不符")
    elif prediction["format"] == "slicer_seg" and case["dataset"] == "aaoca" and prediction["space"] == "source":
        reader = sitk.ImageFileReader()
        with ascii_label(mask, mask.parent) as local:
            reader.SetFileName(str(local))
            reader.ReadImageInformation()
        matrix = np.asarray(reader.GetDirection()).reshape(3, 3) @ np.diag(reader.GetSpacing())
        affine = np.eye(4)
        affine[:3, :3] = np.diag([-1, -1, 1]) @ matrix
        affine[:3, 3] = np.diag([-1, -1, 1]) @ reader.GetOrigin()
        if tuple(reader.GetSize()) != image.shape or not np.allclose(affine, image.affine, atol=1e-4, rtol=0):
            raise ValueError("绑定Slicer预测头与原CT网格不符")
    else:
        raise ValueError("绑定预测mask格式/空间没有明确合同")


# 2026-12-04，GPT-6，先心代码助手4：只重绑原件元数据，不读取CT/mask像素或依赖已取消的本机预处理。
def bind_case(original, source, profile, roots, xu_root, stu_root, mapping=None):
    case = deepcopy(original)
    key, dataset = case["case_id"], case["dataset"]
    previous = source["localization_predictions"]["cases"][key]
    if dataset == "chd1282":
        original_id = key.removeprefix("chd1282_")
        recorded = PurePosixPath(previous["original_CT_binding"]["original_relative_path"])
        if mapping is None:
            relative = Path(*recorded.parts)
        else:
            relative = relative_source(mapping["cases"][original_id]["image"], mapping["data_root"])
            if relative.name != recorded.name:
                raise ValueError("CHD source-inputs与冻结原文件名不符")
        image = roots[dataset] / relative
        mask = Path(xu_root) / (original_id + ".nii.gz")
    else:
        image = roots[dataset] / relative_source(original["image"], profile[dataset + "_root"])
        mask = (roots[dataset] / relative_source(previous["mask"], profile[dataset + "_root"])
                if dataset == "aaoca" else Path(stu_root) / source_path(previous["mask"]).name)
    image, mask = image.resolve(strict=True), mask.resolve(strict=True)
    if not image.is_relative_to(roots[dataset]):
        raise ValueError("绑定CT超出明确指定的原件根")
    mask_root = roots[dataset] if dataset == "aaoca" else Path(xu_root if dataset == "chd1282" else stu_root).resolve(strict=True)
    if not mask.is_relative_to(mask_root):
        raise ValueError("绑定mask超出明确指定的预测根")
    if (image.stat().st_size != original["source_stat"]["image"]["bytes"]
            or mask.stat().st_size != previous["mask_stat"]["bytes"]):
        raise ValueError("绑定原CT/模型mask大小与冻结来源不同")
    case.update(image=str(image), label=str(mask), source_stat={"image": signature(image), "label": signature(mask)})
    prediction = {**deepcopy(previous), "mask": str(mask), "mask_stat": signature(mask), "source_image": signature(image)}
    hu = deepcopy(source["intensity_calibration"]["cases"][key])
    hu["input"] = signature(image)
    calibration_for_case(case, hu)
    header = nib.load(image)
    if hu["reader_scaling"] != {"slope": float(header.dataobj.slope), "intercept": float(header.dataobj.inter)}:
        raise ValueError("绑定读取器缩放与原HU合同不同，禁止重复校正")
    header_pair(header, mask, case, prediction)
    if any(signature(case[name]) != case["source_stat"][name] for name in ("image", "label")):
        raise ValueError("绑定核对期间原CT或模型mask发生变化")
    review = deepcopy(source["research_references"][case["patient_key"]])
    review["selected_ct_image"] = str(image)
    for binding in review["ct_bindings"].values():
        binding["selected_ct_image"] = str(image)
    return case, hu, prediction, review


def bind_common_experiments(inputs, output, data_root, course_root, aaoca_root, imagechd_root, chd1282_root,
                            xu_root, stu_root, author_root=None, author_archive=None, chd_source_inputs=None,
                            device="cuda:0", cpu_threads=2, memory_gib=32, check=False):
    from .author_direct import archive_members
    from .classification import validate_descriptor
    from .experiments import author_members
    from .inputs import save_frozen

    if (author_root is None) == (author_archive is None):
        raise ValueError("须明确选择既有五成员目录或现有官方ZIP之一")
    if device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError("训练设备须为cpu或明确cuda索引")
    if not 1 <= cpu_threads <= (os.cpu_count() or 1) or not 1 <= memory_gib <= 93:
        raise ValueError("CPU线程或主存预算超出明确允许范围")
    inputs, output, data_root, course_root = map(lambda p: Path(p).resolve(), (inputs, output, data_root, course_root))
    if output == inputs or output.is_relative_to(inputs) or inputs.is_relative_to(output):
        raise ValueError("绑定目标须与上传原输入目录独立，保留原包")
    source = read_json(inputs / "cohort.json")
    validate_common(source)
    names = ("project.aaoca_present.preprocess.json", "project.aaoca_present.train.json", "project.author.validation.json", "project.author.test.json")
    profiles = {name: read_json(inputs / name) for name in names}
    for profile in profiles.values():
        if (profile["common_scientific_identity"] != source["scientific_identity"]
                or profile["classification_recipe"] != CALIBRATED_RECIPE
                or profile["label_policy"] != "common_research_sources"
                or profile["localization_source_policy"] != "model_predictions_only"):
            raise ValueError("上传配置不属于当前共同科学输入")
    roots = {key: Path(value).resolve(strict=True) for key, value in
             (("aaoca", aaoca_root), ("imagechd", imagechd_root), ("chd1282", chd1282_root))}
    if any(not root.is_dir() for root in roots.values()):
        raise ValueError("原CT根必须为实际目录")
    mapping = read_json(chd_source_inputs) if chd_source_inputs is not None else None
    target = deepcopy(source)
    for index, original in enumerate(source["cases"]):
        case, hu, prediction, review = bind_case(original, source, profiles[names[0]], roots, xu_root, stu_root, mapping)
        target["cases"][index] = case
        target["intensity_calibration"]["cases"][case["case_id"]] = hu
        target["localization_predictions"]["cases"][case["case_id"]] = prediction
        target["research_references"][case["patient_key"]] = review
    if len({case["image"] for case in target["cases"]}) != len(target["cases"]):
        raise ValueError("绑定后多个研究患者指向同一实际CT")
    source_fields = lambda m: [(c["case_id"], c["patient_key"], c["dataset"], c["role"], c["aliases"],
                                m["research_references"][c["patient_key"]]["labels"]) for c in m["cases"]]
    if source_fields(source) != source_fields(target):
        raise ValueError("路径绑定不得改变患者、角色、别名或标签")
    target["server_binding"] = {"schema": 1, "date": "2026-12-04", "identity": "GPT-6/先心代码助手4",
        "source_scientific_identity": source["scientific_identity"],
        "source_manifest_sha256": hashlib.sha256((inputs / "cohort.json").read_bytes()).hexdigest(),
        "patient_roles_labels_preserved": True, "HU_mapping_parameters_preserved": True,
        "prepared_inputs_required": False,
        "chd_source_binding": "explicit_source_inputs" if mapping is not None else "frozen_Xu_original_relative_path"}
    target["scientific_identity"] = identity({key: value for key, value in target.items() if key != "scientific_identity"})
    validate_common(target)
    if author_archive is not None:
        members = archive_members({"data_root": data_root, "author_archive": author_archive})
    else:
        members = author_members({"data_root": Path(author_root).resolve(strict=True).parent})
        for member in members:
            member["path"] = str(Path(author_root).resolve() / ("member_" + str(member["member_index"] + 1) + ".pt"))
    original_members = profiles["project.author.validation.json"]["classification"]["author_members"]
    if len(members) != 5 or len(original_members) != 5:
        raise ValueError("共同作者实验必须保留五个固定成员")
    for member, original in zip(members, original_members, strict=True):
        validate_descriptor(member, "aaoca_present")
        if any(member[key] != original[key] for key in ("task", "labels", "author_release", "member_index", "source")):
            raise ValueError("作者成员来源、任务或固定顺序发生变化")
        expected = original["archive_entry_bytes"]
        if author_archive is None and Path(member["path"]).stat().st_size != expected:
            raise ValueError("既有作者成员大小与原官方成员不同")
    payloads = {output / "cohort.json": target}
    for name, original in profiles.items():
        value = deepcopy(original)
        for key in ("_reader_to_HU", "author_archive", "aaoca_pairs", "imagechd_manifest", "chd1282_manifest", "geometry_bindings", "xu_raw_root"):
            value.pop(key, None)
        value.update(input_manifest=str(output / "cohort.json"), diagnoses=str(output / "cohort.json"),
            aaoca_root=str(roots["aaoca"]), imagechd_root=str(roots["imagechd"]), chd1282_root=str(roots["chd1282"]),
            project_root=str(course_root), state_root=str(course_root), course_root=str(course_root), data_root=str(data_root),
            common_scientific_identity=target["scientific_identity"], cpu_threads=cpu_threads,
            max_memory_bytes=memory_gib * 2**30, host_memory_fraction=0.95)
        settings = value["classification"]
        if settings.get("experiment_group") == "author":
            settings.update(author_members=deepcopy(members), device="cpu", run_directory=str(course_root / "experiments/author"))
        elif "run_directory" in settings:
            settings.update(device=device, run_directory=str(course_root / "runs/aaoca_present-hu-corrected-v1"))
        payloads[output / name] = value
    size = sum(len(json.dumps(value, ensure_ascii=False, indent=2).replace("\n", os.linesep).encode()) for value in payloads.values())
    if size > 5 * 2**20:
        raise OSError("绑定共同输入/配置超过5MiB预算")
    for path, value in payloads.items():
        if path.exists() and read_json(path) != value:
            raise ValueError("已存在不同绑定，保护原输入/旧运行")
    if not check:
        for path, value in payloads.items():
            save_frozen(path, value)
    counts = {role: dict(Counter("positive" if target["research_references"][case["patient_key"]]["labels"]["aaoca_present"] == 1
                                else "negative" for case in target["cases"] if case["role"] == role))
              for role in ("candidate_train", "candidate_validation", "predict")}
    return {"check_only": check, "files": [str(path) for path in payloads], "bytes_estimated": size,
        "source_scientific_identity": source["scientific_identity"], "bound_scientific_identity": target["scientific_identity"],
        "patients": len(target["cases"]), "counts": counts, "source_arrays_copied": 0,
        "CT_mask_pixels_read": 0, "models_loaded": 0, "prepared_inputs_required": False}
