from copy import deepcopy
import json
import os
from pathlib import Path

from .records import classification_for_task, read_json, write_json
from .intensity_calibration import CALIBRATED_RECIPE


def _absolute(value, base):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def generate_run_configs(config, base_path, output, gpus=1, batch_size=1,
                         epochs=300, device="cuda:0", check=False):
    base_file = Path(base_path).resolve(strict=True)
    base = base_file.parent
    cfg = deepcopy(config)
    cfg.pop("_reader_to_HU", None)
    if not 1 <= gpus <= batch_size or not 2 <= epochs <= 300:
        raise ValueError("需1≤显卡数≤全局batch，轮数2到300")
    if device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError("device须为cpu或cuda:非负整数")
    if device == "cpu" and gpus != 1:
        raise ValueError("CPU配置仅允许gpu_count=1")
    for name in ("state_root", "data_root", "course_root", "input_manifest", "diagnoses", "aaoca_root", "aaoca_pairs", "imagechd_root", "imagechd_manifest", "intensity_calibration_file", "localization_predictions_file", "author_archive"):
        if cfg.get(name) is not None:
            cfg[name] = str((base / cfg[name]).resolve())
    output = Path(output).resolve()
    results = {}
    payloads = {}
    task = cfg.get("classification", {}).get("task", "aaoca_present")
    if task not in {"aaoca_present", "origin_left"}:
        raise ValueError("当前仅生成检测或侧别的配置")
    for task in (task,):
        existing = deepcopy(config.get("classification", cfg.get("classification", {})))
        strategy = "local_from_scratch" if task == "aaoca_present" else existing.get("strategy")
        if task == "origin_left" and strategy not in {"author_detection_transfer", "local_detection_transfer"}:
            raise ValueError("侧别训练须声明真实检测父权重；检测配置可独立生成")
        if task == "origin_left" and not existing.get("pretrained_detection"):
            raise ValueError("侧别缺少实际父检测权重声明")
        prep = deepcopy(cfg)
        corrected = cfg.get("classification_recipe") == CALIBRATED_RECIPE
        prep.update(classification_recipe=CALIBRATED_RECIPE if corrected else "canonical_ras_v1", offset_ras_mm=[10, 0, 10],
                    prepared_input_policy="calibrated" if corrected else "compatible", training_policy="local_adaptation")
        old = prep.pop("prepared_inputs", None)
        if old is not None:
            prep["provenance_prepared_inputs"] = old
        for key in ("direction_review", "coverage_review", "direction_reviews", "coverage_reviews"):
            if key in prep:
                prep["provenance_" + key] = prep.pop(key)
        prep["classification"] = classification_for_task(existing, task, existing.get("prediction_case_ids", []))
        prep["classification"].update(task=task, strategy=strategy)
        prep["prepared_inputs"] = {}

        train = deepcopy(prep)
        train["classification"].update(device=device, gpu_count=gpus, batch_size=batch_size,
            epochs=epochs, learning_rate_recipe="paper_lr_1e-3", member_index=0,
            seed=20261121, run_directory=str(_absolute(cfg["course_root"], base) /
                "runs" / f"{task}-{'hu-corrected-v1' if corrected else 'canonical-v1'}"), checkpoint_interval_updates=10)
        train["classification"].pop("gpu_ids", None)
        results[task] = {"preprocess": prep, "train": train}
        for kind, value in results[task].items():
            path = output / f"project.{task}.{kind}.json"
            payloads[path] = json.loads(json.dumps(value, default=str))
    size = sum(len(json.dumps(v, ensure_ascii=False).encode("utf-8")) for v in payloads.values())
    if size > 128 * 1024:
        raise ValueError("两份正式配置超过128KiB预算")
    for path, value in payloads.items():
        if path.exists() and read_json(path) != value:
            raise FileExistsError("已有配置内容不同，保留原件：" + str(path))
    if not check:
        for path, value in payloads.items():
            if not path.exists():
                write_json(path, value)
    return {"check_only": check, "files": [str(p) for p in payloads], "bytes_estimated": size,
            "configurations": {p.name: v for p, v in payloads.items()}}


def generate_corrected_experiments(config, base_path, output, calibration_file, localization_file,
                                   data_root, course_root, gpus=1, batch_size=1, epochs=300,
                                   device="cuda:0", check=False, author_base_path=None, training_diagnoses=None):
    from .audit import load_frozen
    from .author_direct import archive_members
    from .preprocessing import method, preprocessing_identity
    from .inputs import save_frozen
    from .labels import read_label_rows, reviewed_labels, validate_manifest
    from .records import load_config

    if author_base_path is None:
        raise ValueError("自主训练与作者对照须分别指定真实原配置")
    author_config = load_config(author_base_path)
    data_root, course_root, output = Path(data_root).resolve(), Path(course_root).resolve(), Path(output).resolve()
    def bind_settings(base):
        for new, old in ((data_root, Path(base["data_root"]).resolve()), (course_root, Path(base["course_root"]).resolve())):
            if new == old or old.is_relative_to(new):
                raise ValueError("校正实验须使用独立数据与运行目录，不能覆盖或包含旧根")
        if base.get("run_purpose") == "smoke":
            raise ValueError("正式校正实验不能从小测配置生成")
        value = deepcopy(base)
        value.pop("_reader_to_HU", None)
        value.update(data_root=str(data_root), course_root=str(course_root), state_root=str(course_root),
            classification_recipe=CALIBRATED_RECIPE, prepared_input_policy="calibrated", training_policy="local_adaptation",
            intensity_calibration_file=str(Path(calibration_file).resolve(strict=True)),
            localization_predictions_file=str(Path(localization_file).resolve(strict=True)),
            localization_source_policy="model_predictions_only", implementation_date="2026-12-03")
        if value.get("label_policy") == "patient_research":
            value["label_policy"] = "corrected_research_sources"
        value["classification"].update(task="aaoca_present", strategy="local_from_scratch")
        for key in ("pretrained_detection", "weights", "author_members", "experiment_group", "fine_tuning", "smoke_input_shape", "max_update_attempts"):
            value["classification"].pop(key, None)
        return value

    def cohort_metadata(value):
        manifest = load_frozen(value)
        cases = validate_manifest(manifest)
        references = reviewed_labels(read_label_rows(value["diagnoses"], value.get("diagnosis_sheet")), manifest,
                                     value["label_policy"], aaoca_root=value["aaoca_root"])
        counts = {role: {"requested": 0, "prediction_mask_bound": 0, "positive": 0, "negative": 0,
                         "unknown": 0, "missing_prediction_mask": 0}
                  for role in ("candidate_train", "candidate_validation", "predict")}
        identities = {}
        for case in cases:
            identities[case["case_id"]] = preprocessing_identity(case, method(value, case))
            count = counts[case["role"]]
            count["requested"] += 1
            if "localization_prediction" not in case:
                count["missing_prediction_mask"] += 1
                continue
            count["prediction_mask_bound"] += 1
            truth = references.get(case["patient_key"], {}).get("labels", {}).get("aaoca_present")
            count["positive" if truth == 1 else "negative" if truth == 0 else "unknown"] += 1
        return counts, identities

    local, author = bind_settings(config), bind_settings(author_config)
    if training_diagnoses is not None:
        local["diagnoses"] = str(Path(training_diagnoses).resolve(strict=True))
    training_counts, train_ids = cohort_metadata(local)
    author_counts, author_ids = cohort_metadata(author)
    if any(train_ids[key] != author_ids[key] for key in train_ids.keys() & author_ids.keys()):
        raise ValueError("共用缓存的同名病例必须为同一所选CT、定位和数值方法")
    members = archive_members(author_config)
    planned = generate_run_configs(local, base_path, output, gpus, batch_size, epochs, device, check=True)
    payloads = {output / name: value for name, value in planned["configurations"].items()}
    author_planned = generate_run_configs(author, author_base_path, output / "author-settings", gpus, batch_size, epochs, device, check=True)
    prep = author_planned["configurations"]["project.aaoca_present.preprocess.json"]
    for split in ("validation", "test"):
        value = deepcopy(prep)
        value["classification"].update(device="cpu", gpu_count=1, batch_size=1, author_members=members,
            experiment_group="author", ensemble_mode="five_initializations",
            run_directory=str(course_root / "experiments" / "author-hu-corrected-v1"))
        payloads[output / f"project.author.{split}.json"] = value
    size = sum(len(json.dumps(v, ensure_ascii=False, indent=2).replace("\n", os.linesep).encode("utf-8")) for v in payloads.values())
    if size > 256 * 1024:
        raise ValueError("四份校正实验设置超过256KiB预算")
    if not check:
        for path, value in payloads.items():
            save_frozen(path, value)
    return {"check_only": check, "files": [str(path) for path in payloads],
        "bytes_estimated": size,
        "training_cohort": training_counts, "author_cohort": author_counts, "organ_validity_checked": False,
        "training_strategy": "local_from_scratch", "author_fixed_members": 5,
        "recipe": CALIBRATED_RECIPE, "arrays_read": 0, "training_updates": 0,
        "complete_pipeline_validated": False}
