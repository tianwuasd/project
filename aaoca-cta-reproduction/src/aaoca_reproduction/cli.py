import argparse
import json
from pathlib import Path
import sys

from .audit import check_training, load_frozen, read_ct_registry, save_audit
from .inputs import bind_inputs, export_inputs
from .prepare import prepare_case
from .records import load_config


def main():
    parser = argparse.ArgumentParser(description="AAOCA论文复现：输入核查与明确病例定位裁剪")
    parser.add_argument("action", choices=("audit", "prepare", "prepare-classification", "prepare-dataset", "check-training", "check-label-registry", "organize-two-tasks", "bind-dataset", "export-inputs", "bind-inputs",
                                          "export-confirmed-labels", "generate-run-configs", "reset-preprocessing", "train", "predict", "predict-best",
                                          "audit-sources", "build-cohort", "bind-cohort", "prepare-author-weights", "generate-experiments",
                                          "predict-ensemble", "predict-retrained", "finetune-ensemble", "audit-shortcuts", "build-best-cohort", "predict-best-direct", "preview-reuse-cohort", "predict-author-direct", "generate-corrected-experiments", "build-corrected-contracts", "build-common-experiments", "bind-common-experiments"))
    parser.add_argument("--config", default="project.local.json")
    parser.add_argument("--case")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--variant", choices=("original_values", "calibrated"), default="calibrated")
    parser.add_argument("--calibration")
    parser.add_argument("--localization-predictions")
    parser.add_argument("--xu-results")
    parser.add_argument("--xu-source-root")
    parser.add_argument("--xu-raw-root")
    parser.add_argument("--stu-predictions")
    parser.add_argument("--imagechd-input-state", choices=("HU", "HU_plus_1024"))
    parser.add_argument("--author-config")
    parser.add_argument("--old-training-config")
    parser.add_argument("--chd-clinical")
    parser.add_argument("--source-audit")
    parser.add_argument("--inputs")
    parser.add_argument("--server-root")
    parser.add_argument("--dependency-dir")
    parser.add_argument("--output")
    parser.add_argument("--diagnoses")
    parser.add_argument("--previous-run")
    parser.add_argument("--previous-manifest")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--case-control-90-10", action="store_true")
    parser.add_argument("--reuse-previous", action="store_true")
    parser.add_argument("--input-mode", choices=("prepared", "direct"), default="prepared")
    parser.add_argument("--runtime-root")
    parser.add_argument("--data-root")
    parser.add_argument("--aaoca-root")
    parser.add_argument("--imagechd-root")
    parser.add_argument("--chd1282-root")
    parser.add_argument("--chd1282-source-inputs")
    parser.add_argument("--author-archive")
    parser.add_argument("--author-detection-root")
    parser.add_argument("--xu-predictions")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--memory-gib", type=int, default=32)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--confirm-output-root")
    args = parser.parse_args()
    if args.action == "bind-common-experiments":
        from .common_binding import bind_common_experiments
        if not all((args.inputs, args.output, args.data_root, args.runtime_root, args.aaoca_root,
                    args.imagechd_root, args.chd1282_root, args.xu_predictions, args.stu_predictions)):
            parser.error("共同绑定需要上传5JSON目录、独立output/data/runtime、三来源原CT根和Xu/STU的mask目录")
        result = bind_common_experiments(args.inputs, args.output, args.data_root, args.runtime_root,
            args.aaoca_root, args.imagechd_root, args.chd1282_root, args.xu_predictions, args.stu_predictions,
            author_root=args.author_detection_root, author_archive=args.author_archive,
            chd_source_inputs=args.chd1282_source_inputs, device=args.device, cpu_threads=args.cpu_threads,
            memory_gib=args.memory_gib, check=args.check)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.chd1282_source_inputs and args.action != "bind-cohort":
        parser.error("--chd1282-source-inputs仅适用于三来源原件绑定")
    if args.action in {"audit-sources", "build-cohort"} and args.dependency_dir:
        sys.path.append(str(Path(args.dependency_dir).resolve(strict=True)))
    if args.action in {"generate-corrected-experiments", "build-corrected-contracts", "build-common-experiments"} and args.dependency_dir:
        sys.path.insert(0, str(Path(args.dependency_dir).resolve(strict=True)))
    if args.check and args.action not in {"bind-dataset", "prepare-dataset", "generate-run-configs", "reset-preprocessing", "predict-best",
                                         "build-cohort", "bind-cohort", "prepare-author-weights", "generate-experiments", "generate-corrected-experiments", "build-corrected-contracts", "build-common-experiments", "predict-ensemble", "predict-retrained", "build-best-cohort", "predict-best-direct", "predict-author-direct"}:
        parser.error("--check仅适用于绑定、预处理计划、配置生成、清理计划和最佳模型预测计划")
    config = load_config(args.config)
    if args.action == "train" and config.get("classification", {}).get("experiment_group") == "author":
        parser.error("作者固定预测配置仅用于predict-ensemble，不能启动训练")
    if args.chd1282_source_inputs:
        config["chd1282_source_inputs"] = str(Path(args.chd1282_source_inputs).resolve(strict=True))
    if args.action not in {"generate-corrected-experiments", "build-common-experiments"} and any((args.runtime_root, args.data_root, args.aaoca_root, args.imagechd_root, args.chd1282_root)):
        if args.action not in {"bind-dataset", "bind-cohort"}:
            parser.error("数据及运行根覆盖只适用于bind-dataset，不修改源配置")
        if args.runtime_root:
            config["project_root"] = config["course_root"] = Path(args.runtime_root).resolve()
        for key in ("data_root", "aaoca_root", "imagechd_root", "chd1282_root"):
            if getattr(args, key):
                config[key] = Path(getattr(args, key)).resolve()
    if args.author_archive:
        config["author_archive"] = Path(args.author_archive).resolve(strict=True)
    if args.action == "build-common-experiments":
        from .common_cohort import build_common_cohort
        if not all((args.old_training_config, args.output, args.data_root, args.runtime_root, args.xu_results, args.xu_raw_root,
                    args.xu_source_root, args.stu_predictions, args.chd_clinical, args.source_audit, args.imagechd_input_state, args.localization_predictions)):
            parser.error("共同队列需要旧训练配置、输出/新data/course、Xu/STU来源、临床候选表、ImageCHD输入域和已有定位合同")
        config["localization_predictions_file"] = Path(args.localization_predictions).resolve(strict=True)
        config["xu_raw_root"] = Path(args.xu_raw_root).resolve(strict=True)
        old_config = load_config(args.old_training_config)
        result = build_common_cohort(config, old_config, args.config, args.output, args.data_root, args.runtime_root,
            args.xu_results, args.xu_source_root, args.stu_predictions, args.chd_clinical, args.source_audit, args.imagechd_input_state, check=args.check)
    elif args.action == "audit":
        _, result = save_audit(config)
    elif args.action == "audit-sources":
        from .multisource import source_audit
        result = source_audit(config)
    elif args.action == "build-cohort":
        from .multisource import build_cohort
        if not args.diagnoses or not args.output:
            parser.error("build-cohort需要新CSV的--diagnoses及正式--output目录")
        result = build_cohort(config, args.diagnoses, args.output, check=args.check)
    elif args.action == "bind-cohort":
        from .multisource import bind_cohort
        if not args.inputs or not args.output or not (config.get("chd1282_root") or config.get("chd1282_source_inputs")):
            parser.error("bind-cohort需要--inputs、--output，以及--chd1282-root或--chd1282-source-inputs")
        result = bind_cohort(config, args.inputs, args.output, check=args.check)
    elif args.action == "prepare-author-weights":
        from .experiments import prepare_author_weights
        result = prepare_author_weights(config, check=args.check)
    elif args.action == "generate-experiments":
        from .experiments import generate_experiments
        if not args.output:
            parser.error("generate-experiments需要--output指定独立配置目录")
        result = generate_experiments(config, args.output, device=args.device, check=args.check)
    elif args.action == "generate-corrected-experiments":
        from .workflow import generate_corrected_experiments
        if not all((args.output, args.calibration, args.localization_predictions, args.data_root, args.runtime_root, args.author_config)):
            parser.error("校正实验需要--output、--calibration、--localization-predictions、--data-root、--runtime-root及--author-config")
        result = generate_corrected_experiments(config, args.config, args.output, args.calibration,
            args.localization_predictions, args.data_root, args.runtime_root, gpus=args.gpu_count,
            batch_size=args.batch_size, epochs=args.epochs, device=args.device, check=args.check,
            author_base_path=args.author_config, training_diagnoses=args.diagnoses)
    elif args.action == "generate-run-configs":
        from .workflow import generate_run_configs
        if not args.output:
            parser.error("生成配置须用--output指定独立目录，原配置不改")
        result = generate_run_configs(config, args.config, args.output, gpus=args.gpu_count,
                    batch_size=args.batch_size, epochs=args.epochs, device=args.device, check=args.check)
    elif args.action == "bind-dataset":
        from .migration import bind_dataset
        if not args.inputs or not args.diagnoses or not args.output:
            parser.error("bind-dataset需要--inputs集中目录、--diagnoses工作簿及--output独立运行目录")
        result = bind_dataset(config, args.inputs, args.diagnoses, args.output,
                              Path(args.config).resolve().parent, check=args.check)
    elif args.action == "bind-inputs":
        if not args.inputs:
            parser.error("bind-inputs需要--inputs指定已迁移的相对路径清单")
        result = bind_inputs(config, args.inputs)
    else:
        manifest = load_frozen(config)
        result = None
    if args.action in ("prepare-classification", "prepare-dataset", "train", "predict", "predict-best", "predict-best-direct", "predict-author-direct", "finetune-ensemble", "predict-ensemble", "predict-retrained") and args.dependency_dir:
        sys.path.insert(0, str(Path(args.dependency_dir).resolve(strict=True)))
    if args.action in ("prepare", "prepare-classification"):
        matches = [row for row in manifest["cases"] if row["case_id"] == args.case]
        if len(matches) != 1:
            parser.error("--case需要明确指定冻结清单中的一例")
        if args.action == "prepare-classification":
            from .preprocessing import prepare_classification
            result = prepare_classification(matches[0], config, config["data_root"] / "aaoca-classification" / args.case)
        else:
            result = prepare_case(matches[0], config, config["project_root"] / "work" / "prepared" / args.case)
    elif args.action == "prepare-dataset":
        from .preprocessing_batch import prepare_dataset
        result = prepare_dataset(config, manifest, check=args.check)
    elif args.action == "check-training":
        result = check_training(config, manifest)
    elif args.action == "reset-preprocessing":
        from .reset_preprocessing import reset_preprocessing
        result = reset_preprocessing(config, manifest, confirm_root=args.confirm_output_root, check=args.check)
    elif args.action == "organize-two-tasks":
        from .datasets import organize_two_tasks
        if not args.inputs or not args.output:
            parser.error("organize-two-tasks需要--inputs指定正式诊断表、--output指定独立正式数据集目录")
        result = organize_two_tasks(config, manifest, args.inputs, args.output)
    elif args.action == "check-label-registry":
        from .labels import read_label_rows, summarize_registry_labels
        if not config.get("diagnoses"):
            parser.error("check-label-registry需要diagnoses指定实际英文诊断表")
        result = summarize_registry_labels(read_label_rows(config["diagnoses"], config.get("diagnosis_sheet")),
                                           read_ct_registry(config), manifest, aaoca_root=config["aaoca_root"])
    elif args.action == "export-inputs":
        result = export_inputs(config, manifest, args.server_root)
    elif args.action == "export-confirmed-labels":
        from .labels import export_confirmed_labels
        if not args.output:
            parser.error("需要--output指定private内的新确认标签CSV")
        result = export_confirmed_labels(config, manifest, args.output)
    elif args.action == "train":
        from .training import train
        result = train(config, manifest, resume=args.resume)
    elif args.action == "predict":
        from .prediction import predict
        result = predict(config, manifest)
    elif args.action in {"predict-best", "predict-best-direct"}:
        from .best_prediction import predict_best
        result = predict_best(config, manifest, output=args.output, device=args.device, check=args.check,
                              direct=args.action == "predict-best-direct")
    elif args.action == "build-best-cohort":
        from .best_cohort import build_best_cohort
        if not all((args.previous_run, args.output)):
            parser.error("build-best-cohort需要--previous-run及独立--output；诊断默认读取config，旧manifest默认读取真实run记录")
        result = build_best_cohort(config, manifest, args.previous_run, args.previous_manifest,
                                  args.diagnoses, args.output, threshold=args.threshold, check=args.check,
                                  case_control=args.case_control_90_10, input_mode=args.input_mode, reuse_previous=args.reuse_previous)
    elif args.action == "preview-reuse-cohort":
        from .best_cohort import reuse_cohort_candidates
        _, _, result = reuse_cohort_candidates(config, manifest, args.diagnoses)
    elif args.action == "build-corrected-contracts":
        from .localization_predictions import build_corrected_contracts
        if not all((args.output, args.xu_results, args.xu_source_root, args.stu_predictions, args.imagechd_input_state)):
            parser.error("来源合同需要--output、--xu-results、--xu-source-root、--stu-predictions及--imagechd-input-state")
        result = build_corrected_contracts(config, manifest, args.output, args.xu_results,
            args.xu_source_root, args.stu_predictions, args.imagechd_input_state, check=args.check)
    elif args.action == "predict-author-direct":
        from .author_direct import predict_author_direct
        if not args.cases:
            parser.error("作者有界重试须用--cases明确指定1至2例")
        result = predict_author_direct(config, manifest, args.cases, variant=args.variant,
            calibration_file=args.calibration, output=args.output, device=args.device, check=args.check)
    elif args.action == "predict-ensemble":
        from .experiments import predict_ensemble
        result = predict_ensemble(config, manifest, split=args.split, device=args.device, check=args.check)
    elif args.action == "predict-retrained":
        from .experiments import predict_retrained
        result = predict_retrained(config, manifest, split=args.split, device=args.device, check=args.check)
    elif args.action == "finetune-ensemble":
        from .experiments import finetune_ensemble
        result = finetune_ensemble(config, manifest, resume=args.resume)
    elif args.action == "audit-shortcuts":
        from .experiments import shortcut_audit
        result = shortcut_audit(config, manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
