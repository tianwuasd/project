import argparse
import json
from pathlib import Path

from . import __version__
from .artifacts.store import read_json,json_dumps
from .config import load_config
from .observability.events import event, log_directory, stage


def wait_seconds(value):
    return None if value.lower() == "forever" else float(value)


def main(argv=None):
    import sys
    actual = sys.argv[1:] if argv is None else argv
    if actual and actual[0] == 'models':
        from .models_cli import main as model_main
        return model_main(actual[1:])
    parser = argparse.ArgumentParser(description="先心分割处理")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--output", required=True)
    preprocess = commands.add_parser("preprocess", help="统一离线处理病例，完成后供训练读取")
    preprocess.add_argument("--config", required=True)
    preprocess.add_argument("--prepared", required=True, help="prepare 生成的来源描述")
    preprocess.add_argument("--output", required=True, help="完整离线描述的保存位置")
    preprocess.add_argument("--root", help="data 内专用预处理根目录")
    info = commands.add_parser("data-info", help="查看数据版本容量及任务引用，不删除数据")
    info.add_argument("--prepared", required=True)
    check = commands.add_parser("check", help="必要文件、分组、环境API、路径与离线身份快速检查")
    check.add_argument("--config", required=True)
    check.add_argument("--stage", choices=("prepare", "preprocess", "train"), required=True)
    check.add_argument("--prepared")
    train = commands.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--prepared", "--preprocessed-source", dest='prepared', required=True)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--stop-after", type=int)
    train.add_argument("--device", choices=("cpu", "cuda"))
    train.add_argument("--gpus", type=int, choices=range(1, 5), help="显卡数量")
    train.add_argument("--min-gpus", type=int, choices=range(1, 5), help="允许自动调整的最少卡数；默认等待目标卡数")
    train.add_argument("--share-gpu", action=argparse.BooleanOptionalAction, default=None,
                       help="显式开启繁忙显卡共享；默认关闭")
    train.add_argument("--gpu-ids", help="物理编号或 UUID，逗号分隔，例如 0,2")
    train.add_argument("--batch", type=int, help="全局 batch")
    train.add_argument("--batch-layout", help="手动每卡 batch，例如 2,1,1")
    train.add_argument("--epochs", type=int)
    train.add_argument("--workers", help="全组供数进程上限：auto 或整数")
    train.add_argument("--wait-seconds", type=wait_seconds, default=argparse.SUPPRESS,
                       help="显卡等待秒数；forever 表示持续等待，默认持续等待")
    predict = commands.add_parser("predict")
    predict.add_argument("--config", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--inputs")
    predict.add_argument('--checkpoint', choices=('best','latest'))
    predict.add_argument('--preprocessed-source')
    predict.add_argument('--frozen-prediction',help='已有CHT冻结预测目录')
    predict.add_argument('--prepared',help='冻结预测模式的真实输入与标签合同')
    predict.add_argument("--case", action="append")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--prepared", required=True)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--q3-case",action="append",help="显式解剖评价病例，可重复指定")
    evaluate.add_argument("--q3-surface-reference",help="按结构名称登记复测来源与毫米容差的 JSON 文件")
    evaluate.add_argument("--q3-reference", help="方案A独立逐支及病例参考")
    test = commands.add_parser("test", help="使用训练冻结计划运行内部或外部测试")
    test.add_argument("--config", required=True)
    test.add_argument("--set", dest="test_set", required=True, choices=("internal", "external"))
    test.add_argument("--group", choices=("target_primary", "target_secondary"))
    test.add_argument("--case", action="append")
    test.add_argument('--evaluate-only',action='store_true',help='仅评价已完成预测，不加载模型或创建新预测')
    status = commands.add_parser("status")
    status.add_argument("--run", required=True)
    bind = commands.add_parser("bind-inputs", help="将私有迁移包绑定到本机已有数据，不复制原始数据")
    bind.add_argument("--directory", required=True)
    bind.add_argument("--root", required=True)
    bind.add_argument("--chd-root")
    bind.add_argument("--image-root")
    bind.add_argument("--pretrained", help="已有权重的实际位置")
    for command in (prepare, preprocess, train, predict, evaluate, test, check):
        command.add_argument("--run-dir", help="本次独立任务目录，旧在线任务目录保留")
        command.add_argument("--split", help="旧工程或手动选择的划分文件")
        command.add_argument("--split-format", choices=("auto", "imagechd", "imagechd_roles", "chd1282_cohort", "q1282", "folds", "roles"))
        command.add_argument("--split-id-field", help="清单中的精确映射字段，默认 case_id")
        command.add_argument("--fold", type=int)
    args = parser.parse_args(argv)
    overrides = {}
    if args.command not in ("status", "bind-inputs", "data-info"):
        if args.run_dir is not None:
            overrides["run_dir"] = args.run_dir
        split = {k: v for k, v in {"path": args.split, "format": args.split_format,
                                   "id_field": args.split_id_field}.items() if v is not None}
        if split:
            overrides["split"] = split
        if args.fold is not None:
            overrides["fold"] = args.fold
    if args.command == "preprocess" and args.root is not None:
        overrides["preprocessing"] = {"root": args.root}
    if args.command == "train":
        resources, training = {}, {}
        for key, value in (("device", args.device), ("gpu_count", args.gpus),
                           ("min_gpus", args.min_gpus), ("share", args.share_gpu),
                           ("workers", "auto" if args.workers == "auto" else int(args.workers) if args.workers else None)):
            if value is not None:
                resources[key] = value
        if args.gpu_ids:
            resources["gpu_ids"] = args.gpu_ids.split(",")
            resources["gpu_count"] = len(resources["gpu_ids"])
            if args.gpus is not None and args.gpus != resources["gpu_count"]:
                parser.error("--gpus 与 --gpu-ids 数量不同")
        if args.batch_layout:
            resources["batch_layout"] = [int(value) for value in args.batch_layout.split(",")]
        if hasattr(args, "wait_seconds"):
            resources["wait_seconds"] = args.wait_seconds
        for key, value in (("batch", args.batch), ("epochs", args.epochs)):
            if value is not None:
                training[key] = value
        overrides.update(resources=resources, training=training)
    if args.command == 'predict':
        if bool(args.frozen_prediction)!=bool(args.prepared):
            parser.error('--frozen-prediction与--prepared必须同时指定')
        if args.frozen_prediction and args.checkpoint is not None:
            parser.error('冻结预测模式沿原权重选择记录，不再指定--checkpoint')
        if args.checkpoint is not None:
            overrides['prediction'] = dict(checkpoint=args.checkpoint)
        if args.preprocessed_source is not None:
            overrides['input_source'] = dict(path=args.preprocessed_source)
    if args.command not in ("status", "bind-inputs", "data-info"):
        config = load_config(args.config, overrides)
        event(log_directory(config), "command_ready", command=args.command, dataset=config["dataset"],
              fold=config["fold"], config=str(Path(args.config).resolve()),
              run_dir=config["run_dir"], work_root=config["work_root"])
    if args.command == "data-info":
        from .preprocessing.offline import data_info
        result = data_info(args.prepared)
    elif args.command == "check":
        from .preflight import quick_check
        result = quick_check(config, args.stage, args.prepared)
    elif args.command == "bind-inputs":
        from .datasets.transfer import bind_inputs
        roots = {name: value for name, value in (("chd1282", args.chd_root), ("imagechd", args.image_root)) if value is not None}
        result = bind_inputs(args.directory, args.root, roots, args.pretrained)
    elif args.command == "status":
        result = read_json(Path(args.run) / "summary.json")
    elif args.command == "prepare":
        from time import perf_counter
        with stage(config, "load_prepare_modules"):
            from .preprocessing.prepare import prepare
        existed = Path(config["plan"]).is_file()
        started = perf_counter()
        result = prepare(config, args.output)
        result = {"identity": result["identity"], "scope": result["scope"], "cases": len(result["manifest"]["cases"]),
                  "plan": config["plan"], "planning_mode": config["planning"]["mode"],
                  "plan_reused": existed, "fit_ids": result["plan"].get("fit_ids"),
                  "seconds": perf_counter() - started}
    elif args.command == "preprocess":
        from .preprocessing.offline import preprocess
        record = preprocess(config, args.prepared, args.output)
        result = {"identity": record["identity"], "data": record["storage"]["root"],
                  "cases": len(record["storage"]["cases"]), "complete": True}
    elif args.command == "train":
        with stage(config, "load_training_modules"):
            from .training.engine import train
        result = train(config, args.prepared, args.resume, args.stop_after)
    elif args.command == "predict":
        with stage(config, "load_prediction_modules"):
            from .prediction.infer import predict
        if args.frozen_prediction:
            result = predict(config,args.output,args.inputs,args.case,
                             frozen_prediction=args.frozen_prediction,prepared_path=args.prepared)
        else:
            result = predict(config, args.output, args.inputs, args.case)
    elif args.command == "test":
        with stage(config, "load_test_modules"):
            from .prediction.testing import run_test
        result = run_test(config, args.test_set, args.group, args.case,evaluate_only=args.evaluate_only)
    else:
        with stage(config, "load_evaluation_modules"):
            from .prediction.metrics import evaluate
            from .preprocessing.prepare import load_prepared
        result = evaluate(args.predictions, load_prepared(args.prepared), args.output, config,
                          q3_reference=args.q3_reference,q3_cases=args.q3_case,surface_reference=args.q3_surface_reference)
    print(json_dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
