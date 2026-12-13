# 2026-12-02，模型未提供，代码助手3：VoxTell适配的本地材料核对入口。
import argparse
import json

from .backend import inspect_backend


def main(argv=None):
    parser = argparse.ArgumentParser(description='CHT原生VoxTell适配', allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect-backend', help='只读核对本地API和模型材料，不加载模型')
    for name in ('backend-root', 'model-dir', 'embedding-bank'):
        inspect.add_argument('--'+name, required=True)
    inspect.add_argument('--checkpoint', help='核对已保存的完整原生权重；默认原v1.1 checkpoint_final.pth')
    patients = commands.add_parser('inspect-patients', help='原位源内存编译，只输出计数和摘要，不保存名单')
    for name in ('source-root', 'formal-summary', 'patient-namespace'):
        patients.add_argument('--'+name, required=True)
    check = commands.add_parser('check', help='只读核对CHT冻结输入与本地后端，不加载模型')
    check.add_argument('--config', required=True)
    repair = commands.add_parser('repair-config',help='备份并修复未训练实验的解释器、固定后端和自动资源等待')
    for name in ('config','python','backend-root'):
        repair.add_argument('--'+name,required=True)
    repair.add_argument('--launcher-lock-fd',type=int,help='Linux启动脚本已持有的本实验flock描述符')
    prepare = commands.add_parser('prepare-imagechd', help='由绑定清单和冻结fold自动生成实验配置，不读像素')
    for name in ('root', 'backend-root', 'model-dir', 'embedding-bank', 'python', 'output'):
        prepare.add_argument('--'+name, required=True)
    for name in ('manifest', 'cohort'):
        prepare.add_argument('--'+name)
    prepare.add_argument('--fold', type=int, default=0)
    prepare.add_argument('--updates', type=int, default=1000)
    prepare.add_argument('--learning-rate', type=float, default=.001)
    prepare.add_argument('--seed', type=int, default=20261204)
    prepare.add_argument('--ram-bytes', type=int, default=32*2**30)
    prepare.add_argument('--vram-bytes', type=int, default=20*2**30)
    prepare.add_argument('--cpu-threads', type=int, default=8)
    prepare.add_argument('--world-size',type=int,choices=(1,2),default=1,
                         help='双卡global batch2，须独立新实验目录，不恢复单卡检查点')
    prepare.add_argument('--precision',choices=('fp32','bf16'),default='fp32')
    prepare.add_argument('--tf32',action=argparse.BooleanOptionalAction,default=True)
    prepare.add_argument('--cudnn-benchmark',action=argparse.BooleanOptionalAction,default=True)
    prepare.add_argument('--inference-precision',choices=('author','fp32','bf16'),default='author')
    prepare.add_argument('--accumulation-policy',choices=('auto','cpu','cuda'),default='auto')
    prepare.add_argument('--technical-cases', nargs='+',help='原冻结角色中的1至2例，显式技术协议')
    prepare.add_argument('--data-root',help='技术原件实际根目录；原清单不修改')
    prepare.add_argument('--trainable',choices=('decoders','final_mask_projection'),default='decoders')
    evaluation = commands.add_parser('evaluate', help='独立评价同一冻结test的七类二值结果，读取GT')
    for name in ('config', 'prediction-dir', 'output'):
        evaluation.add_argument('--'+name, required=True)
    evaluation.add_argument('--role', choices=('validation', 'test'), default='test')
    evaluation.add_argument('--case', action='append', help='技术子集评价；省略时要求当前角色的完整冻结队列')
    evaluation.add_argument('--cpu-threads', type=int, help='CPU评价线程上限，实际并发服从资源准入')
    evaluation.add_argument('--ram-bytes', type=int, help='CPU评价规划内存上限，单位字节；整组硬限额由宿主启动器执行')
    verification = commands.add_parser('verify-predictions',help='只读核对完整预测合同及所有病例，成功后可直接评价')
    for name in ('config','prediction-dir'):
        verification.add_argument('--'+name,required=True)
    verification.add_argument('--role',choices=('validation','test'),default='test')
    verification.add_argument('--case',action='append')
    verification.add_argument('--checkpoint')
    for name in ('train', 'predict'):
        command = commands.add_parser(name, help='默认仅核对；本批许可后使用--execute运行')
        command.add_argument('--config', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--execute', action='store_true')
        if name == 'train':
            command.add_argument('--save-weights', action='store_true', help='本批许可包含完整原生权重后保存')
            command.add_argument('--resume', action='store_true', help='仅正式ImageCHD协议：恢复同目录完整检查点')
            command.add_argument('--stop-after', type=int, help='绝对更新数；容量确认不修改正式训练合同')
        else:
            command.add_argument('--case', action='append', help='旧诊断协议须显式病例；实验协议默认冻结test')
            command.add_argument('--checkpoint', help='正式实验checkpoints.json中的best；省略时用原作者基座')
            command.add_argument('--role', choices=('validation', 'test'), help='实验完整预测队列，默认test')
    args = parser.parse_args(argv)
    if args.command == 'prepare-imagechd':
        from .experiment import prepare as prepare_imagechd
        result = prepare_imagechd(args.root, **{key:value for key,value in vars(args).items() if key not in ('root','command')})
    elif args.command == 'repair-config':
        from .repair import repair_config
        result = repair_config(args.config,python=args.python,backend_root=args.backend_root,
                               launcher_lock_fd=args.launcher_lock_fd)
    elif args.command == 'verify-predictions':
        from .experiment_evaluation import verify_predictions
        result = verify_predictions(args.config,args.prediction_dir,role=args.role,names=args.case,checkpoint=args.checkpoint)
    elif args.command == 'evaluate':
        from .experiment_evaluation import evaluate
        result = evaluate(args.config, args.prediction_dir, args.output, role=args.role, names=args.case,
                          cpu_threads=args.cpu_threads, ram_bytes=args.ram_bytes)
    elif args.command == 'inspect-backend':
        result = inspect_backend(args.backend_root, args.model_dir, args.embedding_bank, checkpoint_path=args.checkpoint)
    elif args.command == 'inspect-patients':
        from .patients import audit_patient_sources
        result = audit_patient_sources(args.source_root, args.formal_summary, args.patient_namespace)
    elif args.command != 'check' and args.execute:
        from .runtime import run
        result = run(args.config, args.command, args.output, names=getattr(args, 'case', None),
                     save_weights=getattr(args, 'save_weights', False), resume=getattr(args, 'resume', False),
                     stop_after=getattr(args, 'stop_after', None), checkpoint=getattr(args, 'checkpoint', None),
                     role=getattr(args, 'role', None))
    else:
        from .config import check, load_config
        config = load_config(args.config)
        action = args.command if args.command in ('train','predict') else 'inspect'
        if args.command == 'predict' and 'experiment' not in config and not args.case:
            raise ValueError('有限预测必须显式指定本批病例')
        record = check(config, action=action, names=getattr(args, 'case', None), role=getattr(args,'role',None))
        result = dict(status='metadata_only', identity=record['identity'], cases=len(record['cases']),
                      backend=record['backend'], model_loaded=False, image_voxels_read=False,
                      runtime_verified=False, updates=0)
        if 'experiment' in config:
            result.update(counts=record['counts'],experiment_contract=record['contract'],
                          native_environment=record['native_environment'],
                          split_unit='case',patient_level_verified=False)
        if getattr(args,'resume',False) or getattr(args,'checkpoint',None):
            if 'experiment' not in config:
                raise ValueError('完整检查点核对需要ImageCHD实验协议')
            from .experiment import checkpoint_pointer
            from pathlib import Path
            selected = Path(args.output)/'checkpoints.json' if getattr(args,'resume',False) else args.checkpoint
            result.update(checkpoint=checkpoint_pointer(selected,record['contract'],
                kind='latest' if getattr(args,'resume',False) else 'best'),checkpoint_content_verified=False)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
