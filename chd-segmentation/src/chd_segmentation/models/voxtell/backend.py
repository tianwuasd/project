# 2026-12-02，模型未提供，代码助手3：本地原生实现与模型材料只读核对。
import ast
from hashlib import sha256
import json
import importlib.util
import os
from pathlib import Path
import subprocess


BACKEND_COMMIT = '4d01cbdf9616c89d818d25300dbeaf4f76fd127b'
API_FILES = ('hc06/native.py', 'hc06/native_training.py', 'hc06/native_io.py',
             'hc06/native_predict.py', 'hc06/native_smoke.py', 'hc06/supervision_contract.py',
             'hc06/geometry_contract.py', 'hc06/execution_contract.py',
             'hc06/native_experiment.py', 'hc06/patch_sampling.py',
             'hc06/imagechd_contract.py', 'hc06/imagechd_reader.py')
API_SHA256 = dict(zip(API_FILES, (
    '633cff56199a47753e40d2f1067a8b889eba208a81c1c3d3d4dbb50c5fae5398',
    '9b883ba9b1bfbc1ff85683b6bed6b4ed67b19dd451a0180e3334325a138067fc',
    '781b32c40e02db4cdcb32843aabed30207a704bc8dd4d522b6de3a63fea8422f',
    '068249ba43a3203e396925cb7fa39079c346c89b5d8d9c8623e8b534918961c9',
    '1e8aecf1fc3e680fdfb060818dd4e7fd6aa650b3ac9d7d78e2b2446dc1afb4ad',
    '5846265a209c3ab5fd57592ad15eeab13c236481e7b716fb00d709e7a23c76c6',
    '288c9fb446626a2ccb5f39d82c1c12b883f36060c0bca8ea275a0cbfdb3a6b9f',
    'a84df15b59328ff18128b9869dc71d68e96deecc7d424ec81fa1b16fdc045ad7',
    '1675044ec3c948f8d8b4d1271a0fee976e00a57bb5e79d9acdb9e9eda322870a',
    'f70e00ef35c54cdcad021d5b0bb1f962be54b5f8e58b4f97448e6a6ef6a7cbce',
    '9704ac16f89fceb61bdbb09fe5896574113aab1ced1ce9ef1e20ebbf7562fc8b',
    'e0e61702fd57dae762c231338e743fefb63585297dc009cc536574996324965e',
)))


def file_stamp(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    if not path.is_file() or stat.st_size <= 0:
        raise ValueError('模型材料为空或不是文件：'+str(path))
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def inspect_backend(root, model_dir, embedding_bank, *, checkpoint_path=None):
    root, model_dir = Path(root).resolve(strict=True), Path(model_dir).resolve(strict=True)
    files = {}
    for name in API_FILES:
        path = root/name
        data = path.read_bytes()
        if sha256(data).hexdigest() != API_SHA256[name]:
            raise ValueError('原生接口文件与固定版本不同：'+name)
        tree = ast.parse(data, filename=str(path))
        files[name] = dict(sha256=sha256(data).hexdigest(), bytes=len(data),
                           symbols=[node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))])
        if name == API_FILES[0]:
            versions = [node.value for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == 'API_VERSION' for target in node.targets)]
            if len(versions) != 1 or not isinstance(versions[0], ast.Constant):
                raise ValueError('原生实现没有明确API_VERSION')
            version = versions[0].value
    if version != 'hc06-native-v1' or 'NativeTrainingSession' not in files[API_FILES[1]]['symbols']:
        raise ValueError('本地原生实现与当前适配接口不兼容')
    required = {'load_native_model', 'load_prompt_embeddings', 'native_forward_loss', 'save_native_checkpoint'}
    if not required <= set(files[API_FILES[0]]['symbols']):
        raise ValueError('原生实现缺少训练或检查点接口')
    plan = model_dir/'plans.json'
    plans = json.loads(plan.read_text(encoding='utf-8'))
    patch = plans['configurations']['3d_fullres']['patch_size']
    if patch != [192, 192, 192]:
        raise ValueError('当前原生位置编码只接受作者192³输入')
    return dict(api_version=version, backend_root=str(root), backend_commit=BACKEND_COMMIT, api_files=files,
                model=dict(plans=file_stamp(plan), weights=file_stamp(model_dir/'fold_0/checkpoint_final.pth'
                           if checkpoint_path is None else checkpoint_path)),
                embedding_bank=file_stamp(embedding_bank), patch_size=patch,
                model_loaded=False, image_reads=0, updates=0, weights_content_verified=False,
                runtime_imports_verified=False)


def contract_module(root, name):
    # N4的参数校验器仅使用标准库，前端不调用其影像读取函数。
    relative = 'hc06/'+name+'.py'
    path = Path(root)/relative
    if sha256(path.read_bytes()).hexdigest() != API_SHA256[relative]:
        raise ValueError('原生合同校验器与固定版本不同：'+name)
    source = importlib.util.spec_from_file_location('cht_voxtell_'+name, path)
    module = importlib.util.module_from_spec(source)
    source.loader.exec_module(module)
    return module


def annotation_spec(root, case):
    module = contract_module(root, 'supervision_contract')
    selected = [target for target in case['targets'] if target['known']]
    return module.validate_annotation_coverage([target['label_id'] for target in selected], [True]*len(selected),
        annotation_coverage=case['annotation_coverage'], annotated_voxels=case.get('annotated_voxels'))


def geometry_spec(root, arguments):
    return contract_module(root, 'geometry_contract').validate_geometry_contract(**arguments)


def training_spec(root, training):
    module = contract_module(root, 'execution_contract')
    module.validate_training_device(training['device'], training['precision'])
    module.validate_training_scope(training['trainable'])


def python_executable(value, *, base=None):
    # 2026-12-09，N1：保留venv启动路径，文件校验允许解释器本身为符号链接。
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd().joinpath(path) if base is None else Path(base).joinpath(path)
    path = Path(os.path.abspath(path))
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError('Python入口不存在或不可执行：'+str(path))
    return path


def check_native_environment(config, training):
    environment = dict(os.environ, PYTHONPATH=config['backend_root'], PYTHONDONTWRITEBYTECODE='1',
        CUDA_CACHE_DISABLE='1', nnUNet_compile='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS=str(config['resources']['cpu_threads']),MKL_NUM_THREADS=str(config['resources']['cpu_threads']),
        OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(config['resources']['cpu_threads']))
    command = [config['python'], '-B', str(Path(__file__).with_name('native_check.py'))]
    result = subprocess.run(command, input=json.dumps(dict(backend_root=config['backend_root'],
        device=config['resources']['device'], precision=training['precision'],
        world_size=config.get('experiment',{}).get('distributed',{}).get('world_size',1),
        python=str(python_executable(config['python'])), allocated=False)), text=True, encoding='utf-8',
        env=environment, cwd=config['backend_root'], stdout=subprocess.PIPE, timeout=120, check=True)
    return json.loads(result.stdout)


def configure_torch(torch, device, precision, policy):
    if device.type == 'cuda':
        torch.cuda.init()
        if precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('实际获准CUDA设备不支持BF16')
        torch.backends.cuda.matmul.allow_tf32 = policy['matmul_tf32']
        torch.backends.cudnn.allow_tf32 = policy['cudnn_tf32']
        torch.backends.cudnn.benchmark = policy['cudnn_benchmark']
