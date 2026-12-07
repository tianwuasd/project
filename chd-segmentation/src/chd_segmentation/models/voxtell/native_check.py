# 2026-12-06，模型未提供，代码助手3：在真实模型解释器中只核依赖和设备，不加载网络或影像。
import json
from pathlib import Path
import sys


def main():
    if sys.version_info < (3, 10):
        raise RuntimeError('VoxTell模型环境要求Python>=3.10')
    request = json.load(sys.stdin)
    import torch
    import voxtell
    import nnunetv2
    import psutil
    import filelock
    import yaml
    import packaging
    from packaging.specifiers import SpecifierSet

    if not SpecifierSet('>=2.1.2,!=2.9.*').contains(str(torch.__version__)):
        raise RuntimeError('VoxTell要求torch>=2.1.2且排除2.9.*')
    root = Path(request['backend_root']).resolve(strict=True)
    if not Path(voxtell.__file__).resolve().is_relative_to(root):
        raise ValueError('实际voxtell导入不属于固定原生源码')
    cuda = request['device'] == 'cuda'
    if request['device'] not in ('cuda', 'cpu') or not cuda and request['precision'] != 'fp32':
        raise ValueError('模型环境设备或精度无效，CPU只允许fp32')
    available = torch.cuda.is_available() if cuda else None
    world = request.get('world_size',1)
    if world == 2 and (sys.platform != 'linux' or not cuda or torch.cuda.device_count() != 2 or
                       not torch.distributed.is_nccl_available()):
        raise RuntimeError('ddp2要求恰好两个可见CUDA设备和真实NCCL后端')
    if cuda and (not available or torch.cuda.device_count() < 1):
        raise RuntimeError('配置要求CUDA，但模型解释器无可见GPU')
    if cuda and request['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('实际CUDA设备不支持配置要求的BF16')
    if cuda and world == 2 and request['precision'] == 'bf16':
        for index in range(2):
            with torch.cuda.device(index):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError('ddp2两个设备都须支持实际BF16')
    print(json.dumps(dict(executable=sys.executable, python=sys.version.split()[0], torch=str(torch.__version__),
        imports=['voxtell','nnunetv2','psutil','filelock','yaml','packaging'], device=request['device'],
        precision=request['precision'], cuda_available=available, model_loaded=False, image_voxels_read=False)))


if __name__ == '__main__':
    main()
