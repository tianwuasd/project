# 2026-12-06，模型未提供，代码助手3：在真实模型解释器中只核依赖和设备，不加载网络或影像。
import json
import os
from pathlib import Path
import sys


def device_scope(*, device, precision, world, allocated, platform, available, visible, nccl):
    if type(world) is not int or world not in (1,2) or type(allocated) is not bool:
        raise ValueError('原生设备检查的world或准入阶段无效')
    if device not in ('cuda','cpu') or precision not in ('fp32','bf16') or device == 'cpu' and precision != 'fp32':
        raise ValueError('模型环境设备或精度无效，CPU只允许fp32')
    if world == 2 and (platform != 'linux' or device != 'cuda' or not nccl):
        raise RuntimeError('ddp2要求Linux、CUDA及真实NCCL后端')
    if device == 'cuda' and (not available or visible < world or allocated and visible != world):
        raise RuntimeError('准入前需要足量可见GPU，准入后必须恰好为实际分配的GPU数量')


def inspect_environment(request):
    if sys.version_info < (3, 10):
        raise RuntimeError('VoxTell模型环境要求Python>=3.10')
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
    entry = Path(os.path.abspath(request['python']))
    if os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(str(entry)):
        raise ValueError('实际Python入口与请求的虚拟环境入口不同')
    venv = entry.parent.parent
    if (venv/'pyvenv.cfg').is_file() and Path(sys.prefix).resolve() != venv.resolve():
        raise ValueError('Python入口没有激活其所属虚拟环境')
    cuda = request['device'] == 'cuda'
    available = torch.cuda.is_available() if cuda else None
    world = request.get('world_size',1)
    allocated = request['allocated']
    visible = torch.cuda.device_count() if cuda else 0
    device_scope(device=request['device'],precision=request['precision'],world=world,allocated=allocated,
        platform=sys.platform,available=available,visible=visible,nccl=torch.distributed.is_nccl_available())
    if cuda and allocated and request['precision'] == 'bf16':
        for index in range(world):
            with torch.cuda.device(index):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError('ddp2两个设备都须支持实际BF16')
    return dict(executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,
        python=sys.version.split()[0], torch=str(torch.__version__),
        imports=['voxtell','nnunetv2','psutil','filelock','yaml','packaging'], device=request['device'],
        precision=request['precision'], cuda_available=available,visible_devices=visible,
        allocation_checked=allocated,world_size=world,model_loaded=False, image_voxels_read=False)


def main():
    print(json.dumps(inspect_environment(json.load(sys.stdin))))


if __name__ == '__main__':
    main()
