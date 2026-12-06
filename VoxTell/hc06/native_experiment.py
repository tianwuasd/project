import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

from hc06.native import API_VERSION, PATCH_SIZE
from hc06.native_training import NativeTrainingSession

# 2026-12-04；模型未提供；先心代码助手5；原生正式训练的完整恢复状态，外层持有采样和验证进度。
# 2026-12-05；模型未提供；先心代码助手5；常规保存只计算一次文件摘要，完整读回用于真正恢复。
# 2026-12-06；模型未提供；先心代码助手5；恢复时共用真实TF32/benchmark运行身份校验。
EXPERIMENT_VERSION = 'hc06-native-experiment-v1'


def contract_digest(contract):
    if not isinstance(contract, dict) or not contract:
        raise ValueError('正式训练contract必须为非空JSON字典')
    serialized = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if json.loads(serialized) != contract:
        raise ValueError('contract必须只含JSON原生类型')
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def capture_rng(device):
    device = torch.device(device)
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                torch_cuda=(torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))


def restore_rng(state, device):
    device = torch.device(device)
    if (state['torch_cuda'] is None) != (device.type != 'cuda'):
        raise ValueError('随机状态的CPU/CUDA类型与恢复设备不同')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['torch_cuda'], device)


def runtime_identity():
    return dict(
        torch=str(torch.__version__), numpy=np.__version__, cpu_threads=torch.get_num_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
    )


def validate_runtime_identity(identity):
    if identity != runtime_identity():
        raise ValueError('恢复依赖、CPU线程或确定性/TF32设置不同；需要单独的实验迁移合同')


def validate_experiment_checkpoint(state, *, contract):
    if state['experiment_version'] != EXPERIMENT_VERSION or state['api_version'] != API_VERSION:
        raise ValueError('正式训练checkpoint接口版本不匹配')
    if state['contract_sha256'] != contract_digest(contract) or state['contract'] != contract:
        raise ValueError('正式训练checkpoint与冻结contract不一致')
    spec = state['training_spec']
    NativeExperimentSession._validate_limits(spec['max_updates'], spec['max_attempts'])
    if (type(state['updates']) is not int or type(state['attempts']) is not int
            or not 0 <= state['updates'] <= min(state['attempts'], spec['max_updates'])
            or not 0 <= state['attempts'] <= spec['max_attempts']):
        raise ValueError('checkpoint累计更新或尝试次数无效')
    for key in ('network_weights', 'optimizer', 'scaler', 'rng', 'sampler_state', 'extra_state'):
        if not isinstance(state[key], dict):
            raise ValueError(f'checkpoint缺少字典状态：{key}')
    if state['scheduler_state'] is not None and not isinstance(state['scheduler_state'], dict):
        raise ValueError('scheduler_state必须为字典或None')
    if not state['network_weights'] or not state['trainable_parameters']:
        raise ValueError('checkpoint没有真实模型或可训练参数身份')
    return state


def read_experiment_checkpoint(path, *, expected_sha256, contract):
    contract_digest(contract)
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError('读取正式checkpoint需要冻结的SHA256')
    path = Path(path).resolve(strict=True)
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
        if digest.hexdigest() != expected_sha256:
            raise ValueError('正式checkpoint文件摘要不一致')
        handle.seek(0)
        state = torch.load(handle, map_location='cpu', weights_only=False)
    return validate_experiment_checkpoint(state, contract=contract)


class NativeExperimentSession(NativeTrainingSession):
    @staticmethod
    def _validate_limits(max_updates, max_attempts):
        if (type(max_updates) is not int or type(max_attempts) is not int
                or not 1 <= max_updates <= max_attempts):
            raise ValueError('正式训练需要显式正整数累计更新和尝试上限')

    def __init__(self, model, *, learning_rate, precision, max_updates, max_attempts):
        super().__init__(model, learning_rate=learning_rate, precision=precision,
                         max_updates=max_updates, max_attempts=max_attempts)
        self.training_spec = dict(
            learning_rate=learning_rate, precision=precision, max_updates=max_updates, max_attempts=max_attempts,
            optimizer='SGD', momentum=0.99, nesterov=True, weight_decay=0, gradient_clip_norm=12,
            device_type=self.device.type, patch_size=list(PATCH_SIZE),
        )
        self.trainable_parameters = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        self.training_modes = {name: module.training for name, module in model.named_modules()}
        self._checkpoint_ready = True

    def step(self, *, image, text_embeddings, targets, known, valid_voxels):
        self._checkpoint_ready = False
        for name, module in self.model.named_modules():
            module.training = self.training_modes[name]
        result = super().step(image=image, text_embeddings=text_embeddings, targets=targets,
                              known=known, valid_voxels=valid_voxels)
        if not math.isfinite(result['loss']):
            raise FloatingPointError('正式训练loss为非有限数值')
        self._checkpoint_ready = True
        return result

    def checkpoint_state(self, *, contract, sampler_state, extra_state, scheduler_state=None):
        if not self._checkpoint_ready:
            raise RuntimeError('未完整结束的step不能提交恢复状态')
        if not isinstance(sampler_state, dict) or not isinstance(extra_state, dict):
            raise ValueError('采样游标和额外验证进度必须显式提供字典')
        state = dict(
            experiment_version=EXPERIMENT_VERSION, api_version=API_VERSION,
            contract=contract, contract_sha256=contract_digest(contract),
            network_weights=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            scaler=self.scaler.state_dict(), rng=capture_rng(self.device),
            training_spec=self.training_spec, training_modes=self.training_modes,
            trainable_parameters=self.trainable_parameters, updates=self.updates, attempts=self.attempts,
            sampler_state=sampler_state, scheduler_state=scheduler_state, extra_state=extra_state,
            runtime=runtime_identity(),
        )
        return validate_experiment_checkpoint(state, contract=contract)

    def save_checkpoint(self, output_path, *, contract, sampler_state, extra_state,
                        scheduler_state=None, overwrite=False):
        path = Path(output_path).absolute()
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError('checkpoint输出必须为任务独占普通文件')
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.resolve(strict=True)
        pending = path.with_name(path.name + '.pending')
        state = self.checkpoint_state(contract=contract, sampler_state=sampler_state,
                                      extra_state=extra_state, scheduler_state=scheduler_state)
        with pending.open('xb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        digest = file_sha256(pending)
        del state
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        os.replace(pending, path)
        return dict(path=str(path), sha256=digest, bytes=path.stat().st_size,
                    updates=self.updates, attempts=self.attempts)

    def restore_state(self, checkpoint, *, contract):
        if self.attempts or self.updates or self.optimizer.state:
            raise RuntimeError('只能向刚建立的正式Session恢复状态')
        state = validate_experiment_checkpoint(checkpoint, contract=contract)
        if (state['training_spec'] != self.training_spec
                or state['trainable_parameters'] != self.trainable_parameters
                or state['training_modes'] != self.training_modes):
            raise ValueError('恢复时训练参数范围、精度、超参、模块模式或累计预算不一致')
        validate_runtime_identity(state['runtime'])
        self.model.load_state_dict(state['network_weights'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scaler.load_state_dict(state['scaler'])
        self.attempts, self.updates = state['attempts'], state['updates']
        restore_rng(state['rng'], self.device)
        return dict(sampler_state=state['sampler_state'], scheduler_state=state['scheduler_state'],
                    extra_state=state['extra_state'], updates=self.updates, attempts=self.attempts)
