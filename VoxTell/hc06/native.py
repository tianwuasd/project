import json
from pathlib import Path
import pydoc

import numpy as np
import torch
from torch.nn import functional as F

from voxtell.model.voxtell_model import VoxTellModel
from voxtell.utils.embedding_bank import load_embedding_bank
from hc06.execution_contract import validate_training_scope

# 2026-12-02；模型未提供；先心代码助手5；原生VoxTell训练，保留全部预训练模块。
API_VERSION = 'hc06-native-v1'
PATCH_SIZE = (192, 192, 192)
FUSION_MODULES = (
    'project_bottleneck_embed', 'project_text_embed',
    'project_to_decoder_channels', 'transformer_decoder',
)


def load_native_model(model_dir, *, device, trainable, checkpoint_path=None, network_weights=None):
    validate_training_scope(trainable)
    if checkpoint_path is not None and network_weights is not None:
        raise ValueError('checkpoint_path与已读取network_weights互斥')
    directory = Path(model_dir).resolve(strict=True)
    plans = json.loads((directory / 'plans.json').read_text(encoding='utf-8'))
    config = plans['configurations']['3d_fullres']
    if tuple(config['patch_size']) != PATCH_SIZE:
        raise ValueError('原生模型的固定位置编码要求192³输入')
    architecture = config['architecture']
    kwargs = dict(architecture['arch_kwargs'])
    for key in architecture['_kw_requires_import']:
        if kwargs[key] is not None:
            resolved = pydoc.locate(kwargs[key])
            if resolved is None:
                raise ImportError(kwargs[key])
            kwargs[key] = resolved
    model = VoxTellModel(
        input_channels=1, **kwargs, decoder_layer=4, text_embedding_dim=2560,
        num_maskformer_stages=5, num_heads=32, query_dim=2048,
        project_to_decoder_hidden_dim=2048, deep_supervision=False,
    )
    if network_weights is None:
        checkpoint_file = (directory / 'fold_0' / 'checkpoint_final.pth' if checkpoint_path is None
                           else Path(checkpoint_path).resolve(strict=True))
        checkpoint = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['network_weights'], strict=True)
        del checkpoint
    else:
        model.load_state_dict(network_weights, strict=True)
    model.requires_grad_(trainable == 'all')
    if trainable == 'decoders':
        # decoder.encoder与model.encoder共享参数，不能对整个decoder调用requires_grad_。
        for module in (model.decoder.stages, model.decoder.transpconvs,
                       model.decoder.seg_layers):
            module.requires_grad_(True)
        for name in FUSION_MODULES:
            getattr(model, name).requires_grad_(True)
    elif trainable == 'final_mask_projection':
        # 原最终分辨率mask通道投影；其余原网络保持冻结，192³与forward不变。
        model.project_to_decoder_channels[0].requires_grad_(True)
    model.train()
    if trainable == 'decoders':
        model.encoder.eval()
    elif trainable == 'final_mask_projection':
        model.eval()
        model.project_to_decoder_channels[0].train()
    return model.to(device=device, dtype=torch.float32)


def save_native_checkpoint(model, output_path, *, metadata):
    path = Path(output_path)
    with path.open('xb') as handle:
        torch.save(dict(network_weights=model.state_dict(), api_version=API_VERSION,
                        metadata=metadata), handle)
    return path


def load_prompt_embeddings(bank_path, prompts, *, device):
    normalized = [prompt.lower() for prompt in prompts]
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError('目标文字不能为空或重复')
    bank = load_embedding_bank(str(Path(bank_path).resolve(strict=True)))
    vectors = np.stack([bank[prompt] for prompt in normalized])
    if vectors.shape != (len(prompts), 2560) or not np.isfinite(vectors).all():
        raise ValueError('文字向量的维度或数值不符合v1.1模型')
    # 普通Tensor可以被线性层保存用于反向传播，避免传入inference tensor。
    return torch.tensor(vectors, dtype=torch.float32, device=device).unsqueeze(0)


def known_target_loss(logits, targets, known, valid_voxels):
    if logits.ndim != 5 or targets.shape != logits.shape:
        raise ValueError('logits和二值mask必须同为[B,N,D,H,W]')
    if known.dtype != torch.bool or known.shape != logits.shape[:2]:
        raise ValueError('逐目标known必须是[B,N]布尔Tensor')
    if valid_voxels.dtype != torch.bool or valid_voxels.shape != (logits.shape[0], 1, *logits.shape[2:]):
        raise ValueError('有效体素必须是[B,1,D,H,W]布尔Tensor')
    pairs = known.nonzero(as_tuple=False).tolist()
    if not pairs:
        raise ValueError('本batch没有已知监督目标')
    losses = []
    for batch, prompt in pairs:
        region = valid_voxels[batch, 0]
        prediction = logits[batch, prompt][region].float()
        truth = targets[batch, prompt][region].float()
        if not truth.numel():
            raise ValueError('已知目标没有有效体素')
        if not bool(torch.isfinite(prediction).all()) or not bool(((truth == 0) | (truth == 1)).all()):
            raise ValueError('已知区域的logits须有限、mask须为0/1')
        probability = prediction.sigmoid()
        dice = 1 - (2 * (probability * truth).sum() + 1e-5) / (
            probability.sum() + truth.sum() + 1e-5)
        losses.append(F.binary_cross_entropy_with_logits(prediction, truth) + dice)
    return torch.stack(losses).mean()


def native_forward_loss(model, image, text_embeddings, targets, known, valid_voxels):
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise RuntimeError('原生训练必须开启autograd')
    if image.ndim != 5 or image.shape[1] != 1 or tuple(image.shape[2:]) != PATCH_SIZE:
        raise ValueError('图像必须为[B,1,192,192,192]作者输入')
    if text_embeddings.shape != (image.shape[0], targets.shape[1], 2560):
        raise ValueError('文字向量必须是[B,N,2560]并对应mask顺序')
    if torch.is_inference(text_embeddings):
        raise ValueError('训练文字向量不能是inference tensor')
    logits = model(image, text_embeddings)
    if not logits.requires_grad:
        raise RuntimeError('原生forward未建立梯度图')
    return logits, known_target_loss(logits, targets, known, valid_voxels)
