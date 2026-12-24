# 2026-12-24 先心代码助手3。D2-42 视觉微调，依据原始权重核对两个编码末层。
import hashlib
import inspect
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import encoding_ct


DEFAULT_LAYOUT = dict(
    spatial="visual_transformer.enc_spatial_transformer.layers.3",
    temporal="visual_transformer.enc_temporal_transformer.layers.3",
    evidence="CT-CLIP_v2.pt metadata: two last layers each 16 entries/2638400 elements; projection [512,294912]",
)


def _source(module):
    path = Path(inspect.getsourcefile(type(module))).resolve()
    text = inspect.getsource(type(module))
    return dict(class_name=type(module).__module__ + "." + type(module).__qualname__,
                source_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                class_source_sha256=hashlib.sha256(text.encode()).hexdigest())


def inspect_layout(net):
    # 仅列真实实例中的容器和末层，不凭名称推断哪一层进入实际编码路径。
    visual = net.visual_transformer
    containers = []
    for name, module in visual.named_modules():
        if isinstance(module, (nn.ModuleList, nn.Sequential)) and len(module) == 4:
            containers.append(dict(container="visual_transformer." + name,
                                   last="visual_transformer." + name + ".3",
                                   source=_source(module[-1])))
    return dict(visual_source=_source(visual), candidates=containers,
                projection="to_visual_latent", projection_source=_source(net.to_visual_latent),
                expected_layout=dict(DEFAULT_LAYOUT), requires_explicit_layout=False)


def load_row(row):
    # 原读取器返回 inference tensor；在普通模式复制后才能作为需保存反向信息的输入。
    with torch.inference_mode(False):
        index, image = encoding_ct.load_image(row)
        image = image.clone()
    if image.is_inference() or image.requires_grad or image.dtype != torch.float32:
        raise ValueError("预处理须返回普通 FP32 无梯度张量")
    if tuple(image.shape) != (1, 1, 240, 480, 480) or not torch.isfinite(image).all():
        raise ValueError("预处理影像尺寸或数值异常")
    return index, image


def _last_layer(net, path):
    if not isinstance(path, str) or not path.startswith("visual_transformer."):
        raise ValueError("空间、时间末层须由真实视觉实例的完整路径指定")
    parent, separator, index = path.rpartition(".")
    if not separator or index != "3":
        raise ValueError("D2-42 须选择原四层编码容器的最后一层")
    container = net.get_submodule(parent)
    if not isinstance(container, (nn.ModuleList, nn.Sequential)) or len(container) != 4:
        raise ValueError("给定路径不属于实际四层模块容器")
    module = net.get_submodule(path)
    if module is not container[-1] or not list(module.parameters()):
        raise ValueError("末层模块身份或参数为空")
    return module


class Visual42(nn.Module):
    def __init__(self, net, *, layout, checkpoint_visual=True):
        super().__init__()
        if torch.is_inference_mode_enabled():
            raise RuntimeError("视觉微调模块不能在 inference_mode 内构造")
        if not isinstance(checkpoint_visual, bool):
            raise TypeError("checkpoint_visual 须为布尔值")
        if not isinstance(layout, dict) or set(layout) != {"spatial", "temporal", "evidence"}:
            raise ValueError("layout 必须显式含 spatial、temporal、evidence；先核真实源码及实例")
        if not isinstance(layout["evidence"], str) or not layout["evidence"].strip():
            raise ValueError("须记录实际空间/时间编码调用路径的核验依据")
        if layout["spatial"] == layout["temporal"]:
            raise ValueError("空间和时间末层必须不同")
        if any(layout[key] != DEFAULT_LAYOUT[key] for key in ("spatial", "temporal")):
            raise ValueError("模块路径与已核 CT-CLIP_v2 权重不符")
        self.net = net.requires_grad_(False)
        scopes = {key: _last_layer(net, layout[key]) for key in ("spatial", "temporal")}
        scopes["projection"] = net.to_visual_latent
        if tuple(scopes["projection"].weight.shape) != (512, 294912):
            raise ValueError("原视觉投影形状与已核权重不符")
        state = net.state_dict()
        for key in ("spatial", "temporal"):
            rows = [value for name, value in state.items() if name.startswith(layout[key] + ".")]
            if len(rows) != 16 or sum(value.numel() for value in rows) != 2638400:
                raise ValueError("编码末层结构与已核权重不符")
        if not list(scopes["projection"].parameters()):
            raise ValueError("实际视觉投影参数为空")
        ids = [set(map(id, module.parameters())) for module in scopes.values()]
        if any(a & b for i, a in enumerate(ids) for b in ids[i + 1:]):
            raise ValueError("三个解冻范围存在参数重叠")
        self.paths = dict(spatial=layout["spatial"], temporal=layout["temporal"], projection="to_visual_latent")
        for module in scopes.values():
            module.requires_grad_(True)
        self.unused = set()
        for scope in ("spatial", "temporal"):
            key = self.paths[scope] + ".1.context_norm"
            norm = net.get_submodule(key)
            norm.requires_grad_(False)
            norm.register_forward_pre_hook(self._unexpected_context)
            self.unused.update(key + "." + name for name, _ in norm.named_parameters())
        self.vq_flow = {}
        net.visual_transformer.vq.register_forward_hook(self._vq_bridge)
        self.layout = dict(layout)
        self.checkpoint_visual = checkpoint_visual
        self._initial_versions = {name: p._version for name, p in self.net.named_parameters() if p.requires_grad}
        self._verified = False
        self.train(False)

    def train(self, mode=True):
        if not isinstance(mode, bool):
            raise TypeError("训练状态须为布尔值")
        super().train(False)
        self.training = mode
        for path in self.paths.values():
            self.net.get_submodule(path).train(mode)
        return self

    @staticmethod
    def _unexpected_context(module, inputs):
        raise RuntimeError("实际调用了外部上下文归一化，须复核解冻范围")

    def _vq_bridge(self, module, inputs, output):
        if not self.training:
            return
        x, q = inputs[0], output[0]
        if module.training or not x.requires_grad or x.shape != q.shape or x.dtype != q.dtype:
            raise RuntimeError("量化入口梯度、形状、精度或冻结状态异常")
        flow = dict(input_grad=x.requires_grad, output_grad=q.requires_grad, ste=not q.requires_grad)
        if self.vq_flow and self.vq_flow != flow:
            raise RuntimeError("量化梯度状态变化")
        if not self.vq_flow:
            self.vq_flow = flow
            print("VQ gradient path", flow, flush=True)
        if not q.requires_grad:
            # 冻结离散码本，前向严格保留码字，反向只向量化前的编码传梯度。
            bridged = q + (x - x.detach())
            if not torch.equal(bridged, q):
                raise RuntimeError("直通估计改变码字")
            return (bridged, *output[1:])

    def _tokens(self, image):
        return self.net.visual_transformer(image, return_encoded_tokens=True)

    def _check_input(self, image):
        if not isinstance(image, torch.Tensor) or image.is_inference():
            raise ValueError("输入须为普通张量；原读取器输出请通过 load_row 转换")
        if image.ndim != 5 or not len(image) or tuple(image.shape[1:]) != (1, 240, 480, 480):
            raise ValueError("视觉输入须为 B×1×240×480×480")
        p = next(self.net.to_visual_latent.parameters())
        if image.dtype != torch.float32 or p.dtype != torch.float32 or image.device != p.device:
            raise ValueError("视觉输入和原权重须同设备且为 FP32")
        if not torch.isfinite(image).all():
            raise ValueError("视觉输入存在非有限值")

    def forward(self, image):
        self._check_input(image)
        if self.training and (not torch.is_grad_enabled() or torch.is_inference_mode_enabled()):
            raise RuntimeError("训练视觉编码需要启用普通 autograd")
        if self.training and not self._verified:
            raise RuntimeError("训练前须用真实输入通过 verify_frozen 编码核验")
        with torch.autocast(device_type=image.device.type, enabled=False):
            tokens = checkpoint(self._tokens, image, use_reentrant=False, preserve_rng_state=True) \
                if self.training and self.checkpoint_visual else self._tokens(image)
            z = self.net.to_visual_latent(tokens.mean(1).flatten(1))
            vector = F.normalize(z, dim=-1)
        if vector.shape != (len(image), 512) or not torch.isfinite(vector).all() or (vector.norm(dim=-1) < .99).any():
            raise ValueError("视觉向量形状、数值或范数异常")
        return vector

    def trainable_parameters(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def manifest(self):
        by_scope = {}
        for scope, path in self.paths.items():
            module = self.net.get_submodule(path)
            names = [name for name, p in self.net.named_parameters() if p.requires_grad
                     and (name == path or name.startswith(path + "."))]
            by_scope[scope] = dict(path=path, parameter_names=names,
                                   elements=sum(p.numel() for p in module.parameters()), source=_source(module))
        return dict(layout=self.layout, scopes=by_scope, checkpoint_visual=self.checkpoint_visual,
                    input_shape=[1, 240, 480, 480], output_dimensions=512,
                    precision="fp32_autocast_disabled", frozen_verified=self._verified,
                    allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                    cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))

    def gradient_report(self):
        if not self.vq_flow:
            raise RuntimeError("训练未经过量化检查")
        report = {}
        for scope, path in self.paths.items():
            rows, missing = [], []
            for name, p in self.net.named_parameters():
                if name.startswith(path + "."):
                    if name in self.unused:
                        continue
                    if not p.requires_grad or p.grad is None:
                        missing.append(name)
                    else:
                        grad = p.grad.detach()
                        if not torch.isfinite(grad).all():
                            raise FloatingPointError(f"{name} 梯度非有限")
                        norm = float(torch.linalg.vector_norm(grad, dtype=torch.float64))
                        if not math.isfinite(norm):
                            raise FloatingPointError(f"{name} 梯度范数非有限")
                        rows.append(dict(name=name, elements=grad.numel(), norm=norm))
            if missing or not rows or not any(row["norm"] > 0 for row in rows):
                raise RuntimeError(f"{scope} 梯度缺失或整组为零：{missing}")
            report[scope] = dict(parameters=rows, all_finite=True, nonzero_tensors=sum(r["norm"] > 0 for r in rows))
        if any(p.grad is not None for p in self.net.parameters() if not p.requires_grad):
            raise RuntimeError("冻结参数出现梯度")
        return report

    def verify_frozen(self, image, expected=None, *, atol=0., rtol=0.):
        if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
            raise ValueError("数值容差须非负")
        if any(p._version != self._initial_versions[name] for name, p in self.net.named_parameters() if p.requires_grad):
            raise RuntimeError("原始编码核验必须在任何参数更新之前完成")
        self._check_input(image)
        previous = self.training
        self.eval()
        # 正常结束后恢复调用者状态；失败直接保留 eval 并拒绝训练。
        self._verified = False
        with torch.no_grad(), torch.autocast(device_type=image.device.type, enabled=False):
            tokens = self.net.visual_transformer(image, return_encoded_tokens=True)
            reference = F.normalize(self.net.to_visual_latent(tokens.mean(1).flatten(1)), dim=-1)
            del tokens
            actual = self(image)
        diff = float((actual - reference).abs().max())
        equal = torch.equal(actual, reference)
        if not torch.allclose(actual, reference, atol=atol, rtol=rtol):
            raise ValueError(f"冻结编码与原流程不一致，最大绝对差 {diff}")
        result = dict(reference="encoding_ct.encode_worker_visual_path", max_abs_diff=diff,
                      bitwise_equal=equal, atol=float(atol), rtol=float(rtol))
        if expected is not None:
            expected = torch.as_tensor(expected).detach().to(device=actual.device, dtype=actual.dtype)
            if expected.shape == (512,) and len(actual) == 1:
                expected = expected[None]
            if expected.shape != actual.shape or not torch.isfinite(expected).all():
                raise ValueError("已有冻结缓存形状或数值异常")
            if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                raise ValueError("冻结编码与已有缓存不一致")
            result["cache_max_abs_diff"] = float((actual - expected).abs().max())
            result["cache_bitwise_equal"] = torch.equal(actual, expected)
        self._verified = True
        self.train(previous)
        return result


def build(weights, bert, device, *, layout=None, checkpoint_visual=True):
    net, _ = encoding_ct.backbone(Path(weights), Path(bert), device)
    return Visual42(net, layout=dict(DEFAULT_LAYOUT) if layout is None else layout,
                    checkpoint_visual=checkpoint_visual)
