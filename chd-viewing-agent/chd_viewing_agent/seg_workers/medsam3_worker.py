# 2026-11-30 | GPT-6 / 先心agent项目助手1 | MedSAM3文本、框与真实交互点提示的冻结推理
from contextlib import nullcontext
from pathlib import Path
from types import MethodType
import sys

import nibabel as nib
import numpy as np
from PIL import Image

from .common import worker_main, check_resources
from ..contracts import DATASET_LABELS


def load_model(settings, interactive):
    import torch
    import yaml
    from accelerate import init_empty_weights

    sys.path.insert(0, str(settings.adapter_root))
    from chd_segmentation.models.medsam3.weights import import_official, lora_source
    from chd_segmentation.models.medsam3.adapter import lora_sdpa

    raw_config = {"official_root": str(settings.official_root)}
    _, lora, builder = import_official(raw_config)
    with init_empty_weights(include_buffers=False):
        model = builder.build_sam3_image_model(device="cpu", checkpoint_path=None, load_from_HF=False,
            bpe_path=str(settings.bpe_path), eval_mode=True, compile=False, enable_inst_interactivity=interactive)
    state = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)
    state = state["model"] if "model" in state else state
    translated = {key.removeprefix("detector."): value for key, value in state.items() if key.startswith("detector.")}
    if interactive:
        translated.update({key.replace("tracker.", "inst_interactive_predictor.model.", 1): value for key, value in state.items() if key.startswith("tracker.")})
    expected = set(model.state_dict())
    unknown = set(translated)-expected
    if any(not key.startswith("backbone.vision_backbone.sam2_convs.") for key in unknown) or expected-set(translated):
        raise ValueError("MedSAM3基座与交互模型权重不完整或不匹配")
    model.load_state_dict({k: v for k, v in translated.items() if k in expected}, strict=True, assign=True)
    del state, translated
    if settings.lora_weights is not None:
        config = yaml.safe_load(settings.official_config.read_text(encoding="utf-8"))["lora"]
        interactive_model = model.inst_interactive_predictor
        model.inst_interactive_predictor = None
        model = lora.apply_lora_to_model(model, lora.LoRAConfig(**{**config, "dropout": 0.}))
        for module in model.modules():
            if isinstance(module, lora.MultiheadAttentionLoRA):
                module.forward = MethodType(lora_sdpa, module)
        source, nested = lora_source(settings.lora_weights)
        weights = torch.load(source, map_location="cpu", weights_only=True)
        weights = weights["lora"] if nested else weights
        expected_lora = {key for key in model.state_dict() if key.endswith((".lora_A", ".lora_B"))}
        if set(weights) != expected_lora:
            raise ValueError("MedSAM3 LoRA键不匹配")
        model.load_state_dict(weights, strict=False)
        model.inst_interactive_predictor = interactive_model
    model.requires_grad_(False)
    return model.to("cuda").eval()


def checked_box(box, shape):
    x0, y0, x1, y1 = [float(v) for v in box]
    if not (0 <= x0 < x1 <= shape[0] and 0 <= y0 < y1 <= shape[1]):
        raise ValueError("MedSAM3提示框超出源切片范围")
    return [(x0+x1)/2/shape[0], (y0+y1)/2/shape[1], (x1-x0)/shape[0], (y1-y0)/shape[1]]


def grouped_tasks(tasks):
    groups = {}
    for index, task in enumerate(tasks):
        groups.setdefault(task["slice_idx"], []).append((index, task))
    return [(z, groups[z]) for z in sorted(groups)]


def run(request, started):
    import torch

    settings = request["config"].medsam3
    check_resources(request, started)
    if not torch.cuda.is_available():
        raise RuntimeError("MedSAM3需要已批准的CUDA设备")
    torch.cuda.reset_peak_memory_stats()
    revisions = request.get("revisions", [])
    interactive = any(row.get("pos_points") or row.get("neg_points") for row in revisions)
    model = load_model(settings, interactive)
    from sam3.model.sam3_image_processor import Sam3Processor

    processor = Sam3Processor(model, device="cuda", confidence_threshold=settings.detection_threshold)
    image = nib.load(request["paths"]["oriented"], keep_file_open=True)
    if len(image.shape) != 3 or not np.allclose(image.affine, request["matrix"]):
        raise ValueError("方向修正输入的源网格不匹配")
    shape = image.shape
    names = request["structures"]
    class_order = list(DATASET_LABELS[request["case"].dataset][1:])
    prompts = request["config"].dataset_prompt_profiles[request["case"].dataset]
    tasks = revisions or [{"structure": name, **row} for name in names for row in request["boxes"][name]["slice_boxes_2d"]]
    if revisions:
        output = np.lib.format.open_memmap(request["paths"]["candidate"], mode="w+", dtype=np.bool_, shape=(len(tasks), *shape[:2]))
    else:
        previous = Path(request["paths"]["fine"]).exists()
        output = np.lib.format.open_memmap(request["paths"]["fine"], mode="r+" if previous else "w+", dtype=np.bool_, shape=(len(class_order), *shape))
        if output.shape != (len(class_order), *shape):
            raise ValueError("既有精分割网格或类别不一致")
        if not previous:
            output[:] = False
    confidences, text_cache = [], {}
    low, high = request["window"]
    image_encodings = 0
    for z, group in grouped_tasks(tasks):
        check_resources(request, started)
        if not 0 <= z < shape[2]:
            raise ValueError("精修层号不在源输入范围")
        layer = np.asarray(image.dataobj[:, :, z], dtype=np.float32)
        if not np.isfinite(layer).all():
            raise ValueError("精修原图包含非有限强度")
        pixels = np.uint8(np.clip((layer.T-low)/(high-low), 0, 1)*255)
        precision = torch.autocast("cuda", dtype=torch.bfloat16) if settings.precision == "bf16" else nullcontext()
        with torch.inference_mode(), precision:
            base = processor.set_image(Image.fromarray(pixels).convert("RGB"))
            image_encodings += 1
            for i, task in group:
                check_resources(request, started)
                name = task["structure"]
                if name not in names:
                    raise ValueError("精修类别不在本批词表")
                original = request["boxes"][name]["expanded_bbox_3d_vox"]
                if original is None:
                    raise ValueError("精修结构没有可用的VoxTell框")
                box = task.get("box_xyxy", [original[0][0], original[1][0], original[0][1], original[1][1]])
                if box is None:
                    raise ValueError("精修提示框为空")
                if task.get("action") == "adjust_box":
                    padding = [task.get("delta_mm", 0.)/request["spacing"][axis] for axis in (0, 1)]
                    box = [max(0, box[0]-padding[0]), max(0, box[1]-padding[1]), min(shape[0], box[2]+padding[0]), min(shape[1], box[3]+padding[1])]
                text = task.get("text") or prompts[name]
                if text not in text_cache:
                    text_cache[text] = model.backbone.forward_text([text], device="cuda")
                state = {"original_height": base["original_height"], "original_width": base["original_width"],
                    "backbone_out": {**base["backbone_out"], **text_cache[text]}}
                state = processor.add_geometric_prompt(checked_box(box, shape), True, state)
                if not torch.isfinite(state["scores"]).all():
                    raise ValueError("MedSAM3置信度包含非有限值")
                masks = state["masks"].squeeze(1)
                prediction = masks.any(dim=0).cpu().numpy() if len(masks) else np.zeros(pixels.shape, dtype=bool)
                points = task.get("pos_points", []) + task.get("neg_points", [])
                if points:
                    if any(len(p) != 2 or not (0 <= p[0] < shape[0] and 0 <= p[1] < shape[1]) for p in points):
                        raise ValueError("交互提示点超出切片范围")
                    candidates, scores, _ = model.predict_inst(state, point_coords=np.asarray(points),
                        point_labels=np.asarray([1]*len(task.get("pos_points", []))+[0]*len(task.get("neg_points", []))),
                        box=np.asarray(box), multimask_output=False)
                    prediction = candidates[int(np.argmax(scores))].astype(bool)
                confidences.append({"structure": name, "slice_idx": z, "score": float(state["scores"].max().item()) if len(state["scores"]) else None})
                if revisions:
                    output[i] = prediction.T
                else:
                    output[class_order.index(name), :, :, z] = prediction.T
                del state
            del base
    output.flush()
    torch.cuda.synchronize()
    return {"structures": names, "slices_inferred": len(tasks), "unique_image_encodings": image_encodings,
        "unique_text_encodings": len(text_cache), "confidences": confidences,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "point_prompt_backend": "sam3_instance_interactivity" if interactive else None,
        "checkpoint": {"bytes": settings.checkpoint.stat().st_size, "mtime_ns": settings.checkpoint.stat().st_mtime_ns}, "training_updates": 0}


if __name__ == "__main__":
    worker_main(run)
