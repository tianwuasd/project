# 2026-11-30 | GPT-6 / 先心agent项目助手1 | VoxTell原生3D预测及毫米扩框
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

from .common import worker_main, check_resources, load_ct
from ..contracts import DATASET_LABELS


def expanded_boxes(mask, spacing, pad_mm):
    objects = ndimage.find_objects(mask.astype(np.uint8), max_label=1)
    if not objects or objects[0] is None:
        return {"bbox_3d_vox": None, "expanded_bbox_3d_vox": None, "slice_boxes_2d": []}
    box = objects[0]
    pads = np.ceil(pad_mm/np.asarray(spacing)).astype(int)
    expanded = [[max(0, s.start-int(pads[i])), min(mask.shape[i], s.stop+int(pads[i]))] for i, s in enumerate(box)]
    slices = []
    for z in range(*expanded[2]):
        slices.append({"slice_idx": z, "box_xyxy": [expanded[0][0], expanded[1][0], expanded[0][1], expanded[1][1]]})
    return {"bbox_3d_vox": [[s.start, s.stop] for s in box], "expanded_bbox_3d_vox": expanded, "slice_boxes_2d": slices}


def run(request, started):
    settings = request["config"].voxtell
    sys.path.insert(0, str(settings.source_root))
    import torch
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from voxtell.inference.predictor import VoxTellPredictor
    from voxtell.utils.embedding_bank import load_embedding_bank

    check_resources(request, started)
    if not torch.cuda.is_available():
        raise RuntimeError("VoxTell需要已批准的CUDA设备")
    torch.cuda.reset_peak_memory_stats()
    names = request["structures"]
    prompts = [request["config"].dataset_prompt_profiles[request["case"].dataset][name] for name in names]
    bank = load_embedding_bank(str(settings.embedding_bank))
    if any(prompt.lower() not in bank for prompt in prompts):
        raise ValueError("提示词不在本地embedding bank中；禁止隐式下载或加载额外文本模型")
    image, ct = load_ct(request)
    corrected = nib.Nifti1Image(ct, np.asarray(request["matrix"]))
    corrected.header.set_xyzt_units("mm")
    normalized_path = request["paths"]["oriented"]
    nib.save(corrected, normalized_path)
    del corrected, ct
    reader = NibabelIOWithReorient()
    data, props = reader.read_images([normalized_path])
    predictor = VoxTellPredictor(model_dir=str(settings.weights_dir), device=torch.device("cuda:0"),
        embedding_bank=bank, use_precomputed_embeddings=False)
    predictor.perform_everything_on_device = False
    embeddings = predictor.embed_text_prompts(prompts)
    if predictor.text_backbone is not None:
        raise RuntimeError("本批禁止额外文本骨干加载")
    masks = predictor.predict_single_image(data, text_embeddings=embeddings,
        progress_callback=lambda done, total: bool(check_resources(request, started)))
    if masks.shape[0] != len(names) or masks.shape[1:] != data.shape[1:]:
        raise ValueError("VoxTell返回网格不匹配")
    native_shape = tuple(image.shape) if request["case"].roi_vox is None else tuple(b-a for a, b in request["case"].roi_vox)
    class_order = list(DATASET_LABELS[request["case"].dataset][1:])
    previous = Path(request["paths"]["coarse"]).exists()
    output = np.lib.format.open_memmap(request["paths"]["coarse"], mode="r+" if previous else "w+", dtype=np.bool_, shape=(len(class_order), *native_shape))
    if output.shape != (len(class_order), *native_shape):
        raise ValueError("既有粗分割网格或类别不一致")
    if not previous:
        output[:] = False
    boxes = {}
    for index, name in enumerate(names):
        check_resources(request, started)
        reader.write_seg(masks[index].astype(np.uint8), request["paths"]["restore"], props)
        restored = nib.load(request["paths"]["restore"])
        if restored.shape != native_shape or not np.allclose(restored.affine, request["matrix"]):
            raise ValueError("VoxTell源网格恢复不一致")
        native = np.asarray(restored.dataobj, dtype=bool)
        output[class_order.index(name)] = native
        boxes[name] = {**expanded_boxes(native, request["spacing"], settings.pad_mm), "voxel_count": int(native.sum())}
    output.flush()
    torch.cuda.synchronize()
    return {"structures": names, "boxes": boxes, "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(), "text_backbone_loaded": False,
        "checkpoint": {"bytes": (settings.weights_dir/"fold_0/checkpoint_final.pth").stat().st_size,
            "mtime_ns": (settings.weights_dir/"fold_0/checkpoint_final.pth").stat().st_mtime_ns}}


if __name__ == "__main__":
    worker_main(run)
