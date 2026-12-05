import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

from hc06.native import PATCH_SIZE, known_target_loss
from hc06.geometry_contract import STRICT_AFFINE, validate_geometry_contract
from hc06.imagechd_contract import AUTHOR_LPS_HU
from voxtell.inference.predictor import VoxTellPredictor

# 2026-12-02；模型未提供；先心代码助手5；原生权重沿作者滑窗和空间还原写出。
# 2026-12-04；模型未提供；先心代码助手5；记录实际二值文件、张量轴和作者推断精度策略。
# 2026-12-05；模型未提供；先心代码助手5；ImageCHD同源读取和逆回原数组，预测不读取GT。
class NativeVolumePredictor(VoxTellPredictor):
    def __init__(self, model, *, device, tile_step_size):
        if not 0 < tile_step_size <= 1:
            raise ValueError('tile_step_size须在(0,1]')
        self.network = model.eval()
        self.device = torch.device(device)
        self.patch_size = list(PATCH_SIZE)
        self.tile_step_size = tile_step_size
        self.perform_everything_on_device = False
        self.normalization = ZScoreNormalization(intensityproperties={})


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def validate_native_batch(model, *, image, text_embeddings, targets, known, valid_voxels):
    if model.training:
        raise ValueError('验证前必须显式model.eval()')
    logits = model(image, text_embeddings)
    return logits, known_target_loss(logits, targets, known, valid_voxels)


def predict_native_nifti(model, *, image_path, text_embeddings, output_paths,
                         device, tile_step_size=0.5, progress_callback=None,
                         geometry_policy=STRICT_AFFINE, dataset=None, spacing_xyz=None,
                         spacing_source=None, source_contract=None):
    validate_geometry_contract(geometry_policy=geometry_policy, dataset=dataset,
                               spacing_xyz=spacing_xyz, spacing_source=spacing_source, source_contract=source_contract)
    paths = [Path(path) for path in output_paths]
    if len(paths) != text_embeddings.shape[1] or len(set(path.resolve() for path in paths)) != len(paths):
        raise ValueError('输出路径须与目标一一对应且互不重复')
    if any(path.exists() or not path.parent.is_dir() for path in paths):
        raise FileExistsError('输出不可覆盖已有文件，父目录须经许可创建')
    reader = NibabelIOWithReorient()
    if geometry_policy == AUTHOR_LPS_HU:
        from hc06.imagechd_reader import ImageCHDAuthorReader
        reader = ImageCHDAuthorReader(spacing_xyz=spacing_xyz, spacing_source=spacing_source,
                                     source_contract=source_contract)
    data, props = reader.read_images([str(image_path)])
    predictor = NativeVolumePredictor(model, device=device, tile_step_size=tile_step_size)
    sliding_windows = dict(completed=0, total=None)

    def progress(done, total):
        sliding_windows.update(completed=done, total=total)
        if progress_callback is not None:
            return progress_callback(done, total)

    masks = predictor.predict_single_image(data, text_embeddings=text_embeddings,
                                            progress_callback=progress)
    if sliding_windows['total'] is None or sliding_windows['completed'] != sliding_windows['total']:
        raise RuntimeError('作者整例滑窗未报告全部窗口完成')
    if masks.shape != (text_embeddings.shape[1], *data.shape[1:]):
        raise RuntimeError('作者预测未恢复为原读取器的目标数量与空间shape')
    original = nib.load(image_path)
    files = []
    for index, path in enumerate(paths):
        reader.write_seg(masks[index], str(path), props)
        restored = nib.load(path)
        if restored.shape != original.shape or not np.allclose(restored.affine, original.affine, atol=1e-6, rtol=0):
            raise RuntimeError('作者写出结果未还原为输入CT网格')
        values, counts = np.unique(np.asanyarray(restored.dataobj), return_counts=True)
        if not set(values.tolist()) <= {0, 1}:
            raise RuntimeError('实际写出的分割文件含非二值体素')
        files.append(dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size,
                          shape=restored.shape, affine=restored.affine.tolist(),
                          binary_values=values.tolist(), foreground_voxels=int(counts[values == 1].sum())))
    return dict(format='NIfTI', masks=files, input_sha256=file_sha256(image_path),
                input_shape=original.shape, input_affine=original.affine.tolist(),
                tensor_shape=tuple(masks.shape), reader=type(reader).__name__,
                tensor_axes='N,reverse-of-RAS-spatial-order',
                coverage='author_nonzero_crop_restored_to_full_input_ct_grid',
                sliding_windows=sliding_windows,
                inference_policy=dict(
                    geometry_policy=geometry_policy, source_geometry=props.get('imagechd_author'),
                    device=str(predictor.device), parameter_dtype=str(next(model.parameters()).dtype),
                    autocast_dtype=(str(torch.get_autocast_dtype('cuda'))
                                    if predictor.device.type == 'cuda' else None),
                    accumulation_dtype='torch.float16', accumulation_device='cpu',
                    patch_size=PATCH_SIZE, tile_step_size=tile_step_size, resampling=False),
                output_kind='one binary mask per prompt; no multiclass merging')
