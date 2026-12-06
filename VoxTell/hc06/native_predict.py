import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import psutil
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

from hc06.native import PATCH_SIZE, known_target_loss
from hc06.geometry_contract import STRICT_AFFINE, validate_geometry_contract
from hc06.imagechd_contract import AUTHOR_LPS_HU
from voxtell.inference.predictor import VoxTellPredictor, pad_nd_image, empty_cache

# 2026-12-02；模型未提供；先心代码助手5；原生权重沿作者滑窗和空间还原写出。
# 2026-12-04；模型未提供；先心代码助手5；记录实际二值文件、张量轴和作者推断精度策略。
# 2026-12-05；模型未提供；先心代码助手5；ImageCHD同源读取和逆回原数组，预测不读取GT。
# 2026-12-06；模型未提供；先心代码助手5；一次联合query/输入摘要，显式累加与网络精度政策。
class NativeVolumePredictor(VoxTellPredictor):
    def __init__(self, model, *, device, tile_step_size, query_count, accumulation_policy,
                 gpu_accumulation_limit_bytes, vram_budget_bytes, forward_headroom_bytes, inference_precision):
        if not 0 < tile_step_size <= 1:
            raise ValueError('tile_step_size须在(0,1]')
        self.network = model.eval()
        self.device = torch.device(device)
        self.patch_size = list(PATCH_SIZE)
        self.tile_step_size = tile_step_size
        self.perform_everything_on_device = False
        self.normalization = ZScoreNormalization(intensityproperties={})
        if accumulation_policy not in ('auto', 'cpu', 'cuda'):
            raise ValueError('accumulation_policy必须为auto/cpu/cuda')
        if inference_precision not in ('author', 'fp32', 'bf16'):
            raise ValueError('inference_precision必须为author/fp32/bf16')
        if self.device.type != 'cuda' and (accumulation_policy == 'cuda' or inference_precision == 'bf16'):
            raise ValueError('CPU不支持CUDA累加或BF16推断')
        if self.device.type == 'cuda' and inference_precision == 'bf16':
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError('当前CUDA设备不支持所声明BF16推断')
        for value in (gpu_accumulation_limit_bytes, forward_headroom_bytes):
            if type(value) is not int or value < 0:
                raise ValueError('显存累加上限和前向预留必须为非负整数')
        if vram_budget_bytes is not None and (type(vram_budget_bytes) is not int or vram_budget_bytes <= 0):
            raise ValueError('显式获准VRAM必须为正整数字节')
        self.query_count = query_count
        self.accumulation_policy = accumulation_policy
        self.gpu_accumulation_limit_bytes = min(gpu_accumulation_limit_bytes, 12 * 2**30)
        self.vram_budget_bytes = vram_budget_bytes
        self.forward_headroom_bytes = forward_headroom_bytes
        self.inference_precision = inference_precision

    def preprocess(self, data):
        data, bbox, original_shape = super().preprocess(data)
        padded_shape = tuple(max(actual, patch) for actual, patch in zip(data.shape[1:], PATCH_SIZE))
        planned = int(np.prod(padded_shape)) * (4 + 2 * self.query_count + 2)
        admission = dict(policy=self.accumulation_policy, padded_shape=padded_shape,
            accumulation_bytes=planned, bytes_per_voxel=4 + 2 * self.query_count + 2,
            limit_bytes=self.gpu_accumulation_limit_bytes, granted_vram_bytes=self.vram_budget_bytes,
            forward_headroom_bytes=self.forward_headroom_bytes, actual_free_bytes=None,
            allocator_reusable_bytes=None, allocated_bytes=None, eligible=False)
        if self.device.type == 'cuda' and self.accumulation_policy != 'cpu':
            free, _ = torch.cuda.mem_get_info(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            reusable = torch.cuda.memory_reserved(self.device) - allocated
            need = planned + self.forward_headroom_bytes
            admission.update(actual_free_bytes=free, allocator_reusable_bytes=reusable, allocated_bytes=allocated,
                eligible=(self.vram_budget_bytes is not None and planned <= self.gpu_accumulation_limit_bytes
                          and need <= free + reusable and allocated + need <= self.vram_budget_bytes))
        if self.accumulation_policy == 'cuda' and not admission['eligible']:
            raise MemoryError(f'显式CUDA累加未通过授予显存/实时工作集准入：{admission}')
        self.perform_everything_on_device = self.accumulation_policy != 'cpu' and admission['eligible']
        self.accumulation_admission = admission
        return data, bbox, original_shape

    @torch.inference_mode()
    def predict_sliding_window_return_logits(self, input_image, text_embeddings, progress_callback=None):
        if self.inference_precision == 'author':
            return super().predict_sliding_window_return_logits(input_image, text_embeddings, progress_callback)
        self.network = self.network.to(self.device)
        empty_cache(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.inference_precision == 'bf16'):
            data, reverse = pad_nd_image(input_image, self.patch_size, 'constant', {'value': 0}, True, None)
            slicers = self._internal_get_sliding_window_slicers(data.shape[1:])
            logits = self._internal_predict_sliding_window_return_logits(
                data, text_embeddings, slicers, self.perform_everything_on_device, progress_callback)
            logits = logits[(slice(None), *reverse[1:])]
        return logits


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
                         spacing_source=None, source_contract=None, expected_input_sha256=None,
                         accumulation_policy='auto', gpu_accumulation_limit_bytes=12 * 2**30,
                         vram_budget_bytes=None, forward_headroom_bytes=4 * 2**30, inference_precision='author'):
    validate_geometry_contract(geometry_policy=geometry_policy, dataset=dataset,
                               spacing_xyz=spacing_xyz, spacing_source=spacing_source, source_contract=source_contract)
    paths = [Path(path) for path in output_paths]
    if not paths or text_embeddings.ndim != 3 or text_embeddings.shape[0] != 1 or text_embeddings.shape[2] != 2560:
        raise ValueError('整例推断需要非空输出及[1,N,2560]文字向量')
    if len(paths) != text_embeddings.shape[1] or len(set(path.resolve() for path in paths)) != len(paths):
        raise ValueError('输出路径须与目标一一对应且互不重复')
    if any(path.exists() or not path.parent.is_dir() for path in paths):
        raise FileExistsError('输出不可覆盖已有文件，父目录须经许可创建')
    source_stamp = (Path(image_path).stat().st_size, Path(image_path).stat().st_mtime_ns)
    input_sha256 = file_sha256(image_path)
    if expected_input_sha256 is not None and input_sha256 != expected_input_sha256:
        raise ValueError('实际原CT摘要与冻结输入不一致')
    reader = NibabelIOWithReorient()
    if geometry_policy == AUTHOR_LPS_HU:
        from hc06.imagechd_reader import ImageCHDAuthorReader
        reader = ImageCHDAuthorReader(spacing_xyz=spacing_xyz, spacing_source=spacing_source,
                                     source_contract=source_contract)
    data, props = reader.read_images([str(image_path)])
    predictor = NativeVolumePredictor(model, device=device, tile_step_size=tile_step_size,
        query_count=text_embeddings.shape[1], accumulation_policy=accumulation_policy,
        gpu_accumulation_limit_bytes=gpu_accumulation_limit_bytes, vram_budget_bytes=vram_budget_bytes,
        forward_headroom_bytes=forward_headroom_bytes, inference_precision=inference_precision)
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
    workers = min(len(paths), max(1, torch.get_num_threads()))
    memory = psutil.virtual_memory()
    if memory.available - workers * (int(np.prod(original.shape)) * 4 + 16 * 2**20) < memory.total * .05:
        raise MemoryError('并行输出预计工作区会侵占整机5%主存保留量')

    def write_output(index):
        path = paths[index]
        reader.write_seg(masks[index], str(path), props)
        restored = nib.load(path)
        if restored.shape != original.shape or not np.allclose(restored.affine, original.affine, atol=1e-6, rtol=0):
            raise RuntimeError('作者写出结果未还原为输入CT网格')
        values, counts = np.unique(np.asanyarray(restored.dataobj), return_counts=True)
        if not set(values.tolist()) <= {0, 1}:
            raise RuntimeError('实际写出的分割文件含非二值体素')
        return dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size,
                          shape=restored.shape, affine=restored.affine.tolist(),
                          binary_values=values.tolist(), foreground_voxels=int(counts[values == 1].sum()))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(write_output, range(len(paths))))
    if source_stamp != (Path(image_path).stat().st_size, Path(image_path).stat().st_mtime_ns):
        raise ValueError('预测期间原CT文件发生变化')
    return dict(format='NIfTI', masks=files, input_sha256=input_sha256,
                input_shape=original.shape, input_affine=original.affine.tolist(),
                tensor_shape=tuple(masks.shape), reader=type(reader).__name__,
                tensor_axes='N,reverse-of-RAS-spatial-order',
                coverage='author_nonzero_crop_restored_to_full_input_ct_grid',
                sliding_windows=sliding_windows,
                inference_policy=dict(
                    geometry_policy=geometry_policy, source_geometry=props.get('imagechd_author'),
                    query_execution=('joint-multi-query-single-pass' if len(paths) > 1 else 'single-query-single-pass'),
                    inference_precision=inference_precision, accumulation_admission=predictor.accumulation_admission,
                    output_threads=workers, input_sha256_passes=1,
                    execution_flags=dict(cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark),
                    device=str(predictor.device), parameter_dtype=str(next(model.parameters()).dtype),
                    autocast_dtype=(('torch.bfloat16' if inference_precision == 'bf16' else
                                     str(torch.get_autocast_dtype('cuda')))
                                    if predictor.device.type == 'cuda' and inference_precision != 'fp32' else None),
                    accumulation_dtype='torch.float16',
                    accumulation_device=(str(predictor.device) if predictor.perform_everything_on_device else 'cpu'),
                    patch_size=PATCH_SIZE, tile_step_size=tile_step_size, resampling=False),
                output_kind='one binary mask per prompt; no multiclass merging')
