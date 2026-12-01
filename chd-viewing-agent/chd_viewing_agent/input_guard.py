# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 推理进程的文件读取约束
import os
from pathlib import Path
import sys

_policy = None
_installed = False
_generated = set()
_asset_roots = set()
DATA_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".xlsx", ".xls", ".nii", ".gz", ".nrrd", ".dcm",
    ".npy", ".npz", ".b2nd", ".pkl", ".pickle", ".h5", ".hdf5", ".mha", ".mhd", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".txt", ".md"}
SENSITIVE_PARTS = {"labels", "label", "masks", "mask", "ground_truth", "answers", "truth", "diagnoses", "memories", "memories_v2"}


def audit_open(event, values):
    if event != "open" or _policy is None or not isinstance(values[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(values[0])).resolve()
    name = path.name.lower()
    if path in _generated:
        return
    sensitive = bool({part.lower() for part in path.parts} & SENSITIVE_PARTS)
    if sensitive:
        raise PermissionError("推理进程禁止读取或写入label、疾病答案及其派生目录")
    if path.suffix.lower() in {".py", ".pyc", ".pyd", ".dll", ".so", ".exe"}:
        return
    sensitive = any(token in name for token in ("label", "mask", "ground_truth", "truth", "answer", "diagnos"))
    sensitive = sensitive or name == "imagechd_dataset_info.xlsx"
    if sensitive:
        raise PermissionError("推理进程禁止读取或写入label、疾病答案及其派生文件")
    if path.suffix.lower() not in DATA_SUFFIXES:
        return
    mode = values[1] if len(values) > 1 else None
    flags = values[2] if len(values) > 2 else 0
    writing = (isinstance(mode, str) and any(x in mode for x in ("w", "a", "x", "+"))) or bool(flags and flags & (os.O_WRONLY | os.O_RDWR))
    image, allowed, workspace, package_configs = _policy
    if path == image:
        if writing:
            raise PermissionError("原始CT仅允许读取")
        return
    if path in allowed or any(path.is_relative_to(root) for root in _asset_roots) or path.is_relative_to(package_configs) or workspace is not None and path.is_relative_to(workspace):
        return
    if not writing:
        raise PermissionError("推理数据读取不在当前CT及明确元数据/恢复文件白名单中")


def install_input_guard(case, workspace=None, checkpoint=None):
    global _policy, _installed
    image = case.image.resolve(strict=True)
    if _policy is not None and _policy[0] != image:
        raise PermissionError("一个推理进程只处理一个CT输入")
    allowed = set()
    if case.metadata.spacing_excel is not None:
        allowed.add(case.metadata.spacing_excel.resolve(strict=True))
    if checkpoint is not None:
        checkpoint = Path(checkpoint).resolve()
        allowed.update((checkpoint, checkpoint.with_suffix(checkpoint.suffix + ".pending")))
    workspace = None if workspace is None else Path(workspace).resolve(strict=True)
    _policy = (image, allowed, workspace, (Path(__file__).resolve().parent.parent / "configs").resolve())
    if not _installed:
        sys.addaudithook(audit_open)
        _installed = True


def ensure_input_guard(case):
    if _policy is None:
        install_input_guard(case)
    elif _policy[0] != case.image.resolve(strict=True):
        raise PermissionError("当前推理进程的CT读取白名单与病例不一致")


def register_generated_files(paths, existing=False):
    for value in paths:
        path = Path(value).resolve()
        if (path.exists() and path not in _generated and not existing) or path.is_symlink() or any(part.lower() in SENSITIVE_PARTS for part in path.parts):
            raise PermissionError("预测输出登记必须为不存在且位于独立非答案目录的确切路径")
        _generated.add(path)


def register_asset_roots(paths):
    for value in paths:
        path = Path(value).resolve(strict=True)
        if not path.is_dir() or any(part.lower() in SENSITIVE_PARTS for part in path.parts):
            raise PermissionError("模型依赖目录不能位于答案或人工标签目录")
        _asset_roots.add(path)
