# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 父子进程共用分割临时文件确切清单
import hashlib
from pathlib import Path


def segmentation_cleanup_plan(config):
    digest = hashlib.sha256(str(config.output_dir.resolve()).encode()).hexdigest()[:16]
    root = (config.temp_root / ("chd-seg-"+digest)).resolve()
    paths = {key: root/name for key, name in {"oriented": "oriented_input.nii", "restore": "restore_prediction.nii.gz",
        "coarse": "coarse_prediction.npy", "fine": "fine_prediction.npy", "candidate": "candidate_prediction.npy"}.items()}
    if root.exists():
        raise FileExistsError("本次分割工作目录已存在；禁止复用不明运行文件")
    return root, paths


def cleanup_segmentation_files(plan):
    root, paths = plan
    if not root.exists():
        return {"files_deleted": 0, "bytes_deleted": 0, "directory_absent": True}
    files = [p for p in paths.values() if p.exists()]
    if root.is_symlink() or any(p.is_symlink() or p.resolve().parent != root for p in files):
        raise ValueError("分割临时文件归属变化；拒绝清理")
    size = sum(p.stat().st_size for p in files)
    for path in files:
        path.unlink()
    if not any(root.iterdir()):
        root.rmdir()
    return {"files_deleted": len(files), "bytes_deleted": size, "directory_absent": not root.exists()}
