# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 进程退出后仅清理运行前登记的模型工作文件
from pathlib import Path


def observation_image_limit(max_tools, expert_tools=False):
    return 3*max_tools if expert_tools else 2*max_tools+1


def model_cleanup_plan(root, max_calls, max_tools, expert_tools=False):
    root = Path(root).resolve(strict=True)
    if any(root.iterdir()):
        raise ValueError("本批模型临时目录启动前必须为空")
    directories = [root / f"call-{i:04d}" for i in range(1, max_calls+1)]
    paths = [path for directory in directories for path in [directory / "action.schema.json", *[directory / f"view{i:03d}.png" for i in range(1, observation_image_limit(max_tools, expert_tools)+1)]]]
    return root, directories, paths


def cleanup_model_files(plan):
    root, directories, paths = plan
    existing = [path for path in paths if path.exists()]
    if root.is_symlink() or any(directory.is_symlink() for directory in directories) or any(path.is_symlink() or path.parent.is_symlink() or path.resolve().parent.parent != root for path in existing):
        raise ValueError("模型临时文件归属发生变化")
    total = sum(path.stat().st_size for path in existing)
    for path in existing:
        path.unlink()
    for directory in directories:
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    if root.is_dir() and not any(root.iterdir()):
        root.rmdir()
    return {"files_deleted": len(existing), "bytes_deleted": total, "directory_absent": not root.exists()}
