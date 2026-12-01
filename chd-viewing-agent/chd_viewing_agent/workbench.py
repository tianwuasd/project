# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 桌面配置与本机Slicer连接
import json
from pathlib import Path
import sys
import math
from typing import Literal
from urllib import parse, request

from pydantic import Field, model_validator

from .config_io import load_config_file, dumps_config
from .contracts import BackendConfig, Budget, Contract, RecordMetadata


class WorkbenchProfile(Contract):
    profile_version: Literal[1] = 1
    record: RecordMetadata = RecordMetadata(date="2026-11-29", model="GPT-6", identity="先心agent项目助手1", topic="可视化界面配置")
    name: str = "Codex登录 · 默认"
    assistant: Literal["codex", "openai_compat", "anthropic", "gemini", "cli_agent"] = "codex"
    codex_executable: str = "codex"
    codex_model: str = ""
    workspace: Path = Field(default_factory=Path.cwd)
    backend: BackendConfig = BackendConfig()
    budget: Budget = Budget()
    system_prompt: str = "请使用中文回答。依据已提供内容说明事实和不确定性。只生成回答，不执行命令、不读取文件、不调用工具。临床结论需要原图证据；无法评价时明确说明。"
    agent_config: Path | None = None
    segmentation_config_file: Path | None = None
    worker_python: str = sys.executable
    slicer_url: str = "http://127.0.0.1:2016"

    @model_validator(mode="after")
    def endpoint(self):
        slicer_endpoint(self.slicer_url)
        if not self.codex_executable.strip() or not self.worker_python.strip():
            raise ValueError("Codex和病例工具的程序路径不能为空")
        return self


def slicer_endpoint(url):
    parsed = parse.urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Slicer只接受本机HTTP地址")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise ValueError("Slicer地址仅包含本机主机和端口")
    return url.rstrip("/")


def read_profile(path):
    source = Path(path).resolve(strict=True)
    raw = load_config_file(source)
    if "profile_version" not in raw:
        from .contracts import read_config

        config = read_config(source)
        return WorkbenchProfile(name=source.stem, agent_config=source, backend=config.backend,
                                assistant="codex" if config.backend.backend_type == "deterministic" else config.backend.backend_type,
                                budget=config.budget)
    profile = WorkbenchProfile.model_validate(raw)
    paths = {"workspace": (source.parent / profile.workspace).resolve(strict=True)}
    if profile.agent_config is not None:
        paths["agent_config"] = (source.parent / profile.agent_config).resolve(strict=True)
    if profile.segmentation_config_file is not None:
        paths["segmentation_config_file"] = (source.parent / profile.segmentation_config_file).resolve(strict=True)
    return profile.model_copy(update=paths)


def write_profile(profile, path):
    destination = Path(path).resolve()
    destination.write_text(dumps_config(profile.model_dump(mode="json", exclude_none=True), destination.suffix), encoding="utf-8")


class SlicerConnection:
    def __init__(self, url):
        self.url = slicer_endpoint(url)
        self.opener = request.build_opener(request.ProxyHandler({}))

    def execute(self, code):
        from .backends import RejectRedirect

        opener = request.build_opener(request.ProxyHandler({}), RejectRedirect())
        req = request.Request(self.url + "/slicer/exec", data=code.encode("utf-8"),
                              headers={"Content-Type": "text/plain"}, method="POST")
        with opener.open(req, timeout=15) as response:
            result = json.loads(response.read(1024 * 1024 + 1))
        return result

    def status(self):
        return self.execute("import os\n__execResult = {'pid': os.getpid(), 'version': slicer.app.applicationVersion, 'volumes': [{'id': n.GetID(), 'name': n.GetName()} for n in slicer.util.getNodesByClass('vtkMRMLScalarVolumeNode')]} ")

    def load_case(self, case, additional_bytes, budget):
        import psutil
        from .contracts import require_ct_only

        require_ct_only(case)
        if case.geometry not in {"verified_nifti_ras", "imagechd_lps"}:
            raise ValueError("Slicer患者空间载入需要已核实的NIfTI RAS坐标；当前病例只能在体素工具中查看")
        if case.roi_vox is not None:
            raise ValueError("局部ROI病例请使用体素工具，Slicer载入操作需要明确的整例输入")
        if additional_bytes <= 0:
            raise ValueError("需要病例头计算的内存估计")
        scene = self.status()
        memory = psutil.virtual_memory()
        slicer_rss = psutil.Process(scene["pid"]).memory_info().rss
        if slicer_rss + additional_bytes > budget.ram_gb * 1024**3 or memory.available - additional_bytes < memory.total * (1 - budget.available_fraction):
            raise MemoryError(f"Slicer加载估计超过任务/100GiB上限或整机{1-budget.available_fraction:.0%}保留量")
        # 路径按JSON字面量传递，保留已有场景，不创建磁盘副本。
        correction = ""
        if case.geometry == "imagechd_lps":
            from .spatial import imagechd_ras_from_spacing, IMAGECHD_ORIENTATION_SOURCE

            corrected = imagechd_ras_from_spacing(case.local_spacing_mm).tolist()
            correction = ("import vtk\nsource = vtk.vtkMatrix4x4()\nvolume.GetIJKToRASMatrix(source)\n"
                "if any(abs(source.GetElement(r,c)-float(r==c))>1e-6 for r in range(3) for c in range(3)): raise ValueError('ImageCHD source header changed')\n"
                "corrected = " + repr(corrected) + "\nmatrix = vtk.vtkMatrix4x4()\n"
                "for r in range(4):\n for c in range(4): matrix.SetElement(r,c,corrected[r][c])\n"
                "volume.SetIJKToRASMatrix(matrix)\nvolume.SetAttribute('CHD.OrientationSource', " + repr(IMAGECHD_ORIENTATION_SOURCE) + ")\n")
        return self.execute(
            "volume = slicer.util.loadVolume(" + repr(str(case.image)) + ", {'name': 'CHD source'})\n"
            "if volume is None: raise RuntimeError('CT加载失败')\n"
            + correction +
            "slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)\n"
            "slicer.util.setSliceViewerLayers(background=volume, foreground=None, label=None)\n"
            "slicer.util.resetSliceViews()\n"
            "__execResult = {'volume_id': volume.GetID(), 'input_mode': 'ct_only'}"
        )

    def load_prediction(self, path, volume_id):
        source = Path(path).resolve(strict=True)
        if source.name != "fused_mask.nii.gz" or source.is_symlink():
            raise ValueError("Slicer仅载入本次双结果的fused_mask预测文件")
        return self.execute("import vtk\nvolume = slicer.mrmlScene.GetNodeByID(" + repr(volume_id) + ")\n"
            "if volume is None: raise ValueError('CT节点不存在')\n"
            "prediction = slicer.util.loadLabelVolume(" + repr(str(source)) + ", {'name': 'CHD model prediction'})\n"
            "if prediction is None or prediction.GetImageData().GetDimensions()!=volume.GetImageData().GetDimensions(): raise ValueError('预测与CT网格不一致')\n"
            "matrix = vtk.vtkMatrix4x4()\nvolume.GetIJKToRASMatrix(matrix)\nprediction.SetIJKToRASMatrix(matrix)\n"
            "prediction.SetAttribute('CHD.MaskSource','prediction')\nslicer.util.setSliceViewerLayers(background=volume,label=prediction,labelOpacity=0.3)\n"
            "__execResult = {'prediction_id': prediction.GetID(), 'mask_source': 'prediction'}")

    def jump_voxel(self, node_id, ijk, source_affine_ras, source_shape):
        import numpy as np

        if len(ijk) != 3 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in ijk):
            raise ValueError("定位需要三个体素坐标")
        if any(v < 0 or v >= source_shape[i] for i, v in enumerate(ijk)):
            raise ValueError("源图体素坐标越界")
        matrix = np.asarray(source_affine_ras, dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("源图患者空间矩阵无效")
        ras = (matrix @ [*ijk, 1])[:3].tolist()
        return self.execute(
            "node = slicer.mrmlScene.GetNodeByID(" + repr(node_id) + ")\n"
            "if node is None or not node.IsA('vtkMRMLScalarVolumeNode'): raise ValueError('未找到已加载体积')\n"
            "ijk = " + repr(list(ijk)) + "\n"
            "ras = " + repr(ras) + "\n"
            "slicer.util.setSliceViewerLayers(background=node)\n"
            "slicer.modules.markups.logic().JumpSlicesToLocation(*ras, True)\n"
            "__execResult = {'source_ijk': ijk, 'ras_mm': ras}"
        )
