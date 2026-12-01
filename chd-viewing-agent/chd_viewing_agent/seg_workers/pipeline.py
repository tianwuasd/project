# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 串行模型、运行归属及双结果交付
import json
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import nibabel as nib
import numpy as np
import psutil
from scipy import ndimage

from ..assistant import ProcessJob
from ..contracts import DATASET_LABELS
from ..input_guard import register_generated_files
from ..segmentation_config import preflight
from ..segmentation_cleanup import segmentation_cleanup_plan, cleanup_segmentation_files
from .fusion import fuse, overlap_scores
from .iterative_refiner import defects, revisions_for, revision_gate
from .quality_views import quality_view


def gpu_status(index):
    lines = subprocess.check_output(["nvidia-smi", f"--id={index}", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).strip().split(",")
    return {"total_mb": int(lines[0]), "free_mb": int(lines[1])}


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


class SegmentationPipeline:
    def __init__(self, vol, config, event=None):
        self.vol, self.config, self.event = vol, preflight(config), event
        if vol.case.roi_vox is not None:
            raise ValueError("双结果分割要求完整源CT，局部ROI不能冒充完整体积")
        if vol.spacing is None:
            raise ValueError("毫米扩框需要已确认来源的体素间距")
        if not vol.calibration["patient_orientation_verified"]:
            raise ValueError("VoxTell的RAS重定向需要明确的原生轴来源；未核实方向时可使用CT独立看片")
        self.names = list(DATASET_LABELS[vol.case.dataset][1:])
        self.started, self.active_job = time.monotonic(), None
        self.stages, self.boxes, self.iterations = [], {}, []
        self.box_evidence_ids = set()
        self.iteration = 0
        self.prediction_version = 0
        self.saved_version = None
        self.pending_structures = None
        self.quality_views = []
        self.output = self.config.output_dir.resolve()
        if self.output.exists():
            raise FileExistsError("双结果输出目录已存在；禁止覆盖已有运行")
        self.config.temp_root.mkdir(parents=True, exist_ok=True)
        self.cleanup_plan = segmentation_cleanup_plan(self.config)
        self.root, paths = self.cleanup_plan
        self.root.mkdir()
        self.paths = {key: str(path) for key, path in paths.items()}
        self.output.mkdir(parents=True)
        self.outputs = {name: self.output/name for name in ("fused_mask.nii.gz", "segmentation_summary.json", "diagnosis_report.json", "diagnosis_report.md")}
        if self.config.fusion.save_individual_masks:
            self.outputs.update({name: self.output/name for name in ("voxtell_prediction.nii.gz", "medsam3_prediction.nii.gz")})
        register_generated_files([*self.paths.values(), *self.outputs.values()])

    def progress(self, stage, **values):
        if self.event:
            self.event(stage, **values)

    def worker(self, module, **extra):
        settings = self.config.voxtell if module == "voxtell_worker" else self.config.medsam3
        if self.active_job is not None:
            raise RuntimeError("前一分割进程尚未退出")
        if module == "voxtell_worker" and sum(row["stage"] == module for row in self.stages) >= self.config.voxtell.max_calls:
            raise RuntimeError("VoxTell调用次数超过本批配置")
        if module == "medsam3_worker" and not extra.get("revisions") and sum(row["stage"] == module and row.get("operation") == "initial" for row in self.stages) >= self.config.medsam3.max_initial_calls:
            raise RuntimeError("MedSAM3初分次数超过本批配置")
        before = gpu_status(self.config.gpu_index)
        if before["free_mb"] < settings.min_free_vram_mb:
            raise MemoryError("显存未达到分割准入；本次未启动模型，请取消其他任务后重新提交")
        self.vol.resources.check(int(self.vol.ct.size)*(len(self.names)+1))
        remaining = min(self.config.total_timeout_sec-(time.monotonic()-self.started), self.vol.budget.max_seconds-(time.monotonic()-self.vol.resources.started))
        if remaining <= 0:
            raise TimeoutError("分割总预算耗尽")
        request = {"case": self.vol.case.model_dump(mode="json"), "budget": self.vol.budget.model_dump(mode="json"),
            "config": self.config.model_dump(mode="json"), "paths": self.paths, "structures": self.names,
            "boxes": self.boxes, "window": self.vol.intensity["window"], "spacing": self.vol.spacing.tolist(),
            "matrix": self.vol.matrix.tolist(), **extra}
        peak = psutil.Process().memory_info().rss
        last_sample = {}
        def monitor():
            nonlocal peak
            parent = psutil.Process()
            rss = parent.memory_info().rss + sum(p.memory_info().rss for p in parent.children(recursive=True) if p.is_running())
            peak = max(peak, rss)
            memory = psutil.virtual_memory()
            last_sample.update(rss_bytes=rss, task_limit_bytes=int(self.vol.budget.ram_gb*1024**3),
                system_available_bytes=memory.available, system_reserve_bytes=int(memory.total*(1-self.vol.budget.available_fraction)))
            if rss > self.vol.budget.ram_gb*1024**3:
                return f"分割主/子进程采样RSS为{rss}字节，超过任务上限{last_sample['task_limit_bytes']}字节"
            if memory.available < memory.total*(1-self.vol.budget.available_fraction):
                return f"整机可用内存{memory.available}字节，低于{1-self.vol.budget.available_fraction:.0%}保留量{last_sample['system_reserve_bytes']}字节"
            return None
        self.active_job = ProcessJob(monitor)
        job = self.active_job
        worker_started = time.monotonic()
        try:
            raw = job.run([str(settings.python), "-X", "utf8", "-B", "-m", f"chd_viewing_agent.seg_workers.{module}"],
                json.dumps(request), Path(__file__).resolve().parents[2], min(settings.timeout_sec, remaining))
        finally:
            if job.process is not None and job.process.poll() is None:
                from ..processes import stop_process_tree
                stop_process_tree(job.process)
            self.active_job = None
            error = sys.exc_info()[1]
            if error is not None:
                failure = {"stage": module, "worker_pid": None if job.process is None else job.process.pid,
                    "worker_exited": job.process is None or job.process.poll() is not None,
                    "wall_seconds": time.monotonic()-worker_started, "sampled_parent_and_children_rss_bytes": peak,
                    "resource_sample": last_sample, "error_type": type(error).__name__, "error": str(error)}
                self.stages.append(failure)
                self.progress("segmentation_worker_failed", worker=failure)
        result = json.loads(raw)
        if result["mask_source"] != "prediction":
            raise ValueError("Worker结果来源必须为prediction")
        result.update(stage=module, worker_pid=job.process.pid, worker_exited=True,
            operation="refinement" if extra.get("revisions") else "initial",
            sampled_parent_and_children_rss_bytes=peak, wall_seconds=time.monotonic()-worker_started,
            gpu_before=before, gpu_after=gpu_status(self.config.gpu_index),
            vram_release_scope="exited_worker_cuda_context; other_gpu_processes_preserved")
        self.stages.append(result)
        self.progress("segmentation_worker_completed", worker={key: value for key, value in result.items()
            if key in {"stage", "worker_pid", "worker_exited", "wall_seconds", "sampled_parent_and_children_rss_bytes",
                "torch_peak_allocated_bytes", "torch_peak_reserved_bytes", "gpu_before", "gpu_after"}})
        return result

    def coarse(self, structures, pad_mm=10.):
        if self.pending_structures is not None:
            raise ValueError("上一批粗分割框尚未完成精分割")
        if not structures or len(structures) != len(set(structures)) or not set(structures) <= set(self.names):
            raise ValueError("粗分割结构必须来自本数据集且不重复")
        if not self.boxes and set(structures) != set(self.names):
            raise ValueError("首次粗分割必须覆盖本数据集完整类别清单")
        self.config = self.config.model_copy(update={"voxtell": self.config.voxtell.model_copy(update={"pad_mm": pad_mm})})
        self.progress("segmentation_1_of_4", detail="VoxTell粗分割与毫米扩框")
        result = self.worker("voxtell_worker", structures=structures)
        self.boxes.update(result["boxes"])
        self.pending_structures = list(structures)
        present = [(name, row) for name, row in self.boxes.items() if row["bbox_3d_vox"] is not None]
        images = []
        if present:
            name, row = max(present, key=lambda item: item[1]["voxel_count"])
            z = sum(row["bbox_3d_vox"][2])//2
            array = np.load(self.paths["coarse"], mmap_mode="r", allow_pickle=False)
            try:
                selected = array[self.names.index(name)]
                images = [quality_view(self.vol, name, z, selected, None, selected)]
                self.quality_views.extend(images)
            finally:
                array._mmap.close()
        return self.observation("segment_with_voxtell", {"boxes": self.boxes, "resources": result}, images)

    def refine(self, structures):
        if self.pending_structures is None or set(structures) != set(self.pending_structures):
            raise ValueError("MedSAM3结构必须与最近一次粗分割证据一致")
        self.progress("segmentation_2_of_4", detail="MedSAM3精细分割与融合")
        self.worker("medsam3_worker", structures=structures)
        self.a = np.load(self.paths["coarse"], mmap_mode="r", allow_pickle=False)
        self.b = np.load(self.paths["fine"], mmap_mode="r+", allow_pickle=False)
        proposed, self.summary = fuse(self.a, self.b, self.names, self.config.fusion, self.vol.spacing)
        if self.iteration:
            selected = [self.names.index(name)+1 for name in structures]
            previous = self.labels.copy()
            previous[np.isin(previous, selected)] = 0
            chosen = np.isin(proposed, selected)
            collisions = chosen & (previous != 0)
            self.summary["targeted_overlap_pixels_retained"] = int(collisions.sum())
            previous[chosen & ~collisions] = proposed[chosen & ~collisions]
            self.labels = previous
        else:
            self.labels = proposed
        self.pending_structures = None
        self.iteration = 1
        self.attach()
        self.defect_queue = defects(self.labels, self.a, self.b, self.names, self.config.iterative_refinement)
        images = self.make_quality_view(self.defect_queue)
        public_metrics = {key: value for key, value in self.summary.items() if key in {
            "mask_source", "structures", "overlap_conflicts", "quality_reference", "targeted_overlap_pixels_retained", "initial_model_consistency"}}
        return self.observation("refine_with_medsam3", {**public_metrics, "defect_queue": self.defect_queue}, images)

    def iterate(self, revisions):
        settings = self.config.iterative_refinement
        if not self.iteration or len(self.iterations) >= settings.max_iters:
            raise ValueError("迭代精修未初始化或已达到上限")
        if not revisions or len(revisions) > settings.max_defect_slices_per_iter:
            raise ValueError("缺陷层批次数量超过配置或为空")
        self.progress("segmentation_3_of_4", detail=f"缺陷层精修{len(self.iterations)+1}/{settings.max_iters}")
        self.worker("medsam3_worker", revisions=revisions)
        candidates = np.load(self.paths["candidate"], mmap_mode="r", allow_pickle=False)
        try:
            self.summary.setdefault("initial_model_consistency", {name: dict(value) for name, value in self.summary["structures"].items()})
            rows = []
            for index, revision in enumerate(revisions):
                name, z = revision["structure"], revision["slice_idx"]
                class_id = self.names.index(name)+1
                old, candidate = self.labels[:, :, z] == class_id, candidates[index]
                gate = revision_gate(old, candidate, self.vol.ct[:, :, z], self.labels, class_id, z)
                rows.append({"structure": name, "slice_idx": z, "action": revision["action"], **gate})
                if gate["accepted"]:
                    layer = self.labels[:, :, z]
                    layer[old] = 0
                    layer[candidate] = class_id
                    self.b[class_id-1, :, :, z] = candidate
            self.b.flush()
        finally:
            candidates._mmap.close()
        self.iterations.append({"iteration": len(self.iterations)+1, "accepted_layers": sum(r["accepted"] for r in rows),
            "retained_previous_layers": sum(not r["accepted"] for r in rows), "layers": rows})
        self.attach()
        for index, name in enumerate(self.names):
            values = overlap_scores(self.a[index], self.b[index])
            self.summary["structures"][name].update(values, needs_review=values["dice"] < self.config.fusion.low_agreement_dice_threshold)
            self.summary["structures"][name]["source"] = "voxtell_only_needs_review" if not values["medsam3_voxels"] and values["voxtell_voxels"] else "dual_model_prediction"
        self.defect_queue = defects(self.labels, self.a, self.b, self.names, self.config.iterative_refinement)
        images = self.make_quality_view(self.defect_queue)
        return self.observation("iterate_refine_defects", {**self.iterations[-1], "defect_queue": self.defect_queue,
            "prompt_policy": "cpu_neighbor_memory_or_explicit_agent_revision"}, images)

    def make_quality_view(self, queue):
        if queue:
            item = queue[0]
            name, z = item["structure"], item["slice_idx"]
        else:
            name = max(self.summary["structures"], key=lambda key: self.summary["structures"][key]["voxtell_voxels"])
            box = self.boxes[name]["bbox_3d_vox"]
            if box is None:
                return []
            z = sum(box[2])//2
        index = self.names.index(name)
        image = quality_view(self.vol, name, z, self.a[index], self.b[index], self.labels[:, :, z] == index+1)
        self.quality_views.append(image)
        return [image]

    def attach(self):
        self.prediction_version += 1
        self.vol.resources.check(self.labels.nbytes)
        self.vol.label = self.labels
        self.vol.ct_only = False
        self.vol.prediction_only = True
        self.vol.names = {name: i+1 for i, name in enumerate(self.names)}
        self.vol.boxes = ndimage.find_objects(self.labels, max_label=len(self.names))
        boxes = [b for b in self.vol.boxes if b is not None]
        if not boxes:
            raise ValueError("双模型均未检出前景，不能继续生成诊断")
        self.vol.bbox = tuple(slice(max(0, min(b[i].start for b in boxes)-4), min(self.labels.shape[i], max(b[i].stop for b in boxes)+4)) for i in range(3))
        self.vol.header_axcodes = nib.aff2axcodes(self.vol.matrix)
        self.vol.profile_cache = None
        self.vol.cache.clear()
        self.vol.cache_bytes = 0

    def observation(self, tool, metrics, images=None):
        point = None
        if images:
            first = images[0]
            box = self.boxes[first["structure"]]["bbox_3d_vox"]
            if box is not None:
                point = [sum(box[0])//2, sum(box[1])//2, first["slice_index"]]
        return {"evidence_id": None, "tool": tool, "status": "supported", "summary": "冻结模型预测；一致性不代表真实分割准确率",
            "metrics": {"mask_source": "prediction", "location_basis": "predicted_structure_bbox_center", **metrics},
            "coords_mm": None if point is None else self.vol.coordinates(point), "key_slices_xyz": point, "images": images or [], "budget_remaining": None}

    def save_segmentation(self):
        if self.saved_version == self.prediction_version:
            return
        image = nib.load(self.vol.case.image)
        output = nib.Nifti1Image(self.labels.astype(np.uint8, copy=False), image.affine, image.header.copy())
        output.set_data_dtype(np.uint8)
        output.header["descrip"] = b"mask_source=prediction; no ground truth input"
        nib.save(output, self.outputs["fused_mask.nii.gz"])
        if self.config.fusion.save_individual_masks:
            for array, name in ((self.a, "voxtell_prediction.nii.gz"), (self.b, "medsam3_prediction.nii.gz")):
                individual = np.zeros(self.labels.shape, dtype=np.uint8)
                for index in range(len(self.names)):
                    individual[array[index]] = index+1
                standalone = nib.Nifti1Image(individual, image.affine, image.header.copy())
                standalone.set_data_dtype(np.uint8)
                standalone.header["descrip"] = b"mask_source=prediction; no ground truth input"
                nib.save(standalone, self.outputs[name])
        for index, name in enumerate(self.names):
            self.summary["structures"][name]["volume_ml"] = float(np.count_nonzero(self.labels == index+1)*np.prod(self.vol.spacing)/1000)
        self.summary.update(dataset=self.vol.case.dataset, mask_source="prediction", label_dictionary=self.vol.names,
            expanded_boxes=self.boxes, iterations=self.iterations, stages=self.stages,
            parameters=self.config.model_dump(mode="json"), geometry=self.vol.metadata(),
            final_volume_stage="after_conflict_resolution_and_accepted_refinement",
            same_native_grid_as_input=True, quality_reference="no_ground_truth_used",
            record={"date": datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(), "model": "GPT-6", "identity": "先心agent项目助手1", "topic": "预测分割结果"})
        self.outputs["segmentation_summary.json"].write_text(json.dumps(self.summary, ensure_ascii=False, indent=2, default=json_value), encoding="utf-8")
        self.saved_version = self.prediction_version

    def save_diagnosis(self, report):
        self.save_segmentation()
        caveats = [{"structure": name, **row} for name, row in self.summary["structures"].items() if row["needs_review"] or row["source"] == "voxtell_only_needs_review"]
        result = {**report, "segmentation_consistency_caveats": caveats, "mask_source": "prediction"}
        self.outputs["diagnosis_report.json"].write_text(json.dumps(result, ensure_ascii=False, indent=2, default=json_value), encoding="utf-8")
        final = result["final_report"]
        date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        model = report.get("model") or "模型未提供"
        lines = [f"# {date}_{model}_先心Agent_诊断结果", "", "来源：模型预测分割辅助；无人工GT输入。确定性未经校准。", "", f"状态：{final['overall_status']}", ""]
        for row in final["diagnoses"]:
            identifiers = row.get("evidence_ids", [item["evidence_id"] for item in row.get("supporting_evidence", [])])
            lines.append(f"- {row['code']} / {row['certainty_level']} / {row['certainty_score']}：{row['rationale']}；证据：{', '.join(identifiers)}")
        unevaluable = [row if isinstance(row, str) else row["code"]+"："+row["reason"] for row in final["unevaluable_diseases"]]
        lines += ["", "不可评价：" + "、".join(unevaluable), "", "分割一致性限制：", json.dumps(caveats, ensure_ascii=False, default=json_value)]
        self.outputs["diagnosis_report.md"].write_text("\n".join(lines)+"\n", encoding="utf-8")
        return {"directory": str(self.output), "files": [{"name": name, "bytes": path.stat().st_size} for name, path in self.outputs.items()]}

    def cleanup(self):
        if self.active_job is not None:
            raise RuntimeError("模型进程尚未退出，拒绝清理")
        for key in ("a", "b"):
            if hasattr(self, key):
                getattr(self, key)._mmap.close()
                delattr(self, key)
        return cleanup_segmentation_files(self.cleanup_plan)
