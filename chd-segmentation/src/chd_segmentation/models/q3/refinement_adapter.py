# 2026-12-19｜先心代码助手6｜Q3-A 正式分支，冻结上游，保留原几何辅助任务
import numpy as np
import torch

from .config import REFINEMENT
from .l1.adapter import LandmarkAdapter
from .l1.resources import budget, refinement_budget
from .l1.space import working_source
from .refinement import LocalRefiner, edit_tiles
from .refinement_evidence import build_evidence
from .refinement_metrics import paired_summary
from .refinement_native import validation_grid, restore_pair
from .refinement_training import CorrectionHeads, raw_volume, training_tile
from .region_decision import describe, decide
from .resources import admit_case, active_resources, case_evidence_limit, exported_bytes


class RefinementAdapter(LandmarkAdapter):
    def __init__(self, config, prepared, stage, initialize=True, parent_states=None):
        super().__init__(config, prepared, stage, initialize, parent_states)
        self.refiner = LocalRefiner(self.base, prepared)
        self.model.region = CorrectionHeads(self.refiner).to(self.device)
        self.heads = self.model.region

    def prepare_training(self, dataset, names):
        patients = sorted({self.rows[name]['patient'] for name in names})
        if len(patients) < 2:
            raise ValueError('交叉训练至少需要两位独立患者')
        self.folds = {pid: i % 2 for i, pid in enumerate(patients)}
        super().prepare_training(dataset, names)

    def weights(self, gather):
        return dict(super().weights(gather), refine=1., crossfit=1., benefit=1.)

    def edit_candidates(self, candidates):
        return candidates[:1] if self.settings['refinement_scope']=='first' else candidates

    def case_scope(self, entry, workspace, stage, copies=1):
        shape = entry['image'].shape[1:]
        native = entry['source_shape_xyz']
        patch = self.spec['patch']
        estimate = budget(shape, native, patch, 128, workspace.block_bytes, stage, self.landmark_settings)
        refinement_budget(estimate, shape, native, stage == 'prediction')
        return admit_case(entry, workspace, self.device, patch, 128, stage, self.settings,
                          copies, estimate=estimate)

    def prepare_local_sample(self, entry, rng):
        # 原分支独立抽样，继续学习几何和可见性，不把两份大样本同时驻留。
        if rng.integers(4) == 0:
            return super().prepare_local_sample(entry, rng)
        row = self.rows[entry['case_id']]
        pid = row['patient']
        with self.workspace(entry, 'train') as w, self.case_scope(entry, w, 'local'), self.q3_cache.candidates(
                entry, w, lambda: self.candidates(entry, w)) as (coarse, _, _, candidates):
            # 蓄水池等概率抽一个核心，避免同时保存全部掩膜。
            chosen = None
            for count, tile in enumerate(edit_tiles(self.edit_candidates(candidates), entry['image'].shape[1:]), 1):
                if rng.integers(count) == 0:
                    chosen = tile
            if chosen is None:
                return dict(patient=pid, empty=True)
            with w.boundary():
                return training_tile(entry, row, coarse, chosen, self.folds[pid])

    def prepared_local_fields(self, sample, consume):
        if 'fold' not in sample:
            return super().prepared_local_fields(sample, consume)
        host = (4 if self.device.type == 'cpu' else 1)*2**30
        with active_resources(self.guard, self.device, host, 3*2**30, 'region_replay',
                              release=self.q3_cache.clear):
            return consume(sample['patient'], self.heads.fields(self.refiner, sample))

    def _pair(self, entry, workspace, values):
        if self.model.training or entry['label'] is not None:
            raise ValueError('决策需要评估模式和无真值输入')
        row = self.rows[entry['case_id']]
        xyz = working_source(entry, row)
        affine = xyz[:, [2,1,0,3]]
        gram = affine[:3,:3].T @ affine[:3,:3]
        if not np.allclose(gram, np.diag(np.diag(gram)), atol=1e-6):
            raise ValueError('CT 核验需要正交工作坐标')
        base, direct, mask = restore_pair(self.refiner.eval(), entry, values[0], self.edit_candidates(values[3]), workspace)
        ct = raw_volume(row, entry, 'image').T
        regions = describe(base, direct, ct, np.sqrt(np.diag(gram)))
        return base, direct, mask, regions, affine

    @torch.no_grad()
    def predict_native(self, entry, workspace, arm='geometry'):
        if arm in ('intensity', 'geometry') and not self.heads.calibrated:
            raise ValueError('区域纠错需先完成验证组阈值校准')
        with self.q3_cache.candidates(entry, workspace, lambda: self.candidates(entry, workspace)) as values:
            base, direct, _, regions, affine = self._pair(entry, workspace, values)
            result, info = writeback(base, direct, regions, self.heads, arm)
            del regions
            info.update(coordinate_order='native_zyx', affine=affine.tolist(), scope=self.settings['refinement_scope'],
                        space='author_local_mm', patient_ras_verified=False, editable_working_size=192)
            for record in info['regions']:
                record['first_mm'] = (affine @ [*record['first_index'], 1])[:3].tolist()
                record['reason'] = 'above_threshold' if record['accepted'] else 'keep_base'
            # 老版证据来自单独的学习分支，禁用其掩膜写回。
            _, evidence = super()._predict_cached(entry, workspace, values)
            evidence['learned_geometry_source'] = 'auxiliary_dense_branch_not_final_mask'
            evidence['region_decisions'] = info
            evidence['final_geometry'] = build_evidence(result, affine, entry['case_id'])
            if exported_bytes(evidence) > case_evidence_limit(self.settings):
                raise MemoryError('区域证据超过病例预算')
            return result.T, evidence

    def predict_admitted(self, *args, **kwargs):
        raise ValueError('区域纠错必须使用原图 predict_native 入口')

    @torch.no_grad()
    def validation_records(self, dataset, names):
        records = {}
        for name in names:
            entry = dict(dataset.get(name), label=None)
            row = self.rows[name]
            with self.workspace(entry, 'validation') as w, self.case_scope(entry, w, 'prediction'), self.q3_cache.candidates(
                    entry, w, lambda: self.candidates(entry, w)) as values:
                base, direct, mask, regions, _ = self._pair(entry, w, values)
                raw = raw_volume(row, entry, 'label')
                if not np.isfinite(raw).all() or not np.equal(raw, np.rint(raw)).all():
                    raise ValueError('验证标签不是有限整数')
                truth = raw.astype(np.int16)
                del raw
                truth[np.isin(truth, row.get('ignore_label_ids', []))] = -1
                if truth.min() < -1 or truth.max() > 7:
                    raise ValueError('验证标签超出原生八类协议')
                roi = tuple(slice(*bounds) for bounds in entry['roi_xyz'])[::-1]
                records[name] = validation_grid(base, direct, mask, truth.T, roi, row['unknown_classes'],
                                                regions, self.heads, REFINEMENT['thresholds'])
                del base, direct, mask, regions, truth, values
        return records

    def validation_result(self, records):
        if not records:
            raise ValueError('区域纠错没有独立验证病例')
        grid = REFINEMENT['thresholds']
        mean = np.mean([[o['gain'] for o in rec['options']] for rec in records.values()], axis=0)
        if not np.isfinite(mean).all():
            raise FloatingPointError('配对 Dice 无效')
        # 同分时优先保留基座。1 为完全不修改对照。
        index = max(range(len(grid)), key=lambda i: (mean[i], grid[i]))
        self.heads.threshold.fill_(grid[index])
        intensity = np.mean([[o['gain'] for o in rec['intensity']] for rec in records.values()], axis=0)
        control = max(range(len(grid)), key=lambda i: (intensity[i], grid[i]))
        self.heads.intensity_threshold.fill_(grid[control])
        self.heads.calibrated.fill_(True)
        seed = self.config['seed']
        summaries = dict(
            direct=paired_summary([r['direct'] for r in records.values()], seed),
            intensity=paired_summary([r['intensity'][control] for r in records.values()], seed),
            geometry=paired_summary([r['options'][index] for r in records.values()], seed))
        self.selection_report = dict(threshold=grid[index], gains=mean.tolist(), cases=records, summaries=summaries,
                                     intensity_threshold=grid[control], intensity_gains=intensity.tolist())
        return 1.-float(mean[index])


def writeback(base, direct, regions, heads, arm):
    if arm in ('base', 'direct'):
        count = 0 if regions is None else len(regions.sizes)
        return (base if arm == 'base' else direct).copy(), dict(
            schema='q3-a-region-v1', arm=arm, count=count, threshold=None, regions=[],
            omitted=count, accepted=count if arm == 'direct' else 0, reason='fixed_control')
    if arm not in ('geometry', 'intensity'):
        raise ValueError('未定义的区域对照')
    judge, threshold = ((heads.judge, heads.threshold) if arm == 'geometry' else
                        (heads.intensity, heads.intensity_threshold))
    result, info = decide(base, regions, [judge], float(threshold))
    info['arm'] = arm
    return result, info
