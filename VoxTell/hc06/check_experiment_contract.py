import io
import random
import unittest

import numpy as np
import torch

from hc06.geometry_contract import validate_geometry_contract
from hc06.native_experiment import (NativeExperimentSession, capture_rng, contract_digest,
                                    restore_rng, runtime_identity, validate_runtime_identity)
from hc06.native_training import NativeTrainingSession
from hc06.patch_sampling import select_patch_start
from hc06.imagechd_contract import AUTHOR_LPS_HU, imagechd_source_contract, validate_imagechd_source_contract
from hc06.supervision_contract import validate_ignore_label_ids

# 2026-12-04；模型未提供；先心代码助手5；真实CPU随机状态与纯接口检查，无模型/影像/磁盘产物。
# 2026-12-05；模型未提供；先心代码助手5；来源、忽略ID及方向矩阵检查，实际像素未读。
class ExperimentContractChecks(unittest.TestCase):
    def test_finite_and_experiment_limits(self):
        NativeTrainingSession._validate_limits(2, 2)
        NativeExperimentSession._validate_limits(10000, 12000)
        for limits in ((3, 3), (True, 2), (1, False)):
            with self.assertRaises(ValueError):
                NativeTrainingSession._validate_limits(*limits)
        for limits in ((0, 1), (3, 2), (True, 2)):
            with self.assertRaises(ValueError):
                NativeExperimentSession._validate_limits(*limits)

    def test_contract_identity(self):
        self.assertEqual(contract_digest(dict(dataset='imagechd', seed=0)),
                         contract_digest(dict(seed=0, dataset='imagechd')))
        self.assertNotEqual(contract_digest(dict(seed=1)), contract_digest(dict(seed=2)))
        for contract in ({}, 'legacy-string', dict(seed=float('nan')), dict(shape=(192, 192, 192))):
            with self.assertRaises(ValueError):
                contract_digest(contract)

    def test_actual_cpu_rng_serialization(self):
        self.assertFalse(torch.cuda.is_initialized())
        initial = capture_rng('cpu')
        memory = io.BytesIO()
        torch.save(initial, memory)
        expected = (random.random(), np.random.random(4), torch.rand(4))
        memory.seek(0)
        saved = torch.load(memory, map_location='cpu', weights_only=False)
        restore_rng(saved, 'cpu')
        actual = (random.random(), np.random.random(4), torch.rand(4))
        self.assertEqual(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertTrue(torch.equal(expected[2], actual[2]))
        restore_rng(initial, 'cpu')
        self.assertEqual(runtime_identity()['cpu_threads'], torch.get_num_threads())
        self.assertFalse(torch.cuda.is_initialized())

    def test_runtime_policy_resume_rejection(self):
        identity = runtime_identity()
        validate_runtime_identity(identity)
        for key in ('cudnn_benchmark', 'cudnn_allow_tf32', 'cuda_matmul_allow_tf32'):
            changed = dict(identity, **{key: not identity[key]})
            with self.assertRaises(ValueError):
                validate_runtime_identity(changed)

    def test_crop_seed_local_and_bounded(self):
        shape, patch = (194, 512, 512), (192, 192, 192)
        self.assertEqual(select_patch_start(shape, patch), (1, 160, 160))
        first = select_patch_start(shape, patch, crop_seed=20261204)
        self.assertEqual(first, select_patch_start(shape, patch, crop_seed=20261204))
        self.assertTrue(all(0 <= start <= actual - size for start, actual, size in zip(first, shape, patch)))
        state = np.random.get_state()
        select_patch_start(shape, patch, crop_seed=3)
        np.testing.assert_array_equal(state[1], np.random.get_state()[1])
        self.assertEqual(state[2:], np.random.get_state()[2:])
        self.assertEqual(select_patch_start(patch, patch, crop_seed=4), (0, 0, 0))
        for kwargs in (dict(crop_seed=-1), dict(crop_seed=True),
                       dict(crop_seed=1, crop_start=(0, 0, 0)), dict(crop_start=(3, 0, 0))):
            with self.assertRaises(ValueError):
                select_patch_start(shape, patch, **kwargs)

    def test_geometry_policy_explicit(self):
        evidence = '{"source":"frozen-author-spacing","row":1,"sha256":"source-sha"}'
        self.assertIsNone(validate_geometry_contract())
        for dataset, policy in (('imagechd', 'matching_affine_author_spacing'),
                                ('chd1282', 'shared_index_excel')):
            result = validate_geometry_contract(dataset=dataset, geometry_policy=policy,
                                                spacing_xyz=[0.3, 0.3, 0.75], spacing_source=evidence)
            self.assertEqual(result['geometry_policy'], policy)
        with self.assertRaises(ValueError):
            validate_geometry_contract(dataset='imagechd', geometry_policy='shared_index_excel',
                                       spacing_xyz=[0.3, 0.3, 0.75], spacing_source=evidence)

    def test_imagechd_source_contract(self):
        contract = imagechd_source_contract()
        self.assertEqual(validate_imagechd_source_contract(contract), contract)
        result = validate_geometry_contract(geometry_policy=AUTHOR_LPS_HU, dataset='imagechd',
            spacing_xyz=[0.23438, 0.23438, 0.75], spacing_source='author-excel-row', source_contract=contract)
        self.assertEqual(result['source_contract']['hu_offset'], -1024)
        changed = imagechd_source_contract()
        changed['previous_hu_correction'] = True
        with self.assertRaises(ValueError):
            validate_imagechd_source_contract(changed)
        with self.assertRaises(ValueError):
            validate_geometry_contract(geometry_policy=AUTHOR_LPS_HU, dataset='imagechd',
                                      spacing_xyz=[1, 1, 1], spacing_source='row')

    def test_imagechd_reader_metadata_math(self):
        import nibabel as nib
        from hc06.imagechd_reader import ImageCHDAuthorReader

        reader = ImageCHDAuthorReader(spacing_xyz=[0.23438, 0.23438, 0.75],
            spacing_source='author-excel-row', source_contract=imagechd_source_contract())
        np.testing.assert_array_equal(reader.virtual_affine.diagonal(), [-0.23438, -0.23438, 0.75, 1])
        ras = nib.orientations.axcodes2ornt('RAS')
        lps = nib.orientations.io_orientation(reader.virtual_affine)
        self.assertEqual(nib.aff2axcodes(reader.virtual_affine), ('L', 'P', 'S'))
        transform = nib.orientations.inv_ornt_aff(nib.orientations.ornt_transform(ras, lps), (512, 512, 137))
        np.testing.assert_array_equal(transform @ transform, np.eye(4))

    def test_ignore_ids_conflicts(self):
        ids = [8, 10, 12, 13, 14, 15]
        self.assertEqual(validate_ignore_label_ids(ids, label_ids=[6]), tuple(ids))
        self.assertEqual(validate_ignore_label_ids((), label_ids=[5]), ())
        for ignored in ([0], [-1], [6], [8, 8], [True]):
            with self.assertRaises(ValueError):
                validate_ignore_label_ids(ignored, label_ids=[6])
        with self.assertRaises(ValueError):
            validate_ignore_label_ids([3], label_ids=[5], supervision=dict(negative_label_ids=[3]))


if __name__ == '__main__':
    unittest.main()
