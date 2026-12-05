# 2026-12-04｜模型未提供｜代码助手1-2｜复用获准快照校验真实资源参数。
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest


parser = argparse.ArgumentParser()
parser.add_argument('--snapshot',required=True)
arguments, test_arguments = parser.parse_known_args()
snapshot = Path(arguments.snapshot).resolve(strict=True)
if not (snapshot/'.snapshot.json').is_file():
    raise ValueError('必须复用已有合法快照')
os.environ['CHD_CODE_SNAPSHOT'] = str(snapshot)
sys.path.insert(0,str(snapshot/'src'))
from chd_segmentation import config
if Path(config.__file__).resolve() != (snapshot/'src/chd_segmentation/config.py').resolve():
    raise ValueError('实际配置模块与指定快照不同')


class ResourceBlockDefaults(unittest.TestCase):
    def resources(self, limit=None, maximum=None):
        resources = deepcopy(config.DEFAULTS['resources'])
        resources.update(memory_policy='shared_host_95',validation_max_block_bytes=maximum)
        if limit is not None:
            resources['memory_limit_bytes'] = limit
        return resources

    def test_two_gib_default(self):
        resources = self.resources(2*2**30)
        config.validate_resources(resources,4)
        self.assertEqual(resources['validation_max_block_bytes'],2*2**30)

    def test_large_budget_default(self):
        resources = self.resources()
        config.validate_resources(resources,4)
        self.assertEqual(resources['validation_max_block_bytes'],4*2**30)

    def test_eight_gib_default(self):
        resources = self.resources(8*2**30)
        config.validate_resources(resources,4)
        self.assertEqual(resources['validation_max_block_bytes'],4*2**30)

    def test_old_policy_default(self):
        resources = self.resources(2*2**30)
        resources['memory_policy'] = 'project_limit'
        config.validate_resources(resources,4)
        self.assertIsNone(resources['validation_max_block_bytes'])

    def test_explicit_valid_value(self):
        resources = self.resources(2*2**30,2**30)
        config.validate_resources(resources,4)
        self.assertEqual(resources['validation_max_block_bytes'],2**30)

    def test_explicit_over_project_limit(self):
        with self.assertRaisesRegex(ValueError,'验证最大块预算'):
            config.validate_resources(self.resources(2*2**30,3*2**30),4)

    def test_explicit_over_block_limit(self):
        with self.assertRaisesRegex(ValueError,'不能超过4GiB'):
            config.validate_resources(self.resources(maximum=5*2**30),4)


if __name__=='__main__':
    unittest.main(argv=[sys.argv[0],*test_arguments])
