import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from config import cfg
from datasets import make_dataloader
from utils.metrics import R1_mAP_eval


class ProtocolTests(unittest.TestCase):
    def test_configs_and_manifests(self):
        root = os.environ.get("REID_ROOT")
        for protocol, count, ids, species, targets, total in [
            (1, 108096, 1924, 67, 23, 45287 + 115708),
            (2, 45287, 3943, 10, 80, 108096 + 115708),
        ]:
            c = cfg.clone()
            c.merge_from_file(f"configs/protocol{protocol}.yml")
            c.MODEL.DIST_TRAIN = False
            c.TEST.EVAL = True
            c.DATALOADER.NUM_WORKERS = 0
            if root:
                c.DATASETS.TRAIN_ROOTS = [root]
                c.DATASETS.TEST_ROOTS = [root, root]
            with redirect_stdout(StringIO()):
                train, val, _, classes, _, _, domains, images = make_dataloader(c)
            self.assertEqual((images, classes, domains), (count, ids, species))
            self.assertEqual(len(val), targets)
            self.assertEqual(sum(len(v.dataset) for v in val.values()), total)
            samples = train.dataset.dataset
            self.assertEqual({r[1] for r in samples}, set(range(ids)))
            self.assertEqual(len({(r[4], r[1]) for r in samples}), ids)
            paths = {r[0] for r in samples}
            self.assertEqual(len(paths), count)
            for loader in val.values():
                test_paths = {r[0] for r in loader.dataset.dataset}
                self.assertTrue(paths.isdisjoint(test_paths))
                if root:
                    self.assertEqual(tuple(loader.dataset[0][0].shape), (3, 256, 256))
            if root:
                for path in paths:
                    self.assertTrue(Path(path).is_file(), path)
                self.assertEqual(tuple(train.dataset[0][0].shape), (3, 256, 256))

    def test_pooled_metrics(self):
        evaluator = R1_mAP_eval()
        evaluator.reset()
        features = torch.randn(13, 8, generator=torch.Generator().manual_seed(42))
        evaluator.update((features, np.arange(13) // 3))
        reference = evaluator.compute()[:3]
        for actual, expected in zip(evaluator.compute_chunked(4), reference):
            np.testing.assert_allclose(actual, expected, atol=1e-6)
