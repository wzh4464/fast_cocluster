import os
import unittest

import numpy as np

from scripts.run_memory_profiling import measure_method


def report_process(x, n_clusters, seed):
    return os.getpid(), x.shape, n_clusters, seed


class MeasurementTests(unittest.TestCase):
    def test_each_seed_gets_a_fresh_rss_high_water_mark(self):
        x = np.zeros((3, 2))
        worker_pids = []
        for seed in (4, 5):
            result, elapsed, peak = measure_method(report_process, x, 2, seed)
            worker, shape, k, returned_seed = result
            self.assertEqual((shape, k, returned_seed), ((3, 2), 2, seed))
            self.assertGreaterEqual(elapsed, 0)
            self.assertGreater(peak, 0)
            worker_pids.append(worker)
        self.assertEqual(len({os.getpid(), *worker_pids}), 3)
