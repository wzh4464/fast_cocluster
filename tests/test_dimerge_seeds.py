import unittest

import numpy as np

from baselines.run_dimerge_co_variants import ATOM_METHODS, DiMergeCo


class DiMergeSeedTests(unittest.TestCase):
    def test_atom_seeds_depend_on_run_iteration_and_block(self):
        def collect_seeds(run_seed):
            seeds = []

            def record_atom(block, k, seed):
                seeds.append(seed)
                return np.arange(len(block)) % k

            model = DiMergeCo(record_atom, k=2, m_blocks=2, n_blocks=2, t_p=3)
            model.run(np.ones((8, 6)), seed=run_seed)
            return seeds

        first = collect_seeds(7)
        self.assertEqual(first, collect_seeds(7))
        self.assertEqual(len(first), 12)
        self.assertTrue(set(first).isdisjoint(collect_seeds(8)))
        self.assertEqual(len(set(first)), 12)
        for seed in first:
            self.assertIsInstance(seed, int)
            self.assertTrue(0 <= seed < 2**32)

    def test_atom_initialization_is_independent_of_the_global_rng(self):
        matrix = np.random.default_rng(9).uniform(1, 10, size=(10, 8))
        self.addCleanup(np.random.set_state, np.random.get_state())
        for name, spec in ATOM_METHODS.items():
            with self.subTest(atom=name):
                atom = spec["fn"]
                np.random.seed(17)
                expected = np.random.RandomState(17).rand()
                first = atom(matrix, 2, seed=121)
                self.assertEqual(np.random.rand(), expected)
                np.random.seed(42)
                np.testing.assert_array_equal(first, atom(matrix, 2, seed=121))
