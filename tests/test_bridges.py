import unittest

import numpy as np

from isinglab import Graph, exact, lattice
from isinglab.bridges import compose, exact_block, twin
from isinglab.physics import TC2


class BridgeLaw(unittest.TestCase):
    def test_single_weak_positive_negative_and_cut(self):
        for J in [-1.0, 0.0, 0.35, 1.0, 2.0]:
            g = twin(2, J)
            pred = compose(g, TC2, 3, exact_block)
            actual = exact(g, TC2)["corr"][3]
            np.testing.assert_allclose(pred, actual, atol=1.0e-12)
            module = exact(lattice(2), TC2)["corr"]
            self.assertAlmostEqual(pred[-1], module[3, 0] * np.tanh(J / TC2) * module[0, 3])
            np.testing.assert_allclose(pred[:4], module[3], atol=1.0e-12)

    def test_chain_of_blocks_and_isolated_site(self):
        edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 6), (4, 7)]
        graph = Graph(9, edges, [-0.2, 0.9, -1.0, 0.3, -1.0, 1.0, -0.7, 1.0, -0.2])
        ref = exact(graph, 1.3)["corr"]
        for i in range(9):
            np.testing.assert_allclose(compose(graph, 1.3, i, exact_block), ref[i], atol=1.0e-12)

    def test_two_links_not_separable(self):
        g = twin(2, 1.0)
        graph = Graph(g.n, np.vstack([g.edges, [2, 6]]))
        sizes = []

        def solver(block, T, source):
            sizes.append(block.n)
            return exact_block(block, T, source)

        compose(graph, 2.0, 1, solver)
        self.assertEqual(sizes, [8])

    def test_reject_external_field(self):
        with self.assertRaises(ValueError):
            compose(Graph(2, [(0, 1)], h=0.2), 2.0, 0, exact_block)
