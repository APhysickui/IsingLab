import unittest

import numpy as np
from numpy.testing import assert_allclose

from isinglab import TC2, Graph, bp, exact, lattice, network, response, simulate
from isinglab.physics import ALGORITHMS, coloring, ess, native
from isinglab.samplebench import split_rhat


class Physics(unittest.TestCase):
    def test_periodic_and_open(self):
        for d in range(1, 5):
            for periodic in [False, True]:
                g = lattice(4, d, periodic)
                self.assertEqual(len(g.edges), d * (4 if periodic else 3) * 4 ** (d - 1))
                self.assertEqual(g.energy(np.ones(g.n)), -len(g.edges))
        self.assertEqual(len(lattice(2).edges), 4)
        self.assertEqual(len(network("karate").edges), 78)

    def test_graph_validation(self):
        for edges in ([(0, 0)], [(0, 1), (1, 0)], [(0, 3)], [(0, -1)], [(0, 1.25)]):
            with self.assertRaises(ValueError):
                Graph(3, edges)
        with self.assertRaises(ValueError):
            Graph(2, [(0, 1)], np.inf)
        with self.assertRaises(ValueError):
            lattice(3, drop=1.5)
        self.assertEqual(len(lattice(5, drop=1).edges), 0)

    def test_exact_single_field(self):
        g = Graph(1, [], h=0.5)
        self.assertAlmostEqual(exact(g, 2.0)["mean"][0], np.tanh(0.25))
        self.assertAlmostEqual(exact(g, 2.0)["logZ"], np.log(2 * np.cosh(0.25)))
        with self.assertRaises(ValueError):
            exact(g, 0)
        with self.assertRaises(ValueError):
            exact(lattice(5), 1.0)

    def test_square_identity_and_defect(self):
        g = lattice(2)
        t = 1 / np.arctanh(0.5)
        self.assertAlmostEqual(response(g, t)[3], 8 / 17)
        self.assertAlmostEqual(response(Graph(4, g.edges[1:]), t)[3], 0.25)
        self.assertAlmostEqual(response(Graph(4, [(0, 1), (2, 3)]), t)[3], 0.0)
        self.assertAlmostEqual(exact(g, t)["energy"], -4 * 0.625 / 1.0625)
        self.assertAlmostEqual(TC2, 2.269185314213)

    def test_chain_and_bp_exact_with_fields(self):
        g = Graph(
            5, [(0, 1), (1, 2), (1, 3), (2, 4)], [1.0, -1.2, 0.8, 0.3], h=[0, 0.3, 0, 0, -0.4]
        )
        for pins in ({}, {0: 1}, {2: -1, 3: 1}):
            obs = np.zeros(g.n)
            for j, x in pins.items():
                obs[j] = x
            np.testing.assert_allclose(
                bp(g, 1.8, obs, damping=0), exact(g, 1.8, pins)["mean"], atol=1.0e-10
            )
        chain = lattice(8, 1, False)
        assert_allclose(response(chain, 2), np.tanh(0.5) ** np.arange(8), atol=1e-11)

    def test_conditional_identity_signed(self):
        g = Graph(4, lattice(2).edges, [0.9, -1.0, 0.5, 1.2])
        ref = exact(g, 1.05)
        for i in range(4):
            assert_allclose(exact(g, 1.05, {i: 1})["mean"], ref["corr"][i])
        self.assertAlmostEqual(ref["m"], 0.0)
        self.assertTrue(np.isfinite(exact(g, 1.0e-5)["logZ"]))

    def test_flip_cost(self):
        r = np.random.default_rng(3)
        g = Graph(12, network("ws", 12).edges, r.normal(size=24), r.normal(size=12))
        s = r.choice([-1, 1], 12)
        for i in range(g.n):
            x = s.copy()
            x[i] *= -1
            self.assertAlmostEqual(g.energy(x) - g.energy(s), 2 * s[i] * g.field(s, i))

    def test_coloring(self):
        for g in [lattice(3), lattice(4), network("ba", 12), network("karate")]:
            a = coloring(g)
            self.assertFalse((a[g.edges[:, 0]] == a[g.edges[:, 1]]).any())

    def test_wolff_guard(self):
        for g in (Graph(2, [(0, 1)], -1.0), Graph(2, [(0, 1)], h=0.2)):
            with self.assertRaises(ValueError):
                simulate(g, TC2, 5)
            with self.assertRaises(ValueError):
                simulate(g, TC2, 5, source=1, method="heatbath")
        with self.assertRaises(ValueError):
            simulate(lattice(2), 0.0)
        with self.assertRaises(ValueError):
            simulate(lattice(2), 1.0, initial=[0, 1, 1, 1])

    def test_isolated_even_stride(self):
        s = simulate(Graph(1, []), 1.1, 1000, thin=2, source=0)
        self.assertLess(abs(s.spins.mean()), 0.12)
        self.assertEqual(s.fk[0], 1.0)

    def test_python_reference(self):
        g = lattice(2)
        for m in ALGORITHMS:
            run = simulate(g, 2.3, 5000, warm=400, method=m, seed=817, source=0, backend="python")
            assert_allclose(run.fk, exact(g, 2.3)["corr"][0], atol=0.065)
            self.assertEqual(run.spins.shape, (5000, 4))

    @unittest.skipUnless(native(), "requires native backend")
    def test_native_reference(self):
        for g in [lattice(3), lattice(2)]:
            ref = exact(g, 2.37)
            for m in ALGORITHMS:
                run = simulate(
                    g, 2.37, 24000, warm=500, method=m, source=0, seed=87, backend="native"
                )
                self.assertLess(abs(g.energy(run.spins).mean() / g.n - ref["e"]), 0.048)
                assert_allclose(run.fk, ref["corr"][0], atol=0.055)
        g = Graph(4, lattice(2).edges, [-1, 1, -1, 1], [-0.2, 0.4, 0, 0.1])
        s = simulate(g, 2, 30000, method="checkerboard", backend="native").spins
        assert_allclose(s.mean(0), exact(g, 2)["mean"], atol=0.05)

    def test_stats(self):
        x = np.random.default_rng(27).normal(size=(10, 3000))
        self.assertGreater(ess(x[0]), 1800)
        self.assertLess(ess(np.repeat(x[0], 10)), 4500)
        self.assertEqual(ess(np.ones(100)), 0.0)
        self.assertLess(split_rhat(x), 1.01)
        x[0] += 4
        self.assertGreater(split_rhat(x), 1.2)
