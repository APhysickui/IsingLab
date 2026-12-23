import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from numpy.testing import assert_allclose

from isinglab import Graph, exact, lattice, network
from isinglab.blind import select_prefix
from isinglab.invdata import correlation, features
from isinglab.inverse import PairNet, average_precision, pair_infer, pseudo_likelihood
from isinglab.io import ROOT
from isinglab.models import create, predict, tensors
from isinglab.physics import native
from isinglab.proposals import fast_mh, mh_log_accept, propose, sample
from isinglab.scaling import ScaleNet, predict_scale
from isinglab.train import fit
from isinglab.votes import hide, read, ridge_independent

torch.set_num_threads(1)
KINDS = ["plain", "recurrent", "neuralbp"]


class Models(unittest.TestCase):
    def test_oddness_and_pins(self):
        g = lattice(4)
        x = np.zeros(g.n)
        x[0] = 1
        x[4] = -1
        for k in KINDS:
            model = create(k)
            both = predict(model, g, 2, [x, -x])
            assert_allclose(both[0], -both[1], atol=1e-6)
            self.assertEqual(both[0, 4], -1)
            self.assertEqual(both[0, 0], 1)
            self.assertTrue(np.max(abs(both)) <= 1.0)

    def test_finite_horizon_and_unreachable(self):
        g = lattice(9, 1, False)
        x = np.zeros(9)
        x[0] = 1
        for k in KINDS:
            pred = predict(create(k, steps=3), g, 1.5, x)
            assert_allclose(pred[4:], 0, atol=1e-7)
            out = predict(create(k), Graph(9, []), 1, x)
            assert_allclose(x, out, atol=1e-7)
        g = Graph(9, [(0, 1), (1, 2)])
        y = predict_scale(ScaleNet(), g.edges, 1.5, g.distances(0), 0)
        self.assertEqual(y.shape, (1, 9))
        assert_allclose(y[0, 3:], 0.0)

    def test_permutation(self):
        g = network("karate")
        r = np.random.default_rng(2)
        perm = r.permutation(g.n)
        permg = Graph(g.n, perm[g.edges])
        obs = np.zeros(g.n)
        obs[3] = 1
        for name in KINDS:
            model = create(name)
            a = predict(model, g, 2.0, obs)
            b = predict(model, permg, 2.0, obs[np.argsort(perm)])
            assert_allclose(a, b[perm], atol=1e-5)

    def test_gauge(self):
        g = lattice(4)
        signs = np.random.default_rng(0).choice([-1, 1], g.n)
        h = Graph(g.n, g.edges, signs[g.edges[:, 0]] * signs[g.edges[:, 1]])
        obs = np.zeros(16)
        obs[0] = 1
        for name in KINDS:
            net = create(name)
            assert_allclose(
                predict(net, g, 2.0, obs) * signs, predict(net, h, 2.0, obs * signs), atol=1.0e-5
            )

    def test_gradient(self):
        e, k = tensors(lattice(3), TC)
        x = torch.eye(9)[:2]
        for name in KINDS:
            model = create(name)
            loss = model(e, k.expand(2, -1), x).square().mean()
            loss.backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            )

    def test_observed_markov_blanket(self):
        g = lattice(3)
        obs = np.ones(g.n)
        obs[2] = -1
        obs[0] = 0
        p = predict(create("neuralbp"), g, 2.5, obs)
        self.assertAlmostEqual(p[0], np.tanh(g.field(obs, 0) / 2.5), places=6)

    def test_resume(self):
        g = lattice(2)
        e, k = tensors(g, 2.0)
        x = torch.eye(4)[:, None].repeat(1, 2, 1)
        data = [(e, k.expand(4, -1), x.clone(), x.clone())]
        cfg = dict(width=4, steps=2, iterations=5, batch=4, lr=0.001, validate_every=2)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            from isinglab.train import save

            counter = []

            def stop(payload, path):
                save(payload, path)
                if path.suffix == ".resume" and payload["step"] == 2:
                    counter.append(2)
                    raise InterruptedError()

            with (
                patch("isinglab.train.save", side_effect=stop),
                self.assertRaises(InterruptedError),
            ):
                fit("plain", 11, data, data, cfg, folder, torch.device("cpu"))
            self.assertEqual(counter, [2])
            fit("plain", 11, data, data, cfg, folder, torch.device("cpu"))
            fit("plain", 11, data, data, cfg, folder / "clean", torch.device("cpu"))

            def read(file):
                return torch.load(file, weights_only=True, map_location="cpu")["state"]

            a = read(folder / "base_plain_11.resume")
            b = read(folder / "clean/base_plain_11.resume")
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))


TC = 2.2691853142


class Samplers(unittest.TestCase):
    def test_proposal_normalized_and_reversible(self):
        g = lattice(2)
        states = exact(g, TC, {2: 1, 3: 1})
        x = states["states"]
        pi = states["p"]
        b = np.array([0, 1])
        model = create("neuralbp")
        for ar in [False, True]:
            old = np.repeat(x, 4, axis=0)
            new = np.tile(x, (4, 1))
            _, logq, logr = propose(model, g, TC, old, b, ar, np.random.default_rng(3), forced=new)
            assert_allclose(np.exp(logq).reshape(4, 4).sum(1), 1.0, atol=2e-6)
            accept = mh_log_accept(g.energy(new) - g.energy(old), TC, logq, logr)
            trans = np.exp(logq + accept).reshape(4, 4)
            trans += np.diag(1 - trans.sum(1))
            flows = pi[:, None] * trans
            assert_allclose(flows, flows.T, atol=1e-7)
            assert_allclose(pi @ trans, pi, atol=1e-7)

    @unittest.skipUnless(native(), "requires native backend")
    def test_native_proposal_and_ratio(self):
        model = create("neuralbp")
        torch.manual_seed(125)
        for layer in [model.gate[-1], model.readout[-1]]:
            torch.nn.init.normal_(layer.weight, std=0.1)
        rng = np.random.default_rng(45)
        g = lattice(4)
        for block in [4, 8, 16]:
            for ar in [False, True]:
                old = rng.choice([-1, 1], 16).astype(np.int8)
                order = rng.choice(16, block, replace=False)
                new = old.copy()
                new[order] *= -1
                _, a, b = propose(model, g, TC, old[None], order, ar, rng, forced=new[None])
                _, stats = fast_mh(model, g, TC, 1, 0, 0, block, ar, (old, new), order)
                assert_allclose(
                    [a[0], b[0], (g.energy(old) - g.energy(new)) / TC], stats[2:], atol=3.0e-5
                )

    def test_arbitrary_graph_fallback(self):
        g = network("er", 10)
        s, info = sample(create("neuralbp"), g, TC, 7, 20, 3, 4, True, "python")
        self.assertEqual(s.shape, (20, 10))
        self.assertGreaterEqual(info[0], info[1])
        self.assertTrue(np.isin(s, [-1, 1]).all())


class Reconstruction(unittest.TestCase):
    def test_ties_sorted_together(self):
        self.assertEqual(average_precision([1, 1, 0, 0], [1, 1, 1, 1]), 0.5)
        self.assertEqual(average_precision([1, 1, 0, 0], [0.8, 0.8, 0.3, 0.2]), 1.0)
        self.assertAlmostEqual(average_precision([0, 1, 1], [0.9, 0.3, 0.1]), (1 / 2 + 2 / 3) / 2)

    def test_symmetric_pair_model(self):
        rng = np.random.default_rng(7)
        s = rng.choice([-1, 1], (70, 12))
        c = correlation(s)
        perm = rng.permutation(12)
        net = PairNet()
        p, k = pair_infer(net, c, len(s))
        p2, k2 = pair_infer(net, c[perm][:, perm], len(s))
        assert_allclose(p, p.T, atol=1e-6)
        assert_allclose(k, k.T, atol=1e-6)
        assert_allclose(np.diagonal(k), 0)
        assert_allclose(p2, p[perm][:, perm], atol=1.0e-6)
        self.assertTrue(np.isfinite(features(np.ones((4, 4)), 20)).all())

    def test_pseudolikelihood_recovery(self):
        g = Graph(5, [(0, 1), (1, 2), (2, 3), (1, 4)], [0.6, 1.0, -0.6, 1.2])
        r = exact(g, 2.0)
        s = r["states"][np.random.default_rng(22).choice(len(r["p"]), 25000, p=r["p"])]
        k, _ = pseudo_likelihood(s)
        assert_allclose(k, g.adjacency() / 2, atol=0.04)
        assert_allclose(k, k.T)

    def test_prefix_loss_matches_brute(self):
        rng = np.random.default_rng(4)
        s = rng.choice([-1, 1], (33, 7))
        scores = rng.random((7, 7))
        keep, curve = select_prefix(scores, s, 1.7, 2)
        upper = np.triu_indices(7, 1)
        rank = np.argsort(-scores[upper])
        W = np.zeros((7, 7))
        losses = [np.log(2.0)]
        for idx in rank:
            i, j = upper[0][idx], upper[1][idx]
            W[i, j] = W[j, i] = 1 / 1.7
            losses.append(np.logaddexp(0.0, -2 * s * (s @ W)).mean())
        assert_allclose(curve, losses, atol=1.0e-11)
        self.assertEqual(keep.sum(), np.argmin(losses))

    def test_missing_vote_and_hidden_labels(self):
        if not (ROOT / "data/S117_votes.csv").exists():
            self.skipTest("no votes")
        (train, val, test), meta = read(ROOT / "data")
        self.assertLess(meta["splits"]["train"]["last"], meta["splits"]["validation"]["first"])
        self.assertLess(meta["splits"]["validation"]["last"], meta["splits"]["test"]["first"])
        self.assertEqual(len(test), 146)
        masked, target = hide(test, 31)
        self.assertFalse(((test == 0) & target).any())
        swapped = test.copy()
        swapped[target] *= -1
        assert_allclose(hide(swapped, 31)[0], masked)
        self.assertTrue((masked[target] == 0).all())
        w, _ = ridge_independent(train[:50], 0.1, steps=5)
        assert_allclose(w.diagonal(), 0)
