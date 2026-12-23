import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from isinglab import bp, lattice
from isinglab.exchange import read_capture, replay


class Captures(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name) / "capture.csv"

    def generate(self, d, side):
        n = side**d
        pin = n // 2
        obs = np.eye(1, n, pin)[0]
        y = bp(lattice(side, d), 2.0, obs, damping=0.0, steps=64, tol=0.0)
        return [
            dict(
                node=i,
                L=side,
                dim=d,
                T=2.0,
                graph_seed=12,
                source=pin,
                measurements=100,
                solver="bp",
                spin=1,
                fk_hits=100 if i == pin else 56,
                predicted=y[i],
                **{f"axis_{k}": 1 for k in range(d)},
            )
            for i in reversed(range(n))
        ]

    def write(self, rows):
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

    def test_roundtrip_periodic(self):
        for d in [2, 3, 4]:
            rows = self.generate(d, 4)
            self.write(rows)
            x = read_capture(self.path)
            np.testing.assert_array_equal(x.graph.adjacency(), lattice(4, d).adjacency())
            np.testing.assert_allclose(replay(x), x.prediction, atol=1.0e-8)

    def test_cut_bond(self):
        rows = self.generate(3, 4)
        rows[-1]["axis_1"] = 0
        self.write(rows)
        g = read_capture(self.path).graph
        self.assertEqual(g.adjacency()[0, 4], 0.0)
        self.assertEqual(g.adjacency()[0, 1], 1.0)

    def test_reject_bad_rows(self):
        for key, bad in [
            ("fk_hits", 101),
            ("axis_0", 7),
            ("dim", 3),
            ("spin", 0),
            ("source", -1),
            ("node", 1),
            ("T", float("nan")),
            ("predicted", float("inf")),
        ]:
            rows = self.generate(2, 4)
            rows[0][key] = bad
            self.write(rows)
            with self.assertRaises(ValueError):
                read_capture(self.path)


class Export(unittest.TestCase):
    def test_html_uses_chosen_run(self):
        from unittest.mock import patch

        from isinglab.publish import build

        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            with patch("isinglab.publish.payload", return_value={"marker": "separate_replica"}):
                build(dest)
            body = (dest / "IsingLab.html").read_text(encoding="utf8")
            self.assertIn('const ISING_DATA={"marker":"separate_replica"};', body)
            self.assertNotIn('script src="results.js"', body)
