"""Predicts with a saved LightGBM model without needing LightGBM, which on a Mac needs extra
software (OpenMP) to run at all. Training still uses the real thing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CATEGORY, LEFT_IF_MISSING, MISSING_IS_NAN = 1, 2, 8  # bits of decision_type; bit 4, zero as missing, is not used


class Trees:
    def __init__(self, trees: list[dict]):
        self.trees = trees

    @classmethod
    def load(cls, path: Path) -> "Trees":
        trees = []
        for block in path.read_text(encoding="utf-8").split("end of trees")[0].split("\nTree=")[1:]:
            f = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
            ints = lambda k: [int(v) for v in f.get(k, "").split()]
            kinds = ints("decision_type")
            if any(k & 4 for k in kinds) or f.get("is_linear", "0") != "0":
                raise ValueError("This kind of LightGBM model is not supported.")
            bounds, bits = ints("cat_boundaries"), ints("cat_threshold")
            sets = [np.array([w >> b & 1 for w in bits[a:z] for b in range(32)], bool)
                    for a, z in zip(bounds, bounds[1:])]  # which categories go left
            cuts = [float(v) for v in f.get("threshold", "").split()]
            trees.append({
                "feature": ints("split_feature"), "kind": kinds, "left": ints("left_child"), "right": ints("right_child"),
                "cut": [sets[int(c)] if k & CATEGORY else c for c, k in zip(cuts, kinds)],
                "leaf": [float(v) for v in f["leaf_value"].split()]})
        return cls(trees)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Probability for each row. The rows are handed down each tree in groups."""
        total, cols = np.zeros(len(x)), list(np.ascontiguousarray(np.asarray(x, float).T))
        missing = [np.isnan(c) for c in cols]
        some = [m.any() for m in missing]
        everyone = np.arange(len(x))
        for t in self.trees:
            todo = [(0 if t["feature"] else -1, everyone)]
            while todo:
                node, rows = todo.pop()
                if node < 0:  # a leaf
                    total[rows] += t["leaf"][~node]
                    continue
                j, kind, cut = t["feature"][node], t["kind"][node], t["cut"][node]
                v = cols[j][rows]
                if kind & CATEGORY:
                    known = (v > -1) & (v < len(cut))  # also False for missing values
                    left = np.zeros(len(rows), bool)
                    left[known] = cut[v[known].astype(int)]
                else:
                    left = v <= cut
                    if some[j]:
                        gone = missing[j][rows]
                        left[gone] = bool(kind & LEFT_IF_MISSING) if kind & MISSING_IS_NAN else 0.0 <= cut
                for child, part in ((t["left"][node], rows[left]), (t["right"][node], rows[~left])):
                    if len(part):
                        todo.append((child, part))
        return 1 / (1 + np.exp(-total))
