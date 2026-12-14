"""Release-bin discretization (a mechanism setting, applied on top of the continuous cohort)."""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml


def weighted_quantile_edges(x: np.ndarray, w: np.ndarray, k: int) -> List[float]:
    """Interior edges at weighted quantiles 1/k, ..., (k-1)/k (duplicates removed)."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws) / ws.sum()
    edges = []
    for q in np.arange(1, k) / k:
        # first value whose cumulative weight exceeds q: bins [.., e) hold weight <= q
        e = float(xs[min(np.searchsorted(cw, q, side="right"), len(xs) - 1)])
        # an edge equal to the minimum would create an empty first bin
        if e > xs[0] and (not edges or e > edges[-1]):
            edges.append(e)
    return edges


@dataclass
class FeatureBins:
    name: str
    categorical: bool
    edges: List[float] = field(default_factory=list)   # continuous: interior edges, bins [e_i, e_{i+1})
    categories: List[int] = field(default_factory=list)

    @property
    def n_bins(self) -> int:
        return len(self.categories) if self.categorical else len(self.edges) + 1

    def encode(self, x: np.ndarray) -> np.ndarray:
        if self.categorical:
            lut = {c: i for i, c in enumerate(self.categories)}
            return np.array([lut[int(v)] for v in x], dtype=np.int64)
        return np.searchsorted(np.asarray(self.edges, float), x, side="right").astype(np.int64)

    def labels(self) -> List[str]:
        if self.categorical:
            return [str(c) for c in self.categories]
        e = [-np.inf] + list(self.edges) + [np.inf]
        return [f"[{e[i]:g},{e[i + 1]:g})" for i in range(len(e) - 1)]


def fit_bins(cohort: pd.DataFrame, config: dict, weight_col: str = "weight_svy") -> Dict[str, FeatureBins]:
    w = cohort[weight_col].to_numpy(float)
    out = {}
    for name, spec in config["features"].items():
        if name not in cohort.columns:
            continue  # e.g. 'pir' dropped by preprocessing
        x = cohort[name].to_numpy()
        if spec.get("categorical"):
            out[name] = FeatureBins(name, True, categories=sorted(int(v) for v in np.unique(x)))
        elif "edges" in spec:
            out[name] = FeatureBins(name, False, edges=[float(e) for e in spec["edges"]])
        else:
            edges = weighted_quantile_edges(x.astype(float), w, int(spec["quantiles"]))
            for fe in spec.get("force_edges", []):
                edges.append(float(fe))
            out[name] = FeatureBins(name, False, edges=sorted(set(edges)))
    return out


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def encode_cohort(cohort: pd.DataFrame, bins: Dict[str, FeatureBins]) -> pd.DataFrame:
    return pd.DataFrame({k: b.encode(cohort[k].to_numpy()) for k, b in bins.items()})
