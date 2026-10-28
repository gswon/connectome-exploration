"""Named networks as plain edge lists: the full Traced graph, the browser simulator's w>=3 graph,
or an induced anatomical circuit (e.g. circuit:CX = annotation class CX)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .graph import PROJECT, load_graph, node_blocks

BROWSER_DATA = PROJECT / "site/public/data"


@dataclass
class Net:
    name: str
    src: np.ndarray          # int32 local node index
    dst: np.ndarray
    weight: np.ndarray       # int32 synapse counts
    node_sign: np.ndarray    # int8 index into sign_names
    sign_names: list[str]
    nodes: pd.DataFrame      # local node table: bodyId, type, superclass, class (+ global index)
    lower_bound: int = 1

    @property
    def n(self) -> int:
        return len(self.nodes)

    def blocks(self, scheme: str) -> tuple[np.ndarray, list[str]]:
        if scheme == "none":
            return np.zeros(self.n, np.int32), ["all"]
        if scheme == "superclass":
            labels = self.nodes.superclass.fillna("unknown").astype(str)
        elif scheme == "family":   # cell-type family, see type_family
            labels = self.nodes.type.fillna("").map(type_family)
        else:
            raise ValueError(f"unknown block scheme {scheme!r}")
        names, codes = np.unique(labels.to_numpy(), return_inverse=True)
        return codes.astype(np.int32), names.tolist()

    def strata(self, scheme: str, freeze_autapses: bool = True) -> np.ndarray:
        block, names = self.blocks(scheme)
        nb = len(names)
        key = (self.node_sign[self.src].astype(np.int64) * nb + block[self.src]) * nb + block[self.dst]
        _, stratum = np.unique(key, return_inverse=True)
        stratum = stratum.astype(np.int32)
        if freeze_autapses:
            stratum[self.src == self.dst] = -1
        return stratum


def type_family(t: str) -> str:
    """Cell-type family: hDelta*/vDelta*/Delta7 kept as named; FB<layer>; else the leading
    capital run with at most one interior lowercase letter (PFNa -> PFN, PFGs -> PFG,
    PFL1 -> PFL, EPGt -> EPG, LNOa -> LNO, ExR3 -> ExR, ER4m -> ER, FB4A -> FB4)."""
    if not t:
        return "untyped"
    for prefix in ("hDelta", "vDelta", "Delta7"):
        if t.startswith(prefix):
            return prefix
    m = re.match(r"FB(\d)", t)
    if m:
        return "FB" + m.group(1)
    m = re.match(r"[A-Z][a-z]?[A-Z]+", t) or re.match(r"[A-Za-z]+", t)
    return m.group(0) if m else t


def _signs(cfg, nt_names):
    sign_of = dict(cfg["sign_map"], missing=cfg["missing_nt_sign"], unknown=cfg["missing_nt_sign"])
    names = sorted(set(sign_of.values()))
    return names, np.array([names.index(sign_of[x]) for x in nt_names], np.int8)


def load_net(spec: str, cfg: dict) -> Net:
    if spec == "browser":
        return _browser(cfg)
    g = load_graph(cfg)
    nodes = g.annotations[["bodyId", "type", "superclass", "class"]].copy()
    nodes["global"] = np.arange(g.n_nodes)
    if spec == "full":
        return Net("full", g.src, g.dst, g.weight, g.node_sign, g.sign_names, nodes)
    if spec.startswith("circuit:"):
        cls = spec.split(":", 1)[1]
        keep = nodes["class"].eq(cls).to_numpy()
        if not keep.any():
            raise ValueError(f"no Traced neurons with class {cls!r}")
        local = np.full(g.n_nodes, -1, np.int64)
        local[keep] = np.arange(keep.sum())
        e = keep[g.src] & keep[g.dst]
        return Net(spec, local[g.src[e]].astype(np.int32), local[g.dst[e]].astype(np.int32), g.weight[e],
                   g.node_sign[keep], g.sign_names, nodes[keep].reset_index(drop=True))
    raise ValueError(f"unknown network {spec!r}")


def _browser(cfg) -> Net:
    meta = json.loads((BROWSER_DATA / "meta.json").read_text())
    raw = np.fromfile(BROWSER_DATA / f"graph_w{meta['minWeight']}.bin", np.uint8)
    n, e = (int(x) for x in raw[:8].view(np.uint32))
    o = 8
    indptr = raw[o:o + 4 * (n + 1)].view(np.uint32).astype(np.int64)
    o += 4 * (n + 1)
    dst = raw[o:o + 4 * e].view(np.int32).copy()
    o += 4 * e
    w = raw[o:o + 2 * e].view(np.uint16).astype(np.int32)
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    nb = np.fromfile(BROWSER_DATA / "neurons.bin", np.uint8)
    body = nb[8:8 + 8 * n].view(np.int64)
    o = 8 + n * 8 + n * 12 + n * 4 * 2 + n * 2   # header, bodyIds, soma, indeg, outdeg, cls
    nt, sc = nb[o:o + n], nb[o + n:o + 2 * n]
    sign_names, nt_sign = _signs(cfg, meta["nts"])
    nodes = pd.DataFrame({"bodyId": body, "type": meta["types"],
                          "superclass": np.array(meta["superclasses"], object)[sc], "class": None,
                          "global": np.arange(n)})
    return Net("browser", src, dst, w, nt_sign[nt], sign_names, nodes, lower_bound=meta["minWeight"])
