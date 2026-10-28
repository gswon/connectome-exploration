"""Load the pinned MaleCNS Traced cohort and assign sign classes, blocks and edge strata."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[2]
BLOCK_SCHEMES = ("none", "superclass", "superclass_side")


@dataclass
class Graph:
    body_ids: np.ndarray      # int64, node index -> bodyId (sorted ascending)
    src: np.ndarray           # int32 node index of presynaptic neuron
    dst: np.ndarray           # int32 node index of postsynaptic neuron
    weight: np.ndarray        # int32 synapse count (>= 1)
    node_sign: np.ndarray     # int8 index into sign_names
    sign_names: list[str]
    node_nt: np.ndarray       # object array, raw NT label (or "missing")
    annotations: pd.DataFrame = field(repr=False)  # one row per node, same order as body_ids

    @property
    def n_nodes(self) -> int:
        return len(self.body_ids)

    @property
    def n_edges(self) -> int:
        return len(self.src)


def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path else PROJECT / "config/default.json"
    return json.loads(path.read_text())


def resolve(cfg: dict, key: str) -> Path:
    return (PROJECT / cfg["paths"][key]).resolve()


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_graph(cfg: dict) -> Graph:
    ann = pd.read_feather(resolve(cfg, "annotations"))
    ann = ann.loc[ann.status.eq("Traced")].sort_values("bodyId").reset_index(drop=True)
    body_ids = ann.bodyId.to_numpy(np.int64)

    nt = pd.read_feather(resolve(cfg, "neurotransmitters"), columns=["body", cfg["nt_column"]])
    nt = nt.set_index("body")[cfg["nt_column"]].reindex(body_ids)
    node_nt = nt.fillna("missing").to_numpy(object)
    sign_of = dict(cfg["sign_map"], missing=cfg["missing_nt_sign"])
    unknown = sorted(set(node_nt) - set(sign_of))
    if unknown:
        raise ValueError(f"NT labels without a declared sign: {unknown}")
    sign_names = sorted(set(sign_of.values()))
    node_sign = np.array([sign_names.index(sign_of[x]) for x in node_nt], dtype=np.int8)

    table = pq.read_table(resolve(cfg, "edges"))
    pre = table.column("body_pre").to_numpy()
    post = table.column("body_post").to_numpy()
    w = table.column("weight").to_numpy()
    src = np.searchsorted(body_ids, pre)
    dst = np.searchsorted(body_ids, post)
    if not (np.array_equal(body_ids[src], pre) and np.array_equal(body_ids[dst], post)):
        raise ValueError("edge endpoints outside the Traced cohort")
    if w.min() < 1:
        raise ValueError("nonpositive synapse counts present")
    return Graph(body_ids, src.astype(np.int32), dst.astype(np.int32), w.astype(np.int32),
                 node_sign, sign_names, node_nt, ann)


def node_blocks(g: Graph, scheme: str) -> tuple[np.ndarray, list[str]]:
    """Coarse anatomical/role groups declared before any task outcome."""
    if scheme not in BLOCK_SCHEMES:
        raise ValueError(f"unknown block scheme {scheme!r}")
    if scheme == "none":
        return np.zeros(g.n_nodes, np.int32), ["all"]
    labels = g.annotations.superclass.fillna("unknown").astype(str)
    if scheme == "superclass_side":
        labels = labels + ":" + g.annotations.somaSide.fillna("NA").astype(str)
    names, codes = np.unique(labels.to_numpy(), return_inverse=True)
    return codes.astype(np.int32), names.tolist()


def edge_strata(g: Graph, block: np.ndarray, block_names: list[str],
                autapse_policy: str = "frozen") -> tuple[np.ndarray, pd.DataFrame]:
    """Stratum = (source sign, source block, target block). Frozen edges get -1.

    Moves inside one stratum keep every neuron's out-strength, its in-strength per
    source sign, and every sign-resolved block-to-block budget.
    """
    nb = len(block_names)
    key = (g.node_sign[g.src].astype(np.int64) * nb + block[g.src]) * nb + block[g.dst]
    uniq, stratum = np.unique(key, return_inverse=True)
    stratum = stratum.astype(np.int32)
    if autapse_policy == "frozen":
        stratum[g.src == g.dst] = -1
    elif autapse_policy != "free":
        raise ValueError(f"unknown autapse policy {autapse_policy!r}")
    sign_i, rest = np.divmod(uniq, nb * nb)
    sb, db = np.divmod(rest, nb)
    table = pd.DataFrame({
        "stratum": np.arange(len(uniq)),
        "sign": [g.sign_names[i] for i in sign_i],
        "src_block": [block_names[i] for i in sb],
        "dst_block": [block_names[i] for i in db],
    })
    return stratum, table
