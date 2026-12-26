# !/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UEA multivariate time-series clustering experiments.

Proposed model:
1. Non-overlapping patch partition
2. Variable-wise temporal convolution
3. History-conditioned dynamic QK attention
4. Mamba-style selective state update
5. Patch relation token generation
6. Cluster-discriminative TIR weighting
7. Global Top-k masking
8. Intra-patch reconstruction
9. Cross-patch relation prediction
10. Cluster-guided contrastive learning
11. K-means clustering

Includes:
- 10 local UEA datasets
- EMTC-style baseline
- Ablation experiments
- ACC / F1 / NMI / ARI
- Multiple random seeds
- CSV, JSON, NPZ and model checkpoints

Note: Selective SSM is a PyTorch Mamba-style implementation,
not the official full Mamba block.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

# ============================================================
# 1. Configuration
# ============================================================

DEFAULT10 = [
    "BasicMotions",
    "Epilepsy",
    "RacketSports",
    "NATOPS",
    "ERing",
    "Libras",
    "UWaveGestureLibrary",
    "PhonemeSpectra",
    "CharacterTrajectories",
    "SelfRegulationSCP2",
]

VARIANTS = (
    "proposed",
    "legacy",
    "legacy_matched",
    "no_history",
    "no_tir",
    "local_topk",
    "no_inter",
    "relsoftmax",
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Local UEA dataset loading
# ============================================================

def locate_split(root: Path, name: str, split: str) -> Path:
    target = f"{name}_{split}".lower()
    candidates = []

    for p in root.rglob("*"):

        if not p.is_file():
            continue

        if p.suffix.lower() not in (".ts", ".arff"):
            continue

        if (
                p.stem.lower() == target
                or p.stem.lower() in (
                target + "_eq",
                target + "_nmv",
        )
        ):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"Missing {name}_{split}.ts/.arff under {root}. "
            "Please extract the archives first."
        )

    candidates.sort(
        key=lambda p: (
            p.suffix.lower() != ".ts",
            p.stem.lower() != target,
            len(p.parts),
        )
    )

    return candidates[0]


def read_ts(path: Path):
    try:
        from aeon.datasets import load_from_ts_file
    except ImportError:
        load_from_ts_file = None

    if load_from_ts_file is not None:

        arr, yy = load_from_ts_file(str(path))

        if isinstance(arr, np.ndarray):

            if arr.ndim != 3:
                raise ValueError(
                    f"Expected [N,D,T], got {arr.shape}"
                )

            rows = [
                [
                    np.asarray(ch, dtype=np.float32)
                    for ch in row
                ]
                for row in arr
            ]

        else:

            rows = [
                [
                    np.asarray(ch, dtype=np.float32)
                    for ch in row
                ]
                for row in arr
            ]

        return rows, [str(v) for v in yy]

    raw = path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    ).splitlines()

    in_data = False
    samples = []
    labels = []
    timestamps = False

    for line in raw:

        line = line.strip()

        if not line or line.startswith("#"):
            continue

        low = line.lower()

        if not in_data:

            if low.startswith("@timestamps"):
                timestamps = low.split()[-1] == "true"

            if low == "@data":
                in_data = True

            continue

        if timestamps:
            raise ValueError(
                "Timestamped TS requires aeon."
            )

        parts = line.split(":")

        if len(parts) < 2:
            raise ValueError(
                f"Malformed TS row: {path}"
            )

        series = []

        for part in parts[:-1]:

            a = np.fromstring(
                part.replace("?", "nan"),
                sep=",",
                dtype=np.float32,
            )

            if a.size == 0:
                a = np.array(
                    [np.nan],
                    dtype=np.float32,
                )

            series.append(a)

        samples.append(series)
        labels.append(parts[-1].strip())

    if not samples:
        raise ValueError(
            f"No samples in {path}"
        )

    dims = {len(x) for x in samples}

    if len(dims) != 1:
        raise ValueError(
            f"Inconsistent dimensions: {dims}"
        )

    return samples, labels


def read_arff(path: Path):
    try:
        from aeon.datasets import load_from_arff_file

    except ImportError:

        try:
            from aeon.datasets._data_loaders import (
                load_from_arff_file,
            )
        except ImportError as ex:
            raise ImportError(
                "Install aeon to read ARFF."
            ) from ex

    X, y = load_from_arff_file(str(path))

    if isinstance(X, np.ndarray) and X.ndim != 3:
        raise ValueError(
            f"Expected [N,D,T], got {X.shape}"
        )

    samples = [
        [
            np.asarray(channel, dtype=np.float32)
            for channel in sample
        ]
        for sample in X
    ]

    return samples, [str(v) for v in y]


def equalize_series(samples, max_length):
    lengths = [
        max(len(ch) for ch in x)
        for x in samples
    ]

    max_t = max(lengths)

    if max_length > 0:
        out_t = min(max_t, max_length)
    else:
        out_t = max_t

    n = len(samples)
    d = len(samples[0])

    out = np.empty(
        (n, out_t, d),
        dtype=np.float32,
    )

    for i, row in enumerate(samples):

        for j, ch in enumerate(row):

            ch = np.asarray(
                ch,
                dtype=np.float32,
            )

            if len(ch) == 0:
                out[i, :, j] = 0
                continue

            finite = np.isfinite(ch)

            if not finite.any():

                values = np.zeros(
                    len(ch),
                    dtype=np.float32,
                )

            elif not finite.all():

                values = np.interp(
                    np.arange(len(ch)),
                    np.flatnonzero(finite),
                    ch[finite],
                )

            else:
                values = ch

            if len(values) != out_t:

                out[i, :, j] = np.interp(
                    np.linspace(
                        0,
                        max(len(values) - 1, 0),
                        out_t,
                    ),
                    np.arange(len(values)),
                    values,
                )

            else:
                out[i, :, j] = values

    return out


def load_local(
        root,
        name,
        split,
        max_length,
        normalize=True,
):
    splits = (
        ["TRAIN", "TEST"]
        if split == "all"
        else [split.upper()]
    )

    xlist = []
    ys = []
    paths = []

    for s in splits:

        p = locate_split(root, name, s)

        if p.suffix.lower() == ".ts":
            xx, yy = read_ts(p)
        else:
            xx, yy = read_arff(p)

        xlist.extend(xx)
        ys.extend(yy)
        paths.append(str(p))

    x = equalize_series(
        xlist,
        max_length,
    )

    if normalize:
        mean = x.mean(
            axis=(0, 1),
            keepdims=True,
        )

        std = x.std(
            axis=(0, 1),
            keepdims=True,
        ).clip(min=1e-6)

        x = (x - mean) / std

    y = LabelEncoder().fit_transform(
        ys
    ).astype(np.int64)

    return (
        x.astype(np.float32),
        y,
        paths,
    )


class IndexedDataset(Dataset):

    def __init__(self, x):
        self.x = torch.from_numpy(x)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


# ============================================================
# 3. Selective State Space Model
# ============================================================

class SelectiveState(nn.Module):

    def __init__(
            self,
            token_dim,
            state_channels,
            state_dim,
    ):
        super().__init__()

        self.channels = state_channels
        self.state_dim = state_dim

        self.x_in = nn.Linear(
            token_dim,
            state_channels,
        )

        self.delta = nn.Linear(
            state_channels,
            state_channels,
        )

        self.b_in = nn.Linear(
            state_channels,
            state_dim,
        )

        self.log_a = nn.Parameter(
            torch.zeros(
                state_channels,
                state_dim,
            )
        )

    def forward(self, token, prev):
        x = self.x_in(token)

        dt = F.softplus(
            self.delta(x)
        ).clamp(1e-3, 2.0)

        aa = -self.log_a.exp().clamp(
            max=50.0
        )

        a_bar = torch.exp(
            dt.unsqueeze(-1) * aa
        )

        b = torch.tanh(
            self.b_in(x)
        )

        b_bar = (
                torch.expm1(
                    dt.unsqueeze(-1) * aa
                ) / aa
        )

        state = (
                a_bar * prev
                + b_bar
                * b.unsqueeze(1)
                * x.unsqueeze(-1)
        )

        return state


# ============================================================
# 4. Historical Relation Encoder
# ============================================================

class RelationEncoder(nn.Module):

    def __init__(
            self,
            d,
            patch,
            h=16,
            qk=16,
            tok=32,
            state_channels=32,
            state_dim=8,
            rank=8,
            attention="unified",
            dynamic=True,
    ):

        super().__init__()

        self.d = d
        self.patch = patch
        self.n = d * patch

        self.state_channels = state_channels
        self.state_dim = state_dim

        self.attention = attention
        self.dynamic = dynamic

        self.conv = nn.Conv1d(
            d,
            d * h,
            kernel_size=3,
            padding=1,
            groups=d,
        )

        self.query = nn.Linear(
            h,
            qk,
            bias=False,
        )

        self.key = nn.Linear(
            h,
            qk,
            bias=False,
        )

        self.value = nn.Linear(h, 1)

        self.low_u = nn.Linear(
            h,
            rank,
            bias=False,
        )

        self.low_v = nn.Linear(
            rank,
            qk,
            bias=False,
        )

        self.read_g = nn.Parameter(
            torch.randn(state_dim) * 0.1
        )

        self.to_g = nn.Linear(
            state_channels,
            rank,
            bias=False,
        )

        self.to_token = nn.Sequential(
            nn.Linear(
                self.n * self.n,
                tok,
            ),
            nn.LayerNorm(tok),
        )

        self.ssm = SelectiveState(
            tok,
            state_channels,
            state_dim,
        )

        self.relation_logits = nn.Parameter(
            torch.zeros(4)
        )

        ids = torch.arange(self.n)

        t = ids // d
        dd = ids % d

        rel = torch.stack([

            (t[:, None] == t[None])
            & (dd[:, None] == dd[None]),

            (t[:, None] == t[None])
            & (dd[:, None] != dd[None]),

            (t[:, None] != t[None])
            & (dd[:, None] == dd[None]),

            (t[:, None] != t[None])
            & (dd[:, None] != dd[None]),

        ])

        self.register_buffer(
            "relation_masks",
            rel,
            persistent=False,
        )

    def forward(self, patches, valid):

        bsz, R, w, d = patches.shape

        state = patches.new_zeros(
            bsz,
            self.state_channels,
            self.state_dim,
        )

        tokens = []
        states = []
        scores = []

        for r in range(R):

            p = patches[:, r]

            vm = valid[:, r].reshape(
                bsz,
                self.n,
            ).bool()

            z = F.gelu(
                self.conv(
                    p.transpose(1, 2)
                )
            )

            z = (
                z.view(bsz, d, -1, w)
                .permute(0, 3, 1, 2)
                .reshape(bsz, self.n, -1)
            )

            z = z * vm.unsqueeze(-1)

            # Historical state -> dynamic Query control
            g = torch.tanh(
                self.to_g(
                    (
                            state * self.read_g
                    ).sum(dim=-1)
                )
            )

            q = self.query(z)

            if self.dynamic:
                q = q + self.low_v(
                    self.low_u(z)
                    * g.unsqueeze(1)
                )

            k = self.key(z)

            e = (
                        q @ k.transpose(1, 2)
                ) / math.sqrt(q.shape[-1])

            pair = (
                    vm[:, :, None]
                    & vm[:, None, :]
            )

            e_for_attn = e.masked_fill(
                ~vm[:, None, :],
                -1e4,
            )

            if self.attention == "unified":

                attn = torch.softmax(
                    e_for_attn,
                    dim=-1,
                )

            else:

                attn = torch.zeros_like(e)

                valid_relation = torch.tensor(
                    [
                        self.n > 0,
                        d > 1,
                        w > 1,
                        d > 1 and w > 1,
                    ],
                    device=p.device,
                    dtype=torch.bool,
                )

                pi = torch.softmax(
                    self.relation_logits.masked_fill(
                        ~valid_relation,
                        -1e4,
                    ),
                    dim=0,
                )

                for c in range(4):

                    if not bool(valid_relation[c]):
                        continue

                    mask = (
                            self.relation_masks[c]
                            .unsqueeze(0)
                            & vm[:, None, :]
                    )

                    has = mask.any(
                        dim=-1,
                        keepdim=True,
                    )

                    ac = torch.softmax(
                        e.masked_fill(
                            ~mask,
                            -1e4,
                        ),
                        dim=-1,
                    )

                    ac = torch.where(
                        has,
                        ac,
                        torch.zeros_like(ac),
                    )

                    attn = attn + pi[c] * ac

            # Position-level relation score
            loc = (
                    attn
                    @ F.softplus(
                self.value(z)
            )
            ).squeeze(-1)

            loc = loc.masked_fill(
                ~vm,
                0.0,
            )

            # Relation token from the QK matrix
            tok = self.to_token(
                (e * pair).reshape(
                    bsz,
                    -1,
                )
            )

            # Selective historical state update
            state = self.ssm(
                tok,
                state,
            )

            tokens.append(tok)
            states.append(state)
            scores.append(loc)

        return (
            torch.stack(tokens, dim=1),
            torch.stack(states, dim=1),
            torch.stack(scores, dim=1),
        )


# ============================================================
# 5. Local Temporal Encoder
# ============================================================

class LocalEncoder(nn.Module):

    def __init__(self, d, hidden):
        super().__init__()

        self.net = nn.Sequential(

            nn.Conv1d(
                d,
                hidden,
                3,
                padding=1,
                dilation=1,
            ),
            nn.GELU(),
            nn.GroupNorm(1, hidden),

            nn.Conv1d(
                hidden,
                hidden,
                3,
                padding=2,
                dilation=2,
            ),
            nn.GELU(),
            nn.GroupNorm(1, hidden),

            nn.Conv1d(
                hidden,
                hidden,
                3,
                padding=4,
                dilation=4,
            ),
            nn.GELU(),
            nn.GroupNorm(1, hidden),
        )

    def forward(self, p):
        b, r, w, d = p.shape

        h = self.net(
            p.reshape(
                b * r,
                w,
                d,
            ).transpose(1, 2)
        )

        return (
            h.transpose(1, 2)
            .reshape(b, r, w, -1)
        )


# ============================================================
# 6. Cluster-discriminative TIR
# ============================================================

def token_bank(
        tokens,
        labels,
        n_clusters,
):
    t = F.normalize(
        tokens.float(),
        dim=-1,
    ).mean(dim=1)

    sums = t.new_zeros(
        n_clusters,
        t.shape[-1],
    )

    index = labels[:, None].expand_as(t)

    sums.scatter_add_(
        0,
        index,
        t,
    )

    counts = torch.bincount(
        labels,
        minlength=n_clusters,
    ).to(t.device)

    return {
        "sum": sums,
        "count": counts,
        "sample": t,
    }


def cluster_patch_weights(
        tokens,
        idx,
        pseudo,
        bank,
        temp,
):
    labels = pseudo[idx]

    z = F.normalize(
        tokens,
        dim=-1,
    )

    sums = bank["sum"]
    counts = bank["count"]

    means = (
            sums
            / counts.clamp_min(1).unsqueeze(-1)
    )

    sim = torch.einsum(
        "brh,kh->brk",
        z,
        means,
    )

    cnt = counts[labels]

    # Same-cluster similarity excluding the sample itself
    pos_vec = (
                      sums[labels]
                      - bank["sample"][idx]
              ) / (
                      cnt - 1
              ).clamp_min(1).unsqueeze(-1)

    pos = (
            z * pos_vec.unsqueeze(1)
    ).sum(-1)

    sim = sim.clone()

    sim.scatter_(
        2,
        labels[:, None, None].expand(
            -1,
            z.shape[1],
            1,
        ),
        pos.unsqueeze(-1),
    )

    sim = sim.masked_fill(
        (counts == 0)[None, None, :],
        -1e4,
    )

    omega = torch.softmax(
        sim / temp,
        dim=-1,
    ).gather(
        2,
        labels[:, None, None].expand(
            -1,
            z.shape[1],
            1,
        ),
    ).squeeze(-1)

    omega = torch.where(
        (cnt >= 2)[:, None],
        omega,
        torch.ones_like(omega),
    )

    return omega


# ============================================================
# 7. Proposed Full Model
# ============================================================

class Proposed(nn.Module):

    def __init__(self, d, args, variant):

        super().__init__()

        self.patch = args.window
        self.d = d
        self.variant = variant

        self.keep_ratio = args.keep_ratio
        self.ste_temp = args.ste_temp

        self.encoder = RelationEncoder(
            d=d,
            patch=args.window,
            h=args.token_h,
            qk=args.qk,
            tok=args.token_dim,
            state_channels=args.state_channels,
            state_dim=args.state_dim,
            rank=args.rank,
            attention=(
                "relsoftmax"
                if variant == "relsoftmax"
                else "unified"
            ),
            dynamic=(
                    variant != "no_history"
            ),
        )

        self.read_pred = nn.Parameter(
            torch.randn(args.state_dim) * 0.1
        )

        self.predict = nn.Sequential(
            nn.Linear(
                args.state_channels,
                args.hidden,
            ),
            nn.GELU(),
            nn.Linear(
                args.hidden,
                args.token_dim,
            ),
        )

        self.content = LocalEncoder(
            d,
            args.hidden,
        )

        self.reconstruct = nn.Sequential(
            nn.Linear(
                args.hidden,
                args.hidden,
            ),
            nn.GELU(),
            nn.Linear(
                args.hidden,
                d,
            ),
        )

        self.fuse = nn.Linear(
            args.hidden + args.state_channels,
            args.hidden,
        )

    def to_patches(self, x):

        b, t, d = x.shape

        pad = (-t) % self.patch

        if pad:
            x = F.pad(
                x.transpose(1, 2),
                (0, pad),
            ).transpose(1, 2)

        valid = x.new_ones(
            b,
            t + pad,
            d,
        )

        if pad:
            valid[:, t:, :] = 0

        patches = x.reshape(
            b,
            -1,
            self.patch,
            d,
        )

        valid = valid.reshape(
            b,
            -1,
            self.patch,
            d,
        )

        return patches, valid

    def select_mask(self, score, valid):

        b, r, n = score.shape

        v = valid.reshape(
            b,
            r,
            n,
        ).bool()

        e = score.masked_fill(
            ~v,
            -1e8,
        )

        if self.variant == "local_topk":

            hard = torch.zeros_like(e)
            soft = torch.zeros_like(e)

            for j in range(r):

                kj = max(
                    1,
                    math.ceil(
                        self.keep_ratio
                        * int(v[0, j].sum())
                    ),
                )

                ix = e[:, j].topk(
                    kj,
                    dim=-1,
                ).indices

                hard[:, j].scatter_(
                    1,
                    ix,
                    1.0,
                )

                if self.training:
                    threshold = e[:, j].topk(
                        kj,
                        dim=-1,
                    ).values[:, -1:]

                    soft[:, j] = torch.sigmoid(
                        (
                                e[:, j]
                                - threshold.detach()
                        ) / self.ste_temp
                    )

        else:

            ef = e.reshape(b, -1)

            k = max(
                1,
                math.ceil(
                    self.keep_ratio
                    * int(v[0].sum())
                ),
            )

            ix = ef.topk(
                k,
                dim=-1,
            ).indices

            hardf = torch.zeros_like(ef)

            hardf.scatter_(
                1,
                ix,
                1.0,
            )

            hard = hardf.reshape(
                b,
                r,
                n,
            )

            if self.training:
                threshold = ef.topk(
                    k,
                    dim=-1,
                ).values[:, -1:]

                soft = torch.sigmoid(
                    (
                            ef
                            - threshold.detach()
                    ) / self.ste_temp
                ).reshape(b, r, n)

        if self.training:
            hard = (
                    hard
                    + soft
                    - soft.detach()
            )

        return (
                hard * v
        ).reshape(
            b,
            r,
            self.patch,
            self.d,
        )

    def forward(
            self,
            x,
            idx=None,
            pseudo=None,
            bank=None,
            tau_sel=0.2,
    ):

        patches, valid = self.to_patches(x)

        # Historical relation matching
        full_u, _, local = self.encoder(
            patches,
            valid,
        )

        # Cluster-selective patch weights
        if (
                pseudo is not None
                and bank is not None
                and idx is not None
                and self.variant != "no_tir"
        ):

            omega = cluster_patch_weights(
                full_u,
                idx,
                pseudo,
                bank,
                tau_sel,
            )

        else:

            omega = local.new_ones(
                local.shape[:2]
            )

        # Patch score * position score
        importance = (
                local
                * omega.unsqueeze(-1)
        )

        # Global position selection
        mask = self.select_mask(
            importance,
            valid,
        )

        masked = patches * mask

        # Representation from masked input
        _, state, _ = self.encoder(
            masked,
            valid,
        )

        local_feat = self.content(masked)

        # Intra-patch reconstruction
        target = self.reconstruct(
            local_feat
        )

        mse = (
                (
                        (target - patches).square()
                        * valid
                ).sum()
                / valid.sum().clamp_min(1)
        )

        # Historical relation state reading
        history_read = (
                state * self.read_pred
        ).sum(-1)

        # Predict the next patch relation token
        if state.shape[1] > 1:

            inter = F.mse_loss(
                self.predict(
                    history_read[:, :-1]
                ),
                full_u[:, 1:].detach(),
            )

        else:

            inter = mse.new_zeros(())

        # Sequence-level representation
        position_valid = valid.any(
            dim=-1,
            keepdim=True,
        ).to(local_feat.dtype)

        content_repr = (
                (
                        local_feat * position_valid
                ).sum((1, 2))
                /
                position_valid.sum(
                    (1, 2)
                ).clamp_min(1)
        )

        history_repr = history_read.mean(
            dim=1
        )

        z = F.normalize(
            self.fuse(
                torch.cat(
                    (
                        content_repr,
                        history_repr,
                    ),
                    dim=-1,
                )
            ),
            dim=-1,
        )

        return (
            z,
            full_u,
            mse,
            inter,
            mask,
            omega,
        )


# ============================================================
# 8. Cluster-guided contrastive loss
# ============================================================

def contrastive(z, labels, temp):
    if len(z) < 2:
        return z.new_zeros(())

    sim = (
                  z @ z.T
          ) / temp

    eye = torch.eye(
        len(z),
        dtype=torch.bool,
        device=z.device,
    )

    pos = (
            labels[:, None]
            .eq(labels[None, :])
            & ~eye
    )

    valid = pos.any(-1)

    if not bool(valid.any()):
        return z.new_zeros(())

    positives = torch.logsumexp(
        sim.masked_fill(
            ~pos,
            -1e4,
        ),
        dim=1,
    )

    all_others = torch.logsumexp(
        sim.masked_fill(
            eye,
            -1e4,
        ),
        dim=1,
    )

    return -(
            positives[valid]
            - all_others[valid]
    ).mean()


# ============================================================
# 9. Feature extraction
# ============================================================

def predict_all(
        model,
        loader,
        N,
        device,
        pseudo=None,
        bank=None,
        tau_sel=0.2,
):
    model.eval()

    Z = [None] * N
    U = [None] * N
    keep = [None] * N

    patch_keep = [None] * N
    patch_omega = [None] * N

    with torch.no_grad():

        for x, ix in loader:

            ix_dev = ix.to(device)

            z, u, _, _, mask, omega = model(
                x.to(device),
                ix_dev,
                pseudo,
                bank,
                tau_sel,
            )

            for j, original in enumerate(
                    ix.tolist()
            ):
                Z[original] = z[j].cpu()
                U[original] = u[j].cpu()

                keep[original] = float(
                    mask[j].mean().item()
                )

                patch_keep[original] = (
                    mask[j]
                    .sum(dim=(1, 2))
                    .cpu()
                    .numpy()
                )

                patch_omega[original] = (
                    omega[j]
                    .cpu()
                    .numpy()
                )

    return (
        torch.stack(Z),
        torch.stack(U),
        np.asarray(keep),
        np.stack(patch_keep),
        np.stack(patch_omega),
    )


# ============================================================
# 10. Clustering evaluation
# ============================================================

def evaluate_metrics(y, p):
    true_vals = np.unique(y)
    pred_vals = np.unique(p)

    mat = np.array([
        [
            (p == a).dot(
                (y == b).astype(int)
            )
            for b in true_vals
        ]
        for a in pred_vals
    ])

    row, col = linear_sum_assignment(
        -mat
    )

    mapping = {
        pred_vals[a]: true_vals[b]
        for a, b in zip(row, col)
    }

    mapped = np.array([
        mapping.get(
            a,
            true_vals[0],
        )
        for a in p
    ])

    return {
        "ACC": float(
            np.mean(y == mapped)
        ),
        "F1": float(
            f1_score(
                y,
                mapped,
                average="macro",
                zero_division=0,
            )
        ),
        "NMI": float(
            normalized_mutual_info_score(
                y,
                p,
            )
        ),
        "ARI": float(
            adjusted_rand_score(
                y,
                p,
            )
        ),
    }


# ============================================================
# 11. Training proposed model
# ============================================================

def proposed_seed(
        x,
        y,
        args,
        variant,
        seed,
        device,
        destination,
):
    seed_everything(seed)

    n, t, d = x.shape

    k = len(np.unique(y))

    ds = IndexedDataset(x)

    train = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    full = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = Proposed(
        d,
        args,
        variant,
    ).to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    pseudo = None
    bank = None
    history = []

    for ep in range(
            1,
            args.epochs + 1,
    ):

        model.train()

        acc = np.zeros(4)
        seen = 0

        start = time.time()

        for batch, idx in train:

            batch = batch.to(device)
            idx = idx.to(device)

            optim.zero_grad(
                set_to_none=True
            )

            z, _, li, le, _, _ = model(
                batch,
                idx,
                pseudo,
                bank,
                args.tau_sel,
            )

            if (
                    pseudo is not None
                    and args.gamma > 0
            ):

                lc = contrastive(
                    z,
                    pseudo[idx],
                    args.tau_contra,
                )

            else:

                lc = li.new_zeros(())

            inter_weight = (
                0.0
                if variant == "no_inter"
                else args.lambda_inter
            )

            loss = (
                    args.lambda_intra * li
                    + inter_weight * le
                    + args.gamma * lc
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss: "
                    f"{variant}, ep={ep}"
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                args.grad_clip,
            )

            optim.step()

            acc += np.array([
                loss.item(),
                li.item(),
                le.item(),
                lc.item(),
            ]) * len(batch)

            seen += len(batch)

        # Dynamic pseudo-label update
        if (
                ep >= args.warmup
                and (
                ep == args.warmup
                or ep % args.cluster_every == 0
        )
        ):
            z_all, tok_all, _, _, _ = predict_all(
                model,
                full,
                n,
                device,
                pseudo,
                bank,
                args.tau_sel,
            )

            labels = KMeans(
                n_clusters=k,
                n_init=10,
                random_state=seed + ep,
            ).fit_predict(
                z_all.numpy()
            ).astype(np.int64)

            pseudo = torch.tensor(
                labels,
                dtype=torch.long,
                device=device,
            )

            fresh = token_bank(
                tok_all,
                torch.from_numpy(labels),
                k,
            )

            bank = {
                key: val.to(device)
                for key, val in fresh.items()
            }

        if (
                ep == 1
                or ep % args.log_every == 0
                or ep == args.epochs
        ):
            v = acc / max(seen, 1)

            print(
                f"      {variant} "
                f"ep={ep:3d}/{args.epochs} "
                f"total={v[0]:.4f} "
                f"intra={v[1]:.4f} "
                f"inter={v[2]:.4f} "
                f"contra={v[3]:.4f} "
                f"dt={time.time() - start:.1f}s",
                flush=True,
            )

            history.append({
                "epoch": ep,
                "total": v[0],
                "intra": v[1],
                "inter": v[2],
                "contra": v[3],
            })

    # Final representation
    z_all, tok_all, keep, patch_keep, patch_omega = (
        predict_all(
            model,
            full,
            n,
            device,
            pseudo,
            bank,
            args.tau_sel,
        )
    )

    pred = KMeans(
        n_clusters=k,
        n_init=20,
        random_state=seed,
    ).fit_predict(
        z_all.numpy()
    )

    score = evaluate_metrics(
        y,
        pred,
    )

    torch.save(
        {
            "model": model.state_dict(),
            "config": vars(args),
            "variant": variant,
        },
        destination / "model.pt",
    )

    np.savez_compressed(
        destination / "outputs.npz",
        z=z_all.numpy(),
        full_tokens=tok_all.numpy(),
        pseudo=pred,
        y=y,
        keep=keep,
        patch_keep=patch_keep,
        patch_omega=patch_omega,
    )

    (
            destination / "train_log.json"
    ).write_text(
        json.dumps(
            history,
            indent=2,
        ),
        encoding="utf8",
    )

    return score


# ============================================================
# 12. EMTC-style baseline
# ============================================================

class LegacyRelations(nn.Module):

    def __init__(
            self,
            d,
            w,
            h,
            qk,
    ):

        super().__init__()

        self.d = d
        self.w = w
        self.h = h

        self.conv = nn.Conv1d(
            d,
            d * h,
            3,
            padding=1,
            groups=d,
        )

        self.q = nn.Linear(
            h,
            qk,
            bias=False,
        )

        self.k = nn.Linear(
            h,
            qk,
            bias=False,
        )

        self.logits = nn.Parameter(
            torch.zeros(4)
        )

        ids = torch.arange(d * w)

        t = ids // d
        v = ids % d

        mask = torch.stack([

            (t[:, None] == t[None, :])
            & (v[:, None] == v[None, :]),

            (t[:, None] == t[None, :])
            & (v[:, None] != v[None, :]),

            (t[:, None] != t[None, :])
            & (v[:, None] == v[None, :]),

            (t[:, None] != t[None, :])
            & (v[:, None] != v[None, :]),

        ])

        self.register_buffer(
            "relation_mask",
            mask,
            persistent=False,
        )

    def forward(self, x):

        b, w, d = x.shape

        v = F.gelu(
            self.conv(
                x.transpose(1, 2)
            )
        )

        v = (
            v.view(b, d, self.h, w)
            .permute(0, 3, 1, 2)
            .reshape(b, w * d, self.h)
        )

        e = (
                    self.q(v)
                    @ self.k(v).transpose(1, 2)
            ) / math.sqrt(
            self.q.out_features
        )

        active = self.relation_mask.any(
            dim=(1, 2)
        )

        pi = torch.softmax(
            self.logits.masked_fill(
                ~active,
                -1e4,
            ),
            dim=0,
        )

        attn = torch.zeros_like(e)

        for j in range(4):

            if not bool(active[j]):
                continue

            m = self.relation_mask[j].unsqueeze(0)

            mf = m.to(e.dtype)

            cnt = mf.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(1)

            mean = (
                    (e * mf).sum(
                        dim=-1,
                        keepdim=True,
                    ) / cnt
            )

            var = (
                    (
                            (e - mean).square()
                            * mf
                    ).sum(
                        dim=-1,
                        keepdim=True,
                    ) / cnt
            )

            normalized = (
                                 e - mean
                         ) / (
                                 var + 1e-6
                         ).sqrt()

            ac = torch.softmax(
                normalized.masked_fill(
                    ~m,
                    -1e4,
                ),
                dim=-1,
            )

            attn = (
                    attn
                    + pi[j] * ac
            )

        return (
            (attn @ v).reshape(
                b,
                w,
                d,
                self.h,
            ),
            pi,
        )


def make_mlp(
        inp,
        out,
        hidden,
        n_layers,
):
    layers = []
    dim = inp

    for _ in range(n_layers - 1):
        layers.extend([
            nn.Linear(dim, hidden),
            nn.GELU(),
        ])

        dim = hidden

    layers.append(
        nn.Linear(dim, out)
    )

    return nn.Sequential(*layers)


class LegacyEMTC(nn.Module):

    def __init__(
            self,
            d,
            w,
            stride,
            args,
    ):

        super().__init__()

        self.w = w
        self.stride = stride

        self.keep_ratio = args.keep_ratio
        self.ste_temp = args.ste_temp

        self.rel = LegacyRelations(
            d,
            w,
            args.token_h,
            args.qk,
        )

        self.views = nn.ModuleList([
            LocalEncoder(
                d,
                args.hidden,
            )
            for _ in range(args.views)
        ])

        self.recon = nn.ModuleList([
            make_mlp(
                args.hidden,
                d,
                args.hidden,
                6,
            )
            for _ in range(args.views)
        ])

        self.cross = nn.ModuleDict({

            f"{i}_{j}": make_mlp(
                args.hidden,
                args.hidden,
                args.hidden,
                4,
            )

            for i in range(args.views)
            for j in range(args.views)
            if i != j

        })

    def forward(self, x):

        win = (
            x.unfold(
                1,
                self.w,
                self.stride,
            )
            .permute(0, 1, 3, 2)
            .contiguous()
        )

        b, r, w, d = win.shape

        features = []

        reconstruction = x.new_zeros(())
        cross_loss = x.new_zeros(())
        pi_total = x.new_zeros(4)

        for j in range(r):

            p = win[:, j]

            s, pi = self.rel(p)

            pi_total = pi_total + pi

            score = (
                s.square()
                .mean(dim=-1)
                .add(1e-12)
                .sqrt()
                .reshape(b, -1)
            )

            k = max(
                1,
                math.ceil(
                    self.keep_ratio * w * d
                ),
            )

            ix = score.topk(
                k,
                dim=-1,
            ).indices

            hard = torch.zeros_like(score)

            hard.scatter_(
                1,
                ix,
                1.0,
            )

            if self.training:
                cutoff = score.topk(
                    k,
                    dim=-1,
                ).values[:, -1:]

                soft = torch.sigmoid(
                    (
                            score
                            - cutoff.detach()
                    ) / self.ste_temp
                )

                hard = (
                        hard
                        + soft
                        - soft.detach()
                )

            masked = (
                    p * hard.reshape(
                b,
                w,
                d,
            )
            )

            representations = [
                enc(
                    masked.unsqueeze(1)
                ).squeeze(1)
                for enc in self.views
            ]

            for view, feat in enumerate(
                    representations
            ):
                reconstruction = (
                        reconstruction
                        + F.mse_loss(
                    self.recon[view](feat),
                    p,
                )
                )

            for a in range(
                    len(representations)
            ):

                for c in range(
                        a + 1,
                        len(representations),
                ):
                    cross_loss = (
                            cross_loss
                            + F.mse_loss(
                        self.cross[
                            f"{a}_{c}"
                        ](
                            representations[a]
                        ),
                        representations[c],
                    )
                            + F.mse_loss(
                        self.cross[
                            f"{c}_{a}"
                        ](
                            representations[c]
                        ),
                        representations[a],
                    )
                    )

            pooled = [
                f.mean(dim=1)
                for f in representations
            ]

            features.append(
                torch.stack(pooled).mean(0)
            )

        nv = len(self.views)

        reconstruction = (
                reconstruction / (r * nv)
        )

        cross_loss = (
                cross_loss
                / (
                        r
                        * nv
                        * max(nv - 1, 1)
                )
        )

        return (
            torch.stack(
                features,
                dim=1,
            ),
            reconstruction,
            cross_loss,
            pi_total / r,
        )


# ============================================================
# 13. State-transition distance and K-medoids
# ============================================================

def state_transition_distance(h, lam):
    state = torch.cdist(
        h.transpose(0, 1),
        h.transpose(0, 1),
    ).mean(0)

    if h.shape[1] == 1:
        return state

    transition = (
            h[:, 1:] - h[:, :-1]
    )

    distance = torch.cdist(
        transition.transpose(0, 1),
        transition.transpose(0, 1),
    ).mean(0)

    return (
            state
            + lam * distance
    )


def state_transition_numpy(h, lam):
    ht = torch.from_numpy(
        np.asarray(h)
    ).float()

    return state_transition_distance(
        ht,
        lam,
    ).numpy()


def kmedoids(
        distance,
        k,
        seed,
        max_iter=50,
        n_init=3,
):
    n = len(distance)

    rng = np.random.default_rng(seed)

    best = None
    best_cost = float("inf")

    for _ in range(n_init):

        med = rng.choice(
            n,
            k,
            replace=False,
        )

        for _ in range(max_iter):

            labels = distance[
                :,
                med,
            ].argmin(axis=1)

            nxt = med.copy()

            for c in range(k):

                ids = np.flatnonzero(
                    labels == c
                )

                if len(ids) == 0:

                    farthest = np.argsort(
                        distance[:, med].min(
                            axis=1
                        )
                    )[::-1]

                    nxt[c] = next(
                        int(v)
                        for v in farthest
                        if v not in nxt
                    )

                else:

                    dd = distance[
                        np.ix_(ids, ids)
                    ]

                    nxt[c] = ids[
                        np.argmin(
                            dd.sum(axis=1)
                        )
                    ]

            if np.array_equal(
                    nxt,
                    med,
            ):
                break

            med = nxt

        labels = distance[
            :,
            med,
        ].argmin(axis=1)

        cost = distance[
            np.arange(n),
            med[labels],
        ].sum()

        if cost < best_cost:
            best_cost = cost
            best = labels.copy()

    return best


def contrastive_from_distance(
        dist,
        labels,
        tau,
):
    n = len(labels)

    if n < 2:
        return dist.new_zeros(())

    eye = torch.eye(
        n,
        device=dist.device,
        dtype=torch.bool,
    )

    positives = (
            labels[:, None].eq(
                labels[None, :]
            )
            & ~eye
    )

    valid = positives.any(
        dim=1
    )

    if not bool(valid.any()):
        return dist.new_zeros(())

    logits = -dist / tau

    p = torch.logsumexp(
        logits.masked_fill(
            ~positives,
            -1e4,
        ),
        dim=-1,
    )

    q = torch.logsumexp(
        logits.masked_fill(
            eye,
            -1e4,
        ),
        dim=-1,
    )

    return -(
            p[valid] - q[valid]
    ).mean()


# ============================================================
# 14. Baseline feature extraction and training
# ============================================================

def extract_legacy(
        model,
        loader,
        device,
        n,
):
    model.eval()

    H = [None] * n

    with torch.no_grad():

        for xx, ii in loader:

            h, _, _, _ = model(
                xx.to(device)
            )

            for j, sid in enumerate(
                    ii.tolist()
            ):
                H[sid] = h[j].cpu()

    return torch.stack(H)


def legacy_seed(
        x,
        y,
        args,
        seed,
        device,
        destination,
        matched=False,
):
    seed_everything(seed)

    n, t, d = x.shape
    k = len(np.unique(y))

    if matched:

        w = args.window
        stride = args.window

    else:

        w = args.baseline_window
        stride = args.baseline_stride

    if w > t:
        raise ValueError(
            f"Legacy window={w} exceeds T={t}"
        )

    ds = IndexedDataset(x)

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    eval_dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = LegacyEMTC(
        d,
        w,
        stride,
        args,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    pseudo = None
    logs = []

    for ep in range(
            1,
            args.epochs + 1,
    ):

        model.train()

        loss_sum = np.zeros(4)
        total = 0

        for batch, ids in dl:

            batch = batch.to(device)
            ids = ids.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            h, li, le, pi = model(batch)

            if pseudo is not None:

                lc = contrastive_from_distance(
                    state_transition_distance(
                        h,
                        args.lambda_trans,
                    ),
                    pseudo[ids],
                    args.tau_contra,
                )

            else:

                lc = li.new_zeros(())

            loss = (
                    args.lambda_intra * li
                    + args.lambda_inter * le
                    + args.gamma * lc
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {ep}"
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                args.grad_clip,
            )

            optimizer.step()

            loss_sum += np.array([
                loss.item(),
                li.item(),
                le.item(),
                lc.item(),
            ]) * len(batch)

            total += len(batch)

        if (
                ep >= args.warmup
                and (
                ep == args.warmup
                or ep % args.cluster_every == 0
        )
        ):
            hh = extract_legacy(
                model,
                eval_dl,
                device,
                n,
            ).numpy()

            dis = state_transition_numpy(
                hh,
                args.lambda_trans,
            )

            plabels = kmedoids(
                dis,
                k,
                seed + ep,
            )

            pseudo = torch.tensor(
                plabels,
                dtype=torch.long,
                device=device,
            )

        if (
                ep == 1
                or ep == args.epochs
                or ep % args.log_every == 0
        ):
            vals = (
                    loss_sum / max(total, 1)
            )

            print(
                f"      baseline "
                f"ep={ep:3d}/{args.epochs} "
                f"loss={vals[0]:.4f} "
                f"intra={vals[1]:.4f} "
                f"inter={vals[2]:.4f} "
                f"contra={vals[3]:.4f}",
                flush=True,
            )

            logs.append({
                "epoch": ep,
                "loss": vals[0],
                "intra": vals[1],
                "inter": vals[2],
                "contra": vals[3],
            })

    features = extract_legacy(
        model,
        eval_dl,
        device,
        n,
    ).numpy()

    dis = state_transition_numpy(
        features,
        args.lambda_trans,
    )

    pred_med = kmedoids(
        dis,
        k,
        seed,
    )

    pred_km = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=20,
    ).fit_predict(
        features.mean(axis=1)
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "variant": (
                "legacy_matched"
                if matched
                else "legacy"
            ),
            "config": vars(args),
        },
        destination / "model.pt",
    )

    np.savez_compressed(
        destination / "outputs.npz",
        h=features,
        y=y,
        pred_kmedoids=pred_med,
        pred_kmeans=pred_km,
    )

    (
            destination / "train_log.json"
    ).write_text(
        json.dumps(
            logs,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
            destination / "kmeans_metrics.json"
    ).write_text(
        json.dumps(
            evaluate_metrics(
                y,
                pred_km,
            ),
            indent=2,
        ),
        encoding="utf8",
    )

    return evaluate_metrics(
        y,
        pred_med,
    )


