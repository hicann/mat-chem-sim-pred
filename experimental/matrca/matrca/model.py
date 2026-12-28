# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Differentiable tabular surrogate models (PyTorch, NPU / GPU / CPU).

Two architectures:

* ``mlp`` – standardised continuous inputs + one-hot categoricals → MLP.
* ``ft_transformer`` – FT-Transformer (Gorishniy et al., 2021): every feature
  becomes a token, a Transformer encoder mixes them, the [CLS] token predicts.

All preprocessing is done with tensors on the device, so the surrogate is
differentiable with respect to raw continuous inputs. The explanation,
causal-discovery and counterfactual modules call :meth:`predict_tensor`
directly on device-resident batches.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .device import select_device


class MLPNet(nn.Module):
    """Plain MLP over [standardised continuous, one-hot categorical]."""

    def __init__(self, n_cont, cat_cards, hidden=(64, 32), dropout=0.0):
        super().__init__()
        self.cat_cards = list(cat_cards)
        layers, prev = [], n_cont + sum(self.cat_cards)
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.SiLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_cont, x_cat):
        parts = [x_cont]
        for j, card in enumerate(self.cat_cards):
            parts.append(F.one_hot(x_cat[:, j], card).to(x_cont.dtype))
        return self.net(torch.cat(parts, dim=1)).squeeze(-1)


class FTTransformerNet(nn.Module):
    """Feature-tokenizer Transformer for mixed tabular inputs."""

    def __init__(self, n_cont, cat_cards, d_token=32, n_layers=2, n_heads=4, dropout=0.0):
        super().__init__()
        self.cont_weight = nn.Parameter(torch.randn(n_cont, d_token) * 0.1)
        self.cont_bias = nn.Parameter(torch.zeros(n_cont, d_token))
        cards = list(cat_cards)
        offsets = np.concatenate([[0], np.cumsum(cards)[:-1]]) if cards else np.zeros(0)
        self.register_buffer("cat_offsets", torch.as_tensor(offsets, dtype=torch.long))
        self.cat_embed = nn.Embedding(max(1, int(sum(cards))), d_token)
        self.n_cat = len(cards)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
        layer = nn.TransformerEncoderLayer(d_token, n_heads, dim_feedforward=2 * d_token,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x_cont, x_cat):
        tokens = [x_cont.unsqueeze(-1) * self.cont_weight + self.cont_bias]
        if self.n_cat:
            tokens.append(self.cat_embed(x_cat + self.cat_offsets))
        seq = torch.cat([self.cls.expand(x_cont.shape[0], -1, -1)] + tokens, dim=1)
        return self.head(self.encoder(seq)[:, 0]).squeeze(-1)


class TabularSurrogate:
    """sklearn-style wrapper: ``fit`` / ``predict`` / ``score`` plus tensor-level ``predict_tensor``.

    Inputs are raw feature matrices in domain order; categorical columns hold
    integer codes.
    """

    def __init__(self, feature_names, cat_cards, arch="mlp", hidden=(64, 32), d_token=32,
                 n_layers=2, n_heads=4, dropout=0.0, lr=1e-3, weight_decay=1e-3,
                 max_epochs=3000, patience=200, val_fraction=0.15, batch_size=0,
                 device="auto", seed=42, predict_chunk=131072):
        self.feature_names = list(feature_names)
        self.cat_cards = dict(cat_cards)
        self.arch = arch
        self.hparams = {"hidden": list(hidden), "d_token": d_token, "n_layers": n_layers,
                        "n_heads": n_heads, "dropout": dropout}
        self.lr, self.weight_decay = lr, weight_decay
        self.max_epochs, self.patience = max_epochs, patience
        self.val_fraction, self.batch_size = val_fraction, batch_size
        self.device = select_device(device)
        self.seed = seed
        self.predict_chunk = predict_chunk
        self.cat_idx = [i for i, n in enumerate(self.feature_names) if n in self.cat_cards]
        self.cont_idx = [i for i, n in enumerate(self.feature_names) if n not in self.cat_cards]
        self.net = None
        self.best_epoch = None
        self.categories = {}
        self._stats = None
        self._mu = None
        self._sigma = None
        self._cont_t = None
        self._cat_t = None
        self._card_t = None

    @classmethod
    def load(cls, path, device="auto"):
        """Load a model saved by :meth:`save` onto the selected device."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        hp = ckpt["hparams"]
        model = cls(ckpt["feature_names"], ckpt["cat_cards"], arch=ckpt["arch"], hidden=hp["hidden"],
                    d_token=hp["d_token"], n_layers=hp["n_layers"], n_heads=hp["n_heads"],
                    dropout=hp["dropout"], device=device, seed=ckpt["seed"])
        st = ckpt["stats"]
        model._set_stats(st["mu"], st["sigma"], st["y_mu"], st["y_sigma"])
        model.categories = ckpt.get("categories", {})
        model.net = model._build_net()
        model.net.load_state_dict(ckpt["state_dict"])
        model.net.to(model.device).eval()
        return model

    def fit(self, features, y):
        """Train with AdamW + early stopping on an internal validation split."""
        arr = self._as_array(features)
        y = np.asarray(y, dtype=np.float64).ravel()
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        perm = rng.permutation(len(y))
        n_val = max(1, int(len(y) * self.val_fraction))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
        if tr_idx.size == 0:
            raise ValueError("Validation split leaves no training rows")
        # Fit normalization on training rows only, then apply it to both splits.
        cont = arr[np.ix_(tr_idx, self.cont_idx)].astype(np.float64)
        train_y = y[tr_idx]
        self._set_stats(cont.mean(0), cont.std(0) + 1e-6, train_y.mean(), train_y.std() + 1e-6)

        x_all = torch.as_tensor(arr, device=self.device)
        xc, xk = self._split(x_all)
        y_all = torch.as_tensor(((y - self._stats["y_mu"]) / self._stats["y_sigma"]).astype(np.float32),
                                device=self.device)
        tr = torch.as_tensor(tr_idx, device=self.device)
        va = torch.as_tensor(va_idx, device=self.device)
        self.net = self._build_net().to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bs = self.batch_size if self.batch_size and self.batch_size < len(tr_idx) else len(tr_idx)
        best, best_state, wait = float("inf"), None, 0
        gen = torch.Generator().manual_seed(self.seed)
        for epoch in range(self.max_epochs):
            self.net.train()
            order = tr[torch.randperm(len(tr_idx), generator=gen).to(self.device)] if bs < len(tr_idx) else tr
            for start in range(0, len(tr_idx), bs):
                idx = order[start:start + bs]
                opt.zero_grad()
                loss = F.mse_loss(self.net(xc[idx], xk[idx]), y_all[idx])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val = float(F.mse_loss(self.net(xc[va], xk[va]), y_all[va]).item())
            if val < best - 1e-6:
                best, wait, self.best_epoch = val, 0, epoch
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict_tensor(self, x):
        """Predict from a raw-unit tensor already on ``self.device``; differentiable; returns target units."""
        xc, xk = self._split(x)
        return self.net(xc, xk) * self._stats["y_sigma"] + self._stats["y_mu"]

    def predict_batched(self, x):
        """``predict_tensor`` without gradients, chunked to bound device memory."""
        outs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], self.predict_chunk):
                outs.append(self.predict_tensor(x[start:start + self.predict_chunk]))
        return torch.cat(outs) if outs else torch.zeros(0, device=x.device)

    def predict(self, features):
        """Predict from DataFrame / Series / array; returns float64 numpy."""
        if self.net is None:
            raise RuntimeError("Model is not fitted")
        x = torch.as_tensor(self._as_array(features), device=self.device)
        return self.predict_batched(x).float().cpu().numpy().astype(np.float64)

    def score(self, features, y):
        """R² for one target per sample, supplied as (n,) or (n, 1)."""
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        pred = self.predict(features)
        if y.shape != pred.shape:
            raise ValueError(f"Expected one target per prediction, got {y.shape} for {pred.shape}")
        # A one-row test split also has zero variance. Score exact matches only.
        if y.size and np.all(y == y[0]):
            return float(np.all(y == pred))
        return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    def save(self, path):
        """Save weights and preprocessing (CPU tensors, device independent)."""
        torch.save({"feature_names": self.feature_names, "cat_cards": self.cat_cards, "arch": self.arch,
                    "hparams": self.hparams, "seed": self.seed, "stats": self._stats,
                    "categories": self.categories,
                    "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()}}, path)

    def _build_net(self):
        cards = [self.cat_cards[self.feature_names[i]] for i in self.cat_idx]
        hp = self.hparams
        if self.arch == "mlp":
            return MLPNet(len(self.cont_idx), cards, hp["hidden"], hp["dropout"])
        if self.arch == "ft_transformer":
            return FTTransformerNet(len(self.cont_idx), cards, hp["d_token"], hp["n_layers"],
                                    hp["n_heads"], hp["dropout"])
        raise ValueError(f"Unknown arch {self.arch!r}; use mlp or ft_transformer")

    def _set_stats(self, mu, sigma, y_mu, y_sigma):
        self._stats = {"mu": np.asarray(mu, dtype=np.float32), "sigma": np.asarray(sigma, dtype=np.float32),
                       "y_mu": float(y_mu), "y_sigma": float(y_sigma)}
        self._mu = torch.as_tensor(self._stats["mu"], device=self.device)
        self._sigma = torch.as_tensor(self._stats["sigma"], device=self.device)
        self._cont_t = torch.as_tensor(self.cont_idx, dtype=torch.long, device=self.device)
        self._cat_t = torch.as_tensor(self.cat_idx, dtype=torch.long, device=self.device)
        self._card_t = torch.as_tensor([self.cat_cards[self.feature_names[i]] for i in self.cat_idx],
                                       dtype=torch.long, device=self.device)

    def _split(self, x):
        x = x.to(torch.float32)
        x_cont = (x.index_select(1, self._cont_t) - self._mu) / self._sigma
        if self.cat_idx:
            codes = torch.round(x.index_select(1, self._cat_t)).long()
            x_cat = torch.minimum(torch.clamp(codes, min=0), self._card_t - 1)
        else:
            x_cat = torch.zeros(x.shape[0], 0, dtype=torch.long, device=x.device)
        return x_cont, x_cat

    def _as_array(self, features):
        if isinstance(features, pd.DataFrame):
            return features[self.feature_names].to_numpy(dtype=np.float32)
        if isinstance(features, pd.Series):
            return features[self.feature_names].to_numpy(dtype=np.float32).reshape(1, -1)
        arr = np.asarray(features, dtype=np.float32)
        return arr.reshape(1, -1) if arr.ndim == 1 else arr
