"""scGen reference baseline for the perturbation trial — RUN IN AN ISOLATED ENV.

scGen pins its own scvi-tools and MUST NOT be installed into `neural_nmf_env`
(it would clobber the editable fork, like the pertpy/jax incident). Set up once:

    mamba create -n scgen_env python=3.10 -y
    mamba run -n scgen_env pip install scgen                                  # deps
    mamba run -n scgen_env pip install --no-deps -U git+https://github.com/theislab/scgen.git
    # (PyPI scgen 2.1.0 imports the long-removed `scvi._compat`; the git head, 2.1.1,
    #  works with modern scvi-tools 1.x — install it over the PyPI deps.)

Then run (GPU) — perturbation_trial.ipynb triggers this via subprocess, but it
also runs standalone:

    mamba run -n scgen_env python notebooks/run_scgen_reference.py

Trains on the SAME genes + DEG list as the notebook by reading the sidecar
`figures/perturbation_trial/scgen_inputs.json` (var_names + deg_names) that the
notebook writes in its prep cell — so scGen is scored on the identical gene set,
not an independently re-derived HVG/DEG pass. Writes, all aligned to var_names:
    scgen_pred.h5ad          per-cell predicted stim (log-norm)  -> UMAP / violin
    scgen_pred_mean.npy      per-gene predicted mean (log-norm)  -> reg-mean / R^2
    scgen_real_stim_mean.npy per-gene real-stim mean (log-norm)
    scgen_reference.csv      R^2(all) + R^2(top-100 DEG)
    scgen_reference_regmean.png

scGen is a Gaussian VAE (Normal mean, MSE) on log-normalized data, n_latent=100,
n_hidden=800 — the reason it reaches R²≈0.98 where our 10-dim NB models cannot.
"""
from __future__ import annotations

import os
# The Jupyter kernel exports MPLBACKEND=module://matplotlib_inline.backend_inline; this env
# has no matplotlib_inline, so force a headless backend BEFORE scanpy imports matplotlib.
os.environ["MPLBACKEND"] = "Agg"

import json
from pathlib import Path

import numpy as np
import scanpy as sc
import scgen
from scipy import stats

# --- Compat shim: scgen 2.1.1's SCGENVAE.inference emits the legacy latent keys
#     (z / qz_m / qz_v) it was written for; modern scvi-tools (1.3.x) get_latent_representation
#     expects a "qz" Distribution and returns None for qzv otherwise (AttributeError in predict()).
#     Add the "qz" key so model.predict()'s latent arithmetic works without downgrading the stack. ---
import torch
from torch.distributions import Normal as _Normal
from scgen._scgenvae import SCGENVAE as _SCGENVAE

_orig_inference = _SCGENVAE.inference


def _inference_with_qz(self, x):
    out = _orig_inference(self, x)
    if "qz" not in out and out.get("qz_m") is not None and out.get("qz_v") is not None:
        out["qz"] = _Normal(out["qz_m"], out["qz_v"].sqrt())
    return out


_SCGENVAE.inference = _inference_with_qz

# ---- Config: mirror perturbation_trial.ipynb ----
NB_DIR = Path(__file__).resolve().parent
DATA_DIR = NB_DIR / "data"
OUT_DIR = NB_DIR.parent / "figures" / "perturbation_trial"
OUT_DIR.mkdir(parents=True, exist_ok=True)
KANG_PATH = DATA_DIR / "kang_2018.h5ad"
INPUTS_JSON = OUT_DIR / "scgen_inputs.json"

HELD_OUT = "CD4 T cells"
COND_KEY, CTRL, STIM, CT_KEY = "condition", "control", "stimulated", "cell_type"
SEED = 42
MAX_EPOCHS = 100

sc.settings.verbosity = 1


def _pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for cand in cands:
        if cand in low:
            return low[cand]
    return None


def main():
    # --- shared gene set + DEG list from the notebook (guarantees same eval genes) ---
    assert INPUTS_JSON.exists(), (
        f"{INPUTS_JSON} missing — run the perturbation_trial.ipynb prep cell first "
        "(it writes var_names + deg_names for scGen to train on the same genes)."
    )
    inp = json.loads(INPUTS_JSON.read_text())
    var_names = [str(g) for g in inp["var_names"]]
    deg_names = [str(g) for g in inp["deg_names"]]

    adata = sc.read_h5ad(KANG_PATH)

    # --- normalize obs schema to {condition, cell_type} (same logic as the notebook) ---
    cond_col = _pick(adata.obs.columns, "condition", "label", "stim", "cond")
    ct_col = _pick(adata.obs.columns, "cell_type", "celltype", "cell", "cell_abbr")
    assert cond_col and ct_col, f"cond={cond_col} ct={ct_col}"
    cmap = {}
    for v in adata.obs[cond_col].unique():
        s = str(v).lower()
        if s.startswith(("ctrl", "control")) or s == "0" or "unstim" in s:
            cmap[v] = CTRL
        elif s.startswith("stim") or "ifn" in s or s == "1":
            cmap[v] = STIM
        else:
            cmap[v] = str(v)
    adata.obs[COND_KEY] = adata.obs[cond_col].map(cmap).astype("category")
    adata.obs[CT_KEY] = adata.obs[ct_col].astype(str).astype("category")
    assert HELD_OUT in list(adata.obs[CT_KEY].cat.categories)

    # --- subset to the notebook's HVG set (same order), then log-norm (scGen works on log-norm .X) ---
    missing = [g for g in var_names if g not in set(adata.var_names)]
    assert not missing, f"{len(missing)} notebook genes absent from Kang h5ad, e.g. {missing[:5]}"
    adata = adata[:, var_names].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    var_index = {g: i for i, g in enumerate(adata.var_names)}
    deg_idx = np.array([var_index[g] for g in deg_names if g in var_index])

    # --- hold out CD4 T stimulated, train scGen ---
    held_stim = ((adata.obs[CT_KEY] == HELD_OUT) & (adata.obs[COND_KEY] == STIM)).to_numpy()
    train = adata[~held_stim].copy()
    scgen.SCGEN.setup_anndata(train, batch_key=COND_KEY, labels_key=CT_KEY)
    scgen.SCGEN.seed = SEED
    model = scgen.SCGEN(train)
    try:
        model.train(max_epochs=MAX_EPOCHS, batch_size=32,
                    early_stopping=True, early_stopping_patience=25)
    except TypeError:
        model.train(max_epochs=MAX_EPOCHS)

    # scgen>=2.1.1 (git) returns a single AnnData; older PyPI 2.1.0 returned (pred, delta)
    _out = model.predict(ctrl_key=CTRL, stim_key=STIM, celltype_to_predict=HELD_OUT)
    pred = _out[0] if isinstance(_out, tuple) else _out

    # --- align prediction to var_names + persist per-cell predictions and means ---
    pred = pred[:, adata.var_names].copy()
    real_stim = adata[(adata.obs[CT_KEY] == HELD_OUT) & (adata.obs[COND_KEY] == STIM)]
    x = np.asarray(real_stim.X.mean(0)).ravel()          # real stimulated mean per gene
    y = np.asarray(pred.X.mean(0)).ravel()               # predicted mean per gene

    pred.write_h5ad(OUT_DIR / "scgen_pred.h5ad")
    np.save(OUT_DIR / "scgen_pred_mean.npy", y)
    np.save(OUT_DIR / "scgen_real_stim_mean.npy", x)

    # --- scGen reg-mean R² (linregress r_value**2 of per-gene means), all + top-100 DEG ---
    r2_all = float(stats.linregress(x, y).rvalue ** 2)
    r2_deg = float(stats.linregress(x[deg_idx], y[deg_idx]).rvalue ** 2)
    print(f"scGen  R2_all={r2_all:.3f}  R2_deg={r2_deg:.3f}  (n_latent=100)")

    import pandas as pd
    pd.DataFrame([dict(model="scgen", held_out=HELD_OUT, n_latent=100,
                       r2_all=round(r2_all, 4), r2_deg=round(r2_deg, 4))]
                 ).to_csv(OUT_DIR / "scgen_reference.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(x, y, s=6, alpha=0.4, color="#9aa0a6", label="all genes", rasterized=True)
    ax.scatter(x[deg_idx], y[deg_idx], s=14, alpha=0.8, color="#d1495b", label="top-100 DEG")
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color="black", alpha=0.6)
    ax.text(0.05, 0.95, f"$R^2_{{all}}$={r2_all:.3f}\n$R^2_{{top100}}$={r2_deg:.3f}",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel("real stimulated (mean, log-norm)")
    ax.set_ylabel("scGen predicted (mean, log-norm)")
    ax.set_title(f"scGen reference — {HELD_OUT}")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(OUT_DIR / "scgen_reference_regmean.png", dpi=130, bbox_inches="tight")
    print("wrote scgen_pred.h5ad, scgen_pred_mean.npy, scgen_real_stim_mean.npy, "
          "scgen_reference.csv, scgen_reference_regmean.png")


if __name__ == "__main__":
    main()
