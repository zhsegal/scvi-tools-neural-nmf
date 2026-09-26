"""Step-b sweep: one additive-decoder config -> train (or reload) -> cheap interpretability metrics.

One LSF job-array element per config (``scripts/_run_sweep.sh``). Screening deliberately skips the
LLM judge: it cost a usage-limit outage once. Only the finalists go through the full notebook.

    python scripts/sweep_additive.py --grid <grid.json> --index 3 [--seed 1]

``grid.json`` = ``{"stage": "s1", "configs": [{"name": ..., "kwargs": {...}, "train": {...}}]}``;
``kwargs`` override ``VARIANTS[<--base>]["kwargs"]`` (default ``additive``), ``train`` may set ``max_epochs`` /
``n_epochs_kl_warmup``. Models are cached under the SAME scheme as the notebook's ``SEM_CACHE``
(``semantic_additive/<slug>``), so the incumbent reloads the notebook's model and a finalist
registered as a variant with ``cache_sub="semantic_additive"`` reloads the sweep's.

Writes ``benchmark_results/<dataset>_additive_sweep/rows/<stage>_<name>_s<seed>.csv``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NB_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import bench_config  # noqa: E402
import benchmark_modalities as bm  # noqa: E402
import factor_evidence as fe  # noqa: E402
from benchmark_helpers import _ScviAdapter, load_benchmark_data, train_or_load_semantic_scvi  # noqa: E402


def _last(history, key):
    s = history.get(key)
    return float(np.asarray(s).ravel()[-1]) if s is not None and len(s) else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--index", type=int, required=True, help="1-based (LSB_JOBINDEX)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dataset", default="haniffa_cd8")
    p.add_argument("--gene-selection", default="cod03_clean")
    p.add_argument("--base", default="additive", help="bench_config variant the overrides apply to")
    args = p.parse_args()

    grid = json.loads(args.grid.read_text())
    spec = grid["configs"][args.index - 1]
    stage, name = grid["stage"], spec["name"]
    cfg = bench_config.make_config(args.dataset, args.base, gene_selection=args.gene_selection,
                                   rand_control=False, seed=args.seed)
    kwargs = dict(cfg["SEM_KWARGS"], **spec.get("kwargs", {}))
    max_epochs = spec.get("train", {}).get("max_epochs", cfg["SEM_MAX_EPOCHS"])
    kl_warmup = spec.get("train", {}).get("n_epochs_kl_warmup", cfg["SEM_KL_WARMUP"])
    cache = cfg["MODEL_CACHE_DIR"] / bench_config.VARIANTS[args.base]["cache_sub"] / bench_config.slug(
        {**kwargs, "emb": cfg["SEM_EMBEDDING"], "gene_set": cfg["_GENE_SET"],
         "batch_key": cfg["BATCH_KEY"], **bench_config.kl_tag(kl_warmup),
         **({"seed": args.seed} if args.seed is not None else {})},
        max_epochs, cfg["SEM_WARMUP"], kl_warmup, cfg["HVG_TOP_N"])
    out_dir = cfg["NB_DIR"] / "benchmark_results" / f"{args.dataset}_additive_sweep" / "rows"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{stage}:{name}] seed={args.seed} cache={cache}\n  overrides={spec}", flush=True)

    t0 = time.time()
    adata, maps = load_benchmark_data(cfg)
    ad = adata.copy()
    model = train_or_load_semantic_scvi(
        ad, maps[cfg["SEM_EMBEDDING"]], cache_dir=cache, force_train=False, max_epochs=max_epochs,
        warmup_epochs=cfg["SEM_WARMUP"], n_epochs_kl_warmup=kl_warmup, batch_key=cfg["BATCH_KEY"],
        seed=args.seed, **kwargs)
    mod = model.module
    dev = float(np.abs(mod.loadings_for_genes(maps[cfg["SEM_EMBEDDING"]]) - mod.prior_loadings()).max())

    arm = bench_config.VARIANTS[args.base]["model_name"]   # the impact readout reads the link off the name
    ada = _ScviAdapter(model, ad)
    L, Z, active = bm.drop_inactive_factors({arm: ada.get_loadings()},
                                            {arm: np.asarray(ada.get_latent_representation())},
                                            [arm], thr=0.01)
    idmap, _ = bm.symbol_map(adata, cfg["GENE_MAPPING"])
    spec_L = bm.specificity_loadings(L)[arm]
    coh = [fe.coexpression_coherence([idmap.get(g, g) for g in spec_L[f].nlargest(cfg["N_TOP"]).index],
                                     adata, symbol_col="feature_name") for f in spec_L.columns]
    coh = pd.DataFrame(coh)

    libraries = bm.load_libraries(str(cfg["LIB1_GMT"]), str(cfg["LIB2_GMT"]),
                                  exclude_terms=cfg["MOD4_HELD_OUT_TERMS"])
    bp_detail, bp_summary = bm.best_program_proportions(
        L, libraries, adata, cfg["GENE_MAPPING"], n_top=cfg["N_TOP"], q_thresh=cfg["Q_THRESH"],
        er_thresh=cfg["ER_THRESH"], best_by=cfg["BEST_BY"], rank_by=cfg["MOD4_MOD6_RANK_BY"])
    sig = bp_summary.set_index("Library")["prop_sig_strong"]
    uniq = bm.compute_program_uniqueness(bp_detail)
    uniq = uniq.set_index("Library")["orau"] if len(uniq) else pd.Series(dtype=float)
    _, na = bm.name_activity_consistency(L, Z, adata, n_top=cfg["N_TOP"], rank_by=cfg["MOD4_MOD6_RANK_BY"])
    sp = bm.compute_sparsity(L, mass_frac=cfg["SPARSITY_MASS_FRAC"], eps=cfg["SPARSITY_EPS"])
    co, _ = bm.compute_collinearity(Z, threshold=cfg["COLLIN_THRESHOLD"])
    _, nuis, ns = bm.compute_metadata_nested(Z, adata.obs, cfg["BIO_VARS"], donor_key=cfg["DONOR_KEY"],
                                             site_key=cfg["SITE_KEY"], n_perm=200)
    ns = ns.set_index("Model").loc[arm]
    hist = model.history

    row = dict(
        stage=stage, config=name, seed=args.seed, overrides=json.dumps(spec), cache=str(cache),
        minutes=(time.time() - t0) / 60, roundtrip_dev=dev,
        residual_mass=float(mod.residual_mass()) if mod.decoder_mode in ("structural", "additive") else 0.0,
        active_units=active[arm][0], s_k_max=float(mod.logit_scale().max()),
        s_k_median=float(np.median(mod.logit_scale())),
        val_recon=_last(hist, "reconstruction_loss_validation"), val_elbo=_last(hist, "elbo_validation"),
        coh_ve_median=float(coh["eigengene_ve"].median()), coh_rho_median=float(coh["mean_spearman"].median()),
        coh_strong_median=float(coh["frac_strong"].median()),
        sig_H=sig.get("H", np.nan), sig_C2=sig.get("C2_immune", np.nan), sig_C7=sig.get("C7", np.nan),
        orau_H=uniq.get("H", np.nan), orau_C2=uniq.get("C2_immune", np.nan),
        label_r=float(na.set_index("Model").loc[arm, "median_r"]),
        eff_genes=float(sp["eff_genes"].median()), genes_to_mass=float(sp["genes_to_mass"].median()),
        eff_genes_min=float(sp["eff_genes"].min()), n_collapsed=int((sp["eff_genes"] < 3).sum()),
        eff_genes_list=json.dumps([round(float(v), 1) for v in sp["eff_genes"]]),
        collin=float(co.set_index("Model").loc[arm, "mean_abs_offdiag"]),
        celltype_within=float(ns["cell_type_within_donor"]), status=float(ns["Status_donor"]),
        severity=float(ns["Status_on_day_collection_summary_donor"]),
        severity_p=float(ns["Status_on_day_collection_summary_donor_p"]),
        site_share=float(ns["share_site_mean"]),
    )
    out = out_dir / f"{stage}_{name}_s{'x' if args.seed is None else args.seed}.csv"
    pd.DataFrame([row]).to_csv(out, index=False)
    print(pd.Series(row).to_string(), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
