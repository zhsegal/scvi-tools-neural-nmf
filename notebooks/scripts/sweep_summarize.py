"""Rank a Step-b sweep stage by the pre-registered rule.

composite = mean rank (higher is better) of
    coh_ve_median   module-eigengene VE of each factor's top-30 (co-expression coherence)
    label_r         name <-> activity consistency (mod10 median r)
    sig_HC2         mean prop_sig_strong over Hallmark and C2 (mod4)
    orau_HC2        mean program uniqueness over Hallmark and C2
guards (a config failing either is reported but not ranked):
    val_recon <= incumbent + 1 nat/cell        (the Round E 1-nat rule)
    active_units >= 8

    python scripts/sweep_summarize.py --stage s1 [--dataset haniffa_cd8]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

NB_DIR = Path(__file__).resolve().parents[1]
KEYS = ["coh_ve_median", "label_r", "sig_HC2", "orau_HC2"]


def summarize(stage, dataset="haniffa_cd8", incumbent="incumbent"):
    rows_dir = NB_DIR / "benchmark_results" / f"{dataset}_additive_sweep" / "rows"
    df = pd.concat([pd.read_csv(f) for f in sorted(rows_dir.glob(f"{stage}_*.csv"))], ignore_index=True)
    df["sig_HC2"] = df[["sig_H", "sig_C2"]].mean(axis=1)
    df["orau_HC2"] = df[["orau_H", "orau_C2"]].mean(axis=1)
    inc = df.loc[df.config == incumbent, "val_recon"]
    ref = float(inc.iloc[0]) if len(inc) else float(df["val_recon"].min())
    df["recon_vs_incumbent"] = df["val_recon"] - ref
    df["guard_ok"] = (df["recon_vs_incumbent"] <= 1.0) & (df["active_units"] >= 8)
    ok = df[df.guard_ok]
    df["composite"] = ok[KEYS].rank(ascending=False).mean(axis=1).reindex(df.index)
    df = df.sort_values(["guard_ok", "composite"], ascending=[False, True])
    out = rows_dir.parent / f"summary_{stage}.csv"
    df.to_csv(out, index=False)
    return df, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True)
    p.add_argument("--dataset", default="haniffa_cd8")
    a = p.parse_args()
    df, out = summarize(a.stage, a.dataset)
    cols = ["config", "guard_ok", "composite", *KEYS, "sig_C7", "eff_genes", "active_units",
            "recon_vs_incumbent", "s_k_max", "celltype_within", "severity", "site_share"]
    pd.set_option("display.width", 250)
    print(df[cols].round(3).to_string(index=False))
    print(f"wrote {out}")
