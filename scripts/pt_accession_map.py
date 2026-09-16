#!/usr/bin/env python
"""Derive the PT (MDA / Song 2022) donor -> SRS accession (+ lane) map from the atlas obs.

Login-safe: reads only the h5ad `obs` group via h5py (no full-object load). The atlas obs_names
embed the source sample accession, e.g. ``AAACCTGCAGCTATTG-1_SRS9777814_SRS9777814_PT11`` — so the
donor<->SRS<->lane crosswalk needed to fetch the right GEX BAMs is read straight from the atlas.

Output: ../MF/data/Li2024_atlas/tcr_pt/pt_accession_map.csv  (donor, srs, lane, n_cells)

Run with the neural_nmf_env python:
  /home/.../envs/neural_nmf_env/bin/python scripts/pt_accession_map.py
"""
from __future__ import annotations

import re
from collections import Counter
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ATLAS = HERE / "notebooks" / "MF" / "data" / "CTCL_all_final_portal_tags.h5ad"
MF_ROOT = Path(os.environ.get("MF_ROOT", HERE.parent / "MF"))
OUT_DIR = MF_ROOT / "data" / "Li2024_atlas" / "tcr_pt"
OUT = OUT_DIR / "pt_accession_map.csv"

PT_RE = re.compile(r"-(\d+)_(SRS\d+)_")  # ..._-{lane}_{SRS}_..._PT{N}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(ATLAS, "r") as f:
        obs = f["obs"]
        donor = obs["donor"]
        codes = donor["codes"][:]
        cats = [c.decode() if isinstance(c, bytes) else c for c in donor["categories"][:]]
        idx_key = obs.attrs.get("_index", "_index")
        names = f["obs"][idx_key]

        pt_cat_idx = {i for i, c in enumerate(cats) if c.startswith("PT")}
        pos = np.where(np.isin(codes, list(pt_cat_idx)))[0]
        rows = Counter()
        for p in pos:
            nm = names[p].decode()
            m = PT_RE.search(nm)
            if not m:
                continue
            lane, srs = int(m.group(1)), m.group(2)
            rows[(cats[codes[p]], srs, lane)] += 1

    df = (pd.DataFrame([(d, s, l, n) for (d, s, l), n in rows.items()],
                       columns=["donor", "srs", "lane", "n_cells"])
          .sort_values(["donor", "lane"]).reset_index(drop=True))
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}  ({df['donor'].nunique()} donors, {len(df)} (donor,srs,lane) rows)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
