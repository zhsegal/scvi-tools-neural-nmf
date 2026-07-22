"""Build per-cell-type MSigDB GMTs for the SemanticSCVIVA open-dataset benchmark.

The 4-population Xenium model (notebooks/02_open_dataset.ipynb) has one factor block per cell
type. Each block is scored against biology-appropriate MSigDB collections (C7 = ImmuneSigDB is
immune-only, so it is used only for the T-cell block; stroma/tumor use C8 cell-type signatures
and curated C2 pathways/perturbations). For each cell type and collection this writes:

  type_<safe>_<label>.gmt

where ``<safe>`` = the cell-type label with non-alphanumerics collapsed to ``_``
(e.g. ``CD4+_T_Cells`` -> ``CD4_T_Cells``), matching ``utils.safe_type``, and ``<label>`` is the
collection tag (C8, CP, CGP, C7). ``utils.build_block_libraries`` globs these files back.

Sets are fetched from MSigDB via gseapy; if gseapy can't reach MSigDB they are harvested from the
lib*.gmt files already in this folder (offline-safe, but coverage for the newer collections is then
sparse). Regexes below are seeds (C8/CGP term names run broad across tissues) — tune them here.

GMT format: term<TAB>description<TAB>gene1<TAB>gene2...
Run:  python notebooks/_build_type_libs.py
"""
from __future__ import annotations

import re
from pathlib import Path

NB_DIR = Path("/home/projects/nyosef/zvise/scvi-tools-neural-nmf/notebooks")
MIN_GENES = 5

# Cell type -> list of (label, MSigDB category, term-name regex). Tune here.
TYPE_LIBS = {
    "Stromal": [
        ("C8", "c8.all", r"FIBROBLAST|STROMAL|MESENCHYM|MYOFIBROBLAST|PERICYTE"),
        ("CP", "c2.cp",  r"EXTRACELLULAR_MATRIX|COLLAGEN|FOCAL_ADHESION|INTEGRIN|MATRISOME|ECM"),
    ],
    "Invasive_Tumor": [
        ("CGP", "c2.cgp", r"BREAST|MAMMARY|EMT|EPITHELIAL_MESENCHYMAL|METASTAS|INVASIV|CARCINOMA|LUMINAL|BASAL"),
        ("C8",  "c8.all", r"EPITHELIAL|LUMINAL|MAMMARY|BREAST|DUCTAL|BASAL"),
    ],
    "DCIS": [
        ("CGP", "c2.cgp", r"BREAST|MAMMARY|DUCTAL|IN_SITU|LUMINAL|CARCINOMA|EPITHELIAL_MESENCHYMAL"),
        ("C8",  "c8.all", r"EPITHELIAL|LUMINAL|MAMMARY|BREAST|DUCTAL"),
    ],
    "CD4+_T_Cells": [
        ("C7", "c7.immunesigdb", r"CD4|TCELL|T_CELL|T_HELPER|TH1|TH2|TH17|TREG|TFH|REGULATORY_T"),
        ("C8", "c8.all",         r"CD4|T_CELL|TCELL|LYMPHOCYTE|T_HELPER|REGULATORY_T|MEMORY_T|NAIVE_T"),
    ],
}
# lib*.gmt in this folder harvested for the offline fallback / top-up.
SOURCE_GMTS = ["lib1_immune", "lib2_cd8", "lib2_cd4", "lib2_bcell", "lib2_monocyte", "lib2_nk"]


def _safe(cell_type):
    return re.sub(r"[^0-9A-Za-z]+", "_", cell_type).strip("_")


def _parse_gmt(path: Path):
    out = {}
    for ln in path.read_text().splitlines():
        parts = ln.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        out[parts[0]] = [g for g in parts[2:] if g]
    return out


def _harvest_local(rx):
    """All (term, genes) from local lib*.gmt whose term matches ``rx`` (offline fallback)."""
    out = {}
    for stem in SOURCE_GMTS:
        p = NB_DIR / f"{stem}.gmt"
        if not p.exists():
            continue
        for term, genes in _parse_gmt(p).items():
            if rx.search(term) and term not in out:
                out[term] = genes
    return out


def _fetch_category(category):
    """Full MSigDB gmt for a category (empty dict on any failure)."""
    try:
        from gseapy import Msigdb
        msig = Msigdb()
        for dbver in ("2024.1.Hs", "2023.2.Hs", "2023.1.Hs"):
            try:
                gmt = msig.get_gmt(category=category, dbver=dbver)
                if gmt:
                    return gmt
            except Exception:
                continue
    except Exception as exc:
        print(f"    gseapy fetch {category} failed ({exc})", flush=True)
    return {}


def _write(path: Path, terms, desc):
    lines = []
    for term, genes in terms.items():
        genes = list(dict.fromkeys(g for g in genes if g))  # dedup, keep order
        if len(genes) < MIN_GENES:
            continue
        lines.append("\t".join([term, desc, *genes]))
    path.write_text("\n".join(lines) + "\n")
    return len(lines)


def main():
    cat_cache = {}

    def fetch(category):
        if category not in cat_cache:
            cat_cache[category] = _fetch_category(category)
        return cat_cache[category]

    for ct, libs in TYPE_LIBS.items():
        safe = _safe(ct)
        for stale in NB_DIR.glob(f"type_{safe}_*.gmt"):   # drop stale (incl. old _c2/_c7)
            stale.unlink()
        for label, category, pat in libs:
            rx = re.compile(pat, re.IGNORECASE)
            terms = {t: list(g) for t, g in fetch(category).items() if rx.search(t)}
            if not terms:   # offline / category unavailable -> best-effort local harvest only
                terms = _harvest_local(rx)
                print(f"    (offline) harvested {len(terms)} {label} terms from local lib*.gmt", flush=True)
            out = NB_DIR / f"type_{safe}_{label}.gmt"
            n = _write(out, terms, category.upper())
            print(f"{ct:16s} {label:4s} {category:16s}: {n:5d} terms -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
