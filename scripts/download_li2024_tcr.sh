#!/usr/bin/env bash
# Download Li 2024 (Haniffa CTCL atlas) single-cell V(D)J from ArrayExpress E-MTAB-12303.
# Heavy-ish network I/O (~3 GB scanned) — submit via bsub (see below), not the login shell. Idempotent.
#
# Two classes of V(D)J live in this accession, both CellRanger `vdj` outputs
# (outs/filtered_contig_annotations.csv + clonotypes.csv):
#   - CTCL{N}_VDJ_{k}.tar.gz            -> fresh donors CTCL2 / CTCL3 / CTCL4
#   - WSSS_SKN*.tar.gz (the SMALL ones) -> the other fresh donors (CTCL1/5/6/7/8); the LARGE
#                                          WSSS_SKN* are 5' GEX (skipped). We can't tell VDJ vs GEX
#                                          from the name, so each WSSS is downloaded, probed for a
#                                          contig CSV, and the tarball deleted if it's GEX.
# (E-MTAB-13614 / E-MTAB-14559 are Visium spatial; PRJNA754592 has no V(D)J; PKU MF* V(D)J is in
#  controlled-access GSA HRA000166 — none handled here.)
#
# bsub (queue `long`, no GPU; transfer/gsla-cpu reject this user):
#   bsub -q long -R "rusage[mem=8000]" -W 24:00 -J li2024_tcr_dl \
#        -o scripts/download_li2024_tcr.bsub.log -e scripts/download_li2024_tcr.bsub.log \
#        "bash $PWD/scripts/download_li2024_tcr.sh"
#
# Output: ../MF/data/Li2024_atlas/tcr/   (override the tree with MF_ROOT)
#   <sample>/filtered_contig_annotations.csv (+ clonotypes.csv)   extracted VDJ
#   classified_gex.txt   WSSS samples found to be GEX (skipped on re-run)
#   manifest.csv         (file, accession_sample, vdj_index) — donor/lane resolved in the notebook
set -euo pipefail

ACC="${EMTAB:-E-MTAB-12303}"
BASE="https://www.ebi.ac.uk/biostudies/files/${ACC}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MF_ROOT="${MF_ROOT:-$HERE/../MF}"
OUT="$MF_ROOT/data/Li2024_atlas/tcr"
TARS="$OUT/tars"
GEXLIST="$OUT/classified_gex.txt"
mkdir -p "$TARS"; touch "$GEXLIST"
cd "$OUT"
echo ">> accession: $ACC"

# ---- 1. list candidate V(D)J tarballs: CTCL*_VDJ_* (known VDJ) + all WSSS_SKN* (probe) ----
curl -sL --max-time 120 "https://www.ebi.ac.uk/biostudies/api/v1/studies/${ACC}" -o study.json
test -s study.json || { echo "!! empty study.json for $ACC" >&2; exit 1; }
python3 - <<'PY'
import json, re
d = json.load(open("study.json"))
s = json.dumps(d)
vdj  = sorted(set(re.findall(r'[A-Za-z0-9_./-]*_VDJ_\d+\.tar\.gz', s)))
wsss = sorted(set(re.findall(r'WSSS_SKN[0-9]+\.tar\.gz', s)))
open("cand_files.txt", "w").write("\n".join(vdj + wsss) + "\n")
print(f">> {len(vdj)} CTCL_VDJ + {len(wsss)} WSSS candidate tarballs")
PY

# ---- 2. download + extract contig/clonotype CSVs; drop GEX tarballs ----
extract_contigs () {  # <tarball> <sample-dir>
  tar xzf "$1" -C "$2" --strip-components=2 --wildcards \
      "*/outs/filtered_contig_annotations.csv" "*/outs/clonotypes.csv" 2>/dev/null || true
}

while read -r f; do
  [[ -z "$f" ]] && continue
  base="$(basename "$f")"; sample="${base%.tar.gz}"
  # idempotent: already extracted, or already classified GEX -> skip
  [[ -s "$OUT/$sample/filtered_contig_annotations.csv" ]] && { echo "   [$sample] have contigs"; continue; }
  grep -qxF "$sample" "$GEXLIST" && { echo "   [$sample] known GEX, skip"; continue; }

  tarball="$TARS/$base"
  if [[ ! -s "$tarball" ]]; then
    echo ">> downloading $base"
    curl -fL --retry 3 --max-time 3600 "${BASE}/${f}" -o "$tarball" || { echo "   (download failed: $f)"; rm -f "$tarball"; continue; }
  fi
  mkdir -p "$OUT/$sample"
  extract_contigs "$tarball" "$OUT/$sample"
  if [[ -s "$OUT/$sample/filtered_contig_annotations.csv" ]]; then
    echo "   [$sample] VDJ -> kept"                       # keep tarball for provenance/resume
  else
    echo "   [$sample] GEX -> dropped"
    rmdir "$OUT/$sample" 2>/dev/null || true
    echo "$sample" >> "$GEXLIST"
    rm -f "$tarball"                                       # reclaim disk for the big GEX runs
  fi
done < cand_files.txt

# ---- 3. manifest over every extracted contig file (CTCL_VDJ + WSSS-VDJ alike) ----
python3 - <<'PY'
import csv, re
from pathlib import Path
rows = []
for p in sorted(Path(".").glob("*/filtered_contig_annotations.csv")):
    sample = p.parent.name
    m = re.match(r'(.+)_VDJ_(\d+)$', sample)
    rows.append({"file": str(p),
                 "accession_sample": m.group(1) if m else sample,
                 "vdj_index": m.group(2) if m else ""})
with open("manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "accession_sample", "vdj_index"])
    w.writeheader(); w.writerows(rows)
print(f">> wrote manifest.csv ({len(rows)} contig files)")
for r in rows:
    print("   ", r["file"])
PY

echo ">> done. files in: $OUT"
