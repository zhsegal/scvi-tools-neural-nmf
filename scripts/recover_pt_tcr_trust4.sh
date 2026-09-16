#!/usr/bin/env bash
# Recover scTCR for the MDA / Song-2022 cohort (PT11..PT56) by read-mining the 5' GEX BAMs, and feed
# it into notebook 11. TRB-primary / partial yield — enough to call the dominant (malignant) clone.
#
# Data situation (ENA, resolved 2026-06-06):
#   PRJNA754592 deposited per 10x channel BOTH a 5' GEX run (*_possorted_genome_bam.bam, genome-
#   aligned, CB/UB tags) and a dedicated V(D)J run (*_all_contig.bam). The V(D)J BAM is aligned to
#   per-barcode contigs from an OLD CellRanger pipeline (no @RG) — bamtofastq rejects it and TRUST4's
#   coordinate-based -b mode can't use it without CellRanger. So we mine the GEX BAM, which TRUST4
#   handles natively. (This is why the Haniffa atlas excluded the cohort's TCR.)
#
# Cost trick: the GEX possorted BAMs are huge (~40-150 GB each, ~850 GB total). We DON'T download
# them. ENA serves each BAM with its .bai, so we stream only the TCR-locus reads remotely with
# samtools (~15-20 MB/channel), reheader the contigs to the chr-prefixed names TRUST4's
# hg38_bcrtcr.fa expects (the BAM uses '7'/'14', the ref uses 'chr7'/'chr14'), then TRUST4 -b.
#
# Crosswalk solved upstream by scripts/pt_accession_map.py: pt_accession_map.csv maps each atlas
# (donor, SRS, lane). We process ONLY the SRS the atlas integrated (channels with a GEX run; some
# donors have a second VDJ-only channel that is skipped — donor-level coverage stays complete).
# Each airr maps back to its (donor, lane) by barcode overlap in the notebook.
#
# HEAVY-ish (TRUST4 CPU + remote streaming) — run via run_pt_tcr_trust4.sh under bsub (queue `long`).
# Idempotent. Output: ../MF/data/Li2024_atlas/tcr_pt/   (override the tree with MF_ROOT)
#   <SRS>_barcode_airr.tsv   per-channel TRUST4 AIRR (per-cell CDR3)
#   bams/<SRS>.gex_tcr.bam   streamed TCR-locus subset (reheadered, small) — kept for resume
#   manifest_trust4.csv      (airr_file, srs, srr, donor, lane, source)
#   RUN_LOG.md
set -uo pipefail   # NB: no -e; we handle per-channel failures explicitly and keep going

THREADS="${THREADS:-16}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MF_ROOT="${MF_ROOT:-$HERE/../MF}"
OUT="$MF_ROOT/data/Li2024_atlas/tcr_pt"
BAMS="$OUT/bams"
MAP="$OUT/pt_accession_map.csv"
LOG="$OUT/RUN_LOG.md"
TRUST4_DIR="${TRUST4_DIR:-$HERE/TRUST4}"
COORD="${COORD:-$TRUST4_DIR/hg38_bcrtcr.fa}"
IMGT="${IMGT:-$TRUST4_DIR/human_IMGT+C.fa}"
# TCR loci, GRCh38 1-based, NON-chr naming (matches the remote BAM): TRB + TRG (chr7), TRA/TRD (chr14)
REGIONS="7:142000000-142900000 7:38200000-38400000 14:21000000-23000000"

mkdir -p "$BAMS"; cd "$OUT"
: > "$LOG"; echo "# RUN_LOG — PT (Song 2022) TCR via TRUST4 (GEX locus-stream)   ($(date -u +%FT%TZ))" >> "$LOG"
log(){ echo "$@" | tee -a "$LOG"; }

[[ -s "$MAP" ]] || { log "!! missing $MAP — run scripts/pt_accession_map.py first"; exit 1; }
command -v run-trust4 >/dev/null || { log "!! run-trust4 not on PATH (activate tcr_recover)"; exit 1; }
command -v samtools  >/dev/null || { log "!! samtools not on PATH (activate tcr_recover)"; exit 1; }
[[ -s "$COORD" && -s "$IMGT" ]] || { log "!! TRUST4 refs missing ($COORD / $IMGT)"; exit 1; }

# ---- 1. resolve each atlas SRS -> GEX possorted BAM url via ENA (per-SRS, retried) -------------
log ""; log "## Step 1 — resolve SRS -> GEX possorted_genome_bam via ENA"
python3 - "$MAP" > srs_to_fetch.tsv 2>>"$LOG" <<'PY'
import csv, sys, time, urllib.request
need = {}
for r in csv.DictReader(open(sys.argv[1])):
    need[r["srs"]] = (r["donor"], r["lane"])
API = ("https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}"
       "&result=read_run&fields=run_accession,submitted_ftp&format=tsv")
def fetch(acc, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(API.format(acc=acc), timeout=120) as fh:
                return fh.read().decode()
        except Exception as e:
            sys.stderr.write(f"   ENA retry {k+1} for {acc}: {e}\n"); time.sleep(5 * (k + 1))
    return ""
w = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")  # avoid \r\n -> trailing CR in fields
w.writerow(["srs", "srr", "donor", "lane", "bam_url"])
for srs, (donor, lane) in sorted(need.items()):
    gex = None
    for row in csv.DictReader(fetch(srs).splitlines(), delimiter="\t"):
        for f in (row.get("submitted_ftp") or "").split(";"):
            if "possorted_genome" in f and (f.endswith(".bam") or f.endswith(".bam.1")):
                gex = (row["run_accession"], f)
    if not gex:
        sys.stderr.write(f"   WARN {srs} ({donor}): no GEX possorted_genome_bam (VDJ-only channel) — skip\n"); continue
    w.writerow([srs, gex[0], donor, lane, gex[1]])
PY
log "   $(($(wc -l < srs_to_fetch.tsv) - 1)) / $(($(wc -l < "$MAP") - 1)) atlas SRS have a GEX run"

# ---- 2/3. per channel: stream TCR-locus subset -> reheader -> TRUST4 ---------------------------
log ""; log "## Step 2/3 — stream TCR loci + TRUST4 per channel"
: > manifest_trust4.tmp
while IFS=$'\t' read -r srs srr donor lane url; do
  [[ "$srs" == "srs" ]] && continue
  url="${url%$'\r'}"; lane="${lane%$'\r'}"   # defensive: strip any stray CR
  air="${srs}_barcode_airr.tsv"
  if [[ -s "$air" ]]; then
    log "   [$srs/$donor] airr exists — skip"; echo "$air,$srs,$srr,$donor,$lane,gex" >> manifest_trust4.tmp; continue
  fi
  dl="$url"; [[ "$dl" == *"://"* ]] || dl="https://$dl"   # ENA submitted_ftp has no scheme

  bam="$BAMS/${srs}.gex_tcr.bam"
  if [[ ! -s "$bam" ]]; then
    raw="$BAMS/${srs}.raw.bam"
    log "   [$srs/$donor] streaming TCR loci from $(basename "$url")"
    if ! samtools view -b "$dl" $REGIONS -o "$raw" 2>>"$LOG"; then
      log "   [$srs] remote stream FAILED"; rm -f "$raw"; continue; fi
    # reheader contig names '7'/'14'/... -> 'chr7'/'chr14'/... to match hg38_bcrtcr.fa
    samtools view -H "$raw" \
      | sed -E 's/\tSN:([0-9XYM]+)\t/\tSN:chr\1\t/; s/\tSN:([0-9XYM]+)$/\tSN:chr\1/' > "$BAMS/${srs}.hdr.sam"
    samtools reheader "$BAMS/${srs}.hdr.sam" "$raw" > "$bam" 2>>"$LOG" || { log "   [$srs] reheader FAILED"; rm -f "$bam"; continue; }
    samtools index "$bam" 2>>"$LOG" || true
    rm -f "$raw" "$BAMS/${srs}.hdr.sam"
  fi
  nreads=$(samtools view -c "$bam" 2>/dev/null)
  log "   [$srs/$donor] subset reads=$nreads -> TRUST4 BAM mode (5' GEX mining)"
  run-trust4 -b "$bam" -f "$COORD" --ref "$IMGT" --barcode CB --UMI UB \
             -t "$THREADS" --od "$OUT" -o "$srs" >>"$LOG" 2>&1 || { log "   [$srs] TRUST4 FAILED"; continue; }

  if [[ -s "$air" ]]; then
    n=$(($(wc -l < "$air") - 1)); log "   [$srs/$donor] OK -> $air ($n rows)"
    echo "$air,$srs,$srr,$donor,$lane,gex" >> manifest_trust4.tmp
  else
    log "   [$srs/$donor] TRUST4 produced no $air"
  fi
done < srs_to_fetch.tsv

# ---- 4. manifest -------------------------------------------------------------------------------
{ echo "airr_file,srs,srr,donor,lane,source"; sort -t, -k4,4 -k5,5n manifest_trust4.tmp; } > manifest_trust4.csv
rm -f manifest_trust4.tmp
log ""; log "## Done — $(($(wc -l < manifest_trust4.csv) - 1)) channels in manifest_trust4.csv"
log "   donors: $(tail -n +2 manifest_trust4.csv | cut -d, -f4 | sort -u | tr '\n' ' ')"
