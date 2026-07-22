# Why `random` ≈ real embeddings — a post-mortem of the SemanticSCVI gene-embedding sweep

*Companion analysis for `benchmark_embedding_sweep_haniffa_cd8.ipynb`.*

This note reconstructs, in full, the investigation into a failure we hit in the gene-embedding
sweep: **every** gene-embedding prior — including a `random` floor control and a `none`
no-prior ablation — produced near-identical benchmark results. It documents (1) what we
observed, (2) the hypotheses we entertained, (3) the root cause we converged on, (4) every
correction we implemented, (5) the controls we added to test them, and (6) the diagnostics that
proved the mechanism. All quantitative claims are backed by cached artifacts
(`benchmark_results/haniffa_cd8_embedding_sweep_corrections/diag_d1_anisotropy.csv`,
`diag_d2_imprint.csv`) and by loading the on-disk `model.pt` buffers; every code claim cites a
`file:line`.

---

## 1. Observation — the pathology

`benchmark_embedding_sweep_haniffa_cd8.ipynb` is the **transpose** of the modality benchmark.
Instead of comparing factor *models*, it holds the model fixed — **SemanticSCVI**, one shared
config (`loss_mode="geometric"`, `coherence_weight=2000`, `n_latent=10`, 200 epochs, 20 warmup)
— and sweeps the **gene embedding it consumes as its semantic prior**. The leaderboard rows are
therefore *embeddings*:

| kind | rows |
|---|---|
| learned priors | `geneformer` (1152-d), `genept` (3072-d), `gene2vec` (200-d), `scgpt` (512-d) |
| controls | `pca` (raw-PCA baseline), `random` (floor), `none` (`coherence_weight=0`, architecture-identical no-prior ablation) |

**Expectation.** Biologically meaningful embeddings should beat `random` and `none` on the five
interpretability axes (gene sparsity, program independence, subsample stability, MSigDB
best-program-per-factor, factor↔metadata association).

**What we saw.** All rows — `random` and `none` included — landed at essentially the same
scores. The semantic prior was **non-discriminative**: it either was not influencing the model,
or was influencing it in a way blind to the biological content that distinguishes one embedding
from another.

## 2. The fork — plumbing failure vs. objective mis-specification

`random ≈ real ≈ none` admits exactly two families of cause, and the whole effort was telling
them apart:

- **(A) Plumbing / gradient failure.** The embedding never reaches the loss; all maps are
  effectively identical; a stale model is reused across rows; or the semantic term carries no
  gradient (warmup eats every epoch, or the weight is ~0). Then *nothing* is being learned from
  the prior.
- **(B) Objective mis-specification.** The prior *is* plumbed and *does* optimize, but the
  objective is insensitive to the part of the embedding that varies across sources. The prior is
  "working" mechanically yet scientifically inert.

**Verdict: (B)** — but only after **(A)** was actively and empirically eliminated.

### (A) ruled out — verified against the on-disk caches

- **Distinct models per embedding.** Each `semantic_{emb}` cache stores a **different**
  `semantic_map` buffer (dims 1152 / 3072 / 256, distinct hashes) **and** different decoder
  loading weights. There is no "one cached model reused for every embedding" bug. The cache is
  keyed by a per-embedding directory: `variant_stem(emb, corr)` → `semantic_{emb}` (cell 5) fed
  to `train_or_load_semantic_scvi` (`benchmark_helpers.py:244–268`).
- **Semantic term is live.** `coherence_weight=2000`; warmup is 20 of 200 epochs; the saved
  `semantic_loss_scale=1.0` confirms warmup finished in the ON state
  (`SemanticWarmupCallback`, `src/scvi/model/_semantic_scvi.py:17–27`). The D3 loss curves
  (cell 16) confirm the semantic loss actually decreases post-warmup.
- **`random` really is plumbed.** It is a **seeded** `N(0,1)` matrix of shape `(n_genes, 256)`
  (`build_random_map`, `notebooks/gene_embeddings.py:149–153`), genuinely stored in
  `semantic_random`; `none` deliberately reuses that same map with `coherence_weight=0`.
- **Smoke test (cell 6).** Each map is finite and `shape[0]==n_vars`, and a 1-epoch fit confirms
  construct → forward → backward flows for every embedding.

**A caching subtlety worth recording.** `semantic_map` is registered as a *persistent* buffer
(`src/scvi/module/_vae.py:982`), so it is serialized into `model.pt` and `SemanticSCVI.load`
restores the **on-disk** map — any freshly-passed map is ignored on the load path. With
`FORCE_TRAIN=False`, the corrections run's `baseline` variants therefore **reload** the earlier
run's models rather than retraining. We verified this: `mod2_collinearity.csv` values are
byte-identical between the original sweep and `geneformer:baseline`. This is by design, but it
means the baseline rows are frozen to the prior sweep — worth remembering when comparing runs.

## 3. Root cause — uncentered, full-matrix cosine-Gram matching

The `geometric` loss (`src/scvi/module/_vae.py:1092–1151`) does, per minibatch:

1. sample genes with a norm-weighted importance sampler (`_vae.py:1096–1101`);
2. `W_sub = W[indices]`; `sim_W = normalize(W_sub) @ normalize(W_sub)ᵀ` — the cosine Gram of the
   **loadings**. `W` is **rank ≤ n_latent = 10** and **non-negative** (softplus, because
   `weights_positive=True`, `_vae.py:1051`);
3. `sim_S = normalize(semantic_map[indices]) @ (…)ᵀ` — the cosine Gram of the **embedding**,
   **full rank** (up to d = 3072);
4. `MSE(sim_W, sim_S)` over the **full matrix, uncentered, diagonal included**
   (`_vae.py:1141–1142`).

### The empirical mechanism (D1)

Contrary to the first intuition ("all embeddings are anisotropic"), the diagnostics show that
**most embeddings are near-isotropic** — their cosine Gram ≈ the identity matrix — and only
GenePT is strongly anisotropic:

| embedding | d | mean off-diag cosine | top-10 eig share | frac zero-filled |
|---|---:|---:|---:|---:|
| geneformer | 1152 | 0.014 | 0.108 | 0.18 |
| random | 256 | 0.000 | 0.065 | 0.00 |
| scgpt | 512 | 0.027 | 0.191 | 0.001 |
| pca | 50 | 0.044 | 0.410 | 0.001 |
| gene2vec | 200 | 0.081 | 0.366 | 0.164 |
| **genept** | 3072 | **0.346** | **0.538** | 0.067 |

*(source: `diag_d1_anisotropy.csv`)*

For a near-isotropic embedding, `sim_S ≈ I` (off-diagonals ≈ 0, diagonal = 1). So `geneformer`,
`gene2vec`, `scgpt`, `pca` **and** `random` all hand the model *the same near-identity target*.
The uncentered full-matrix MSE — whose value is dominated by the diagonal 1s and the near-zero
off-diagonals — drives them all toward nearly the same non-negative loadings. The
biologically-meaningful signal lives in the tiny (~0.01–0.08) off-diagonal deviations, and it is
**swamped** by the constant identity structure. **GenePT is the only embedding whose Gram is far
enough from identity to imprint at all.**

Two structural culprits produce the swamping:

- **(a) Uncentered, diagonal-included.** The constant identity floor (self-similarity 1s +
  near-zero off-diagonals) dominates the MSE; the embedding-specific residual barely contributes
  to the gradient.
- **(b) Rank mismatch.** `sim_W` is rank ≤ 10 while `sim_S` is full rank; a rank-10 Gram can only
  match the top-10 eigenvectors of the target. This is secondary for near-identity targets, but
  it is the *dominant* issue for anisotropic **genept** (`top10_eig_share = 0.538` — the top 10
  eigenvectors already capture 54% of the Gram, and the leading one is the global "all-genes-
  similar" anisotropy blob). So even genept transmits a coarse global mode rather than its fine
  structure.

### The signal actually reaches the decoder, not the latent

The semantic loss is computed on `get_effective_loadings` (`_vae.py:1044–1067`) = softplus of
the **decoder** loading matrix, and the weighted term is added to the total loss
(`_vae.py:1162–1163`). So its gradient reaches the **decoder loadings directly** — but **not**
the encoder/latent, which feels the prior only second-hand through the reconstruction term. This
is the mechanistic reason the factor↔metadata modality (mod5, a latent-space metric) was
essentially identical across all rows even where the loadings did differ.

## 4. Corrections we tried and implemented

All corrections were implemented in the **library** as new `loss_mode`s and the I1–I4 flags on
`SemanticLDVAE.__init__` (`src/scvi/module/_vae.py:961–996`), and driven from the **notebook**
via the `CORRECTIONS` dict (cell 2). They form a ladder from minimal to aggressive, each
stripping more of the identity/anisotropy floor.

### C1 — Two-sided centering (`centered_mse`; the *fixed* I1)
- **Idea.** Strip the global DC / identity floor by **double-centering both** Grams before the
  MSE.
- **Math / code.** `_double_center(M) = M − rowmean − colmean + grandmean`
  (`_vae.py:1069–1072`), applied to **both** `sim_W` and `sim_S` (`_vae.py:1130–1133`); entry
  selection switches to **off-diagonal only** (`_vae.py:1138–1140`), since the diagonal is a
  constant 1 that would otherwise dominate.
- **A prior failed attempt.** The *original* I1 centered only the **target** `sim_S`, leaving the
  prediction `sim_W` uncentered — mathematically inconsistent (regressing a centered target onto
  an uncentered prediction leaves the DC term as an irreducible bias). The fix, and the reason
  for it, is documented inline: *"center BOTH Grams, not just the target"* (`_vae.py:1131`).
- **A precompute caveat.** A slice of a fully-centered `G×G` matrix is **not** the centered
  slice, so centering is applied to the **sampled submatrix inside `loss()`**, not baked into a
  precomputed target (`_vae.py:1009–1012`).
- **Notebook.** `CORRECTIONS["centered_mse"] = dict(center_similarity=True)`.

### C2 — Proper linear CKA (`cka`)
- **Idea.** Use **Centered Kernel Alignment**, the standard scale- and rotation-invariant
  representational-similarity measure; the loss is `1 − CKA` (`_vae.py:1120–1128`).
- **Why stronger than C1.** CKA centers both Grams **and** divides by `‖cW‖·‖cS‖`, removing not
  just the DC offset but also overall **scale**. A rank-≤10 non-negative `sim_W` can then align
  to the target's *relative* structure without having to match magnitudes.
- **Weight recalibration.** CKA is a single scalar in `[0,1]`, not a per-entry MSE, so
  `coherence_weight=2000` (tuned for MSE) is wrong → `CW_CKA=50`.
- **Notebook.** `CORRECTIONS["cka"] = dict(loss_mode="cka", coherence_weight=50)`.

### C3 — Rank-K target (`cka_rankK`; I3)
- **Idea.** Make the target **achievable** by a rank-≤n_latent Gram: replace `sim_S` with its
  top-`r` eigen-approximation (`target_eig_rank=n_latent`), matching a rank-10 loading Gram to a
  rank-10 target — apples to apples.
- **Code.** Eigendecompose the full similarity, keep the top-`r` eigenpairs,
  `sem_target = Vr·diag(λr)·Vrᵀ` (`_vae.py:1029–1034`), consumed at `_vae.py:1114–1115`. Combined
  with CKA centering.
- **Notebook.** `CORRECTIONS["cka_rankK"] = dict(loss_mode="cka", target_eig_rank=N_LATENT, coherence_weight=50)`.

### C4 — Graph-Laplacian prior (`laplacian`; netNMF-sc style; I2 taken to its limit)
- **Idea.** Abandon dense Gram-matching; use only **local** structure so global anisotropy
  becomes irrelevant. Build a symmetric kNN gene graph (top-50 cosine neighbors) from the
  embedding and penalize `Tr(Ŵᵀ L_sym Ŵ)/G` with row-normalized loadings — pulling
  embedding-neighbour genes toward **parallel loading directions**.
- **Code.** Symmetric kNN adjacency (`_vae.py:1018–1028`), symmetric-normalized Laplacian
  `L = I − D^{-1/2} A D^{-1/2}` (`_vae.py:1035–1042`), loss (`_vae.py:1153–1160`). Only graph
  **edges** enter, so the global mean never dominates.
- **Weight.** trace/G ~ O(1) → `CW_LAP=50`.
- **Notebook.** `CORRECTIONS["laplacian"] = dict(loss_mode="laplacian", neighbor_topk=50, coherence_weight=50)`.

### C5 — Coverage / missing-gene handling (I4 + importance sampling)
- Missing genes (not in the embedding vocabulary) are zero-filled and thus have zero-norm rows.
  The norm-weighted importance sampler already down-weights them (`sampling_probs ∝ ‖gene‖`,
  `_vae.py:1001–1007`); `mask_semantic_missing` drops them outright (`_vae.py:1102–1105`). D4
  (`frac_zero_filled`) quantifies the exposure — geneformer and gene2vec miss 16–18% of genes,
  another route by which their Grams share a large identical (zero) block.

### C6 — Per-mode weight recalibration
- A methodological correction in its own right: `coherence_weight` is **not comparable** across
  formulations — per-entry MSE is large, CKA ∈ `[0,1]`, the Laplacian trace is ~O(1). This is
  encoded as `CW_CKA`/`CW_LAP` (mid-range starting points, "sweep if needed") and swept
  explicitly in D6.

## 5. Controls added to test the fixes

### Shuffled-embedding null (a far stronger control than `random`)
`_perm_rows` (cell 5, gated `RUN_NULL=True`) row-permutes each real embedding, producing a map
with **identical** marginal vector distribution, anisotropy, and coverage, but with the
**gene↔vector correspondence destroyed**. Each real embedding is then trained against its **own**
shuffle under CKA. The GO signal is **real ≫ shuffled**. This isolates "biological gene→vector
correspondence" from confounds that a fresh Gaussian `random` also changes (dimensionality, norm
distribution, anisotropy). `random` was a *weak* control; the permutation null holds everything
fixed except the one thing we care about.

### `none` ablation
`coherence_weight=0` — architecture-identical, prior fully off. The floor a working prior must
beat.

## 6. Diagnostics D1–D6 — and what they showed

- **D1 — anisotropy / coverage** (cell 14). `mean_offdiag_cos`, `top10_eig_share`,
  `frac_zero_filled`. "Is the disease present?" → yes: table in §3 shows five of six embeddings
  are near-isotropic, only genept is anisotropic.
- **D2 — imprint (GO/NO-GO)** (cell 15). The decisive readout: correlate the off-diagonal cosine
  of the **learned loadings** with the off-diagonal cosine of the **embedding**. A working prior
  gives real ≫ random/shuffled.
- **D3 — coherence-loss curves** (cell 16). Confirms the semantic term optimizes post-warmup —
  kills the (A) "inert gradient" hypothesis.
- **D4 — coverage.** Folded into D1 (`frac_zero_filled`).
- **D5/D6** (cell 17, gated `RUN_DIAG_TRAINING`). Sweep `coherence_weight ∈ {0,200,2000,10000}`
  × {`baseline`, `centered_mse`}; D5 repeats with `decorrelation_loss_weight=0` to isolate the
  semantic term. Prediction: under `baseline`, rising `cw` *worsens* sparsity Gini and
  collinearity (the identity/anisotropy pull densifies and correlates the loadings — the smoking
  gun), while `centered_mse` stays sane.

### The D2 result — the corrections work

`diag_d2_imprint.csv`, `loading_vs_embedding_r` (higher = more prior structure reached the
loadings):

| variant | baseline | cka | cka_rankK | centered_mse | laplacian | own shuffle (cka) |
|---|---:|---:|---:|---:|---:|---:|
| **geneformer** | 0.073 | 0.173 | **0.311** | 0.254 | 0.164 | 0.014 |
| **genept** | 0.374 | 0.147 | 0.195 | **0.630** | 0.131 | 0.000 |
| **random** | 0.000 | 0.002 | 0.002 | 0.041 | 0.005 | 0.005 |
| `none` | 0.000 | — | — | — | — | — |

Three conclusions:

1. **Baseline confirms the failure.** Under the original loss, `geneformer` (0.073) barely
   imprints and clusters with `random`/`none` (~0.000). Only `genept` (0.374) stands apart — the
   lone anisotropic embedding, exactly as §3 predicts.
2. **The corrections restore discrimination.** Centering/CKA lift the geneformer imprint by
   **~4×** (0.073 → 0.173 → 0.254 → 0.311), and — the decisive test — every corrected real
   embedding sits **far above its own shuffled null** (geneformer:cka 0.173 vs shuffle 0.014,
   ~12×; genept:cka 0.147 vs shuffle 0.000), while `random` stays pinned at its shuffle's floor
   (0.002 vs 0.005). This is the GO signal we designed the permutation null to detect.
3. **The best correction depends on the embedding's geometry.** geneformer (near-isotropic, weak
   fine structure) gains most from `cka_rankK` (0.311); genept (anisotropic, rich structure)
   gains most from `centered_mse` (0.630) and is actually *hurt* by CKA's scale-invariance
   (0.147). There is **no single dominant fix** — a substantive finding in its own right.

## 7. Discussion

The failure was **not** a plumbing bug: the embeddings are plumbed, the gradient flows to the
decoder loadings, and the semantic loss optimizes. It was a **mis-specified objective**.
Uncentered, full-matrix cosine-Gram matching against non-negative loadings is dominated by the
constant identity floor that near-isotropic embeddings share, so it cannot distinguish
geneformer/gene2vec/scgpt/pca/random; only the anisotropic GenePT imprints, and even it does so
coarsely, through its top eigenvector rather than its fine structure.

The corrections form a coherent ladder — center the MSE (C1) → scale- and DC-invariant CKA (C2)
→ rank-feasible target (C3) → discard the global Gram for a local graph (C4) — each removing more
of that floor, backed by a proper permutation null (§5) and a D1–D6 instrument to prove the fix
(§6). The D2 numbers close the loop: after centering, real embeddings imprint far above both
`random` and their own shuffled nulls.

**Caveats and open items.**
- Whether a given correction also *improves the downstream interpretability metrics* (not just
  the D2 imprint) is the empirical question the full leaderboard answers; a strong imprint is
  necessary but not sufficient.
- The per-mode weights (`CW_CKA`, `CW_LAP`) are heuristic mid-range guesses; D6 is the intended
  sweep to tune them.
- The stability axis is disabled for the correction test (`RUN_STABILITY=False`), so those
  leaderboard columns are NaN.
- Baseline rows are frozen to the prior sweep via the persistent-buffer reload (§2); rerun with
  `FORCE_TRAIN=True` if the baseline must reflect the current data/config.
