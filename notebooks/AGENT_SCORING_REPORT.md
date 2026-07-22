# Modality 6 — An Evidence-Grounded LLM Agent for Factor Interpretability

*Compiled: July 2026. Audience: SemanticSCVI / scvi-tools fork — the five-modality factor-model benchmark. Goal: document what the Modality-6 agent scorer measures, how it is implemented, and the literature that motivates each design choice, at a rigor sufficient for a methods section. Implementation lives in `notebooks/llm_scorers.py`, `notebooks/factor_evidence.py`, and `notebooks/benchmark_modalities.py`; parameters are set in `notebooks/benchmark_modalities_*.ipynb`.*

---

## TL;DR

Modalities 1–5 score a factor model on quantitative, model-internal axes (sparsity, program independence, subsampling stability, curated-set enrichment, metadata association). They cannot answer the question a biologist actually asks of a discovered program: *does this factor's top-gene list read as **one** coherent, nameable biological program, or is it a mixture / noise?* Modality-4 enrichment saturates — for any reasonable model, *some* MSigDB set matches nearly every factor, so a "significant enrichment exists" flag cannot rank the top models (`benchmark_modalities.py:572-576`).

Modality 6 fills that gap with an **evidence-grounded, self-verifying LLM agent**. For each factor it (1) assembles a **quantitative evidence bundle** — in-population co-expression (a WGCNA module eigengene), curated MSigDB hypergeometric enrichment, and gene-embedding compactness — then (2) asks an LLM to return a **structured verdict** (`single_program` / `mixture` / `noise`, plus a 0–100 coherence score, a calibrated confidence, and an evidence-agreement flag) that it must **ground in that evidence** rather than free-associate from gene names, and (3) **verifies its own claim** when a confident label is not backed by the numbers. Scores are **calibrated against random gene-list controls**, so a factor at the random floor scores ≈ 0.5, not 1.0. The design follows the GeneAgent / Hu-et-al. line of evidence-checked LLM gene-set analysis (Wang et al. 2025; Hu et al. 2024) and the LLM-as-judge, self-refinement, and calibration literature (Zheng et al. 2023; Shinn et al. 2023; Madaan et al. 2023; Tian et al. 2023).

---

## 1. Motivation: why five modalities need a sixth

The benchmark scores five factor models — `semantic_geom`, `ldvae_nn`, `schpf_k10`, `cnmf_k10`, `expimap_k10` (§9) — on five quantitative axes (`benchmark_modalities.py:1-17`):

1. **Gene sparsity** — how concentrated a factor's loadings are (Gini / effective-gene-count / genes-to-mass, with structural-zero-robust `gini_support`, `frac_used` so masked decoders are not penalised; `benchmark_modalities.py:119-145`).
2. **Program independence** — pairwise |Pearson r| between factor cell-usages; want mostly independent, not degenerate (`compute_collinearity`, `benchmark_modalities.py:175-192`).
3. **Stability under subsampling** — retrain on fewer cells; rotation-invariant CCA of the cell embedding on shared cells (`subspace_stability`, `benchmark_modalities.py:286`).
4. **MSigDB best-program-per-factor** — per factor, its best-fitting curated set, BH-corrected per model×library (`best_program_proportions`, `benchmark_modalities.py:528-585`).
5. **Factor↔metadata association** — max η² of any factor with each metadata variable; reward biological variables, penalise batch (`compute_metadata_assoc`, `benchmark_modalities.py:675-711`).

**The gap.** Modality 4's binary signal `prop_sig_strong` "saturates at 1.0 for any coherent model (a best-of-library match almost always exists), so it can't discriminate the top" (`benchmark_modalities.py:572-576`). Modality 4 mitigates this with a graded, ceiling-free `median_ER`, but even a graded enrichment answers only *"does some curated set overlap the top genes?"* — not *"do the top genes form a single program?"*. A factor can significantly enrich a set while being a two-program mixture, and a factor of recognizable-but-unrelated marker genes can enrich nothing yet still look plausible to a careless reader.

Modality 6 asks the harder question directly, and — critically — makes an LLM answer it **only from evidence**, not from what the gene names evoke.

---

## 2. Design principle: ground the judge, then make it verify itself

Two failure modes make a naive "ask GPT if these genes are a program" scorer worthless:

- **Gene-name free-association / hallucination.** LLMs will confabulate a coherent story for almost any list of recognizable gene symbols. Hu et al. (2024, *Nat. Methods*) showed LLMs *can* name gene-set functions but also assign confident names to random sets; GeneAgent (Wang et al. 2025, *Nat. Methods*) addresses this by having the agent **verify each claim against domain databases** before committing. Our scorer adopts the same stance: the agent is *fed the evidence* and "must ground its judgement in it, then verifies its own claims against the data/gene-set libraries before committing (cf. GeneAgent 2024; Ideker et al., Nat. Methods 2024)" (`llm_scorers.py:503-511`; `factor_evidence.py:1-6`).
- **Uncalibrated confidence.** A single scalar from one prompt is neither reproducible nor calibrated. We instead use the **LLM-as-judge** pattern (Zheng et al. 2023) with a *structured* verdict, a **negative-control floor** (§6), and an explicit **calibrated-probability** confidence field (Kadavath et al. 2022; Tian et al. 2023).

The system prompt makes the grounding rule explicit (`llm_scorers.py:584-607`, verbatim):

> "You are a rigorous single-cell biology analyst… You are given, per factor, the ranked top genes AND quantitative evidence: (a) in-population co-expression …, (b) curated MSigDB gene-set enrichment, (c) gene-embedding neighbors. **Ground your judgement in this evidence — do NOT rely on gene names alone; recognizable names with no co-expression and no enrichment are noise.**"

---

## 3. The evidence bundle

Per factor, the top `n_top` genes (default 30) are extracted from the loadings matrix and mapped to HGNC symbols (`benchmark_modalities.py:852-854`). `factor_evidence.build_factor_evidence` (`factor_evidence.py:220-249`) then assembles up to three **orthogonal** views; any view whose inputs are missing is simply omitted. `format_evidence` (`factor_evidence.py:252-280`) renders them to the text the LLM sees.

### 3.1 In-population co-expression — a WGCNA module eigengene

`coexpression_coherence` (`factor_evidence.py:48-99`) asks: do the top genes actually co-vary **in the cells the factor was learned on** (optionally restricted to a `pop_mask`)? Using up to `max_genes=40` located genes on log-normalized expression:

- **`eigengene_ve`** — the fraction of variance explained by PC1 of the z-scored top-gene submatrix, `s[0]²/Σs²` (`factor_evidence.py:86-89`). This is exactly a **WGCNA "module eigengene"**: the first principal component of a co-expression module, used as its representative summary (Zhang & Horvath 2005; Langfelder & Horvath 2008). A genuine program has one dominant axis (high VE); a mixture spreads variance across several PCs.
- **`mean_spearman`** — signed mean of off-diagonal pairwise **Spearman** correlations (rank-based, so robust to single-cell dropout; `factor_evidence.py:91-97`).
- **`frac_strong`** — fraction of gene pairs with |r| > 0.3 (`factor_evidence.py:98`).

A random gene list has ≈ 0 mean correlation and low eigengene VE (`factor_evidence.py:8-11`), which is what makes this the single most discriminative evidence source.

### 3.2 Curated MSigDB enrichment — hypergeometric fold-enrichment

`_hg_rows` (`factor_evidence.py:105-125`) computes, per gene set, a **one-sided hypergeometric** p-value (`hypergeom.sf(overlap-1, G, n_c, n_f)`) and a **fold-enrichment** `ER = (overlap/set_size)/(n_found/G)`, mirroring `benchmark_modalities._hg_rows`. This is standard over-representation analysis over the **MSigDB** collections (Liberzon et al. 2011; Hallmark collection: Liberzon et al. 2015) — the gene-set framework introduced with GSEA (Subramanian et al. 2005). Two summaries reach the agent:

- **`top_enriched`** — top 3 sets per library, BH-corrected q, sorted `(q, -ER)`, each flagged significant at q < 0.05 (`factor_evidence.py:128-151`).
- **`best_set_overlap`** — the single set maximising `overlap_frac = |genes ∩ set| / |genes ∩ universe|`: "how much of the claimed program actually co-occurs in *some* curated set (GeneAgent-style grounding)" (`factor_evidence.py:154-171`). This field is what the self-verification test reads (§5).

### 3.3 Gene-embedding neighborhood — semantic compactness

`semantic_neighborhood` (`factor_evidence.py:177-214`) unit-normalizes the gene-embedding rows (GenePT or Geneformer) and reports **`centroid_cosine`** — the mean cosine of the top-gene embeddings to their unit centroid (a compactness measure) — plus each gene's nearest neighbors in embedding space. GenePT (Chen & Zou 2024) is the preferred map here per `GENE_EMBEDDINGS_REPORT.md`; Geneformer (Theodoris et al. 2023) is the alternative. This view is the weakest evidence (embeddings encode literature co-mention, not co-expression in *this* dataset) and is used as corroboration, not as a primary signal.

**Rendered evidence** (`factor_evidence.py:252-280`) is compact text, e.g. `co-expression (in this population, 27/30 genes found): eigengene_VE=0.41, mean_Spearman=+0.22, frac|r|>0.3=0.35`, followed by `enriched[H]: HALLMARK_INTERFERON_ALPHA_RESPONSE (ER=6.1, q=1e-5, overlap 8/97, sig)` lines and the embedding compactness/neighbors.

---

## 4. The agent and its structured verdict

`EvidenceGroundedScorer` (`llm_scorers.py:610+`) issues one LLM call per batch of factors and forces a **structured verdict** via a JSON tool schema (`_VERDICT_TOOL_SCHEMA`, `llm_scorers.py:514-560`):

| Field | Type | Meaning |
|---|---|---|
| `id` | string | factor label, echoed back verbatim (used to map verdicts back; `_match_verdicts`, `llm_scorers.py:795-815`) |
| `program` | string ≤80 | 2–6 word program name, or "noise / mixed" |
| `verdict` | enum | `single_program` \| `mixture` \| `noise` |
| `score` | int 0–100 | coherence as a single program (0 = random, 100 = textbook) |
| `confidence` | float 0–1 | **calibrated** probability a domain expert accepts the label |
| `evidence_agreement` | enum | `supported` \| `partial` \| `contradicted` |
| `supporting_genes` / `contradicting_genes` | string[] | genes on / off the named program |

The prompt pins the scale: noise → confidence < 0.2; a mixture of ≥ 2 programs → `mixture`; confidence > 0.8 and score > 80 reserved for evidence-backed programs; a textbook module with strong evidence is 90+ (`llm_scorers.py:595-600`). `confidence` is explicitly framed as a **calibrated probability** (`llm_scorers.py:601-602`), following work showing LLMs carry usable self-assessed confidence when asked for it directly (Kadavath et al. 2022; Tian et al. 2023).

**Backends.** `backend="cli"` scores via the Claude Code CLI on a subscription (no API key); `backend="api"` uses the Anthropic API. The CLI call is `claude -p --model … --output-format json --append-system-prompt … --json-schema … --disallowedTools …` with the prompt on **stdin** (`llm_scorers.py:695-724`). **All built-in tools are disabled** (`_CLI_DISALLOWED_TOOLS`, `llm_scorers.py:577-581`): the scorer needs none, and with no tools the model is forced to one-shot the answer, which shrinks context and prevents runaway agentic loops.

---

## 5. Self-verification loop

The agent checks its own confident claims before committing — the mechanism that most distinguishes it from a one-shot judge, and the direct analogue of GeneAgent's database self-verification (Wang et al. 2025) and of the verbal self-reflection / self-refinement paradigm (Shinn et al. 2023, *Reflexion*; Madaan et al. 2023, *Self-Refine*).

A **deterministic** trigger, `_mismatch` (`llm_scorers.py:868-894`), fires only on a **confident-but-unsupported** verdict — all of:

- `confidence ≥ 0.7`, and
- **weak co-expression**: `eigengene_ve < 0.25` **and** (`mean_spearman` missing or `< 0.1`), and
- **weak curated match**: best set `overlap_frac < 0.25`.

When it fires, the factor is re-scored in **one extra batched call** with a reconcile note appended (`llm_scorers.py:966-1020`), verbatim:

> "VERIFICATION — reconcile before finalizing: you named '{program}' at confidence {conf}, but in these cells the genes barely co-express (eigengene_VE=…, mean_Spearman=…) and their best curated match is weak (…). If the data do not support a single coherent program, lower confidence, set verdict to 'mixture' or 'noise', and set evidence_agreement to 'partial' or 'contradicted'."

If the re-score returns a valid verdict it replaces the original and `revised=True`; otherwise it falls back to the original (`llm_scorers.py:1006-1019`). This is a *targeted* refinement (only suspect verdicts are re-examined, one call per batch), not blanket resampling — closer to Reflexion's error-triggered reflection than to self-consistency's blind majority vote (Wang et al. 2023). The `factor_agent_validation.ipynb` ablation reports that enabling verification lowers the score of confident-but-unsupported factors, as intended (§8).

---

## 6. Negative-control calibration

Raw LLM scores are not comparable across runs or models without a floor. `make_control_lists` (`benchmark_modalities.py:858-865`) draws random gene lists of size `n_top` from the dataset's gene universe (`n_controls`; the CD8 notebook uses 15, `seed=42`) and scores them **once** with the same agent. Then each real factor's score `sc` is turned into a **midrank percentile** against the control distribution, ties counted half (`benchmark_modalities.py:909-912`):

```
ctrl_percentile = mean(ctrl_scores < sc) + 0.5 · mean(ctrl_scores == sc)
```

so a factor sitting **at** the random floor scores ≈ 0.5, not 1.0. Per model, the summary reports `mean_ctrl_percentile` and `frac_above_ctrl95 = mean(ctrl_percentile > 0.95)` — the fraction of a model's factors that out-score 95 % of random gene lists (`benchmark_modalities.py:925-933`). This is the benchmark's headline Modality-6 discriminator: it rewards models whose factors are *reliably* above the noise floor.

---

## 7. Batching, caching, reproducibility

- **Batching.** The dominant cost is fixed per-call harness overhead (a fresh `claude -p` reloads the whole system prompt + tool schema), so `batch_size` factors (default 10) are scored per call and batches run concurrently (`ThreadPoolExecutor`, `max_workers=8`); the verify re-score is itself one extra call per batch, not per factor (`llm_scorers.py:562-564, 941-946`).
- **Content-addressed cache.** Verdicts are pickled, keyed by `(model, cell_type_context, sha256(sorted genes), evidence_digest, bool(verify))` (`llm_scorers.py:897-899`); `evidence_digest` hashes the numeric evidence (`factor_evidence.py`), so any drift in genes *or* evidence invalidates the entry. The cache is written after every batch to survive interruption (`llm_scorers.py:960-961`).
- **NaN is never cached** (`llm_scorers.py:957`, guard `sc == sc`). A failed/missing verdict (e.g. an exhausted token budget → `_nan_verdict`, `llm_scorers.py:861-865`) is retried on the next run; only successful scores persist. **Consequence:** re-running Modality 6 re-scores exactly the factors that came back NaN and skips the ones already scored — no wasted tokens.

---

## 8. Outputs and how to read them

All under `notebooks/benchmark_results/haniffa_cd8_modalities/` (set per notebook):

- `mod6_agent_detail.csv` — one row per (Model, Factor): `program`, `verdict`, `score`, `confidence`, `evidence_agreement`, `revised`, `ctrl_percentile`.
- `mod6_agent_summary.csv` — per model: `n_factors`, `mean_score`, `mean_confidence`, `frac_single_program`, `frac_noise`, `mean_ctrl_percentile`, `frac_above_ctrl95`.
- `agent_cache.pkl` — the verdict cache (§7).
- `mod6_agent_leaderboard.png` (+ paper SVG in `figures/benchmark_modalities_haniffa_cd8/`) — two panels: mean agent confidence, and verdict mix (`plot_agent_leaderboard`, `benchmark_modalities.py:937-957`).

**Reading the verdict-mix panel.** It plots only `single_program` and `noise`; the enum has three values, so the two bars sum to `1 − frac_mixture` (the visible gap = fraction judged `mixture`). NaN/failed factors are labelled `noise` by `_nan_verdict`, so they fall in the noise bar rather than creating a gap.

**Note.** Modality 6 is not yet embedded in the HTML `build_modalities_report` (`benchmark_modalities.py:758-822`), which currently renders Modalities 1–5 only; the Modality-6 CSVs and figure stand alone.

---

## 9. Baselines scored

Five factor models, all reduced to a genes×factors loadings matrix and a cells×factors usage matrix before scoring:

- **`semantic_geom`** — SemanticSCVI (this fork): linear VAE, positive-weight decoder, geometric semantic loss with a Geneformer gene-embedding prior (`coherence_weight=2000`, `n_latent=10`, NB likelihood).
- **`ldvae_nn`** — non-negative linearly-decoded VAE / LDVAE+ (Svensson et al. 2020), `weights_positive=True`.
- **`schpf_k10`** — single-cell hierarchical Poisson factorization (Levitin et al. 2019), k = 10.
- **`cnmf_k10`** — consensus NMF (Kotliar et al. 2019): 20 NMF replicates pooled, density-threshold 0.5, k = 10.
- **`expimap_k10`** — annotation-supervised masked decoder tied to 10 HALLMARK terms (Lotfollahi et al. 2023); its factors *are* those terms, so its mask terms are held out from the H/C2 libraries for all models to keep Modality 4/6 fair.

(The SemanticSCVI family builds on scVI — Lopez et al. 2018.)

---

## References

**A — LLM-for-gene-set prior art**

- Wang, Z., Jin, Q., Wei, C.-H., Tian, S., Lai, P.-T., Zhu, Q., Day, C.-P., Ross, C., Leaman, R., & Lu, Z. (2025). *GeneAgent: self-verification language agent for gene-set analysis using domain databases*. **Nature Methods** 22(8). DOI: [10.1038/s41592-025-02748-6](https://doi.org/10.1038/s41592-025-02748-6). Preprint: arXiv:2405.16205.
- Hu, M., Alkhairy, S., Lee, I., Pillich, R. T., Fong, D., Smith, K., Bachelder, R., Ideker, T., & Pratt, D. (2024). *Evaluation of large language models for discovery of gene set function*. **Nature Methods** 22(1), 82–91. DOI: [10.1038/s41592-024-02525-x](https://doi.org/10.1038/s41592-024-02525-x). Preprint: arXiv:2309.04019. *(This is the "Ideker et al., Nat. Methods 2024" cited in the code; Ideker is senior author.)*

**B — Statistics (co-expression eigengene, enrichment)**

- Zhang, B., & Horvath, S. (2005). *A general framework for weighted gene co-expression network analysis*. **Stat. Appl. Genet. Mol. Biol.** 4(1), Art. 17. DOI: [10.2202/1544-6115.1128](https://doi.org/10.2202/1544-6115.1128). *(Module-eigengene origin.)*
- Langfelder, P., & Horvath, S. (2008). *WGCNA: an R package for weighted correlation network analysis*. **BMC Bioinformatics** 9, 559. DOI: [10.1186/1471-2105-9-559](https://doi.org/10.1186/1471-2105-9-559).
- Subramanian, A., et al. (2005). *Gene set enrichment analysis: a knowledge-based approach for interpreting genome-wide expression profiles*. **PNAS** 102(43), 15545–15550. DOI: [10.1073/pnas.0506580102](https://doi.org/10.1073/pnas.0506580102).
- Liberzon, A., Subramanian, A., Pinchback, R., Thorvaldsdóttir, H., Tamayo, P., & Mesirov, J. P. (2011). *Molecular signatures database (MSigDB) 3.0*. **Bioinformatics** 27(12), 1739–1740. DOI: [10.1093/bioinformatics/btr260](https://doi.org/10.1093/bioinformatics/btr260).
- Liberzon, A., Birger, C., Thorvaldsdóttir, H., Ghandi, M., Mesirov, J. P., & Tamayo, P. (2015). *The Molecular Signatures Database (MSigDB) Hallmark Gene Set Collection*. **Cell Systems** 1(6), 417–425. DOI: [10.1016/j.cels.2015.12.004](https://doi.org/10.1016/j.cels.2015.12.004).

**C — LLM methodology (judging, self-verification, calibration)**

- Zheng, L., et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. **NeurIPS 2023** (Datasets & Benchmarks). arXiv: [2306.05685](https://arxiv.org/abs/2306.05685).
- Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., & Yao, S. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. **NeurIPS 2023**. arXiv: [2303.11366](https://arxiv.org/abs/2303.11366).
- Madaan, A., et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. **NeurIPS 2023**. arXiv: [2303.17651](https://arxiv.org/abs/2303.17651).
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023). *Self-Consistency Improves Chain of Thought Reasoning in Language Models*. **ICLR 2023**. arXiv: [2203.11171](https://arxiv.org/abs/2203.11171).
- Wei, J., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. **NeurIPS 2022**. arXiv: [2201.11903](https://arxiv.org/abs/2201.11903).
- Kadavath, S., Conerly, T., Askell, A., et al. (2022). *Language Models (Mostly) Know What They Know*. arXiv: [2207.05221](https://arxiv.org/abs/2207.05221).
- Tian, K., Mitchell, E., Zhou, A., Sharma, A., Rafailov, R., Yao, H., Finn, C., & Manning, C. D. (2023). *Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback*. **EMNLP 2023**, 5433–5442. arXiv: [2305.14975](https://arxiv.org/abs/2305.14975).

**D — Gene embeddings (evidence view 3; full survey in `GENE_EMBEDDINGS_REPORT.md`)**

- Chen, Y., & Zou, J. (2024). *GenePT* — literature-derived gene embeddings (Nature Biomedical Engineering; Zenodo record 10833191). See `GENE_EMBEDDINGS_REPORT.md` for the full locator and the GenePT-vs-Geneformer rationale.
- Theodoris, C. V., et al. (2023). *Transfer learning enables predictions in network biology* (Geneformer). **Nature** 618, 616–624. DOI: [10.1038/s41586-023-06139-9](https://doi.org/10.1038/s41586-023-06139-9).

**E — Factor-model baselines**

- Lopez, R., Regier, J., Cole, M. B., Jordan, M. I., & Yosef, N. (2018). *Deep generative modeling for single-cell transcriptomics*. **Nature Methods** 15(12), 1053–1058. DOI: [10.1038/s41592-018-0229-2](https://doi.org/10.1038/s41592-018-0229-2).
- Svensson, V., Gayoso, A., Yosef, N., & Pachter, L. (2020). *Interpretable factor models of single-cell RNA-seq via variational autoencoders*. **Bioinformatics** 36(11), 3418–3421. DOI: [10.1093/bioinformatics/btaa169](https://doi.org/10.1093/bioinformatics/btaa169).
- Levitin, H. M., et al. (2019). *De novo gene signature identification from single-cell RNA-seq with hierarchical Poisson factorization*. **Mol. Syst. Biol.** 15(2), e8557. DOI: [10.15252/msb.20188557](https://doi.org/10.15252/msb.20188557).
- Kotliar, D., et al. (2019). *Identifying gene expression programs of cell-type identity and cellular activity with single-cell RNA-Seq*. **eLife** 8, e43803. DOI: [10.7554/eLife.43803](https://doi.org/10.7554/eLife.43803).
- Lotfollahi, M., Rybakov, S., Hrovatin, K., et al. (2023). *Biologically informed deep learning to query gene programs in single-cell atlases* (expiMap). **Nature Cell Biology** 25(2), 337–350. DOI: [10.1038/s41556-022-01072-x](https://doi.org/10.1038/s41556-022-01072-x).
