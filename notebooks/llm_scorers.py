"""Batched LLM scoring of gene lists / latent factors.

:class:`FactorQualityScorer` is the modality-6 judge: an evidence-grounded
**0-10 biology-quality** score per factor (10 = textbook single program, 5 =
mixture, 0 = garbage), one LLM call per batch of factors. It takes evidence
bundles, not bare gene lists — see :meth:`FactorQualityScorer.score_factors` and
``benchmark_modalities.score_factor_quality``.

The three scorers below are the older 0-100 gene-list judges, all sharing the
same interface so they're interchangeable in the retired
``archive/benchmarking.py::SemanticBenchmark._score_*_llm``:

- ``ClaudeAPIScorer``  — direct Anthropic API call, tool-use structured output,
  prompt caching. Default model: ``claude-opus-4-7``.
- ``GeminiAPIScorer``  — direct google-genai API call, native JSON-mode.
  Default model: ``gemini-3.1-pro-preview``.
- ``ClaudeCLIScorer``  — *legacy*: shells out to the ``claude -p`` CLI. Kept
  for ad-hoc use; no longer wired into the benchmark defaults.

Common contract::

    Scorer(
        model=...,
        cache_path=Path | None,
        cell_type_context: str,
        timeout: int = 300,
    )

    scorer.score_batch({name: [genes]}) -> {name: {"score": float, "program": str|None}}

Cache key: ``(model, cell_type_context, sha256("|".join(sorted(genes))))``.
Pickle on disk. The cell-type context **is** part of the key, so re-scoring the
same genes under a different population does not return stale scores.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
from pathlib import Path

DEFAULT_CELL_TYPE_CONTEXT = "the cells under study"


def _system_prompt(cell_type_context: str) -> str:
    return (
        "You are a strict biological-coherence judge for single-cell gene-expression programs. "
        f"The cells under study are: {cell_type_context}. "
        "For each gene list you are given, output a score 0-100 for how well that list "
        "represents a single coherent biological program in this cellular context. "
        "0 = random / unrelated genes. 100 = a clean, textbook-recognizable module "
        "(e.g. canonical type-I IFN, OXPHOS, TNFα/NFkB inflammation, G2/M cell cycle). "
        "Be strict: most automatically-extracted lists are noisy mixtures and should score in "
        "the 20-60 range; reserve 80+ for genuinely coherent programs and 90+ for textbook ones. "
        "Use the actual biology of the named cell type when judging (e.g. exhaustion / cytotoxic "
        "modules for CD8 T cells, V(D)J / class-switch / germinal-center programs for B cells, "
        "innate / TLR / inflammation for monocytes). "
        "For each list, echo its label verbatim in the `id` field (exactly as given, "
        "e.g. 'factor_Z_0') and put the 2-6 word program name in the `program` field "
        "(e.g. 'TNFα/NFkB inflammatory response', 'type-I interferon signature', "
        "'OXPHOS / mitochondrial', 'cell cycle G2/M', 'cytotoxic effector', "
        "'CD8 exhaustion', 'noise / mixed'). Never put the program name in `id`."
    )


def _build_user_prompt(name_to_genes: dict[str, list[str]], cell_type_context: str) -> str:
    lines = [
        f"Score each of the following {len(name_to_genes)} gene lists for biological "
        "coherence as a single expression program (0-100). For each list also give a "
        "2-6 word program name. Apply the same strict standard to every list. "
        "In each result set `id` to the list label exactly as given (the text before "
        "the colon, e.g. 'factor_Z_0') and put the program name in `program`. "
        f"Cellular context: {cell_type_context}.",
        "",
        "Gene lists:",
    ]
    for name, genes in name_to_genes.items():
        lines.append(f"- {name}: {', '.join(genes)}")
    return "\n".join(lines)


def _gene_hash(genes: list[str]) -> str:
    return hashlib.sha256("|".join(sorted(genes)).encode()).hexdigest()


def _match_scores(requested, entries) -> dict[str, dict]:
    """Map each requested label -> {"score", "program"}, tolerant of the model
    swapping fields. Models sometimes echo the list label in ``program`` (or
    ``name``) and put the program description elsewhere, so we locate the
    requested label in *whichever* string field it lands in and treat the other
    string field as the program. Falls back to positional matching only when the
    entry count matches and labels couldn't be located by value.
    """
    req = [str(r) for r in requested]
    req_set = {r.strip() for r in req}
    entries = [e for e in (entries or []) if isinstance(e, dict)]

    def _score(e):
        try:
            return float(e.get("score"))
        except (TypeError, ValueError):
            return float("nan")

    out: dict[str, dict] = {}
    used = [False] * len(entries)
    # pass 1: find the requested label among the entry's string fields
    for i, e in enumerate(entries):
        texts = [(k, v) for k, v in e.items() if k != "score" and isinstance(v, str)]
        label = next((v.strip() for _, v in texts if v.strip() in req_set), None)
        if label is None or label in out:
            continue
        program = next((v for _, v in texts if v.strip() != label), None)
        out[label] = {"score": _score(e), "program": program}
        used[i] = True
    # pass 2: positional fallback for still-missing labels (counts must align)
    missing = [n for n in req if n not in out]
    leftover = [e for i, e in enumerate(entries) if not used[i]]
    if missing and len(missing) == len(leftover):
        for n, e in zip(missing, leftover):
            texts = [v for k, v in e.items() if k != "score" and isinstance(v, str)]
            out[n] = {"score": _score(e), "program": texts[0] if texts else None}
    return out


# ---------------------------------------------------------------------------
# Shared cache + scoring-loop scaffolding
# ---------------------------------------------------------------------------


class _BaseScorer:
    """Common cache + dispatch loop. Subclasses implement ``_call_llm``."""

    def __init__(
        self,
        model: str,
        cache_path: Path | str | None,
        cell_type_context: str,
        timeout: int = 300,
    ):
        self.model = model
        self.cell_type_context = cell_type_context
        self.timeout = timeout
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[tuple[str, str], dict] = self._load_cache()

    def _load_cache(self) -> dict[tuple[str, str], dict]:
        if self.cache_path and self.cache_path.exists():
            with self.cache_path.open("rb") as fh:
                raw = pickle.load(fh)
            out: dict[tuple[str, str], dict] = {}
            for key, value in raw.items():
                if isinstance(value, dict):
                    out[key] = value
                else:
                    out[key] = {"score": float(value), "program": None}
            return out
        return {}

    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # atomic: batch jobs share this file, and an in-place "wb" lets a concurrent reader see
            # it truncated. Concurrent writers can still drop each other's new entries (they are
            # simply re-scored next time), but the file is never half-written.
            tmp = self.cache_path.with_name(f"{self.cache_path.name}.{os.getpid()}.tmp")
            with tmp.open("wb") as fh:
                pickle.dump(self.cache, fh)
            os.replace(tmp, self.cache_path)

    def _cache_key(self, genes: list[str]) -> tuple:
        """Cache key for a gene list. Includes the cell-type context so the same
        genes scored under a different population don't collide."""
        return (self.model, self.cell_type_context, _gene_hash(genes))

    def _call_llm(self, name_to_genes: dict[str, list[str]]) -> list[dict]:
        """Return ``[{name, score, program}, ...]`` for the given lists."""
        raise NotImplementedError

    def score_batch(self, name_to_genes: dict[str, list[str]]) -> dict[str, dict]:
        """Return ``{name: {"score": float, "program": str|None}}``."""
        if not name_to_genes:
            return {}

        cached: dict[str, dict] = {}
        pending: dict[str, list[str]] = {}
        for name, genes in name_to_genes.items():
            key = self._cache_key(genes)
            if key in self.cache:
                cached[name] = self.cache[key]
            else:
                pending[name] = genes

        scored: dict[str, dict] = dict(cached)
        if pending:
            try:
                arr = self._call_llm(pending)
            except Exception as exc:
                raise RuntimeError(
                    f"{type(self).__name__}({self.model}) failed: {exc}"
                ) from exc
            by_name = _match_scores(pending.keys(), arr)
            for name, genes in pending.items():
                record = by_name.get(name)
                if record is None or record["score"] != record["score"]:  # missing/NaN
                    print(
                        f"  ! {type(self).__name__}({self.model}): missing score "
                        f"for {name!r}; defaulting to NaN"
                    )
                    record = {"score": float("nan"), "program": None}
                scored[name] = record
                if record["score"] == record["score"]:  # not NaN
                    self.cache[self._cache_key(genes)] = record
            self._save_cache()
        return scored


# ---------------------------------------------------------------------------
# Claude API (anthropic SDK, tool-use structured output, prompt caching)
# ---------------------------------------------------------------------------


_SCORE_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "the gene-list label, echoed back EXACTLY as given "
                        "(e.g. 'factor_Z_0'); do NOT put the program name here",
                    },
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                    "program": {
                        "type": "string",
                        "maxLength": 80,
                        "description": "the 2-6 word program name for this list",
                    },
                },
                "required": ["id", "score", "program"],
            },
        }
    },
    "required": ["scores"],
}


class ClaudeAPIScorer(_BaseScorer):
    """Score gene lists via the Anthropic API with tool-use structured output.

    Uses prompt caching on the system prompt + tool definition so re-runs within
    the 5-minute cache window pay the cached input rate.

    Set ``thinking_budget`` (in tokens) to enable extended thinking for deeper
    reasoning at the cost of higher latency.
    """

    def __init__(
        self,
        model: str = "claude-opus-4-7",
        cache_path: Path | str | None = None,
        cell_type_context: str = DEFAULT_CELL_TYPE_CONTEXT,
        thinking_budget: int | None = None,
        timeout: int = 300,
        max_tokens: int = 8192,
    ):
        super().__init__(model, cache_path, cell_type_context, timeout)
        self.thinking_budget = thinking_budget
        self.max_tokens = max_tokens
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "ClaudeAPIScorer requires `anthropic` (pip install 'anthropic>=0.40')"
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it or load it via the "
                "notebook's API-keys cell before constructing ClaudeAPIScorer."
            )
        self._client = anthropic.Anthropic()

    def _call_llm(self, name_to_genes: dict[str, list[str]]) -> list[dict]:
        user_prompt = _build_user_prompt(name_to_genes, self.cell_type_context)
        system = [
            {
                "type": "text",
                "text": _system_prompt(self.cell_type_context),
                "cache_control": {"type": "ephemeral"},
            }
        ]
        tools = [
            {
                "name": "score_gene_lists",
                "description": (
                    "Return one (score, program) pair per input gene list. "
                    "`name` must match the input list name exactly."
                ),
                "input_schema": _SCORE_TOOL_SCHEMA,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            tool_choice={"type": "tool", "name": "score_gene_lists"},
            messages=[{"role": "user", "content": user_prompt}],
            timeout=self.timeout,
        )
        if self.thinking_budget:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            }
            # Thinking forbids forced tool choice; relax it.
            kwargs["tool_choice"] = {"type": "auto"}

        resp = self._client.messages.create(**kwargs)
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and block.name == "score_gene_lists":
                payload = block.input
                if isinstance(payload, str):
                    payload = json.loads(payload)
                return payload["scores"]
        raise RuntimeError(
            f"ClaudeAPIScorer: no score_gene_lists tool_use in response "
            f"(stop_reason={resp.stop_reason}). Content blocks: "
            f"{[getattr(b, 'type', '?') for b in resp.content]}"
        )


# ---------------------------------------------------------------------------
# Gemini API (google-genai SDK, native JSON-mode)
# ---------------------------------------------------------------------------


_GEMINI_SCORE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "scores": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "score": {"type": "INTEGER"},
                    "program": {"type": "STRING"},
                },
                "required": ["name", "score", "program"],
                "propertyOrdering": ["name", "score", "program"],
            },
        }
    },
    "required": ["scores"],
    "propertyOrdering": ["scores"],
}


class GeminiAPIScorer(_BaseScorer):
    """Score gene lists via the Gemini API with native JSON-mode.

    Default model ``gemini-3.1-pro-preview`` (May 2026 flagship). Use
    ``gemini-3.5-flash`` to cut cost ~25% with a small accuracy hit, or
    ``gemini-2.5-pro`` if 3.x isn't available on your account.
    """

    def __init__(
        self,
        model: str = "gemini-3.1-pro-preview",
        cache_path: Path | str | None = None,
        cell_type_context: str = DEFAULT_CELL_TYPE_CONTEXT,
        thinking_budget: int | None = None,
        timeout: int = 300,
    ):
        super().__init__(model, cache_path, cell_type_context, timeout)
        self.thinking_budget = thinking_budget
        try:
            from google import genai  # noqa: F401
            from google.genai import types  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "GeminiAPIScorer requires `google-genai>=1.51.0` "
                "(pip install 'google-genai>=1.51.0')"
            ) from exc
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Export it or "
                "load it via the notebook's API-keys cell before constructing "
                "GeminiAPIScorer."
            )
        from google import genai
        self._client = genai.Client()
        self._types = __import__("google.genai.types", fromlist=["types"])

    def _call_llm(self, name_to_genes: dict[str, list[str]]) -> list[dict]:
        types = self._types
        user_prompt = _build_user_prompt(name_to_genes, self.cell_type_context)
        cfg_kwargs = dict(
            system_instruction=_system_prompt(self.cell_type_context),
            response_mime_type="application/json",
            response_schema=_GEMINI_SCORE_SCHEMA,
        )
        if self.thinking_budget is not None:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        config = types.GenerateContentConfig(**cfg_kwargs)
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=config,
        )
        text = resp.text
        if not text:
            raise RuntimeError(
                f"GeminiAPIScorer: empty response (finish_reason="
                f"{getattr(resp.candidates[0], 'finish_reason', '?') if resp.candidates else '?'})"
            )
        payload = json.loads(text)
        if isinstance(payload, dict) and "scores" in payload:
            return payload["scores"]
        if isinstance(payload, list):
            return payload
        raise RuntimeError(
            f"GeminiAPIScorer: unexpected JSON shape: {type(payload).__name__}"
        )


# ---------------------------------------------------------------------------
# Claude CLI scorer — legacy, kept for ad-hoc use
# ---------------------------------------------------------------------------


class ClaudeCLIScorer(_BaseScorer):
    """Legacy: shells out to ``claude -p --model {sonnet|haiku|...}``.

    Superseded by :class:`ClaudeAPIScorer` which is faster, uses prompt caching,
    and supports extended thinking. Retained for ad-hoc scoring without an API key.
    """

    def __init__(
        self,
        model: str = "sonnet",
        cache_path: Path | str | None = None,
        cell_type_context: str = DEFAULT_CELL_TYPE_CONTEXT,
        timeout: int = 300,
        cwd: str = "/tmp",
    ):
        super().__init__(model, cache_path, cell_type_context, timeout)
        self.cwd = cwd

    def _call_llm(self, name_to_genes: dict[str, list[str]]) -> list[dict]:
        prompt = _build_user_prompt(name_to_genes, self.cell_type_context)
        schema = _SCORE_TOOL_SCHEMA
        cmd = [
            "claude",
            "-p",
            "--model",
            self.model,
            "--output-format",
            "json",
            "--append-system-prompt",
            _system_prompt(self.cell_type_context),
            "--json-schema",
            json.dumps(schema),
            prompt,
        ]
        proc = subprocess.run(
            cmd,
            cwd=self.cwd,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude CLI exited {proc.returncode}\n"
                f"STDERR:\n{proc.stderr[:1500]}\nSTDOUT:\n{proc.stdout[:1500]}"
            )
        if not proc.stdout.strip():
            raise RuntimeError(
                f"claude CLI returned empty stdout (rc={proc.returncode}). "
                f"STDERR:\n{proc.stderr[:1500]}"
            )
        envelope = json.loads(proc.stdout.strip())
        if envelope.get("is_error"):
            raise RuntimeError(
                f"claude returned error: {envelope.get('result', '')[:300]}"
            )
        structured = envelope.get("structured_output")
        if structured is None:
            structured = json.loads(_extract_json(envelope.get("result", "")))
        if isinstance(structured, dict) and "scores" in structured:
            structured = structured["scores"]
        return structured


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    return text.strip().rstrip("`").strip()


# ---------------------------------------------------------------------------
# Factor biology-quality judge (modality 6)
# ---------------------------------------------------------------------------
#
# One integer 0-10 per factor: how well its top genes read as ONE coherent
# biological program. Unlike the gene-name-only scorers above, the judge is *fed
# the evidence* (in-population co-expression, curated enrichment, embedding
# compactness — built by ``factor_evidence.build_factor_evidence``) and must
# ground the score in it. Single pass, no self-verification round: a whole batch
# of factors is scored in ONE call, because the dominant token cost is the fixed
# per-call prefix (the `claude -p` harness reloads its system prompt every time),
# not the ~200-token per-factor payload.

QUALITY_RUBRIC_VERSION = "q10-v1"  # folded into the cache key; bump on rubric change

_CLI_DISALLOWED_TOOLS = [
    "Bash", "BashOutput", "KillShell", "Read", "Edit", "MultiEdit", "Write",
    "NotebookEdit", "Glob", "Grep", "Task", "TodoWrite", "WebFetch", "WebSearch",
    "SlashCommand", "ExitPlanMode",
]

_QUALITY_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {
            "type": "string",
            "description": "the factor label, echoed back EXACTLY as given",
        },
        "quality": {
            "type": "integer",
            "minimum": 0,
            "maximum": 10,
            "description": "0-10 biological quality (10=textbook program, 5=mixture, 0=garbage)",
        },
        "program": {
            "type": "string",
            "maxLength": 60,
            "description": "2-6 word program name, or 'none / random'",
        },
        "reason": {
            "type": "string",
            "maxLength": 160,
            "description": "at most 15 words, citing the evidence (co-expression VE / enrichment)",
        },
    },
    "required": ["id", "quality", "program", "reason"],
}

# One call scores many factors: amortizes the fixed per-call prefix over the batch.
_QUALITY_ARRAY_SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": _QUALITY_SCHEMA}},
    "required": ["scores"],
}


def _quality_system_prompt(cell_type_context: str) -> str:
    return (
        "You are a rigorous single-cell biology analyst. For each latent factor you score, as an "
        "integer 0-10, how well its top genes form ONE coherent, interpretable biological program "
        f"in {cell_type_context}. "
        "You are given, per factor, the ranked top genes AND quantitative evidence: (a) "
        "in-population co-expression (module-eigengene variance explained and mean pairwise "
        "Spearman among the genes IN THESE CELLS), (b) curated MSigDB gene-set enrichment, "
        "(c) gene-embedding compactness. Ground the score in this evidence — do NOT rely on gene "
        "names alone; recognizable names with no co-expression and no enrichment are noise. "
        "Rubric: "
        "10 = textbook single program (canonical type-I IFN, OXPHOS, G2/M, cytotoxic effector), "
        "strongly co-expressed here AND enriched; "
        "8-9 = clear single program, a few off-program genes; "
        "6-7 = recognizable program but diluted, or the evidence only partly supports it; "
        "5 = medium — two programs mixed, or a plausible name the data support weakly; "
        "3-4 = mostly incoherent, only a small nameable core; "
        "1-2 = no program — the genes neither co-express here nor enrich any curated set; "
        "0 = random garbage. "
        "Be strict and apply the identical standard to every factor; most automatically extracted "
        "factors land in 4-7. "
        "`program` is a 2-6 word name ('cytotoxic effector', 'type-I interferon signature', "
        "'cell cycle G2/M') or 'none / random'. `reason` is at most 15 words and must cite the "
        "evidence. Echo the factor label verbatim in `id`; never put the program name in `id`."
    )


class FactorQualityScorer(_BaseScorer):
    """Evidence-grounded 0-10 biology-quality judge for latent factors.

    Scored via :meth:`score_factors`, which takes evidence bundles (from
    ``factor_evidence.build_factor_evidence``) rather than gene lists alone, and
    returns ``{label: {"quality": int|nan, "program": str|None, "reason": str|None}}``.

    Two backends (identical output):

    - ``backend="cli"`` (default) — shells out to the ``claude -p`` CLI, so it
      uses the local Claude Code subscription and needs **no API key**; model is
      a CLI alias (``"sonnet"`` / ``"opus"`` / ``"haiku"``).
    - ``backend="api"`` — direct Anthropic API (needs ``ANTHROPIC_API_KEY``);
      model is a full id (e.g. ``"claude-sonnet-5"``), with prompt caching.

    Cache key folds in the model, cell-type context, gene hash, an evidence
    digest, and :data:`QUALITY_RUBRIC_VERSION`, so 0-100-era pickles can never be
    read back on the 0-10 scale.
    """

    def __init__(
        self,
        model: str | None = None,
        cache_path: Path | str | None = None,
        cell_type_context: str = DEFAULT_CELL_TYPE_CONTEXT,
        backend: str = "cli",
        cwd: str = "/tmp",
        thinking_budget: int | None = None,
        timeout: int = 600,
        max_tokens: int = 2048,
        max_workers: int = 4,
        batch_size: int = 20,
        list_variant: str = "",
    ):
        if backend not in ("cli", "api"):
            raise ValueError(f"backend must be 'cli' or 'api', got {backend!r}")
        if model is None:
            model = "sonnet" if backend == "cli" else "claude-sonnet-5"
        super().__init__(model, cache_path, cell_type_context, timeout)
        self.backend = backend
        self.cwd = cwd
        self.thinking_budget = thinking_budget
        self.max_tokens = max_tokens
        self.max_workers = max(1, int(max_workers))
        self.batch_size = max(1, int(batch_size))
        # How the gene list was ranked ("" = raw loadings, "specificity" = per-gene z across
        # factors). Folded into the cache key: the key hashes the SORTED gene set, so without this
        # a re-ranked list that happens to hold the same 30 genes would reuse a score the judge
        # produced from a different ranking — and the prompt does send the ranking.
        self.list_variant = str(list_variant or "")
        self._client = None
        if backend == "api":
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    "FactorQualityScorer(backend='api') requires `anthropic` "
                    "(pip install 'anthropic>=0.40'); use backend='cli' for the "
                    "no-API-key path."
                ) from exc
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Export it, or use "
                    "backend='cli' (default) to score via the Claude Code CLI."
                )
            self._client = anthropic.Anthropic()

    # -- prompt / call -----------------------------------------------------
    @staticmethod
    def _batch_user_prompt(items: list[dict]) -> str:
        """One prompt scoring many factors. ``items`` = ``{label, genes, ev_text}``."""
        parts = [
            f"Score the following {len(items)} latent factors 0-10 for biological quality as "
            "single expression programs. Apply the SAME strict standard to every factor. For "
            "EACH factor return exactly one object with `id` set to that factor's label EXACTLY "
            "as given."
        ]
        for it in items:
            parts += [
                "",
                f"=== Factor {it['label']} ===",
                f"Top genes (ranked): {', '.join(it['genes'])}",
                "Evidence:",
                it.get("ev_text") or "  (none available)",
            ]
        parts += ["", f"Return exactly {len(items)} objects in `scores`, one per factor, each "
                  "`id` echoing the corresponding factor label above."]
        return "\n".join(parts)

    def _cli_invoke(self, prompt: str, schema: dict) -> dict:
        """One ``claude -p`` call returning parsed structured output (Claude Code
        subscription; no API key). The prompt goes on stdin (not argv) so the
        variadic ``--disallowedTools`` can't swallow it, and all tools are disabled
        so the model one-shots the answer with a minimal context."""
        cmd = [
            "claude", "-p", "--model", self.model,
            "--output-format", "json",
            "--append-system-prompt", _quality_system_prompt(self.cell_type_context),
            "--json-schema", json.dumps(schema),
            "--disallowedTools", *_CLI_DISALLOWED_TOOLS,
        ]
        proc = subprocess.run(cmd, cwd=self.cwd, input=prompt, capture_output=True,
                              text=True, timeout=self.timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude CLI exited {proc.returncode}\nSTDERR:\n{proc.stderr[:1500]}"
            )
        if not proc.stdout.strip():
            raise RuntimeError(
                f"claude CLI returned empty stdout (rc={proc.returncode}). "
                f"STDERR:\n{proc.stderr[:1500]}"
            )
        envelope = json.loads(proc.stdout.strip())
        if envelope.get("is_error"):
            raise RuntimeError(f"claude returned error: {envelope.get('result', '')[:300]}")
        structured = envelope.get("structured_output")
        if structured is None:
            structured = json.loads(_extract_json(envelope.get("result", "")))
        return structured

    def _call_batch(self, items: list[dict]) -> list[dict]:
        """Score a batch of factors in ONE LLM call; returns the raw score list."""
        if self.backend == "cli":
            structured = self._cli_invoke(
                self._batch_user_prompt(items), _QUALITY_ARRAY_SCHEMA)
        else:
            structured = self._call_api_batch(items)
        if isinstance(structured, dict):
            return structured.get("scores", []) or []
        return structured or []

    def _call_api_batch(self, items: list[dict]) -> dict:
        system = [{
            "type": "text",
            "text": _quality_system_prompt(self.cell_type_context),
            "cache_control": {"type": "ephemeral"},
        }]
        tools = [{
            "name": "score_factors",
            "description": "Return one 0-10 quality score per factor.",
            "input_schema": _QUALITY_ARRAY_SCHEMA,
            "cache_control": {"type": "ephemeral"},
        }]
        kwargs = dict(
            model=self.model, max_tokens=self.max_tokens, system=system, tools=tools,
            tool_choice={"type": "tool", "name": "score_factors"},
            messages=[{"role": "user", "content": self._batch_user_prompt(items)}],
            timeout=self.timeout,
        )
        if self.thinking_budget:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
            kwargs["tool_choice"] = {"type": "auto"}
        resp = self._client.messages.create(**kwargs)
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and block.name == "score_factors":
                payload = block.input
                if isinstance(payload, str):
                    payload = json.loads(payload)
                return payload
        raise RuntimeError(
            f"FactorQualityScorer: no score_factors tool_use "
            f"(stop_reason={resp.stop_reason})"
        )

    @staticmethod
    def _match_by_id(labels, entries) -> dict[str, dict]:
        """Map each requested label -> entry. Match by `id`; positional fallback
        when counts align. Missing labels are left absent (caller supplies NaN)."""
        labels = [str(x) for x in labels]
        label_set = set(labels)
        entries = [e for e in (entries or []) if isinstance(e, dict)]
        out: dict[str, dict] = {}
        used = [False] * len(entries)
        for i, e in enumerate(entries):
            eid = str(e.get("id", "")).strip()
            if eid in label_set and eid not in out:
                out[eid] = e
                used[i] = True
        missing = [x for x in labels if x not in out]
        leftover = [e for i, e in enumerate(entries) if not used[i]]
        if missing and len(missing) == len(leftover):
            for x, e in zip(missing, leftover):
                out[x] = e
        return out

    @staticmethod
    def _nan_row(label) -> dict:
        return {"id": label, "quality": float("nan"), "program": None, "reason": None}

    # -- public entry point ------------------------------------------------
    def _cache_key(self, genes, evidence_digest=""):
        key = (self.model, self.cell_type_context, _gene_hash(genes),
               evidence_digest, QUALITY_RUBRIC_VERSION)
        # bare tuple when list_variant is "" so every pre-parity cached score stays readable
        return key if not self.list_variant else (*key, self.list_variant)

    @staticmethod
    def _evidence_digest(evidence: dict, ev_text: str = "") -> str:
        if ev_text and not evidence:
            return hashlib.sha256(ev_text.encode()).hexdigest()[:16]
        ce = evidence.get("coexpression", {})
        best = evidence.get("best_set_overlap") or {}
        te = evidence.get("top_enriched") or []
        parts = [
            f"ve={round(ce.get('eigengene_ve', float('nan')), 3)}",
            f"rho={round(ce.get('mean_spearman', float('nan')), 3)}",
            f"best={best.get('gene_set', '')}:{round(best.get('overlap_frac', 0.0), 3)}",
            "enr=" + ",".join(f"{r['gene_set']}:{round(r['ER'], 2)}" for r in te),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def score_factors(self, factor_to_payload: dict[str, dict]) -> dict[str, dict]:
        """Score factors from evidence bundles.

        ``factor_to_payload`` maps ``label -> {"genes": [...], "evidence": {...}}``
        where ``evidence`` is a ``factor_evidence.build_factor_evidence`` bundle
        (or ``{}``). A pre-rendered ``"ev_text"`` may be given instead of
        ``evidence`` (used by the smoke test). Returns
        ``{label: {"quality", "program", "reason"}}``; unscored factors get
        ``quality=nan`` and are never cached.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from factor_evidence import format_evidence

        out: dict[str, dict] = {}
        pending: list[dict] = []  # {label, genes, ev_text, key}
        for label, payload in factor_to_payload.items():
            genes = list(payload.get("genes", []))
            evidence = payload.get("evidence", {}) or {}
            ev_text = payload.get("ev_text") or (format_evidence(evidence) if evidence else "")
            key = self._cache_key(genes, self._evidence_digest(evidence, ev_text))
            if key in self.cache:
                out[label] = self.cache[key]
                continue
            pending.append({"label": label, "genes": genes, "ev_text": ev_text, "key": key})
        if not pending:
            return out

        batches = [pending[i:i + self.batch_size]
                   for i in range(0, len(pending), self.batch_size)]
        workers = min(self.max_workers, len(batches))
        dirty = False
        print(f"  FactorQualityScorer({self.model}): scoring {len(pending)} factors "
              f"in {len(batches)} call(s) of <= {self.batch_size} ({workers}-way)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self._score_batch, b) for b in batches]
            for done, fut in enumerate(as_completed(futs), 1):
                for label, key, row in fut.result():
                    out[label] = row
                    q = row.get("quality")
                    if isinstance(q, (int, float)) and q == q:  # cache non-NaN only
                        self.cache[key] = row
                        dirty = True
                if dirty:  # save after each batch — survives Ctrl-C
                    self._save_cache()
                print(f"    {done}/{len(batches)} call(s) done", end="\r", flush=True)
        print()
        n_nan = sum(1 for r in out.values() if not (r.get("quality") == r.get("quality")))
        if n_nan:
            print(f"  ! FactorQualityScorer({self.model}): {n_nan}/{len(out)} factors unscored "
                  "(NaN) — rerun to fill them; NaNs are not cached.")
        return out

    def _score_batch(self, batch: list[dict]) -> list[tuple]:
        """Score one batch in one LLM call. Returns ``[(label, key, row), ...]``."""
        labels = [it["label"] for it in batch]
        items = [{"label": it["label"], "genes": it["genes"], "ev_text": it["ev_text"]}
                 for it in batch]
        try:
            by_label = self._match_by_id(labels, self._call_batch(items))
        except Exception as exc:
            print(f"  ! FactorQualityScorer({self.model}): batch failed: {exc}")
            by_label = {}

        results: list[tuple] = []
        for it in batch:
            row = by_label.get(it["label"])
            q = row.get("quality") if isinstance(row, dict) else None
            if not isinstance(q, (int, float)) or isinstance(q, bool) or q != q:
                results.append((it["label"], it["key"], self._nan_row(it["label"])))
                continue
            row = {"id": it["label"], "quality": int(q),
                   "program": row.get("program"), "reason": row.get("reason")}
            results.append((it["label"], it["key"], row))
        return results


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------


def smoke_test_api(scorer_cls, **kwargs):
    """Run a quick monocyte-vs-garbage check against any 0-100 scorer class."""
    scorer = scorer_cls(
        cache_path=None,
        cell_type_context="classical human monocytes from peripheral blood",
        **kwargs,
    )
    out = scorer.score_batch(
        {
            "monocyte_module": ["CD14", "FCN1", "S100A8", "S100A9", "LYZ", "VCAN"],
            "random_garbage": ["RBM27", "POLR3K", "PSMA1", "MIR4500HG", "LRRC8B"],
        }
    )
    print(f"{scorer_cls.__name__}({scorer.model}): {out}")
    assert out["monocyte_module"]["score"] >= 70, "monocyte module should score high"
    assert out["random_garbage"]["score"] <= 40, "monocyte garbage should score low"


def smoke_test_quality(**kwargs):
    """One LLM call: a textbook OXPHOS factor (strong evidence) must score >= 8,
    a random list with null evidence <= 3. Exercises prompt + schema + parsing."""
    scorer = FactorQualityScorer(
        cache_path=None,
        cell_type_context="classical human monocytes from peripheral blood",
        **kwargs,
    )
    good = {
        "genes": ["NDUFA1", "NDUFB2", "COX7C", "COX5B", "UQCRB", "ATP5F1E", "SDHB",
                  "CYC1", "MT-CO1", "MT-ND4"],
        "ev_text": ("  co-expression (in this population, 10/10 genes found): "
                    "eigengene_VE=0.55, mean_Spearman=+0.31, frac|r|>0.3=0.48\n"
                    "  enriched[lib1]: HALLMARK_OXIDATIVE_PHOSPHORYLATION "
                    "(ER=12.4, q=3.1e-14, overlap 9/200, sig)\n"
                    "  embedding compactness (centroid cosine): 0.71"),
    }
    bad = {
        "genes": ["RBM27", "POLR3K", "MIR4500HG", "LRRC8B", "ZNF706", "TMEM248",
                  "CCDC58", "FAM118A", "SPATA5L1", "ANKRD13C"],
        "ev_text": ("  co-expression (in this population, 10/10 genes found): "
                    "eigengene_VE=0.06, mean_Spearman=+0.01, frac|r|>0.3=0.00\n"
                    "  enriched: no gene set overlaps the top genes\n"
                    "  embedding compactness (centroid cosine): 0.12"),
    }
    out = scorer.score_factors({"oxphos_module": good, "random_garbage": bad})
    print(f"FactorQualityScorer({scorer.model}): {out}")
    assert out["oxphos_module"]["quality"] >= 8, "textbook OXPHOS module should score >= 8"
    assert out["random_garbage"]["quality"] <= 3, "random garbage should score <= 3"


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("claude", "all"):
        smoke_test_api(ClaudeAPIScorer)
    if which in ("gemini", "all"):
        smoke_test_api(GeminiAPIScorer)
    if which == "cli":
        smoke_test_api(ClaudeCLIScorer, model="haiku")
    if which in ("quality", "all"):
        smoke_test_quality()
