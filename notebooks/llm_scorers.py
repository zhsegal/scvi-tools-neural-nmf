"""Batched LLM scoring of gene lists for ``SemanticBenchmark``.

Three scorers, all sharing the same interface so they're interchangeable in
``benchmarking.SemanticBenchmark._score_*_llm``:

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
            with self.cache_path.open("wb") as fh:
                pickle.dump(self.cache, fh)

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
# Evidence-grounded, self-verifying agent
# ---------------------------------------------------------------------------
#
# Unlike the gene-name-only scorers above, this agent is *fed the evidence*
# (in-population co-expression, curated enrichment, embedding neighbors — built
# by ``factor_evidence.build_factor_evidence``) and must ground its judgement in
# it, then verifies its own claims against the data/gene-set libraries before
# committing (cf. GeneAgent 2024; Ideker et al., Nat. Methods 2024). Returns a
# structured verdict, not a bare 0-100 scalar.


_VERDICT_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {
            "type": "string",
            "description": "the factor label, echoed back EXACTLY as given",
        },
        "program": {
            "type": "string",
            "maxLength": 80,
            "description": "2-6 word program name, or 'noise / mixed' if none",
        },
        "verdict": {
            "type": "string",
            "enum": ["single_program", "mixture", "noise"],
            "description": "single coherent program vs a mixture of >=2 vs noise",
        },
        "score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100,
            "description": "0-100 coherence as a single program (0=random, 100=textbook)",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "calibrated probability a domain expert accepts the label",
        },
        "evidence_agreement": {
            "type": "string",
            "enum": ["supported", "partial", "contradicted"],
            "description": "does the quantitative evidence back the label",
        },
        "supporting_genes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "given genes that belong to the named program",
        },
        "contradicting_genes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "given genes inconsistent with the named program",
        },
    },
    "required": ["id", "program", "verdict", "score", "confidence", "evidence_agreement"],
}

# Batched output: one call scores many factors, returning one verdict each. Amortizes
# the (large) per-call `claude -p` harness overhead + the scorer's fixed prefix across
# the whole batch instead of paying it per factor.
_VERDICT_ARRAY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {"type": "array", "items": _VERDICT_TOOL_SCHEMA},
    },
    "required": ["verdicts"],
}

# Every `claude -p` call disables all built-in tools: the scorer needs none (it uses
# --json-schema structured output), and with no tools the model is forced to one-shot
# the answer — this both shrinks the loaded context and prevents runaway agentic loops
# (a single available tool can send the process off exploring and blow up token use).
_CLI_DISALLOWED_TOOLS = [
    "Bash", "BashOutput", "KillShell", "Read", "Edit", "MultiEdit", "Write",
    "NotebookEdit", "Glob", "Grep", "Task", "TodoWrite", "WebFetch", "WebSearch",
    "SlashCommand", "ExitPlanMode",
]


def _evidence_system_prompt(cell_type_context: str) -> str:
    return (
        "You are a rigorous single-cell biology analyst. You score how well a "
        "latent factor's top genes form ONE coherent, interpretable biological "
        f"program in {cell_type_context}. "
        "You are given, per factor, the ranked top genes AND quantitative "
        "evidence: (a) in-population co-expression (module-eigengene variance "
        "explained and mean pairwise Spearman among the genes IN THESE CELLS), "
        "(b) curated MSigDB gene-set enrichment, (c) gene-embedding neighbors. "
        "Ground your judgement in this evidence — do NOT rely on gene names "
        "alone; recognizable names with no co-expression and no enrichment are "
        "noise. Rules: "
        "if the genes neither co-express here (low eigengene VE, ~0 mean "
        "Spearman) NOR enrich any curated set, call it 'noise' with confidence "
        "< 0.2; if two or more distinct programs are present, call it 'mixture'; "
        "reserve confidence > 0.8 and score > 80 for programs the evidence "
        "clearly supports; a textbook module backed by strong evidence is 90+. "
        "`confidence` in [0,1] is your calibrated probability that a domain "
        "expert would accept the program label. `supporting_genes` are the given "
        "genes belonging to the program; `contradicting_genes` are the "
        "off-program ones. `evidence_agreement` states whether the quantitative "
        "evidence supports / partially supports / contradicts your label. "
        "Echo the factor label verbatim in `id`; never put the program name in `id`."
    )


class EvidenceGroundedScorer(_BaseScorer):
    """Evidence-grounded, self-verifying factor-coherence agent.

    Scored via :meth:`score_factors`, which takes evidence bundles (from
    ``factor_evidence.build_factor_evidence``) rather than gene lists alone. Each
    factor is scored, then — when ``verify`` is set — the verdict is checked
    against the data/library evidence and, on a confident-but-unsupported
    mismatch, the agent is re-prompted with a verification report and revises.

    Two backends (both give the same structured verdict):

    - ``backend="cli"`` (default) — shells out to the ``claude -p`` CLI, so it
      uses the local Claude Code subscription and needs **no API key**. This is
      the same mechanism as the legacy :class:`ClaudeCLIScorer`; model is a CLI
      alias (``"opus"`` / ``"sonnet"`` / ``"haiku"``).
    - ``backend="api"`` — direct Anthropic API (needs ``ANTHROPIC_API_KEY``);
      model is a full id (e.g. ``"claude-opus-4-8"``), supports prompt caching.

    Cache key folds in the model, cell-type context, gene hash, an evidence
    digest, and the ``verify`` flag, so changing any of them re-scores.
    """

    def __init__(
        self,
        model: str | None = None,
        cache_path: Path | str | None = None,
        cell_type_context: str = DEFAULT_CELL_TYPE_CONTEXT,
        verify: bool = True,
        backend: str = "cli",
        cwd: str = "/tmp",
        thinking_budget: int | None = None,
        timeout: int = 300,
        max_tokens: int = 8192,
        max_workers: int = 8,
        batch_size: int = 10,
    ):
        if backend not in ("cli", "api"):
            raise ValueError(f"backend must be 'cli' or 'api', got {backend!r}")
        if model is None:
            model = "opus" if backend == "cli" else "claude-opus-4-8"
        super().__init__(model, cache_path, cell_type_context, timeout)
        self.verify = verify
        self.backend = backend
        self.cwd = cwd
        self.thinking_budget = thinking_budget
        self.max_tokens = max_tokens
        self.max_workers = max(1, int(max_workers))
        self.batch_size = max(1, int(batch_size))
        self._client = None
        if backend == "api":
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    "EvidenceGroundedScorer(backend='api') requires `anthropic` "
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
    def _user_prompt(label, genes, evidence_text, note=None):
        parts = [
            f"Factor label: {label}",
            f"Top genes (ranked): {', '.join(genes)}",
            "",
            "Evidence:",
            evidence_text or "  (none available)",
        ]
        if note:
            parts += ["", note]
        parts += ["", "Score this factor. Set `id` to the factor label exactly."]
        return "\n".join(parts)

    def _call_once(self, label, genes, evidence_text, note=None) -> dict:
        if self.backend == "cli":
            return self._call_cli(label, genes, evidence_text, note)
        return self._call_api(label, genes, evidence_text, note)

    def _cli_invoke(self, prompt: str, schema: dict) -> dict:
        """One ``claude -p`` call returning parsed structured output (Claude Code
        subscription; no API key). The prompt goes on stdin (not argv) so the
        variadic ``--disallowedTools`` can't swallow it, and all tools are disabled
        so the model one-shots the answer with a minimal context."""
        cmd = [
            "claude", "-p", "--model", self.model,
            "--output-format", "json",
            "--append-system-prompt", _evidence_system_prompt(self.cell_type_context),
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

    def _call_cli(self, label, genes, evidence_text, note=None) -> dict:
        """Score a single factor via the ``claude -p`` CLI."""
        return self._cli_invoke(
            self._user_prompt(label, genes, evidence_text, note), _VERDICT_TOOL_SCHEMA)

    def _call_api(self, label, genes, evidence_text, note=None) -> dict:
        system = [{
            "type": "text",
            "text": _evidence_system_prompt(self.cell_type_context),
            "cache_control": {"type": "ephemeral"},
        }]
        tools = [{
            "name": "score_factor",
            "description": "Return the structured coherence verdict for this factor.",
            "input_schema": _VERDICT_TOOL_SCHEMA,
            "cache_control": {"type": "ephemeral"},
        }]
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            tool_choice={"type": "tool", "name": "score_factor"},
            messages=[{
                "role": "user",
                "content": self._user_prompt(label, genes, evidence_text, note),
            }],
            timeout=self.timeout,
        )
        if self.thinking_budget:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
            kwargs["tool_choice"] = {"type": "auto"}
        resp = self._client.messages.create(**kwargs)
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and block.name == "score_factor":
                payload = block.input
                if isinstance(payload, str):
                    payload = json.loads(payload)
                return payload
        raise RuntimeError(
            f"EvidenceGroundedScorer: no score_factor tool_use "
            f"(stop_reason={resp.stop_reason})"
        )

    # -- batched call (many factors per LLM call) --------------------------
    @staticmethod
    def _batch_user_prompt(items: list[dict]) -> str:
        """One prompt scoring many factors. ``items`` = list of
        ``{label, genes, ev_text, note?}``."""
        parts = [
            f"Score the following {len(items)} latent factors for biological "
            "coherence as single expression programs. Apply the SAME strict "
            "standard to every factor. For EACH factor, return exactly one verdict "
            "object and set its `id` to that factor's label EXACTLY as given."
        ]
        for it in items:
            parts += [
                "",
                f"=== Factor {it['label']} ===",
                f"Top genes (ranked): {', '.join(it['genes'])}",
                "Evidence:",
                it.get("ev_text") or "  (none available)",
            ]
            if it.get("note"):
                parts.append(it["note"])
        parts += ["", f"Return exactly {len(items)} verdicts in `verdicts`, one per "
                  "factor, each `id` echoing the corresponding factor label above."]
        return "\n".join(parts)

    @staticmethod
    def _match_verdicts(labels, verdicts) -> dict[str, dict]:
        """Map each requested label -> verdict dict. Match by `id`; positional
        fallback when counts align. Missing labels are left absent (the caller
        supplies a NaN fallback)."""
        labels = [str(x) for x in labels]
        label_set = set(labels)
        entries = [v for v in (verdicts or []) if isinstance(v, dict)]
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

    def _call_batch(self, items: list[dict]) -> list[dict]:
        """Score a batch of factors in ONE LLM call; returns the raw verdict list."""
        if self.backend == "cli":
            structured = self._cli_invoke(
                self._batch_user_prompt(items), _VERDICT_ARRAY_SCHEMA)
        else:
            structured = self._call_api_batch(items)
        if isinstance(structured, dict):
            return structured.get("verdicts", []) or []
        return structured or []

    def _call_api_batch(self, items: list[dict]) -> dict:
        system = [{
            "type": "text",
            "text": _evidence_system_prompt(self.cell_type_context),
            "cache_control": {"type": "ephemeral"},
        }]
        tools = [{
            "name": "score_factors",
            "description": "Return one structured coherence verdict per factor.",
            "input_schema": _VERDICT_ARRAY_SCHEMA,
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
            f"EvidenceGroundedScorer: no score_factors tool_use "
            f"(stop_reason={resp.stop_reason})"
        )

    def _nan_verdict(self, label) -> dict:
        return {"id": label, "program": None, "verdict": "noise",
                "score": float("nan"), "confidence": float("nan"),
                "evidence_agreement": None, "verified": bool(self.verify),
                "revised": False}

    # -- deterministic verification ---------------------------------------
    @staticmethod
    def _mismatch(evidence: dict, verdict: dict):
        """Return a verification note if the verdict is confident but the
        evidence (co-expression + best curated overlap) doesn't back it, else None."""
        ce = evidence.get("coexpression", {})
        ve = ce.get("eigengene_ve")
        rho = ce.get("mean_spearman")
        best = evidence.get("best_set_overlap")
        conf = verdict.get("confidence")
        weak_coexpr = (ve is not None and ve == ve and ve < 0.25) and (
            rho is None or rho != rho or rho < 0.1)
        frac = (best or {}).get("overlap_frac", 0.0)
        weak_curated = frac < 0.25
        if conf is not None and conf >= 0.7 and weak_coexpr and weak_curated:
            best_txt = (f"{best['gene_set']} (overlap {best['overlap']}/{best['set_size']})"
                        if best else "no curated set")
            return (
                "VERIFICATION — reconcile before finalizing: you named "
                f"'{verdict.get('program')}' at confidence {conf:.2f}, but in "
                f"these cells the genes barely co-express (eigengene_VE="
                f"{ve:.2f}, mean_Spearman={rho if rho == rho else float('nan'):+.2f}) "
                f"and their best curated match is weak ({best_txt}, "
                f"{frac:.0%} of the genes). If the data do not support a single "
                "coherent program, lower confidence, set verdict to 'mixture' or "
                "'noise', and set evidence_agreement to 'partial' or 'contradicted'."
            )
        return None

    # -- public entry point ------------------------------------------------
    def _cache_key(self, genes, evidence_digest=""):
        return (self.model, self.cell_type_context, _gene_hash(genes),
                evidence_digest, bool(self.verify))

    @staticmethod
    def _evidence_digest(evidence: dict) -> str:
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
        (or ``{}``). Returns ``{label: verdict-dict}`` with the tool-schema fields
        plus ``verified`` and ``revised`` flags.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from factor_evidence import format_evidence

        out: dict[str, dict] = {}
        pending: list[dict] = []  # {label, genes, evidence, ev_text, key}
        for label, payload in factor_to_payload.items():
            genes = list(payload.get("genes", []))
            evidence = payload.get("evidence", {}) or {}
            key = self._cache_key(genes, self._evidence_digest(evidence))
            if key in self.cache:
                out[label] = self.cache[key]
                continue
            ev_text = format_evidence(evidence) if evidence else ""
            pending.append({"label": label, "genes": genes, "evidence": evidence,
                            "ev_text": ev_text, "key": key})
        if not pending:
            return out

        # Many factors per LLM call: the dominant cost is the fixed per-call harness
        # overhead (a fresh `claude -p` reloads the whole system prompt + tool schemas),
        # so batching ~batch_size factors amortizes it. Batches run concurrently; the
        # verify re-score is itself batched (one extra call per batch, not per factor).
        batches = [pending[i:i + self.batch_size]
                   for i in range(0, len(pending), self.batch_size)]
        workers = min(self.max_workers, len(batches))
        dirty = False
        print(f"  EvidenceGroundedScorer({self.model}): scoring {len(pending)} factors "
              f"in {len(batches)} batch(es) of <= {self.batch_size} ({workers}-way)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self._score_batch, b) for b in batches]
            for done, fut in enumerate(as_completed(futs), 1):
                for label, key, verdict in fut.result():
                    out[label] = verdict
                    sc = verdict.get("score")
                    if isinstance(sc, (int, float)) and sc == sc:  # cache non-NaN only
                        self.cache[key] = verdict
                        dirty = True
                if dirty:  # save after each batch — survives Ctrl-C
                    self._save_cache()
                print(f"    {done}/{len(batches)} batches done", end="\r", flush=True)
        print()
        return out

    def _score_batch(self, batch: list[dict]) -> list[tuple]:
        """Score one batch (one LLM call) + a batched verify re-score for any
        confident-but-unsupported verdicts. Returns ``[(label, key, verdict), ...]``."""
        labels = [it["label"] for it in batch]
        items = [{"label": it["label"], "genes": it["genes"], "ev_text": it["ev_text"]}
                 for it in batch]
        try:
            by_label = self._match_verdicts(labels, self._call_batch(items))
        except Exception as exc:
            print(f"  ! EvidenceGroundedScorer({self.model}): batch failed: {exc}")
            by_label = {}

        results: list[tuple] = []
        reverify: list[tuple] = []  # (item, note) for confident-but-unsupported factors
        for it in batch:
            verdict = by_label.get(it["label"])
            if not isinstance(verdict, dict) or not isinstance(verdict.get("score"), (int, float)):
                results.append((it["label"], it["key"], self._nan_verdict(it["label"])))
                continue
            verdict.setdefault("id", it["label"])
            verdict["verified"] = bool(self.verify)
            verdict["revised"] = False
            note = self._mismatch(it["evidence"], verdict) if self.verify else None
            if note is not None:
                reverify.append((it, note))
                continue
            verdict.setdefault("evidence_agreement",
                               "contradicted" if self._mismatch(it["evidence"], verdict)
                               else "supported")
            results.append((it["label"], it["key"], verdict))

        if reverify:
            items2 = [{"label": it["label"], "genes": it["genes"],
                       "ev_text": it["ev_text"], "note": note} for it, note in reverify]
            try:
                v2 = self._match_verdicts([it["label"] for it, _ in reverify],
                                          self._call_batch(items2))
            except Exception as exc:
                print(f"  ! EvidenceGroundedScorer({self.model}): verify batch failed: {exc}")
                v2 = {}
            for it, _ in reverify:
                verdict = v2.get(it["label"])
                if not isinstance(verdict, dict) or not isinstance(verdict.get("score"), (int, float)):
                    verdict = by_label.get(it["label"]) or self._nan_verdict(it["label"])
                    revised = False
                else:
                    revised = True
                verdict.setdefault("id", it["label"])
                verdict["verified"] = True
                verdict["revised"] = revised
                verdict.setdefault("evidence_agreement",
                                   "contradicted" if self._mismatch(it["evidence"], verdict)
                                   else "supported")
                results.append((it["label"], it["key"], verdict))
        return results


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def smoke_test_api(scorer_cls, **kwargs):
    """Run a quick monocyte-vs-garbage check against any scorer class."""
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
    assert out["random_garbage"]["score"] <= 40, "random garbage should score low"


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("claude", "all"):
        smoke_test_api(ClaudeAPIScorer)
    if which in ("gemini", "all"):
        smoke_test_api(GeminiAPIScorer)
    if which == "cli":
        smoke_test_api(ClaudeCLIScorer, model="haiku")
