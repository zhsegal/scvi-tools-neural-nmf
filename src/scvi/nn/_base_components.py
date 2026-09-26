import collections
import math
from collections.abc import Callable, Iterable
from typing import Literal

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import ModuleList

from scvi.nn._utils import ExpActivation


def _identity(x):
    return x


class PositiveLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, std=0.1, mean=-0.5):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * std + mean)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        weight = torch.nn.functional.softplus(self.weight)
        if self.bias is not None:
            return torch.nn.functional.linear(x, weight, self.bias)
        return torch.nn.functional.linear(x, weight)


class SemanticPositiveLinear(nn.Module):
    """Structural gene-embedding decoder: loadings are a function of a frozen gene embedding.

    W = softplus(logit(g, k)), shape [out_features(G), in_features(K)], where S is the frozen
    L2-normalized gene embedding [G, D] and alpha [K, D] are learned factor embeddings (each factor =
    a direction in embedding space). Drop-in replacement for ``PositiveLinear`` as the ``X_layer`` of
    a ``DualLinear`` — same forward signature, non-negative weights.

    Two parameterizations of the logit:

    ``scale_mode='raw'`` (default, the original)
        ``logit = (S @ alpha.T)/tau - b``. Here ``||alpha_k||/tau`` *is* the inverse temperature and
        gradient descent grows it without bound: on haniffa_cd8 it went from 1 at k-means init to
        22-39, which with a per-factor cosine std of ~0.06 puts 73% of logits below -3. Softplus below
        -3 is effectively ``exp``, i.e. an unbounded multiplicative link, so a 0.1 cosine difference
        becomes a 20x loading ratio and each gene's K-vector goes near one-hot. ``tau`` cannot fix this
        because it is the same knob the optimizer is already free to move.

    ``scale_mode='decoupled'`` (recommended)
        ``logit = s_k * cos(S_g, alpha_k) - b_k`` with ``alpha`` L2-normalized on use, so direction and
        sharpness are separate parameters. ``s_k`` is bounded by construction,
        ``s = s_min + (s_max - s_min) * sigmoid(scale_raw)`` — a sigmoid rather than ``exp`` + clamp so
        the gradient does not vanish at the boundary (cf. CLIP's learned-and-clamped logit scale;
        ArcFace/CosFace normalize prototypes and fix the scale outright).

    ``b_mode='quantile'`` makes breadth an explicit knob: ``b_k`` is pinned at the ``b_quantile``
    quantile of that factor's cosines, so ~``(1 - b_quantile)`` of genes sit above the softplus knee.
    (With ``b_slack=0`` the ``b`` parameter is then inert — no gradient reaches it. It stays registered
    so a checkpoint can be reloaded under either ``b_mode``.)
    The quantile is taken over **valid** rows only — genes missing from the embedding vocabulary have
    an all-zero row and hence cosine exactly 0 for every factor, which would drag every threshold
    toward 0 and recreate a linear-regime "dump" factor. With ``b_slack > 0`` the data may move the
    threshold within +-``b_slack`` logits.

    ``missing_residual=True`` gives the vocabulary-missing genes their own bounded free logits
    (expiMap-style de novo capacity) so they stop forcing one factor to be a near-constant dump for
    all of them; ``bias=True`` adds a per-gene intercept, which the surrounding ``DualLinear``/
    ``LinearDecoderSCVI`` chain already threads but this layer used to silently drop.

    ``b_detach=False`` stops detaching the quantile threshold. Detached (the default, and what every
    run through Round C used), the gradient sees a *fixed* ``b_eff`` and therefore reads "raising
    ``s_k`` lifts every top gene's logit" as a free win — which is why ``s_k`` walks to
    ``logit_scale_max`` in every configuration tried, at 15, 30 and 60. Mathematically ``q_k`` scales
    with ``s_k``, so letting the gradient flow through it removes that phantom incentive and lets the
    data choose a sharpness inside the bound.

    ``proj_dim=d`` inserts a learned, **gene-independent** projection ``P [D, d]`` before the
    similarity: ``logit = s_k * cos(S_g P, alpha_k) - b_k`` with ``alpha [K, d]``. Without it the
    similarity is a plain cosine in the raw embedding metric, so every embedding direction counts
    equally and the only way to sharpen the map is to raise ``s_k``. Because ``P`` does not depend on
    ``g``, the zero-shot path stays legal — an unseen gene is projected by the same matrix.

    ``gate_mode='gene_factor'`` (or ``'gene'``) multiplies the loadings by hard-concrete L0 gates
    (Louizos et al. 2018), ``W = m ⊙ softplus(logit)``. The gates can only switch a loading OFF: the
    embedding still decides which factor a gene can belong to, and the data decides whether it
    does. That targets the failure the structural decoder cannot fix by itself. A gene inside factor
    k's cosine cap gets its loading whether or not its counts move with ``z_k``. Measured on
    haniffa_cd8, a "G2M"-named factor's expressed genes were GZMK/CD74/CCL5. Gates start open
    (``gate_init``), are penalized through :meth:`l0_penalty` (expected open fraction), and are
    undefined for an unseen gene. :meth:`weights_for` is therefore the ungated prior, i.e. the
    loading the gene would have before the data pruned it.
    """

    _HC_BETA, _HC_GAMMA, _HC_ZETA = 2.0 / 3.0, -0.1, 1.1   # hard-concrete temperature / stretch

    def __init__(
        self,
        semantic_map,
        n_latent,
        tau=1.0,
        alpha_init=None,
        scale_mode: Literal["raw", "decoupled"] = "raw",
        logit_scale_init: float = 15.0,
        logit_scale_min: float = 5.0,
        logit_scale_max: float = 30.0,
        learn_scale: bool = True,
        b_mode: Literal["free", "quantile"] = "free",
        b_quantile: float = 0.98,
        b_slack: float = 0.0,
        b_detach: bool = True,
        missing_residual: bool = False,
        missing_residual_max: float = 3.0,
        bias: bool = False,
        proj_dim: int | None = None,
        gate_mode: Literal["gene", "gene_factor"] | None = None,
        gate_init: float = 3.0,
        full_residual: bool = False,
    ):
        super().__init__()
        if scale_mode not in ("raw", "decoupled"):
            raise ValueError(f"scale_mode must be 'raw' or 'decoupled', got {scale_mode!r}")
        if b_mode not in ("free", "quantile"):
            raise ValueError(f"b_mode must be 'free' or 'quantile', got {b_mode!r}")
        if gate_mode not in (None, "gene", "gene_factor"):
            raise ValueError(f"gate_mode must be None, 'gene' or 'gene_factor', got {gate_mode!r}")
        S = torch.nn.functional.normalize(semantic_map.float(), p=2, dim=1)
        # non-persistent: S is rebuilt from `semantic_map`, which SemanticSCVI already carries in
        # init_params_, so persisting it only bloated the checkpoint (~11 MB of 38 MB).
        self.register_buffer("S", S, persistent=False)
        self.register_buffer("valid_mask", S.norm(dim=1) > 0, persistent=False)
        n_dim = S.shape[1]
        if proj_dim is None:
            self.register_parameter("proj", None)
        else:
            proj_dim = int(proj_dim)
            if not 0 < proj_dim <= n_dim:
                raise ValueError(f"proj_dim must be in (0, {n_dim}], got {proj_dim}")
            p0 = torch.empty(n_dim, proj_dim)
            nn.init.orthogonal_(p0)  # norm-preserving up to sqrt(d/D); rows renormalized on use
            self.proj = nn.Parameter(p0)
            n_dim = proj_dim
        if alpha_init is None:
            alpha_init = torch.randn(n_latent, n_dim) * (n_dim ** -0.5)
        elif self.proj is not None and alpha_init.shape[1] != n_dim:
            # the caller's k-means centroids live in the raw embedding space; project them through the
            # same (initially random-orthogonal) P rather than re-running k-means in projected space,
            # which is the same init up to the projection's distance distortion
            alpha_init = alpha_init.float() @ self.proj.detach()
        self.alpha = nn.Parameter(alpha_init.clone().float())  # [K, D] (or [K, proj_dim])
        self.b = nn.Parameter(torch.zeros(n_latent))           # per-factor threshold
        # a tensor buffer (not a float) so it follows .to(device); non-persistent because
        # `factor_temp` already round-trips through init_params_.
        self.register_buffer("tau", torch.tensor(float(tau)), persistent=False)

        self.scale_mode = scale_mode
        self.b_mode = b_mode
        self.b_quantile = float(b_quantile)
        self.b_slack = float(b_slack)
        self.b_detach = bool(b_detach)
        self.missing_residual = bool(missing_residual)
        self.missing_residual_max = float(missing_residual_max)

        if scale_mode == "decoupled":
            if not (logit_scale_min < logit_scale_init < logit_scale_max):
                raise ValueError("need logit_scale_min < logit_scale_init < logit_scale_max")
            self.logit_scale_min = float(logit_scale_min)
            self.logit_scale_max = float(logit_scale_max)
            frac = (logit_scale_init - logit_scale_min) / (logit_scale_max - logit_scale_min)
            raw0 = torch.full((n_latent,), math.log(frac / (1.0 - frac)))
            self.scale_raw = nn.Parameter(raw0, requires_grad=bool(learn_scale))

        if self.missing_residual:
            missing_idx = (~self.valid_mask).nonzero(as_tuple=True)[0]
            self.register_buffer("missing_idx", missing_idx, persistent=False)
            self.residual = nn.Parameter(torch.zeros(missing_idx.numel(), n_latent))

        if bias:
            self.gene_bias = nn.Parameter(torch.zeros(S.shape[0]))
        else:
            self.register_parameter("gene_bias", None)

        # free per-gene x factor logit correction on top of the embedding prior (penalized by the
        # module); unseen genes get the prior alone, see `prior_weight` / `weights_for`
        if full_residual:
            self.full_residual = nn.Parameter(torch.zeros(S.shape[0], n_latent))
        else:
            self.register_parameter("full_residual", None)

        self.gate_mode = gate_mode
        if gate_mode is not None:
            shape = (S.shape[0], 1) if gate_mode == "gene" else (S.shape[0], n_latent)
            self.gate_logit = nn.Parameter(torch.full(shape, float(gate_init)))
        else:
            self.register_parameter("gate_logit", None)

    def gates(self):
        """Hard-concrete gates in [0, 1] (stochastic in training, their mean in eval), or None."""
        if self.gate_logit is None:
            return None
        if self.training:
            u = torch.rand_like(self.gate_logit).clamp(1e-6, 1.0 - 1e-6)
            s = torch.sigmoid((u.log() - (-u).log1p() + self.gate_logit) / self._HC_BETA)
        else:
            s = torch.sigmoid(self.gate_logit)
        return (s * (self._HC_ZETA - self._HC_GAMMA) + self._HC_GAMMA).clamp(0.0, 1.0)

    def l0_penalty(self):
        """Expected fraction of open gates (the L0 term, normalized so its weight is per-model)."""
        if self.gate_logit is None:
            return self.alpha.new_zeros(())
        shift = self._HC_BETA * math.log(-self._HC_GAMMA / self._HC_ZETA)
        return torch.sigmoid(self.gate_logit - shift).mean()

    def logit_scale(self):
        """Per-factor inverse temperature actually in force (``||alpha_k||/tau`` in raw mode)."""
        if self.scale_mode == "raw":
            return self.alpha.norm(dim=1) / self.tau
        span = self.logit_scale_max - self.logit_scale_min
        return self.logit_scale_min + span * torch.sigmoid(self.scale_raw)

    def _embed(self, S):
        """Apply the learned projection, if any. Gene-independent, so it is zero-shot legal."""
        if self.proj is None:
            return S
        return torch.nn.functional.normalize(S @ self.proj, p=2, dim=1)

    def _raw_logits(self, S):
        """Pre-threshold logits for an arbitrary (already L2-normalized) embedding matrix."""
        S = self._embed(S)
        if self.scale_mode == "raw":
            return (S @ self.alpha.t()) / self.tau
        a = torch.nn.functional.normalize(self.alpha, p=2, dim=1)
        return (S @ a.t()) * self.logit_scale()

    def b_eff(self, raw_logits=None):
        """Per-factor threshold actually subtracted.

        In ``b_mode='quantile'`` this is a function of the **training** genes' logit distribution, so
        evaluating unseen genes must reuse this value rather than recompute the quantile over the new
        gene set (which would re-centre the threshold on different data).
        """
        if self.b_mode == "free":
            return self.b
        if raw_logits is None:
            raw_logits = self._raw_logits(self.S)
        # valid rows only: zero-embedding genes have cos == 0 for every factor
        q_in = raw_logits[self.valid_mask]
        q = torch.quantile(q_in.detach() if self.b_detach else q_in, self.b_quantile, dim=0)
        return q + (self.b_slack * torch.tanh(self.b) if self.b_slack > 0 else 0.0)

    def logits_for(self, semantic_map_new):
        """Logits [G_new, K] for genes this layer never saw, with ``b_eff`` frozen at its training value.

        Undefined whenever a gene-indexed *parameter* exists — a per-gene intercept (``bias=True``) or
        the vocabulary-missing residual has no value for an unseen gene, so those configurations cannot
        make a zero-shot prediction and say so rather than silently dropping the term.
        """
        if self.gene_bias is not None:
            raise ValueError(
                "logits_for() is undefined with bias=True: the per-gene intercept is a free "
                "parameter with no value for an unseen gene."
            )
        if self.missing_residual:
            raise ValueError(
                "logits_for() is undefined with missing_residual=True: the residual is a free "
                "per-gene logit with no value for an unseen gene."
            )
        S_new = torch.nn.functional.normalize(
            semantic_map_new.float().to(self.S.device), p=2, dim=1
        )
        return self._raw_logits(S_new) - self.b_eff()

    def weights_for(self, semantic_map_new):
        """Non-negative loadings [G_new, K] for unseen genes — the zero-shot prediction of the
        structural decoder. A free-``W`` decoder has no counterpart: its weight matrix has no row for
        a gene that was not in the training gene set. Ungated: an unseen gene has no gate."""
        return torch.nn.functional.softplus(self.logits_for(semantic_map_new))

    def _logits(self):
        logits = self._raw_logits(self.S)
        logits = logits - self.b_eff(logits)
        if self.missing_residual:
            logits = logits.index_add(
                0, self.missing_idx, self.missing_residual_max * torch.tanh(self.residual)
            )
        if self.gene_bias is not None:
            logits = logits + self.gene_bias.unsqueeze(1)
        if self.full_residual is not None:
            logits = logits + self.full_residual
        return logits

    def prior_weight(self):
        """Loadings from the embedding alone (no residual, gates, bias): ``weights_for`` on the
        training genes reproduces this exactly."""
        raw = self._raw_logits(self.S)
        return torch.nn.functional.softplus(raw - self.b_eff(raw))

    def residual_l1(self):
        if self.full_residual is None:
            return self.alpha.new_zeros(())
        return self.full_residual.abs().mean()

    def ungated_weight(self):
        """The embedding-only loadings, before any gate prunes them."""
        return torch.nn.functional.softplus(self._logits())

    def effective_weight(self):
        w = self.ungated_weight()
        m = self.gates()
        return w if m is None else w * m

    @torch.no_grad()
    def logit_stats(self):
        """Diagnostics for the sharpness failure mode. ``frac_below_m3`` near 1 means softplus is
        acting as ``exp`` and the per-gene loading profile is effectively one-hot."""
        logits = self._logits()[self.valid_mask]
        return {
            "frac_below_m3": float((logits < -3).float().mean()),
            "logit_std_per_factor": logits.std(0).cpu().numpy(),
            "logit_mean_per_factor": logits.mean(0).cpu().numpy(),
            "logit_scale": self.logit_scale().detach().cpu().numpy(),
        }

    def forward(self, x):
        return torch.nn.functional.linear(x, self.effective_weight())


class SemanticAdditiveDecoder(nn.Module):
    """Rate-additive semantic NMF decoder: each factor is a gene *distribution* read off the embedding.

    ``px_scale = softmax_g( log(β_0g + Σ_k h_k β_kg) + c_{batch, g} )`` with

    * ``β_k = softmax_g(s_k · cos(S_g, α_k))`` — factor k's program, a distribution over genes that
      is an explicit function of the frozen embedding (same ``α``, ``s_k``, projection machinery as
      :class:`SemanticPositiveLinear`; a per-factor threshold would be a no-op under the softmax);
    * ``β_0`` — a free background profile, so programs model counts added on top of a baseline
      instead of having to carry mean expression;
    * ``h ≥ 0`` — the factor activities (the module passes ``softplus(z)``);
    * ``c_{batch, g}`` — a per-batch gene offset, i.e. a multiplicative gene scale per batch.

    Versus the log-linear ``softmax(Wz)`` decoder:

    * **Programs add counts rather than multiply them.** This is NMF / topic-model composition, the
      one the DRVI ablation and cNMF favour for parts-based programs.
    * **Loading mass is conserved.** Putting ``β_k`` mass on a gene with no counts predicts counts
      where there are none, and moves mass away from the genes that do respond. The log-linear
      decoder loads such genes for free: on haniffa_cd8 they named 2/10 factors.
    * **``s_k`` gets a counter-force.** A sharper topic concentrates mass on fewer genes; a broader
      one spends it on genes that do not respond. So a factor's breadth is set by the likelihood
      instead of pinning at ``logit_scale_max``.

    Zero-shot: :meth:`betas_for` scores unseen genes with the training genes' normalizer, so their
    values are on the same scale as the trained ``β``.

    ``logit_norm='std'`` divides each factor's cosines by their spread over the training genes,
    ``β_k = softmax_g(s_k · cos(S_g, α_k) / σ_k)``, so ``s_k`` is in logit units per SD of cosine and
    sets the same breadth for every factor. With raw cosines, a factor whose ``α`` lands on one gene's
    embedding gets that gene as a many-SD outlier, and any fixed ``s`` then makes the program one-hot
    (haniffa_cd8 / Parse: 4 of 10 programs at 1-2 effective genes). ``σ_k`` is always taken from the
    training genes and detached, so :meth:`betas_for` stays on the trained scale.
    """

    def __init__(self, n_input, n_output, semantic_map, n_cat_list=None, *, background_init=None,
                 eps=1e-8, logit_norm=None, residual=False, **topic_kwargs):
        super().__init__()
        for k in ("missing_residual", "bias", "gate_mode"):
            if topic_kwargs.get(k):
                raise ValueError(f"SemanticAdditiveDecoder does not support {k}")
        if logit_norm not in (None, "std"):
            raise ValueError(f"logit_norm must be None or 'std', got {logit_norm!r}")
        self.logit_norm = logit_norm
        topic_kwargs.setdefault("b_mode", "free")
        self.topics = SemanticPositiveLinear(semantic_map, n_input, **topic_kwargs)
        n_cat_list = [c for c in (n_cat_list or []) if c > 1]
        self.n_batch = n_cat_list[0] if n_cat_list else 0
        if self.n_batch:
            self.batch_gene = nn.Parameter(torch.zeros(self.n_batch, n_output))
        else:
            self.register_parameter("batch_gene", None)
        bg = (torch.zeros(n_output) if background_init is None
              else torch.as_tensor(background_init, dtype=torch.float32).clone())
        self.background_logit = nn.Parameter(bg)
        self.eps = float(eps)
        # free per-gene x factor logit correction u: beta_k = softmax_g(prior logits + u); the module
        # penalizes |u|, so the embedding stays the program's prior rather than its definition
        if residual:
            self.residual = nn.Parameter(torch.zeros(n_output, n_input))
        else:
            self.register_parameter("residual", None)

    def topic_logits(self, S=None):
        logits = self.topics._raw_logits(self.topics.S if S is None else S)
        if self.logit_norm is None:
            return logits
        train = logits if S is None else self.topics._raw_logits(self.topics.S)
        # raw logits are s_k * cos, so s_k / std(raw) turns them into s_k * cos / std(cos)
        sd = train[self.topics.valid_mask].std(0).detach().clamp_min(1e-6)
        return logits * (self.topics.logit_scale() / sd)

    def eff_genes(self):
        """Effective genes per program, ``1 / sum_g beta_gk^2`` [K] (inverse participation ratio)."""
        return 1.0 / self.beta().pow(2).sum(0)

    def beta(self):
        """Factor programs [G, K]; each column sums to 1. Written as ``exp(l - logsumexp l)``, the
        same expression :meth:`betas_for` uses, so the zero-shot path reproduces it bit-for-bit on
        the training genes (``softmax`` rounds differently: 1.6e-5 apart on CPU at s_k ~ 47)."""
        logits = self.topic_logits()
        if self.residual is not None:
            logits = logits + self.residual
        return torch.exp(logits - torch.logsumexp(logits, dim=0))

    def beta_prior(self):
        """Programs from the embedding alone (== :meth:`beta` without a residual)."""
        logits = self.topic_logits()
        return torch.exp(logits - torch.logsumexp(logits, dim=0))

    def residual_l1(self):
        if self.residual is None:
            return self.background_logit.new_zeros(())
        return self.residual.abs().mean()

    def beta0(self):
        return torch.softmax(self.background_logit, dim=0)

    def betas_for(self, semantic_map_new):
        """Program weights [G_new, K] for unseen genes, on the training genes' normalizer."""
        S_new = torch.nn.functional.normalize(
            semantic_map_new.float().to(self.topics.S.device), p=2, dim=1
        )
        lse = torch.logsumexp(self.topic_logits(), dim=0)
        return torch.exp(self.topic_logits(S_new) - lse)

    def forward(self, dispersion: str, h: torch.Tensor, library: torch.Tensor, *cat_list: int):
        mix = self.beta0() + h @ self.beta().t()
        logits = torch.log(mix + self.eps)
        if self.batch_gene is not None:
            b = cat_list[0]
            oh = torch.nn.functional.one_hot(b.reshape(-1).long(), self.n_batch).to(logits.dtype)
            logits = logits + oh @ self.batch_gene
        px_scale = torch.softmax(logits, dim=-1)
        px_rate = torch.exp(library) * px_scale
        return px_scale, None, px_rate, torch.zeros_like(px_scale)


class DualLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, num_covariates=0):
        super().__init__()
        self.X_layer = PositiveLinear(
            in_features,
            out_features,
            bias=bias,
        )
        self.covariate_layer = nn.Linear(num_covariates, out_features, bias=bias)
        self.in_features = in_features
        self.num_covariates = num_covariates

    def forward(self, x):
        x, covariates = x[:, : self.in_features], x[:, self.in_features :]
        x = self.X_layer(x)
        covariates = self.covariate_layer(covariates)
        return x + covariates


class FCLayers(nn.Module):
    """A helper class to build fully-connected layers for a neural network.

    Parameters
    ----------
    n_in
        The dimensionality of the input
    n_out
        The dimensionality of the output
    n_cat_list
        A list containing, for each category of interest,
        the number of categories. Each category will be
        included using a one-hot encoding.
    n_cont
        The dimensionality of the continuous covariates
    n_layers
        The number of fully-connected hidden layers
    n_hidden
        The number of nodes per hidden layer
    dropout_rate
        Dropout rate to apply to each of the hidden layers
    use_batch_norm
        Whether to have `BatchNorm` layers or not
    use_layer_norm
        Whether to have `LayerNorm` layers or not
    use_activation
        Whether to have layer activation or not
    bias
        Whether to learn bias in linear layers or not
    inject_covariates
        Whether to inject covariates in each layer, or just the first (default).
    activation_fn
        Which activation function to use
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_cat_list: Iterable[int] = None,
        n_cont: int = 0,
        n_layers: int = 1,
        n_hidden: int = 128,
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        use_layer_norm: bool = False,
        use_activation: bool = True,
        bias: bool = True,
        inject_covariates: bool = True,
        activation_fn: nn.Module = nn.ReLU,
        weights_positive: bool = False,
    ):
        super().__init__()
        self.inject_covariates = inject_covariates
        layers_dim = [n_in] + (n_layers - 1) * [n_hidden] + [n_out]

        if n_cat_list is not None:
            # n_cat = 1 will be ignored
            self.n_cat_list = [n_cat if n_cat > 1 else 0 for n_cat in n_cat_list]
        else:
            self.n_cat_list = []

        self.n_cov = n_cont + sum(self.n_cat_list)
        self.weights_positive = weights_positive

        layers = collections.OrderedDict()
        for i, (n_in, n_out) in enumerate(zip(layers_dim[:-1], layers_dim[1:], strict=True)):

            if weights_positive:
                linear = DualLinear(n_in, n_out, bias=bias, num_covariates=self.n_cov)
            else:
                linear = nn.Linear(n_in + self.n_cov * self.inject_into_layer(i), n_out, bias=bias)
            layer_modules = [linear]

            # Add normalization layers if specified
            if use_batch_norm:
                layer_modules.append(nn.BatchNorm1d(n_out, momentum=0.01, eps=0.001))
            elif use_layer_norm:
                layer_modules.append(nn.LayerNorm(n_out, elementwise_affine=False))

            # Add activation and dropout if specified
            if use_activation:
                layer_modules.append(activation_fn())
            if dropout_rate > 0:
                layer_modules.append(nn.Dropout(p=dropout_rate))

            layers[f"Layer {i}"] = nn.Sequential(*layer_modules)

        self.fc_layers = nn.Sequential(layers)

    def inject_into_layer(self, layer_num) -> bool:
        """Helper to determine if covariates should be injected."""
        user_cond = layer_num == 0 or (layer_num > 0 and self.inject_covariates)
        return user_cond

    def set_online_update_hooks(self, hook_first_layer=True):
        """Set online update hooks."""
        self.hooks = []

        def _hook_fn_weight(grad):
            categorical_dims = sum(self.n_cat_list)
            new_grad = torch.zeros_like(grad)
            if categorical_dims > 0:
                new_grad[:, -categorical_dims:] = grad[:, -categorical_dims:]
            return new_grad

        def _hook_fn_zero_out(grad):
            return grad * 0

        for i, layers in enumerate(self.fc_layers):
            for layer in layers:
                if i == 0 and not hook_first_layer:
                    continue
                if isinstance(layer, nn.Linear):
                    if self.inject_into_layer(i):
                        w = layer.weight.register_hook(_hook_fn_weight)
                    else:
                        w = layer.weight.register_hook(_hook_fn_zero_out)
                    self.hooks.append(w)
                    b = layer.bias.register_hook(_hook_fn_zero_out)
                    self.hooks.append(b)

    def forward(self, x: torch.Tensor, *cat_list: int, cont: torch.Tensor | None = None):
        """Forward computation on ``x``.

        Parameters
        ----------
        x
            tensor of values with shape ``(n_in,)``
        cat_list
            list of category membership(s) for this sample
        cont
            tensor of continuous covariates with shape ``(n_cont,)``

        Returns
        -------
        :class:`torch.Tensor`
            tensor of shape ``(n_out,)``
        """
        one_hot_cat_list = []  # for generality in this list many idxs useless.
        cont_list = [cont] if cont is not None else []
        cat_list = cat_list or []

        if len(self.n_cat_list) > len(cat_list):
            raise ValueError("nb. categorical args provided doesn't match init. params.")
        for n_cat, cat in zip(self.n_cat_list, cat_list, strict=False):
            if n_cat and cat is None:
                raise ValueError("cat not provided while n_cat != 0 in init. params.")
            if n_cat > 1:  # n_cat = 1 will be ignored - no additional information
                if cat.size(1) != n_cat:
                    one_hot_cat = nn.functional.one_hot(cat.squeeze(-1), n_cat)
                else:
                    one_hot_cat = cat  # cat has already been one_hot encoded
                one_hot_cat_list += [one_hot_cat]
        cov_list = cont_list + one_hot_cat_list
        for i, layers in enumerate(self.fc_layers):
            for layer in layers:
                if layer is not None:
                    if isinstance(layer, nn.BatchNorm1d):
                        if x.dim() == 3:
                            if x.device.type == "mps":  # TODO: remove this when MPS supports for loop.
                                x = torch.cat([(layer(slice_x.clone())).unsqueeze(0) for slice_x in x], dim=0)
                            else:
                                x = torch.cat([layer(slice_x).unsqueeze(0) for slice_x in x], dim=0)
                        else:
                            x = layer(x)
                    else:
                        if (isinstance(layer, nn.Linear) or isinstance(layer, DualLinear)) and self.inject_into_layer(
                            i
                        ):
                            if x.dim() == 3:
                                cov_list_layer = [
                                    o.unsqueeze(0).expand((x.size(0), o.size(0), o.size(1))) for o in cov_list
                                ]
                            else:
                                cov_list_layer = cov_list
                            if self.weights_positive and isinstance(layer, PositiveLinear):
                                x = torch.nn.functional.softplus(x)
                            x = torch.cat((x, *cov_list_layer), dim=-1)

                        x = layer(x)
        return x


# Encoder
class Encoder(nn.Module):
    """Encode data of ``n_input`` dimensions into a latent space of ``n_output`` dimensions.

    Uses a fully-connected neural network of ``n_hidden`` layers.

    Parameters
    ----------
    n_input
        The dimensionality of the input (data space)
    n_output
        The dimensionality of the output (latent space)
    n_cat_list
        A list containing the number of categories
        for each category of interest. Each category will be
        included using a one-hot encoding
    n_layers
        The number of fully-connected hidden layers
    n_hidden
        The number of nodes per hidden layer
    dropout_rate
        Dropout rate to apply to each of the hidden layers
    distribution
        Distribution of z
    var_eps
        Minimum value for the variance;
        used for numerical stability
    var_activation
        Callable used to ensure positivity of the variance.
        Defaults to :meth:`torch.exp`.
    return_dist
        Return directly the distribution of z instead of its parameters.
    **kwargs
        Keyword args for :class:`~scvi.nn.FCLayers`
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_cat_list: Iterable[int] = None,
        n_layers: int = 1,
        n_hidden: int = 128,
        dropout_rate: float = 0.1,
        distribution: str = "normal",
        var_eps: float = 1e-4,
        var_activation: Callable | None = None,
        return_dist: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.distribution = distribution
        self.var_eps = var_eps
        self.encoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            **kwargs,
        )
        self.mean_encoder = nn.Linear(n_hidden, n_output)
        self.var_encoder = nn.Linear(n_hidden, n_output)
        self.return_dist = return_dist

        if distribution == "ln":
            self.z_transformation = nn.Softmax(dim=-1)
        else:
            self.z_transformation = _identity
        self.var_activation = torch.exp if var_activation is None else var_activation

    def forward(self, x: torch.Tensor, *cat_list: int):
        r"""The forward computation for a single sample.

         #. Encodes the data into latent space using the encoder network
         #. Generates a mean \\( q_m \\) and variance \\( q_v \\)
         #. Samples a new value from an i.i.d. multivariate normal
            \\( \\sim Ne(q_m, \\mathbf{I}q_v) \\)

        Parameters
        ----------
        x
            tensor with shape (n_input,)
        cat_list
            list of category membership(s) for this sample

        Returns
        -------
        3-tuple of :py:class:`torch.Tensor`
            tensors of shape ``(n_latent,)`` for mean and var, and sample

        """
        # Parameters for latent distribution
        q = self.encoder(x, *cat_list)
        q_m = self.mean_encoder(q)
        q_v = self.var_activation(self.var_encoder(q)) + self.var_eps
        dist = Normal(q_m, q_v.sqrt())
        latent = self.z_transformation(dist.rsample())
        if self.return_dist:
            return dist, latent
        return q_m, q_v, latent


# Decoder
class DecoderSCVI(nn.Module):
    """Decodes data from latent space of ``n_input`` dimensions into ``n_output`` dimensions.

    Uses a fully-connected neural network of ``n_hidden`` layers.

    Parameters
    ----------
    n_input
        The dimensionality of the input (latent space)
    n_output
        The dimensionality of the output (data space)
    n_cat_list
        A list containing the number of categories
        for each category of interest. Each category will be
        included using a one-hot encoding
    n_layers
        The number of fully-connected hidden layers
    n_hidden
        The number of nodes per hidden layer
    dropout_rate
        Dropout rate to apply to each of the hidden layers
    inject_covariates
        Whether to inject covariates in each layer, or just the first (default).
    use_batch_norm
        Whether to use batch norm in layers
    use_layer_norm
        Whether to use layer norm in layers
    scale_activation
        Activation layer to use for px_scale_decoder
    **kwargs
        Keyword args for :class:`~scvi.nn.FCLayers`.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_cat_list: Iterable[int] = None,
        n_layers: int = 1,
        n_hidden: int = 128,
        inject_covariates: bool = True,
        use_batch_norm: bool = False,
        use_layer_norm: bool = False,
        scale_activation: Literal["softmax", "softplus"] = "softmax",
        **kwargs,
    ):
        super().__init__()
        self.px_decoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=0,
            inject_covariates=inject_covariates,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
            **kwargs,
        )

        # mean gamma
        if scale_activation == "softmax":
            px_scale_activation = nn.Softmax(dim=-1)
        elif scale_activation == "softplus":
            px_scale_activation = nn.Softplus()
        self.px_scale_decoder = nn.Sequential(
            nn.Linear(n_hidden, n_output),
            px_scale_activation,
        )

        # dispersion: here we only deal with gene-cell dispersion case
        self.px_r_decoder = nn.Linear(n_hidden, n_output)

        # dropout
        self.px_dropout_decoder = nn.Linear(n_hidden, n_output)

    def forward(
        self,
        dispersion: str,
        z: torch.Tensor,
        library: torch.Tensor,
        *cat_list: int,
    ):
        """The forward computation for a single sample.

         #. Decodes the data from the latent space using the decoder network
         #. Returns parameters for the ZINB distribution of expression
         #. If ``dispersion != 'gene-cell'`` then value for that param will be ``None``

        Parameters
        ----------
        dispersion
            One of the following

            * ``'gene'`` - dispersion parameter of NB is constant per gene across cells
            * ``'gene-batch'`` - dispersion can differ between different batches
            * ``'gene-label'`` - dispersion can differ between different labels
            * ``'gene-cell'`` - dispersion can differ for every gene in every cell
        z :
            tensor with shape ``(n_input,)``
        library_size
            library size
        cat_list
            list of category membership(s) for this sample

        Returns
        -------
        4-tuple of :py:class:`torch.Tensor`
            parameters for the ZINB distribution of expression

        """
        # The decoder returns values for the parameters of the ZINB distribution
        px = self.px_decoder(z, *cat_list)
        px_scale = self.px_scale_decoder(px)
        px_dropout = self.px_dropout_decoder(px)
        # Clamp to high value: exp(12) ~ 160000 to avoid nans (computational stability)
        px_rate = torch.exp(library) * px_scale  # torch.clamp( , max=12)
        px_r = self.px_r_decoder(px) if dispersion == "gene-cell" else None
        return px_scale, px_r, px_rate, px_dropout


class LinearDecoderSCVI(nn.Module):
    """Linear decoder for scVI."""

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_cat_list: Iterable[int] = None,
        use_batch_norm: bool = False,
        use_layer_norm: bool = False,
        bias: bool = False,
        **kwargs,
    ):
        super().__init__()

        # mean gamma
        self.factor_regressor = FCLayers(
            n_in=n_input,
            n_out=n_output,
            n_cat_list=n_cat_list,
            n_layers=1,
            use_activation=False,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
            bias=bias,
            dropout_rate=0,
            **kwargs,
        )

        # dropout
        self.px_dropout_decoder = FCLayers(
            n_in=n_input,
            n_out=n_output,
            n_cat_list=n_cat_list,
            n_layers=1,
            use_activation=False,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
            bias=bias,
            dropout_rate=0,
            **kwargs,
        )

    def forward(self, dispersion: str, z: torch.Tensor, library: torch.Tensor, *cat_list: int):
        """Forward pass."""
        # The decoder returns values for the parameters of the ZINB distribution
        raw_px_scale = self.factor_regressor(z, *cat_list)
        px_scale = torch.softmax(raw_px_scale, dim=-1)
        px_dropout = self.px_dropout_decoder(z, *cat_list)
        px_rate = torch.exp(library) * px_scale
        px_r = None

        return px_scale, px_r, px_rate, px_dropout


# Decoder
class Decoder(nn.Module):
    """Decodes data from latent space to data space.

    ``n_input`` dimensions to ``n_output``
    dimensions using a fully-connected neural network of ``n_hidden`` layers.
    Output is the mean and variance of a multivariate Gaussian

    Parameters
    ----------
    n_input
        The dimensionality of the input (latent space)
    n_output
        The dimensionality of the output (data space)
    n_cat_list
        A list containing the number of categories
        for each category of interest. Each category will be
        included using a one-hot encoding
    n_layers
        The number of fully-connected hidden layers
    n_hidden
        The number of nodes per hidden layer
    dropout_rate
        Dropout rate to apply to each of the hidden layers
    kwargs
        Keyword args for :class:`~scvi.module._base.FCLayers`
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_cat_list: Iterable[int] = None,
        n_layers: int = 1,
        n_hidden: int = 128,
        **kwargs,
    ):
        super().__init__()
        self.decoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=0,
            **kwargs,
        )

        self.mean_decoder = nn.Linear(n_hidden, n_output)
        self.var_decoder = nn.Linear(n_hidden, n_output)

    def forward(self, x: torch.Tensor, *cat_list: int):
        """The forward computation for a single sample.

         #. Decodes the data from the latent space using the decoder network
         #. Returns tensors for the mean and variance of a multivariate distribution

        Parameters
        ----------
        x
            tensor with shape ``(n_input,)``
        cat_list
            list of category membership(s) for this sample

        Returns
        -------
        2-tuple of :py:class:`torch.Tensor`
            Mean and variance tensors of shape ``(n_output,)``

        """
        # Parameters for latent distribution
        p = self.decoder(x, *cat_list)
        p_m = self.mean_decoder(p)
        p_v = torch.exp(self.var_decoder(p))
        return p_m, p_v


class MultiEncoder(nn.Module):
    """MultiEncoder."""

    def __init__(
        self,
        n_heads: int,
        n_input_list: list[int],
        n_output: int,
        n_hidden: int = 128,
        n_layers_individual: int = 1,
        n_layers_shared: int = 2,
        n_cat_list: Iterable[int] = None,
        distribution: str = "normal",
        dropout_rate: float = 0.1,
        return_dist: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.encoders = ModuleList(
            [
                FCLayers(
                    n_in=n_input_list[i],
                    n_out=n_hidden,
                    n_cat_list=n_cat_list,
                    n_layers=n_layers_individual,
                    n_hidden=n_hidden,
                    dropout_rate=dropout_rate,
                    use_batch_norm=True,
                    **kwargs,
                )
                for i in range(n_heads)
            ]
        )

        self.encoder_shared = FCLayers(
            n_in=n_hidden,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers_shared,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            **kwargs,
        )

        if distribution == "ln":
            self.z_transformation = nn.Softmax(dim=-1)
        else:
            self.z_transformation = _identity

        self.mean_encoder = nn.Linear(n_hidden, n_output)
        self.var_encoder = nn.Linear(n_hidden, n_output)
        self.return_dist = return_dist

    def forward(self, x: torch.Tensor, head_id: int, *cat_list: int):
        """Forward pass."""
        q = self.encoders[head_id](x, *cat_list)
        q = self.encoder_shared(q, *cat_list)

        q_m = self.mean_encoder(q)
        q_v = torch.exp(self.var_encoder(q))
        dist = Normal(q_m, q_v.sqrt())
        latent = dist.rsample()
        if self.return_dist:
            return dist, latent
        return q_m, q_v, latent


class MultiDecoder(nn.Module):
    """MultiDecoder."""

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_hidden_conditioned: int = 32,
        n_hidden_shared: int = 128,
        n_layers_conditioned: int = 1,
        n_layers_shared: int = 1,
        n_cat_list: Iterable[int] = None,
        dropout_rate: float = 0.2,
        **kwargs,
    ):
        super().__init__()

        n_out = n_hidden_conditioned if n_layers_shared else n_hidden_shared
        if n_layers_conditioned:
            self.px_decoder_conditioned = FCLayers(
                n_in=n_input,
                n_out=n_out,
                n_cat_list=n_cat_list,
                n_layers=n_layers_conditioned,
                n_hidden=n_hidden_conditioned,
                dropout_rate=dropout_rate,
                use_batch_norm=True,
                **kwargs,
            )
            n_in = n_out
        else:
            self.px_decoder_conditioned = None
            n_in = n_input

        if n_layers_shared:
            self.px_decoder_final = FCLayers(
                n_in=n_in,
                n_out=n_hidden_shared,
                n_cat_list=[],
                n_layers=n_layers_shared,
                n_hidden=n_hidden_shared,
                dropout_rate=dropout_rate,
                use_batch_norm=True,
                **kwargs,
            )
            n_in = n_hidden_shared
        else:
            self.px_decoder_final = None

        self.px_scale_decoder = nn.Sequential(nn.Linear(n_in, n_output), nn.Softmax(dim=-1))
        self.px_r_decoder = nn.Linear(n_in, n_output)
        self.px_dropout_decoder = nn.Linear(n_in, n_output)

    def forward(
        self,
        z: torch.Tensor,
        dataset_id: int,
        library: torch.Tensor,
        dispersion: str,
        *cat_list: int,
    ):
        """Forward pass."""
        px = z
        if self.px_decoder_conditioned:
            px = self.px_decoder_conditioned(px, *cat_list)
        if self.px_decoder_final:
            px = self.px_decoder_final(px, *cat_list)

        px_scale = self.px_scale_decoder(px)
        px_dropout = self.px_dropout_decoder(px)
        px_rate = torch.exp(library) * px_scale
        px_r = self.px_r_decoder(px) if dispersion == "gene-cell" else None

        return px_scale, px_r, px_rate, px_dropout


class DecoderTOTALVI(nn.Module):
    """Decodes data from latent space of ``n_input`` dimensions ``n_output`` dimensions.

    Uses a linear decoder.

    Parameters
    ----------
    n_input
        The dimensionality of the input (latent space)
    n_output_genes
        The dimensionality of the output (gene space)
    n_output_proteins
        The dimensionality of the output (protein space)
    n_cat_list
        A list containing the number of categories
        for each category of interest. Each category will be
        included using a one-hot encoding
    use_batch_norm
        Whether to use batch norm in layers
    use_layer_norm
        Whether to use layer norm in layers
    scale_activation
        Activation layer to use for px_scale_decoder
    """

    def __init__(
        self,
        n_input: int,
        n_output_genes: int,
        n_output_proteins: int,
        n_cat_list: Iterable[int] = None,
        n_layers: int = 1,
        n_hidden: int = 256,
        dropout_rate: float = 0,
        use_batch_norm: float = True,
        use_layer_norm: float = False,
        scale_activation: Literal["softmax", "softplus"] = "softmax",
        activation_function_bg: Literal["exp", "softplus"] = "softplus",
    ):
        super().__init__()
        self.n_output_genes = n_output_genes
        self.n_output_proteins = n_output_proteins
        if activation_function_bg == "exp":
            self.activation_function_bg = ExpActivation()  # reproducibility remove for totalVI 2.0
        elif activation_function_bg == "softplus":
            self.activation_function_bg = nn.Softplus()

        linear_args = {
            "n_layers": 1,
            "use_activation": False,
            "use_batch_norm": False,
            "use_layer_norm": False,
            "dropout_rate": 0,
        }

        self.px_decoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
        )

        # mean gamma
        self.px_scale_decoder = FCLayers(
            n_in=n_hidden + n_input,
            n_out=n_output_genes,
            n_cat_list=n_cat_list,
            **linear_args,
        )
        if scale_activation == "softmax":
            self.px_scale_activation = nn.Softmax(dim=-1)
        elif scale_activation == "softplus":
            self.px_scale_activation = nn.Softplus()

        # background mean first decoder
        self.py_back_decoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
        )
        # background mean parameters second decoder
        self.py_back_mean_log_alpha = FCLayers(
            n_in=n_hidden + n_input,
            n_out=n_output_proteins,
            n_cat_list=n_cat_list,
            **linear_args,
        )
        self.py_back_mean_log_beta = FCLayers(
            n_in=n_hidden + n_input,
            n_out=n_output_proteins,
            n_cat_list=n_cat_list,
            **linear_args,
        )

        # foreground increment decoder step 1
        self.py_fore_decoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
        )
        # foreground increment decoder step 2
        self.py_fore_scale_decoder = FCLayers(
            n_in=n_hidden + n_input,
            n_out=n_output_proteins,
            n_cat_list=n_cat_list,
            n_layers=1,
            use_activation=True,
            use_batch_norm=False,
            use_layer_norm=False,
            dropout_rate=0,
            activation_fn=nn.ReLU,
        )

        # dropout (mixture component for proteins, ZI probability for genes)
        self.sigmoid_decoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
        )
        self.px_dropout_decoder_gene = FCLayers(
            n_in=n_hidden + n_input,
            n_out=n_output_genes,
            n_cat_list=n_cat_list,
            **linear_args,
        )

        self.py_background_decoder = FCLayers(
            n_in=n_hidden + n_input,
            n_out=n_output_proteins,
            n_cat_list=n_cat_list,
            **linear_args,
        )

    def forward(self, z: torch.Tensor, library_gene: torch.Tensor, *cat_list: int):
        """The forward computation for a single sample.

         #. Decodes the data from the latent space using the decoder network
         #. Returns local parameters for the ZINB distribution for genes
         #. Returns local parameters for the Mixture NB distribution for proteins

         We use the dictionary `px_` to contain the parameters of the ZINB/NB for genes.
         The rate refers to the mean of the NB, dropout refers to Bernoulli mixing parameters.
         `scale` refers to the quanity upon which differential expression is performed. For genes,
         this can be viewed as the mean of the underlying gamma distribution.

         We use the dictionary `py_` to contain the parameters of the Mixture NB distribution for
         proteins. `rate_fore` refers to foreground mean, while `rate_back` refers to background
         mean. `scale` refers to foreground mean adjusted for background probability and scaled to
         reside in simplex. `back_alpha` and `back_beta` are the posterior parameters for
         `rate_back`. `fore_scale` is the scaling factor that enforces `rate_fore` > `rate_back`.

        Parameters
        ----------
        z
            tensor with shape ``(n_input,)``
        library_gene
            library size
        cat_list
            list of category membership(s) for this sample

        Returns
        -------
        3-tuple (first 2-tuple :py:class:`dict`, last :py:class:`torch.Tensor`)
            parameters for the ZINB distribution of expression

        """
        px_ = {}
        py_ = {}

        px = self.px_decoder(z, *cat_list)
        px_cat_z = torch.cat([px, z], dim=-1)
        unnorm_px_scale = self.px_scale_decoder(px_cat_z, *cat_list)
        px_["scale"] = self.px_scale_activation(unnorm_px_scale)
        px_["rate"] = library_gene * px_["scale"]

        py_back = self.py_back_decoder(z, *cat_list)
        py_back_cat_z = torch.cat([py_back, z], dim=-1)

        py_["back_alpha"] = self.py_back_mean_log_alpha(py_back_cat_z, *cat_list)
        py_["back_beta"] = self.activation_function_bg(self.py_back_mean_log_beta(py_back_cat_z, *cat_list)) + 1e-8
        log_pro_back_mean = Normal(py_["back_alpha"], py_["back_beta"]).rsample()
        py_["rate_back"] = torch.exp(log_pro_back_mean)

        py_fore = self.py_fore_decoder(z, *cat_list)
        py_fore_cat_z = torch.cat([py_fore, z], dim=-1)
        py_["fore_scale"] = self.py_fore_scale_decoder(py_fore_cat_z, *cat_list) + 1 + 1e-8
        py_["rate_fore"] = py_["rate_back"] * py_["fore_scale"]

        p_mixing = self.sigmoid_decoder(z, *cat_list)
        p_mixing_cat_z = torch.cat([p_mixing, z], dim=-1)
        px_["dropout"] = self.px_dropout_decoder_gene(p_mixing_cat_z, *cat_list)
        py_["mixing"] = self.py_background_decoder(p_mixing_cat_z, *cat_list)

        protein_mixing = 1 / (1 + torch.exp(-py_["mixing"]))
        py_["scale"] = torch.nn.functional.normalize((1 - protein_mixing) * py_["rate_fore"], p=1, dim=-1)

        return (px_, py_, log_pro_back_mean)


# Encoder
class EncoderTOTALVI(nn.Module):
    """Encodes data of ``n_input`` dimensions into a latent space of ``n_output`` dimensions.

    Uses a fully-connected neural network of ``n_hidden`` layers.

    Parameters
    ----------
    n_input
        The dimensionality of the input (data space)
    n_output
        The dimensionality of the output (latent space)
    n_cat_list
        A list containing the number of categories
        for each category of interest. Each category will be
        included using a one-hot encoding
    n_layers
        The number of fully-connected hidden layers
    n_hidden
        The number of nodes per hidden layer
    dropout_rate
        Dropout rate to apply to each of the hidden layers
    distribution
        Distribution of the latent space, one of

        * ``'normal'`` - Normal distribution
        * ``'ln'`` - Logistic normal
    use_batch_norm
        Whether to use batch norm in layers
    use_layer_norm
        Whether to use layer norm
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_cat_list: Iterable[int] = None,
        n_layers: int = 2,
        n_hidden: int = 256,
        dropout_rate: float = 0.1,
        distribution: str = "ln",
        use_batch_norm: bool = True,
        use_layer_norm: bool = False,
    ):
        super().__init__()

        self.encoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
        )
        self.z_mean_encoder = nn.Linear(n_hidden, n_output)
        self.z_var_encoder = nn.Linear(n_hidden, n_output)

        self.l_gene_encoder = FCLayers(
            n_in=n_input,
            n_out=n_hidden,
            n_cat_list=n_cat_list,
            n_layers=1,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
        )
        self.l_gene_mean_encoder = nn.Linear(n_hidden, 1)
        self.l_gene_var_encoder = nn.Linear(n_hidden, 1)

        self.distribution = distribution

        if distribution == "ln":
            self.z_transformation = nn.Softmax(dim=-1)
        else:
            self.z_transformation = _identity

        self.l_transformation = torch.exp

    def reparameterize_transformation(self, mu, var):
        """Reparameterization trick to sample from a normal distribution."""
        untran_z = Normal(mu, var.sqrt()).rsample()
        z = self.z_transformation(untran_z)
        return z, untran_z

    def forward(self, data: torch.Tensor, *cat_list: int):
        r"""The forward computation for a single sample.

         #. Encodes the data into latent space using the encoder network
         #. Generates a mean \\( q_m \\) and variance \\( q_v \\)
         #. Samples a new value from an i.i.d. latent distribution

        The dictionary ``latent`` contains the samples of the latent variables, while
        ``untran_latent`` contains the untransformed versions of these latent variables. For
        example, the library size is log normally distributed, so ``untran_latent["l"]`` gives the
        normal sample that was later exponentiated to become ``latent["l"]``. The logistic normal
        distribution is equivalent to applying softmax to a normal sample.

        Parameters
        ----------
        data
            tensor with shape ``(n_input,)``
        cat_list
            list of category membership(s) for this sample

        Returns
        -------
        6-tuple. First 4 of :py:class:`torch.Tensor`, next 2 are `dict` of :py:class:`torch.Tensor`
            tensors of shape ``(n_latent,)`` for mean and var, and sample

        """
        # Parameters for latent distribution
        q = self.encoder(data, *cat_list)
        qz_m = self.z_mean_encoder(q)
        qz_v = torch.exp(self.z_var_encoder(q)) + 1e-4
        q_z = Normal(qz_m, qz_v.sqrt())
        untran_z = q_z.rsample()
        z = self.z_transformation(untran_z)

        ql_gene = self.l_gene_encoder(data, *cat_list)
        ql_m = self.l_gene_mean_encoder(ql_gene)
        ql_v = torch.exp(self.l_gene_var_encoder(ql_gene)) + 1e-4
        q_l = Normal(ql_m, ql_v.sqrt())
        log_library_gene = q_l.rsample()
        log_library_gene = torch.clamp(log_library_gene, max=15)
        library_gene = self.l_transformation(log_library_gene)

        latent = {}
        untran_latent = {}
        latent["z"] = z
        latent["l"] = library_gene
        untran_latent["z"] = untran_z
        untran_latent["l"] = log_library_gene

        return q_z, q_l, latent, untran_latent
