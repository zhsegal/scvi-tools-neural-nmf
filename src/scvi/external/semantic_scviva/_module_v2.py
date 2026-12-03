"""SemanticSCVIVA v2 module -- rate-additive, Geneformer-guided programs (proposal 2026-10-10).

Self-contained alternative to :class:`semantic_nicheVAE` (v1 is untouched). Design and the v1 failure modes
it answers are documented in ``SemanticSCVIVA/docs/V2_TRACKING.md``. In short:

* expression ``r_g = beta0_{y,g} + sum_k h_k beta_kg`` in *rate* space with ``h = softplus(z) >= 0``. A program
  puts probability mass on genes, so mass on a gene the cell never expresses predicts counts that are not there
  (v1's ``softmax(Wz)`` let unexpressed genes carry free loadings).
* one global dictionary of ``K`` programs + a per-cell-type baseline ``beta0_t`` (identity lives in the baseline,
  not in the latent); a label-conditional Gaussian prior ``p(z | y)`` sets type-specific program usage.
* ``beta_k = softmax_g(s_k cos(S_g, a_k) / sd_k + rho tanh(v_gk))``: the program is a cap in the (frozen,
  transformed) Geneformer space, refined by a bounded, L1-penalized residual.
* optional per-type gene mask (foreign-type markers / spillover): masked genes are dropped from the likelihood,
  the library and the encoder input of that type.
* spatial heads are linear in ``h`` and conditioned on own type + batch (section): Dirichlet-multinomial on the
  k-NN neighbour-type counts, and a Gaussian on the neighbours' program activities (eta) weighted by each
  neighbour type's share of the niche.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, kl_divergence

from scvi import REGISTRY_KEYS
from scvi.distributions import NegativeBinomial
from scvi.module._constants import MODULE_KEYS
from scvi.module.base import auto_move_data
from scvi.nn import Encoder
from scvi.nn._base_components import SemanticPositiveLinear

from ..scviva._constants import SCVIVA_REGISTRY_KEYS
from ..scviva._module import NicheLossOutput, nicheVAE

H_KEY = "h"
PX_SCALE_FULL_KEY = "px_scale_full"
ALPHA_LOGITS_KEY = "alpha_logits"
ETA_MEAN_KEY = "eta_mean"
RHO_KEY = "rho"
PX_SCALE_OWN_KEY = "px_scale_own"


class AdditiveProgramDecoder(nn.Module):
    """``px_scale = softmax_g(log(beta0_y + h @ beta^T) + c_{batch,g})``.

    ``beta [G, K]`` columns are gene distributions read off the semantic map (``SemanticPositiveLinear`` holds the
    factor directions ``alpha``, the bounded per-program sharpness ``s_k`` and the optional projection);
    ``beta0 [T, G]`` rows are per-type baseline distributions.
    """

    def __init__(
        self,
        n_programs: int,
        n_genes: int,
        semantic_map: torch.Tensor,
        n_labels: int,
        n_batch: int,
        *,
        baseline_init: torch.Tensor | None = None,
        alpha_init: torch.Tensor | None = None,
        logit_scale_init: float = 2.0,
        logit_scale_min: float = 0.5,
        logit_scale_max: float = 6.0,
        learn_scale: bool = True,
        proj_dim: int | None = None,
        residual_max: float = 3.0,
        cos_clip: float = 4.0,
        eps: float = 1e-8,
        free_uncovered: bool = False,
    ):
        super().__init__()
        self.cos_clip = float(cos_clip)
        # paper_v2 follow-up (2026-11-06): genes without an embedding row (``~topics.valid_mask``) have a zero prior
        # logit in every program; with ``free_uncovered`` their residual is the raw parameter (no tanh bound), so they
        # can take any loading, like a free NMF column. Covered genes keep the bounded residual. Off by default.
        self.free_uncovered = bool(free_uncovered)
        if self.free_uncovered and float(residual_max) <= 0:
            raise ValueError("free_uncovered needs residual_max > 0 (the residual parameter must exist)")
        self.topics = SemanticPositiveLinear(
            semantic_map, n_programs, alpha_init=alpha_init, scale_mode="decoupled",
            logit_scale_init=logit_scale_init, logit_scale_min=logit_scale_min,
            logit_scale_max=logit_scale_max, learn_scale=learn_scale, b_mode="free", proj_dim=proj_dim,
        )
        self.topics.b.requires_grad_(False)  # a per-program shift is a no-op under the gene softmax
        self.residual_max = float(residual_max)
        if self.residual_max > 0:
            self.residual_raw = nn.Parameter(torch.zeros(n_genes, n_programs))
        else:
            self.register_parameter("residual_raw", None)
        bl = torch.zeros(n_labels, n_genes) if baseline_init is None else baseline_init.float().clone()
        self.background_logit = nn.Parameter(bl)
        self.n_batch = int(n_batch)
        if self.n_batch > 1:
            self.batch_gene = nn.Parameter(torch.zeros(self.n_batch, n_genes))
        else:
            self.register_parameter("batch_gene", None)
        self.eps = float(eps)

    # ---- programs ---------------------------------------------------------------------------------- #
    def cosines(self, S: torch.Tensor | None = None) -> torch.Tensor:
        """``cos(S_g, alpha_k)`` [G, K] in the (projected) embedding space."""
        t = self.topics
        S = t._embed(t.S if S is None else S)
        return S @ F.normalize(t.alpha, p=2, dim=1).t()

    def prior_logits(self) -> torch.Tensor:
        """``s_k * clip(cos / sd_k)``; ``sd_k`` over valid training genes, detached (scale-free sharpness).

        The standardized cosine is soft-clipped at ``cos_clip`` SDs: a factor direction that lands on one gene's
        embedding makes that gene a many-SD outlier, and without the clip any sharpness turns the program one-hot.
        """
        c = self.cosines()
        sd = c[self.topics.valid_mask].std(0).detach().clamp_min(1e-6)
        zc = c / sd
        if self.cos_clip > 0:
            zc = self.cos_clip * torch.tanh(zc / self.cos_clip)
        return zc * self.topics.logit_scale()

    def residual(self) -> torch.Tensor | None:
        if self.residual_raw is None:
            return None
        r = self.residual_max * torch.tanh(self.residual_raw)
        if self.free_uncovered:
            r = torch.where(self.topics.valid_mask[:, None], r, self.residual_raw)
        return r

    def logits(self) -> torch.Tensor:
        L = self.prior_logits()
        r = self.residual()
        return L if r is None else L + r

    def beta(self) -> torch.Tensor:
        """Programs [G, K], columns sum to 1."""
        L = self.logits()
        return torch.exp(L - torch.logsumexp(L, dim=0, keepdim=True))

    def beta_prior(self) -> torch.Tensor:
        """Programs from the embedding alone (no residual)."""
        L = self.prior_logits()
        return torch.exp(L - torch.logsumexp(L, dim=0, keepdim=True))

    def beta0(self) -> torch.Tensor:
        """Per-type baselines [T, G], rows sum to 1."""
        return torch.softmax(self.background_logit, dim=-1)

    def forward(self, h: torch.Tensor, batch_index: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``px_scale`` over all genes; ``h`` is ``[n, K]`` or ``[S, n, K]``, ``y``/``batch_index`` are ``[n]``."""
        mix = self.beta0()[y] + h @ self.beta().t()
        logits = torch.log(mix + self.eps)
        if self.batch_gene is not None:
            logits = logits + self.batch_gene[batch_index]
        return torch.softmax(logits, dim=-1)


class SemanticNicheVAEv2(nicheVAE):
    """nicheVAE frame (encoder + composition and niche-activation arms) with the v2 expression arm.

    Parameters beyond :class:`~scvi.external.scviva._module.nicheVAE`
    ----------------------------------------------------------------
    semantic_map
        ``(n_genes, d)`` gene embedding, already transformed (centering etc. is done by the model class).
    spatial_weight
        Weight on the two spatial NLLs; ``0`` skips them entirely (stage 1 / pre-spatial twin).
    k_nn
        Neighbours per niche (the composition target is ``round(fraction * k_nn)`` counts).
    gene_mask
        ``[T, G]`` 1 = drop gene ``g`` for cells of type ``t`` (likelihood, library and encoder input).
    baseline_init, alpha_init, composition_init, eta_init
        Data-derived initial values (per-type log baselines ``[T, G]``, factor directions ``[K, d]``,
        own-type log neighbour composition ``[T, T]``, own x neighbour-type mean eta ``[T, T, K_eta]``).
    prior_mu_init
        Initial mean of ``p(z | y)`` (and of the encoder's mean head): ``softplus(-3) ~ 0.05`` keeps the baseline
        dominant at initialization.
    n_type_programs
        Programs reserved per cell type: the last ``T * n_type_programs`` of the ``n_latent`` programs are each
        available to one type only (``h_k = 0`` for every other type), the rest are global. Gives low-variance types
        guaranteed capacity a global dictionary would spend on the large within-type axes.
    admixture, admixture_prior_b
        Segmentation-spillover model: ``px_scale = (1 - rho) own + rho * sum_t alpha_obs_t beta0_t`` -- a cell's
        counts are a mix of its own profile and its *observed* neighbours' type baselines. ``rho`` is per cell (an
        encoder head, MAP) with a ``Beta(1, admixture_prior_b)`` prior (mean ~ 1/b). Spillover is then explained by an
        observed input, not by the latent the spatial arms read.
    admixture_mode, ambient_eps
        ``"free"`` (round 4): rho from the encoder's hidden layer, the own profile covers every gene -- collapses
        (rho -> 0) because flexible programs absorb foreign markers more cheaply. ``"hybrid"``: every gene is scored,
        but the cell's own profile (baseline + programs) is restricted to its type's *kept* genes, so foreign-marker
        counts can only come from ``rho * neighbours`` (+ ``ambient_eps`` of the mean baseline, keeping stray counts
        finite); ``rho = 0.5 * sigmoid(w . log1p(x * mask_y) + b)`` is read off the foreign counts alone, and the
        z-encoder input stays masked, so the latent the spatial arms read still never sees spillover.
    encode_label
        Append ``onehot(y)`` to the encoder input.
    residual_max, residual_weight
        Bound and L1 weight of the per-gene x program residual on the embedding prior.
    free_uncovered
        Genes with no embedding row get an unbounded residual (free loadings); the L1 still applies.
    cos_clip
        Soft clip (in SDs) of the standardized gene-factor cosine, see :meth:`AdditiveProgramDecoder.prior_logits`.
    min_eff_genes, width_weight
        Width floor on each program's effective number of genes ``1/sum_g beta_gk^2``.
    decor_weight
        Factor-factor decorrelation of the (centered) programs.
    """

    def __init__(
        self,
        n_input: int,
        n_output_niche: int,
        semantic_map: torch.Tensor,
        n_batch: int = 0,
        n_labels: int = 0,
        n_hidden: int = 128,
        n_latent: int = 30,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        dispersion: str = "gene",
        gene_likelihood: str = "nb",
        latent_distribution: str = "normal",
        spatial_weight: float = 1.0,
        k_nn: int = 20,
        gene_mask: torch.Tensor | None = None,
        baseline_init: torch.Tensor | None = None,
        alpha_init: torch.Tensor | None = None,
        composition_init: torch.Tensor | None = None,
        eta_init: torch.Tensor | None = None,
        eta_scale: torch.Tensor | None = None,
        prior_mu_init: float = -3.0,
        n_type_programs: int = 0,
        admixture: bool = False,
        admixture_prior_b: float = 30.0,
        admixture_mode: str = "free",
        ambient_eps: float = 0.002,
        encode_label: bool = True,
        logit_scale_init: float = 2.0,
        logit_scale_min: float = 0.5,
        logit_scale_max: float = 6.0,
        learn_scale: bool = True,
        proj_dim: int | None = None,
        residual_max: float = 3.0,
        cos_clip: float = 4.0,
        residual_weight: float = 1.0,
        free_uncovered: bool = False,
        min_eff_genes: float = 10.0,
        width_weight: float = 100.0,
        decor_weight: float = 200.0,
        niche_section_offsets: bool = True,
        **kwargs,
    ):
        if gene_likelihood != "nb" or dispersion != "gene":
            raise NotImplementedError("SemanticNicheVAEv2 supports gene_likelihood='nb', dispersion='gene'")
        super().__init__(
            n_input=n_input, n_output_niche=n_output_niche, n_batch=n_batch, n_labels=n_labels,
            n_hidden=n_hidden, n_latent=n_latent, n_layers=n_layers, dropout_rate=dropout_rate,
            dispersion=dispersion, gene_likelihood=gene_likelihood, latent_distribution=latent_distribution,
            spatial_weight=spatial_weight, semisupervised=False, prior_mixture=False, **kwargs,
        )
        if not self.use_observed_lib_size:
            raise NotImplementedError("SemanticNicheVAEv2 uses the observed (kept-gene) library size")
        T, K, G = n_labels, n_latent, n_input
        self.n_types, self.n_programs, self.n_genes = T, K, G
        self.n_type_programs = int(n_type_programs)
        avail = torch.ones(T, K)
        if self.n_type_programs:
            kg = K - T * self.n_type_programs
            if kg < 0:
                raise ValueError(f"n_latent={K} < n_labels * n_type_programs = {T * self.n_type_programs}")
            avail[:, kg:] = 0.0
            for t in range(T):
                avail[t, kg + t * self.n_type_programs: kg + (t + 1) * self.n_type_programs] = 1.0
        # non-persistent: rebuilt from (n_latent, n_labels, n_type_programs), so pre-slot checkpoints still load
        self.register_buffer("program_avail", avail, persistent=False)
        self.k_nn = int(k_nn)
        self.encode_label = bool(encode_label)
        self.residual_weight = float(residual_weight)
        self.min_eff_genes = float(min_eff_genes)
        self.width_weight = float(width_weight)
        self.decor_weight = float(decor_weight)

        # scVIVA's MLP arms and nonlinear decoder are replaced below
        self.niche_decoder = None
        self.composition_decoder = None

        self.z_encoder = Encoder(
            G + (T if self.encode_label else 0), K, n_layers=n_layers, n_hidden=n_hidden,
            dropout_rate=dropout_rate, distribution="normal", use_batch_norm=False, use_layer_norm=True,
            return_dist=True,
        )
        with torch.no_grad():
            self.z_encoder.mean_encoder.bias.fill_(float(prior_mu_init))
        self.admixture = bool(admixture)
        self.admixture_prior_b = float(admixture_prior_b)
        if admixture_mode not in ("free", "hybrid"):
            raise ValueError(f"admixture_mode must be 'free' or 'hybrid', got {admixture_mode!r}")
        self.hybrid = self.admixture and admixture_mode == "hybrid"
        self.ambient_eps = float(ambient_eps)
        if self.admixture:
            self.rho_head = nn.Linear(G if self.hybrid else n_hidden, 1)
            with torch.no_grad():
                self.rho_head.weight.zero_()
                self.rho_head.bias.fill_(math.log(1.0 / (self.admixture_prior_b - 1.0)))   # rho0 = 1/b
        else:
            self.rho_head = None

        self.decoder = AdditiveProgramDecoder(
            K, G, semantic_map, T, n_batch, baseline_init=baseline_init, alpha_init=alpha_init,
            logit_scale_init=logit_scale_init, logit_scale_min=logit_scale_min,
            logit_scale_max=logit_scale_max, learn_scale=learn_scale, proj_dim=proj_dim,
            residual_max=residual_max, cos_clip=cos_clip, free_uncovered=free_uncovered,
        )
        mask = torch.zeros(T, G) if gene_mask is None else gene_mask.float().clone()
        if tuple(mask.shape) != (T, G):
            raise ValueError(f"gene_mask must be [{T}, {G}], got {tuple(mask.shape)}")
        self.register_buffer("gene_mask", mask)

        # label-conditional prior p(z | y) = N(mu_y, sigma_y^2)
        self.prior_mu = nn.Parameter(torch.full((T, K), float(prior_mu_init)))
        self.prior_log_sigma = nn.Parameter(torch.zeros(T, K))

        # spatial heads: linear in h, own-type + batch intercepts. niche_section_offsets=False drops the batch
        # (section) intercepts, so section-level niche structure can only be explained through h (round 7)
        self.niche_section_offsets = bool(niche_section_offsets)
        nb = max(int(n_batch), 1)
        Ke = int(n_output_niche)
        self.comp_A = nn.Parameter(torch.zeros(T, T, K))                        # own x nbr x program
        ci = torch.zeros(T, T) if composition_init is None else composition_init.float().clone()
        self.comp_a = nn.Parameter(ci)                                          # own x nbr (log p)
        self.comp_b = nn.Parameter(torch.zeros(nb, T))                          # batch x nbr
        self.comp_log_phi = nn.Parameter(torch.full((T,), math.log(20.0)))      # DM precision per own type
        self.eta_B = nn.Parameter(torch.zeros(T, Ke, K))                        # nbr x eta-dim x program
        ei = torch.zeros(T, T, Ke) if eta_init is None else eta_init.float().clone()
        self.eta_a = nn.Parameter(ei)                                           # own x nbr x eta-dim
        self.eta_b = nn.Parameter(torch.zeros(nb, T, Ke))                       # batch x nbr x eta-dim
        # kept only so pre-fix checkpoints load; the eta NLL uses the fixed data scale below. A learned per-dim sd
        # ran away to ~1e-4 on near-constant targets (dead programs) -> unbounded NLL -> it flattened h (2026-10-10).
        self.eta_log_sd = nn.Parameter(torch.zeros(T, Ke), requires_grad=False)
        sc = torch.full((T, Ke), 0.05) if eta_scale is None else eta_scale.float().clone()
        self.register_buffer("eta_scale", sc, persistent=False)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def keep(self, y: torch.Tensor) -> torch.Tensor:
        """``[n, G]`` 1 for genes in the likelihood of each cell (its type's mask removed)."""
        return 1.0 - self.gene_mask[y]

    def _lik_keep(self, y: torch.Tensor) -> torch.Tensor:
        """Genes scored by the likelihood: the type's kept genes, or every gene under the hybrid admixture (where
        foreign-marker counts are explained by the neighbour term instead of being dropped)."""
        k = self.keep(y)
        return torch.ones_like(k) if self.hybrid else k

    @staticmethod
    def _flat_long(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1).long()

    def _niche_heads(self, h, y, b):
        """Composition logits ``[.., n, T]`` and eta means ``[.., n, T, K_eta]`` from ``h [.., n, K]``."""
        alpha_logits = torch.einsum("...nk,ntk->...nt", h, self.comp_A[y]) + self.comp_a[y]
        eta_mean = torch.einsum("...nk,tjk->...ntj", h, self.eta_B) + self.eta_a[y]
        if self.niche_section_offsets:
            alpha_logits = alpha_logits + self.comp_b[b]
            eta_mean = eta_mean + self.eta_b[b]
        return alpha_logits, eta_mean

    def _dm_nll(self, counts, alpha_logits, y):
        """Dirichlet-multinomial NLL of neighbour-type counts ``[n, T]`` (per cell)."""
        p = torch.softmax(alpha_logits, dim=-1)
        phi = self.comp_log_phi[y].exp().unsqueeze(-1)
        a = phi * p + 1e-8
        A = a.sum(-1)
        N = counts.sum(-1)
        ll = (torch.lgamma(A) - torch.lgamma(N + A)
              + (torch.lgamma(counts + a) - torch.lgamma(a)).sum(-1)
              + torch.lgamma(N + 1.0) - torch.lgamma(counts + 1.0).sum(-1))
        return -ll

    def _eta_nll(self, eta_obs, eta_mean, w):
        """Squared error of the neighbours' mean activity per neighbour type, in units of each target's spread
        (``eta_scale``, fixed from the data, floored), weighted by that type's share of the niche. A fixed scale keeps
        the term bounded below: near-constant targets cannot buy an arbitrarily negative NLL."""
        zz = (eta_obs - eta_mean) / self.eta_scale
        return (0.5 * zz.pow(2).sum(-1) * w).sum(-1)

    def program_regularizers(self):
        """``(penalty, metrics)`` for the residual L1, the width floor and factor-factor decorrelation."""
        dec = self.decoder
        metrics = {}
        pen = torch.zeros((), device=dec.background_logit.device)
        r = dec.residual()
        if r is not None:
            l1 = r.abs().mean()
            metrics["residual_l1"] = l1.detach()
            if self.residual_weight:
                pen = pen + self.residual_weight * l1
        B = dec.beta()
        eff = 1.0 / B.pow(2).sum(0)
        metrics["eff_genes_min"] = eff.min().detach()
        metrics["eff_genes_median"] = eff.median().detach()
        if self.width_weight and self.min_eff_genes > 1:
            wp = torch.relu(math.log(self.min_eff_genes) - eff.log()).pow(2).mean()
            metrics["width_pen"] = wp.detach()
            pen = pen + self.width_weight * wp
        if self.decor_weight:
            Bc = F.normalize(B - B.mean(0, keepdim=True), p=2, dim=0)
            gram = Bc.t() @ Bc
            dl = (gram - torch.eye(gram.shape[0], device=gram.device)).pow(2).mean()
            metrics["decorrelation_loss"] = dl.detach()
            pen = pen + self.decor_weight * dl
        if r is not None:
            prior = dec.beta_prior()
            metrics["residual_mass"] = (0.5 * (B - prior).abs().sum(0).mean()).detach()
        metrics["logit_scale_mean"] = dec.topics.logit_scale().mean().detach()
        return pen, metrics

    # ------------------------------------------------------------------ #
    # inference / generative / loss
    # ------------------------------------------------------------------ #
    def _get_inference_input(self, tensors, full_forward_pass: bool = False):
        out = super()._get_inference_input(tensors, full_forward_pass=full_forward_pass)
        out["y"] = tensors[REGISTRY_KEYS.LABELS_KEY]
        return out

    @auto_move_data
    def _regular_inference(self, x, batch_index, y=None, cont_covs=None, cat_covs=None, n_samples: int = 1):
        y_ = self._flat_long(y)
        keep = self.keep(y_)
        xk = x * keep
        library = torch.log((x if self.hybrid else xk).sum(1, keepdim=True).clamp_min(1.0))
        enc_in = torch.log1p(xk)
        if self.encode_label:
            enc_in = torch.cat([enc_in, F.one_hot(y_, self.n_types).to(enc_in.dtype)], dim=-1)
        rho = None
        if self.hybrid:
            qz, z = self.z_encoder(enc_in)
            rho = 0.5 * torch.sigmoid(self.rho_head(torch.log1p(x * (1.0 - keep))))
        elif self.admixture:   # same computation as scvi.nn.Encoder.forward, keeping the hidden layer for the rho head
            e = self.z_encoder
            q = e.encoder(enc_in)
            qz = Normal(e.mean_encoder(q), (e.var_activation(e.var_encoder(q)) + e.var_eps).sqrt())
            z = qz.rsample()
            rho = torch.sigmoid(self.rho_head(q))
        else:
            qz, z = self.z_encoder(enc_in)
        if n_samples > 1:
            z = qz.sample((n_samples,))
            library = library.unsqueeze(0).expand((n_samples, library.size(0), library.size(1)))
        return {MODULE_KEYS.Z_KEY: z, MODULE_KEYS.QZ_KEY: qz, MODULE_KEYS.QL_KEY: None,
                MODULE_KEYS.LIBRARY_KEY: library, RHO_KEY: rho}

    def _get_generative_input(self, tensors, inference_outputs):
        out = super()._get_generative_input(tensors, inference_outputs)
        if self.admixture:
            out["comp"] = tensors.get(SCVIVA_REGISTRY_KEYS.NICHE_COMPOSITION_KEY)
            out["rho"] = inference_outputs.get(RHO_KEY)
        return out

    @auto_move_data
    def generative(self, z, library, batch_index, cont_covs=None, cat_covs=None, size_factor=None, y=None,
                   transform_batch=None, comp=None, rho=None):
        y_ = self._flat_long(y)
        b_ = self._flat_long(batch_index)
        if transform_batch is not None:
            b_ = torch.full_like(b_, int(transform_batch))
        h = F.softplus(z) * self.program_avail[y_]
        px_scale_own = self.decoder(h, b_, y_)
        px_scale = px_scale_own
        if self.admixture and comp is not None and rho is not None:
            b0 = self.decoder.beta0()
            nbr = comp.to(px_scale_own.dtype) @ b0                            # [n, G] neighbours' type baselines
            if self.hybrid:
                own = px_scale_own * self.keep(y_)
                own = own / own.sum(-1, keepdim=True).clamp_min(1e-12)
                eps = self.ambient_eps
                px_scale = (1.0 - rho - eps) * own + rho * nbr + eps * b0.mean(0)
            else:
                px_scale = (1.0 - rho) * px_scale_own + rho * nbr
        keep = self._lik_keep(y_)
        ps_keep = px_scale * keep
        ps_keep = ps_keep / ps_keep.sum(-1, keepdim=True).clamp_min(1e-12)
        px_rate = torch.exp(library) * ps_keep + 1e-10  # floor keeps masked genes finite (they are not scored)
        px = NegativeBinomial(mu=px_rate, theta=torch.exp(self.px_r), scale=px_scale)
        pz = Normal(self.prior_mu[y_], self.prior_log_sigma[y_].exp())
        alpha_logits, eta_mean = self._niche_heads(h, y_, b_)
        return {
            MODULE_KEYS.PX_KEY: px, MODULE_KEYS.PL_KEY: None, MODULE_KEYS.PZ_KEY: pz,
            PX_SCALE_FULL_KEY: px_scale, PX_SCALE_OWN_KEY: px_scale_own, H_KEY: h,
            ALPHA_LOGITS_KEY: alpha_logits, ETA_MEAN_KEY: eta_mean,
        }

    def loss(self, tensors, inference_outputs, generative_outputs, kl_weight: float = 1.0, **kwargs):
        # `kl_weight` is named so scvi's TrainingPlan passes the KL warmup (v1 loss silently ran at 1.0)
        x = tensors[REGISTRY_KEYS.X_KEY]
        y_ = self._flat_long(tensors[REGISTRY_KEYS.LABELS_KEY])
        px = generative_outputs[MODULE_KEYS.PX_KEY]
        keep = self._lik_keep(y_)
        rec = -(px.log_prob(x) * keep).sum(-1)
        kl_z = kl_divergence(inference_outputs[MODULE_KEYS.QZ_KEY], generative_outputs[MODULE_KEYS.PZ_KEY]).sum(-1)
        loss = torch.mean(rec + kl_weight * kl_z)

        metrics = {}
        with torch.no_grad():   # comparable to v1: NB over all genes with the full library
            ps_full = generative_outputs[PX_SCALE_FULL_KEY]
            px_full = NegativeBinomial(mu=x.sum(-1, keepdim=True) * ps_full + 1e-10, theta=torch.exp(self.px_r))
            metrics["reconst_all_genes"] = (-px_full.log_prob(x).sum(-1)).mean()
            metrics["kept_gene_frac"] = keep.mean()

        dm = eta = torch.zeros_like(rec)
        if self.spatial_weight:
            comp = tensors[SCVIVA_REGISTRY_KEYS.NICHE_COMPOSITION_KEY]
            counts = torch.round(comp * self.k_nn)
            dm = self._dm_nll(counts, generative_outputs[ALPHA_LOGITS_KEY], y_)
            eta = self._eta_nll(tensors[SCVIVA_REGISTRY_KEYS.Z1_MEAN_CT_KEY],
                                generative_outputs[ETA_MEAN_KEY], counts / self.k_nn)
            loss = loss + self.spatial_weight * torch.mean(dm + eta)
        metrics["niche_compo"] = dm.mean()
        metrics["niche_reconst"] = eta.mean()

        if self.admixture and inference_outputs.get(RHO_KEY) is not None:
            rho = inference_outputs[RHO_KEY].reshape(-1)
            rho_pen = -(self.admixture_prior_b - 1.0) * torch.log1p(-rho.clamp(max=1 - 1e-6))   # -log Beta(1, b)
            loss = loss + rho_pen.mean()
            metrics["rho_mean"] = rho.mean().detach()
            metrics["rho_p90"] = torch.quantile(rho.detach(), 0.9)
        pen, reg_metrics = self.program_regularizers()
        loss = loss + pen
        metrics.update(reg_metrics)
        metrics["kl_z"] = kl_z.mean().detach()

        return NicheLossOutput(
            loss=loss,
            reconstruction_loss=rec,
            kl_local={MODULE_KEYS.KL_L_KEY: torch.zeros_like(kl_z), MODULE_KEYS.KL_Z_KEY: kl_z},
            composition_loss=dm,
            niche_loss=eta,
            extra_metrics=metrics,
        )
