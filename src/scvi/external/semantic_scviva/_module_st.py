"""Single-cell-type SemanticSCVIVA module ("ST", 2026-12).

scVIVA's :class:`nicheVAE` with only the expression decoder replaced by a linear, non-negative program decoder.
The encoder, the niche-activation (eta) ``NicheDecoder``, the composition (alpha) ``DirichletDecoder`` and their
loss terms are the upstream ones. Meant to be trained on the cells of ONE cell type, with niche targets computed
beforehand on all cells (so ``n_labels`` = number of neighbour types, while every cell has the same own type).

Expression decoders (``decoder_kind``):

* ``"additive"``  -- :class:`AdditiveProgramDecoder` (v2): ``rate = beta0 + sum_k softplus(z_k) beta_k``,
  ``beta_k = softmax_g(s_k cos(S_g, a_k)/sd_k + residual)``.
* ``"free"``      -- same rate-additive form, ``beta_k = softmax_g(free logits)`` (no gene embedding).
* ``"structural"``-- semantic_v3 log-linear: ``px_scale = softmax_g(z W^T + bias)``, ``W = softplus(s cos - b)``.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

from scvi import REGISTRY_KEYS
from scvi.distributions import NegativeBinomial
from scvi.module._constants import MODULE_KEYS
from scvi.module.base import auto_move_data
from scvi.nn._base_components import SemanticPositiveLinear

from ..scviva._constants import SCVIVA_MODULE_KEYS
from ..scviva._module import nicheVAE
from ._module_v2 import AdditiveProgramDecoder

H_KEY = "h"
RHO_KEY = "rho"
NBR_KEY = "nbr_expr"          # registry key: pooled counts of each cell's other-type spatial neighbours
DECODER_KINDS = ("additive", "free", "structural")
HEAD_PREFIXES = ("niche_decoder.", "composition_decoder.")


class MaskedAdditiveProgramDecoder(AdditiveProgramDecoder):
    """:class:`AdditiveProgramDecoder` whose programs cannot load on masked genes (they keep their baseline)."""

    def __init__(self, *args, program_gene_mask: torch.Tensor, mask_logit: float = -30.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("program_gene_mask", program_gene_mask.bool().reshape(-1, 1))
        self.mask_logit = float(mask_logit)

    def prior_logits(self) -> torch.Tensor:
        return super().prior_logits().masked_fill(self.program_gene_mask, self.mask_logit)

    def logits(self) -> torch.Tensor:
        return super().logits().masked_fill(self.program_gene_mask, self.mask_logit)


class FreeProgramDecoder(nn.Module):
    """Rate-additive programs with free gene logits: ``px_scale = softmax_g(log(beta0 + h beta^T) + c_batch)``."""

    def __init__(self, n_programs: int, n_genes: int, n_batch: int, *, baseline_init: torch.Tensor | None = None,
                 logits_init: torch.Tensor | None = None, init_scale: float = 0.5, eps: float = 1e-8):
        super().__init__()
        li = torch.randn(n_genes, n_programs) * init_scale if logits_init is None else logits_init.float().clone()
        self.program_logit = nn.Parameter(li)
        bl = torch.zeros(1, n_genes) if baseline_init is None else baseline_init.float().reshape(1, n_genes).clone()
        self.background_logit = nn.Parameter(bl)
        self.n_batch = int(n_batch)
        if self.n_batch > 1:
            self.batch_gene = nn.Parameter(torch.zeros(self.n_batch, n_genes))
        else:
            self.register_parameter("batch_gene", None)
        self.eps = float(eps)

    def residual(self):
        return None

    def beta(self) -> torch.Tensor:
        return torch.softmax(self.program_logit, dim=0)

    def beta_prior(self) -> torch.Tensor:
        return self.beta()

    def beta0(self) -> torch.Tensor:
        return torch.softmax(self.background_logit, dim=-1)

    def forward(self, h: torch.Tensor, batch_index: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        logits = torch.log(self.beta0()[0] + h @ self.beta().t() + self.eps)
        if self.batch_gene is not None:
            logits = logits + self.batch_gene[batch_index]
        return torch.softmax(logits, dim=-1)


class StructuralProgramDecoder(nn.Module):
    """semantic_v3: ``px_scale = softmax_g(z W^T + bias_g + c_batch)`` with ``W = softplus(s_k cos(S_g, a_k) - b_k)``."""

    def __init__(self, n_programs: int, n_genes: int, semantic_map: torch.Tensor, n_batch: int, *,
                 baseline_init: torch.Tensor | None = None, alpha_init: torch.Tensor | None = None,
                 logit_scale_init: float = 15.0, logit_scale_min: float = 5.0, logit_scale_max: float = 30.0,
                 learn_scale: bool = False, b_quantile: float = 0.90):
        super().__init__()
        self.topics = SemanticPositiveLinear(
            semantic_map, n_programs, alpha_init=alpha_init, scale_mode="decoupled",
            logit_scale_init=logit_scale_init, logit_scale_min=logit_scale_min, logit_scale_max=logit_scale_max,
            learn_scale=learn_scale, b_mode="quantile", b_quantile=b_quantile,
        )
        bl = torch.zeros(n_genes) if baseline_init is None else baseline_init.float().reshape(n_genes).clone()
        self.gene_bias = nn.Parameter(bl)
        self.n_batch = int(n_batch)
        if self.n_batch > 1:
            self.batch_gene = nn.Parameter(torch.zeros(self.n_batch, n_genes))
        else:
            self.register_parameter("batch_gene", None)

    def residual(self):
        return None

    def weight(self) -> torch.Tensor:
        return self.topics.effective_weight()

    def beta(self) -> torch.Tensor:
        W = self.weight()
        return W / W.sum(0, keepdim=True).clamp_min(1e-12)

    def beta_prior(self) -> torch.Tensor:
        W = self.topics.prior_weight()
        return W / W.sum(0, keepdim=True).clamp_min(1e-12)

    def beta0(self) -> torch.Tensor:
        return torch.softmax(self.gene_bias, dim=-1).unsqueeze(0)

    def forward(self, z: torch.Tensor, batch_index: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        logits = z @ self.weight().t() + self.gene_bias
        if self.batch_gene is not None:
            logits = logits + self.batch_gene[batch_index]
        return torch.softmax(logits, dim=-1)


class SemanticNicheVAEst(nicheVAE):
    """:class:`nicheVAE` with a linear program decoder for expression; spatial arms untouched.

    Parameters beyond :class:`~scvi.external.scviva._module.nicheVAE`
    ----------------------------------------------------------------
    semantic_map
        ``(n_genes, d)`` gene embedding, already transformed. Ignored by ``decoder_kind="free"``.
    decoder_kind, decoder_kwargs
        Which expression decoder (see module docstring) and its keyword arguments.
    baseline_init
        ``[G]`` log mean expression profile of the training cells (initial ``beta0`` / gene bias).
    alpha_init
        ``[K, d]`` initial program directions in the transformed embedding space.
    prior_mu_init
        Non-negative kinds: initial mean of the learned prior ``p(z) = N(mu, sigma^2)`` and of the encoder's mean
        head (``softplus(-3) ~ 0.05`` keeps the baseline dominant at initialization). Structural: ``N(0, 1)``.
    residual_weight, min_eff_genes, width_weight, decor_weight
        Residual L1, width floor on each program's effective number of genes, program decorrelation.
    foreign_mask
        ``[G]`` bool, genes better explained by the cell's other-type neighbours than by the cell (scVIVA's
        local-marker rule: neighbours > cell). Used by the two spillover options below.
    mask_programs
        Programs cannot load on ``foreign_mask`` genes (additive decoder only).
    admixture, admixture_prior_b, rho_max
        Neighbour-expression admixture: ``px_scale = (1 - rho) own + rho n`` with ``n`` the normalized pooled
        expression of the cell's other-type spatial neighbours (registry key ``nbr_expr``) and
        ``rho = rho_max * sigmoid(w * log1p(foreign counts) + b)``, ``w >= 0``, read from the observed counts on
        ``foreign_mask`` genes only (a free ``rho`` is not identifiable against the programs; V2_TRACKING V5/V6).
        ``Beta(1, admixture_prior_b)`` prior on ``rho``. ``admixture_mode="fixed"``: no parameters, ``rho`` =
        (cell's count share on ``foreign_mask`` genes) / (neighbours' share on them), times ``rho_scale``, clipped to ``[0, rho_max]``.
    """

    def __init__(
        self,
        n_input: int,
        n_output_niche: int,
        semantic_map: torch.Tensor | None = None,
        n_batch: int = 0,
        n_labels: int = 0,
        n_hidden: int = 128,
        n_latent: int = 10,
        n_layers: int = 2,
        dropout_rate: float = 0.1,
        dispersion: str = "gene",
        gene_likelihood: str = "nb",
        latent_distribution: str = "normal",
        spatial_weight: float = 10.0,
        decoder_kind: str = "additive",
        decoder_kwargs: dict | None = None,
        baseline_init: torch.Tensor | None = None,
        alpha_init: torch.Tensor | None = None,
        prior_mu_init: float = -3.0,
        residual_weight: float = 1.0,
        min_eff_genes: float = 25.0,
        width_weight: float = 100.0,
        decor_weight: float = 20.0,
        foreign_mask: torch.Tensor | None = None,
        mask_programs: bool = False,
        admixture: bool = False,
        admixture_prior_b: float = 30.0,
        rho_max: float = 0.5,
        admixture_mode: str = "learned",
        rho_scale: float = 1.0,
        **kwargs,
    ):
        if gene_likelihood != "nb" or dispersion != "gene" or latent_distribution != "normal":
            raise NotImplementedError("SemanticNicheVAEst: gene_likelihood='nb', dispersion='gene', normal latent")
        if decoder_kind not in DECODER_KINDS:
            raise ValueError(f"decoder_kind must be one of {DECODER_KINDS}, got {decoder_kind!r}")
        if kwargs.get("batch_representation", "one-hot") != "one-hot":
            raise NotImplementedError("SemanticNicheVAEst supports batch_representation='one-hot'")
        super().__init__(
            n_input=n_input, n_output_niche=n_output_niche, n_batch=n_batch, n_labels=n_labels,
            n_hidden=n_hidden, n_latent=n_latent, n_layers=n_layers, dropout_rate=dropout_rate,
            dispersion=dispersion, gene_likelihood=gene_likelihood, latent_distribution=latent_distribution,
            spatial_weight=spatial_weight, semisupervised=False, prior_mixture=False, **kwargs,
        )
        if not self.use_observed_lib_size:
            raise NotImplementedError("SemanticNicheVAEst uses the observed library size")
        K, G = int(n_latent), int(n_input)
        self.n_programs, self.n_genes = K, G
        self.decoder_kind = decoder_kind
        self.nonneg = decoder_kind in ("additive", "free")
        self.residual_weight = float(residual_weight)
        self.min_eff_genes = float(min_eff_genes)
        self.width_weight = float(width_weight)
        self.decor_weight = float(decor_weight)
        dk = dict(decoder_kwargs or {})
        bl = None if baseline_init is None else baseline_init.float().reshape(-1)
        if decoder_kind == "additive":
            if semantic_map is None:
                raise ValueError("decoder_kind='additive' needs `semantic_map`")
            if mask_programs:
                if foreign_mask is None:
                    raise ValueError("mask_programs needs `foreign_mask`")
                self.decoder = MaskedAdditiveProgramDecoder(
                    K, G, semantic_map, 1, n_batch, baseline_init=None if bl is None else bl[None, :],
                    alpha_init=alpha_init, program_gene_mask=torch.as_tensor(foreign_mask), **dk)
            else:
                self.decoder = AdditiveProgramDecoder(
                    K, G, semantic_map, 1, n_batch, baseline_init=None if bl is None else bl[None, :],
                    alpha_init=alpha_init, **dk)
        elif decoder_kind == "free":
            self.decoder = FreeProgramDecoder(K, G, n_batch, baseline_init=bl, **dk)
        else:
            if semantic_map is None:
                raise ValueError("decoder_kind='structural' needs `semantic_map`")
            self.decoder = StructuralProgramDecoder(K, G, semantic_map, n_batch, baseline_init=bl,
                                                    alpha_init=alpha_init, **dk)
        if mask_programs and decoder_kind != "additive":
            raise NotImplementedError("mask_programs is implemented for decoder_kind='additive'")
        self.admixture = bool(admixture)
        self.admixture_prior_b = float(admixture_prior_b)
        self.rho_max = float(rho_max)
        if admixture_mode not in ("learned", "fixed"):
            raise ValueError("admixture_mode: 'learned' | 'fixed'")
        self.admixture_mode = admixture_mode
        self.rho_scale = float(rho_scale)
        if self.admixture:
            if foreign_mask is None or not bool(torch.as_tensor(foreign_mask).any()):
                raise ValueError("admixture needs a non-empty `foreign_mask`")
            self.register_buffer("foreign_mask", torch.as_tensor(foreign_mask).float().reshape(1, -1))
            if admixture_mode == "learned":
                self.rho_w_raw = nn.Parameter(torch.tensor(0.5413))             # softplus -> 1
                self.rho_b = nn.Parameter(torch.tensor(math.log(1.0 / (self.admixture_prior_b - 1.0))))
        if self.nonneg:
            with torch.no_grad():
                self.z_encoder.dist_encoder.bias[:K].fill_(float(prior_mu_init))   # mean half of scVIVA's head
            self.prior_mu = nn.Parameter(torch.full((K,), float(prior_mu_init)))
            self.prior_log_sigma = nn.Parameter(torch.zeros(K))
        else:
            self.register_parameter("prior_mu", None)
            self.register_parameter("prior_log_sigma", None)

    def program_regularizers(self):
        """``(penalty, metrics)``: residual L1, width floor and program-program decorrelation."""
        dec = self.decoder
        metrics = {}
        B = dec.beta()
        pen = torch.zeros((), device=B.device)
        r = dec.residual()
        if r is not None:
            l1 = r.abs().mean()
            metrics["residual_l1"] = l1.detach()
            if self.residual_weight:
                pen = pen + self.residual_weight * l1
        eff = 1.0 / B.pow(2).sum(0)
        metrics["eff_genes_min"] = eff.min().detach()
        metrics["eff_genes_median"] = eff.median().detach()
        if self.nonneg and self.width_weight and self.min_eff_genes > 1:
            wp = torch.relu(math.log(self.min_eff_genes) - eff.log()).pow(2).mean()
            metrics["width_pen"] = wp.detach()
            pen = pen + self.width_weight * wp
        if self.decor_weight:
            Bc = F.normalize(B - B.mean(0, keepdim=True), p=2, dim=0)
            gram = Bc.t() @ Bc
            dl = (gram - torch.eye(gram.shape[0], device=gram.device)).pow(2).mean()
            metrics["decorrelation_loss"] = dl.detach()
            pen = pen + self.decor_weight * dl
        return pen, metrics

    def _get_generative_input(self, tensors, inference_outputs):
        d = super()._get_generative_input(tensors, inference_outputs)
        if self.admixture:
            d["x_obs"] = tensors[REGISTRY_KEYS.X_KEY]
            d["nbr"] = tensors[NBR_KEY]
        return d

    def admixture_rho(self, x_obs, nbr):
        """``(rho [n, 1], n [n, G])``; ``rho = 0`` for cells without other-type neighbours."""
        tot = nbr.sum(-1, keepdim=True)
        n = nbr / tot.clamp_min(1.0)
        if self.admixture_mode == "fixed":
            # all counts on foreign genes are attributed to the neighbours: rho = own foreign share / neighbour foreign share
            own = (x_obs * self.foreign_mask).sum(-1, keepdim=True) / x_obs.sum(-1, keepdim=True).clamp_min(1.0)
            ref = (n * self.foreign_mask).sum(-1, keepdim=True)
            rho = (self.rho_scale * own / ref.clamp_min(1e-3)).clamp(0.0, self.rho_max)
            return rho * ((tot > 0) & (ref > 1e-3)).float(), n
        f = torch.log1p((x_obs * self.foreign_mask).sum(-1, keepdim=True))
        rho = self.rho_max * torch.sigmoid(F.softplus(self.rho_w_raw) * f + self.rho_b)
        return rho * (tot > 0).float(), n

    @auto_move_data
    def generative(self, z, library, batch_index, cont_covs=None, cat_covs=None, size_factor=None, y=None,
                   transform_batch=None, x_obs=None, nbr=None):
        if cont_covs is None:
            decoder_input = z
        elif z.dim() != cont_covs.dim():
            decoder_input = torch.cat([z, cont_covs.unsqueeze(0).expand(z.size(0), -1, -1)], dim=-1)
        else:
            decoder_input = torch.cat([z, cont_covs], dim=-1)
        categorical_input = torch.split(cat_covs, 1, dim=1) if cat_covs is not None else ()
        if transform_batch is not None:
            batch_index = torch.ones_like(batch_index) * transform_batch
        b_ = batch_index.reshape(-1).long()

        h = F.softplus(z) if self.nonneg else z
        px_scale = self.decoder(h, b_, torch.zeros_like(b_))   # one baseline: every cell is the same type
        rho = None
        if self.admixture:
            rho, n = self.admixture_rho(x_obs, nbr)
            px_scale = (1.0 - rho) * px_scale + rho * n
        px_rate = torch.exp(library) * px_scale + 1e-10
        px = NegativeBinomial(mu=px_rate, theta=torch.exp(self.px_r), scale=px_scale)
        if self.nonneg:
            pz = Normal(self.prior_mu.expand_as(z), self.prior_log_sigma.exp().expand_as(z))
        else:
            pz = Normal(torch.zeros_like(z), torch.ones_like(z))

        # spatial arms: upstream scVIVA, verbatim
        niche_composition = self.composition_decoder(decoder_input, batch_index, *categorical_input)
        niche_mean, niche_variance = self.niche_decoder(decoder_input, batch_index, *categorical_input)
        if self.niche_likelihood == "poisson":
            niche_expression = torch.distributions.Poisson(niche_variance)
        else:
            niche_expression = Normal(niche_mean, niche_variance)
        return {
            MODULE_KEYS.PX_KEY: px,
            MODULE_KEYS.PL_KEY: None,
            MODULE_KEYS.PZ_KEY: pz,
            SCVIVA_MODULE_KEYS.NICHE_MEAN: niche_mean,
            SCVIVA_MODULE_KEYS.NICHE_VARIANCE: niche_variance,
            SCVIVA_MODULE_KEYS.P_NICHE_EXPRESSION: niche_expression,
            SCVIVA_MODULE_KEYS.P_NICHE_COMPOSITION: niche_composition,
            H_KEY: h,
            RHO_KEY: rho,
        }

    def loss(self, tensors, inference_outputs, generative_outputs, kl_weight: float = 1.0, **kwargs):
        out = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight, **kwargs)
        pen, metrics = self.program_regularizers()
        extra = dict(out.extra_metrics or {})
        extra.update(metrics)
        extra["kl_z"] = out.kl_local[MODULE_KEYS.KL_Z_KEY].mean().detach()
        rho = generative_outputs.get(RHO_KEY)
        if rho is not None:
            if self.admixture_mode == "learned":
                pen = pen - (self.admixture_prior_b - 1.0) * torch.log1p(-rho.clamp(max=0.999)).mean()
            extra["rho_mean"] = rho.mean().detach()
        return out.replace(loss=out.loss + pen, extra_metrics=extra)
