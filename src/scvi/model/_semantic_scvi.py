from __future__ import annotations
import math
import torch
import logging
from lightning.pytorch.callbacks import Callback
from scvi.model import LinearSCVI
from scvi.module._vae import SemanticLDVAE

logger = logging.getLogger(__name__)

class SemanticWarmupCallback(Callback):
    def __init__(self, warmup_epochs=10, ramp_epochs=0):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.ramp_epochs = ramp_epochs

    def on_train_epoch_start(self, trainer, pl_module):
        e = trainer.current_epoch
        if e < self.warmup_epochs:
            scale = 0.0
        elif self.ramp_epochs > 0:
            t = e - self.warmup_epochs
            scale = 1.0 if t >= self.ramp_epochs else 0.5 * (1 - math.cos(math.pi * t / self.ramp_epochs))
        else:
            scale = 1.0
        buf = pl_module.module.semantic_loss_scale
        if buf.item() != scale:
            buf.fill_(scale)

class SemanticSCVI(LinearSCVI):
    _module_cls = SemanticLDVAE 

    def __init__(
        self,
        adata,
        semantic_map: torch.Tensor,
        coherence_weight: float = 10.0,
        loss_mode: str = 'centroid', # centroid | geometric | cka | laplacian | jaccard
        n_gene_sample: int = 1024,
        center_similarity: bool = False,
        neighbor_topk: int | None = None,
        target_eig_rank: int | None = None,
        mask_semantic_missing: bool = False,
        jaccard_topk: int = 10,
        jaccard_temp: float = 0.1,
        jaccard_relax: str = 'soft',
        decoder_mode: str = 'penalty',   # 'penalty' | 'structural' (embedding-parameterized W)
        factor_temp: float = 1.0,
        alpha_init: str = 'kmeans',      # 'kmeans' | 'kmeans_expr' | 'nmf' | 'random'
        learn_alpha: bool = True,
        scale_mode: str = 'raw',         # 'raw' | 'decoupled' (bounded per-factor sharpness)
        logit_scale_init: float = 15.0,
        logit_scale_min: float = 5.0,
        logit_scale_max: float = 30.0,
        learn_scale: bool = True,
        b_mode: str = 'free',            # 'free' | 'quantile' (breadth as an explicit knob)
        b_quantile: float = 0.98,
        b_slack: float = 0.0,
        b_detach: bool = True,           # detach the quantile threshold from the s_k gradient
        proj_dim: int | None = None,     # learned [D, proj_dim] projection of the gene embedding
        missing_residual: bool = False,  # free bounded logits for vocab-missing genes
        missing_residual_max: float = 3.0,
        usage_balance_weight: float = 0.0,
        usage_balance_mode: str = 'entropy',
        gate_mode: str | None = None,    # structural: None | 'gene' | 'gene_factor' L0 gates on W
        gate_l0_weight: float = 5.0,
        gate_init: float = 3.0,
        activity: str | None = None,     # 'signed' | 'softplus' (default: softplus for 'additive')
        logit_norm: str | None = None,   # additive: None | 'std' (per-factor cosine standardisation)
        min_eff_genes: float = 0.0,      # additive: width floor on each program's effective genes
        width_weight: float = 0.0,       # additive: weight of the width-floor penalty
        residual: bool = False,          # free per-gene x factor logit residual on the embedding prior
        residual_weight: float = 0.0,    # weight on mean|residual| (0 = unpenalized)
        **kwargs
    ):
        import numpy as np
        import scipy.sparse as sp

        X = adata.layers["counts"] if "counts" in adata.layers else adata.X
        alpha_init_weights = None
        if alpha_init == 'kmeans_expr':
            # weight the k-means by gene detection rate, NOT variance: the semantically-coherent but
            # biologically irrelevant factors (testis, neuronal) exist precisely because those genes
            # were HVG-selected, so they already have high variance. Detection rate demotes them.
            rate = (X > 0).mean(axis=0)
            rate = np.asarray(rate.todense() if sp.issparse(rate) else rate).ravel()
            alpha_init_weights = torch.as_tensor(rate, dtype=torch.float32)
        alpha_init_centers = None
        if alpha_init == 'nmf':
            alpha_init_centers = self._nmf_alpha_init(X, semantic_map, kwargs.get("n_latent", 10))
        background_init = None
        if decoder_mode == 'additive':
            # start the background profile at the mean library-normalized expression, so the
            # programs begin as deviations from the average cell rather than having to build it
            lib = np.asarray(X.sum(axis=1)).ravel()
            lib[lib == 0] = 1.0
            Xn = sp.diags(1.0 / lib) @ X if sp.issparse(X) else X / lib[:, None]
            frac = np.asarray(Xn.mean(axis=0)).ravel()
            background_init = torch.as_tensor(np.log(frac + 1e-8), dtype=torch.float32)

        super().__init__(
            adata,
            semantic_map=semantic_map,
            coherence_weight=coherence_weight,
            loss_mode=loss_mode,
            n_gene_sample=n_gene_sample,
            center_similarity=center_similarity,
            neighbor_topk=neighbor_topk,
            target_eig_rank=target_eig_rank,
            mask_semantic_missing=mask_semantic_missing,
            jaccard_topk=jaccard_topk,
            jaccard_temp=jaccard_temp,
            jaccard_relax=jaccard_relax,
            decoder_mode=decoder_mode,
            factor_temp=factor_temp,
            alpha_init=alpha_init,
            alpha_init_weights=alpha_init_weights,
            learn_alpha=learn_alpha,
            scale_mode=scale_mode,
            logit_scale_init=logit_scale_init,
            logit_scale_min=logit_scale_min,
            logit_scale_max=logit_scale_max,
            learn_scale=learn_scale,
            b_mode=b_mode,
            b_quantile=b_quantile,
            b_slack=b_slack,
            b_detach=b_detach,
            proj_dim=proj_dim,
            missing_residual=missing_residual,
            missing_residual_max=missing_residual_max,
            usage_balance_weight=usage_balance_weight,
            usage_balance_mode=usage_balance_mode,
            gate_mode=gate_mode,
            gate_l0_weight=gate_l0_weight,
            gate_init=gate_init,
            activity=activity,
            background_init=background_init,
            logit_norm=logit_norm,
            min_eff_genes=min_eff_genes,
            width_weight=width_weight,
            alpha_init_centers=alpha_init_centers,
            residual=residual,
            residual_weight=residual_weight,
            **kwargs
        )

        self._model_summary_string = (
            f"SemanticSCVI Model (decoder: {decoder_mode}, loss_mode: {loss_mode})\n"
            f"Weight: {coherence_weight}, n_latent: {self.n_latent}"
        )
        self.init_params_ = self._get_init_params(locals())

    @staticmethod
    def _nmf_alpha_init(X, semantic_map, n_latent, n_cells=10000, n_top=50, seed=0):
        """Data-driven factor directions: NMF on log1p(CP10k) of a cell subsample, then alpha_k = the
        normalized, loading-weighted mean embedding of factor k's top in-vocabulary genes.

        k-means on the embedding places factors on embedding clusters whether or not their genes are
        co-expressed in this data (haniffa_cd8: a CCR8/CCR4/TNFRSF4 "Treg" factor among CD8 T cells);
        starting from NMF puts each factor on a co-expressed program that the embedding then smooths.
        """
        import numpy as np
        import scipy.sparse as sp
        from sklearn.decomposition import NMF

        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(X.shape[0], min(n_cells, X.shape[0]), replace=False))
        Xs = X[idx]
        Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
        lib = Xs.sum(1, keepdims=True)
        lib[lib == 0] = 1.0
        Xs = np.log1p(Xs / lib * 1e4).astype(np.float32)
        H = NMF(n_components=n_latent, init="nndsvda", random_state=seed, max_iter=400).fit(Xs).components_
        S = torch.nn.functional.normalize(torch.as_tensor(semantic_map).float().cpu(), p=2, dim=1)
        valid = (S.norm(dim=1) > 0).numpy()
        H = np.where(valid[None, :], H, 0.0)
        centers = []
        for k in range(n_latent):
            top = np.argsort(-H[k])[:n_top]
            w = torch.as_tensor(H[k, top], dtype=torch.float32)
            centers.append((w[:, None] * S[top]).sum(0))
        return torch.nn.functional.normalize(torch.stack(centers), p=2, dim=1)

    def get_latent_representation(self, *args, activity: bool = True, **kwargs):
        """Posterior-mean latent; with ``activity=True`` and a ``'softplus'`` module, the activity
        ``softplus(E[z])`` the decoder actually mixes, which is what factor<->metadata metrics should
        read. It is a plug-in approximation of ``E[softplus(z)]``, and it preserves ranks."""
        z = super().get_latent_representation(*args, **kwargs)
        if activity and getattr(self.module, "activity", "signed") == "softplus" \
                and not kwargs.get("return_dist", False):
            import numpy as np

            z = np.logaddexp(0.0, z)
        return z

    def train(self, max_epochs=None, warmup_epochs=0, n_epochs_kl_warmup=40, semantic_ramp_epochs=0, **kwargs):
        train_callbacks = kwargs.get("callbacks", []) or []
        mode = getattr(self.module, "decoder_mode", "penalty")
        structural = mode in ("structural", "additive")
        # `semantic_loss_scale` (what the callback writes) gates the semantic penalty in penalty mode
        # and the usage-balance / L0-gate terms in structural mode. With none active the callback is
        # a no-op, so don't insert it and don't claim a warmup is happening.
        gate_on = getattr(self.module, "gate_mode", None) is not None
        gated = (self.module.usage_balance_weight != 0 or gate_on) if structural else True
        if (warmup_epochs > 0 or semantic_ramp_epochs > 0) and gated:
            what = (
                ("L0 gates" if gate_on else f"Usage-balance ({self.module.usage_balance_mode})")
                if structural else f"Semantic Loss ({self.module.loss_mode})"
            )
            print(
                f"Warmup Enabled: {what} OFF for {warmup_epochs} epochs"
                + (f", then cosine ramp over {semantic_ramp_epochs} epochs." if semantic_ramp_epochs > 0 else ".")
            )
            train_callbacks.insert(0, SemanticWarmupCallback(warmup_epochs, ramp_epochs=semantic_ramp_epochs))
            kwargs["callbacks"] = train_callbacks
        elif (warmup_epochs > 0 or semantic_ramp_epochs > 0) and not gated:
            logger.warning(
                f"warmup_epochs={warmup_epochs} has no effect: decoder_mode={mode!r} has no "
                "semantic penalty, and no usage-balance or gate term, so there is nothing to ramp."
            )

        plan_kwargs = kwargs.get("plan_kwargs") or {}
        plan_kwargs.setdefault("n_epochs_kl_warmup", n_epochs_kl_warmup)
        kwargs["plan_kwargs"] = plan_kwargs

        super(SemanticSCVI, self).train(max_epochs=max_epochs, **kwargs)