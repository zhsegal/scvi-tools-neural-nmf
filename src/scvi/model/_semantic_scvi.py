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
        **kwargs
    ):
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
            **kwargs
        )

        self._model_summary_string = (
            f"SemanticSCVI Model (Mode: {loss_mode})\n"
            f"Weight: {coherence_weight}, n_latent: {self.n_latent}"
        )
        self.init_params_ = self._get_init_params(locals())

    def train(self, max_epochs=None, warmup_epochs=0, n_epochs_kl_warmup=40, semantic_ramp_epochs=0, **kwargs):
        train_callbacks = kwargs.get("callbacks", []) or []
        if warmup_epochs > 0 or semantic_ramp_epochs > 0:
            print(
                f"Warmup Enabled: Semantic Loss ({self.module.loss_mode}) OFF for {warmup_epochs} epochs"
                + (f", then cosine ramp over {semantic_ramp_epochs} epochs." if semantic_ramp_epochs > 0 else ".")
            )
            train_callbacks.insert(0, SemanticWarmupCallback(warmup_epochs, ramp_epochs=semantic_ramp_epochs))
            kwargs["callbacks"] = train_callbacks

        plan_kwargs = kwargs.get("plan_kwargs") or {}
        plan_kwargs.setdefault("n_epochs_kl_warmup", n_epochs_kl_warmup)
        kwargs["plan_kwargs"] = plan_kwargs

        super(SemanticSCVI, self).train(max_epochs=max_epochs, **kwargs)