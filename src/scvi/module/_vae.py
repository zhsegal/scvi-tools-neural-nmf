from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING
import math

import numpy as np
import torch
from torch.nn.functional import one_hot

from scvi import REGISTRY_KEYS, settings
from scvi.data._constants import ADATA_MINIFY_TYPE
from scvi.module._constants import MODULE_KEYS
from scvi.module.base import (
    BaseMinifiedModeModuleClass,
    EmbeddingModuleMixin,
    LossOutput,
    auto_move_data,
)
from scvi.utils import unsupported_if_adata_minified

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from torch.distributions import Distribution

logger = logging.getLogger(__name__)


class VAE(EmbeddingModuleMixin, BaseMinifiedModeModuleClass):
    """Variational auto-encoder :cite:p:`Lopez18`.

    Parameters
    ----------
    n_input
        Number of input features.
    n_batch
        Number of batches. If ``0``, no batch correction is performed.
    n_labels
        Number of labels.
    n_hidden
        Number of nodes per hidden layer. Passed into :class:`~scvi.nn.Encoder` and
        :class:`~scvi.nn.DecoderSCVI`.
    n_latent
        Dimensionality of the latent space.
    n_layers
        Number of hidden layers. Passed into :class:`~scvi.nn.Encoder` and
        :class:`~scvi.nn.DecoderSCVI`.
    n_continuous_cov
        Number of continuous covariates.
    n_cats_per_cov
        A list of integers containing the number of categories for each categorical covariate.
    dropout_rate
        Dropout rate. Passed into :class:`~scvi.nn.Encoder` but not :class:`~scvi.nn.DecoderSCVI`.
    dispersion
        Flexibility of the dispersion parameter when ``gene_likelihood`` is either ``"nb"`` or
        ``"zinb"``. One of the following:

        * ``"gene"``: parameter is constant per gene across cells.
        * ``"gene-batch"``: parameter is constant per gene per batch.
        * ``"gene-label"``: parameter is constant per gene per label.
        * ``"gene-cell"``: parameter is constant per gene per cell.
    log_variational
        If ``True``, use :func:`~torch.log1p` on input data before encoding for numerical stability
        (not normalization).
    gene_likelihood
        Distribution to use for reconstruction in the generative process. One of the following:

        * ``"nb"``: :class:`~scvi.distributions.NegativeBinomial`.
        * ``"zinb"``: :class:`~scvi.distributions.ZeroInflatedNegativeBinomial`.
        * ``"poisson"``: :class:`~scvi.distributions.Poisson`.
        * ``"normal"``: :class:`~torch.distributions.Normal`.
    latent_distribution
        Distribution to use for the latent space. One of the following:

        * ``"normal"``: isotropic normal.
        * ``"ln"``: logistic normal with normal params N(0, 1).
    encode_covariates
        If ``True``, covariates are concatenated to gene expression prior to passing through
        the encoder(s). Else, only gene expression is used.
    deeply_inject_covariates
        If ``True`` and ``n_layers > 1``, covariates are concatenated to the outputs of hidden
        layers in the encoder(s) (if ``encoder_covariates`` is ``True``) and the decoder prior to
        passing through the next layer.
    batch_representation
        ``EXPERIMENTAL`` Method for encoding batch information. One of the following:

        * ``"one-hot"``: represent batches with one-hot encodings.
        * ``"embedding"``: represent batches with continuously-valued embeddings using
          :class:`~scvi.nn.Embedding`.

        Note that batch representations are only passed into the encoder(s) if
        ``encode_covariates`` is ``True``.
    use_batch_norm
        Specifies where to use :class:`~torch.nn.BatchNorm1d` in the model. One of the following:

        * ``"none"``: don't use batch norm in either encoder(s) or decoder.
        * ``"encoder"``: use batch norm only in the encoder(s).
        * ``"decoder"``: use batch norm only in the decoder.
        * ``"both"``: use batch norm in both encoder(s) and decoder.

        Note: if ``use_layer_norm`` is also specified, both will be applied (first
        :class:`~torch.nn.BatchNorm1d`, then :class:`~torch.nn.LayerNorm`).
    use_layer_norm
        Specifies where to use :class:`~torch.nn.LayerNorm` in the model. One of the following:

        * ``"none"``: don't use layer norm in either encoder(s) or decoder.
        * ``"encoder"``: use layer norm only in the encoder(s).
        * ``"decoder"``: use layer norm only in the decoder.
        * ``"both"``: use layer norm in both encoder(s) and decoder.

        Note: if ``use_batch_norm`` is also specified, both will be applied (first
        :class:`~torch.nn.BatchNorm1d`, then :class:`~torch.nn.LayerNorm`).
    use_size_factor_key
        If ``True``, use the :attr:`~anndata.AnnData.obs` column as defined by the
        ``size_factor_key`` parameter in the model's ``setup_anndata`` method as the scaling
        factor in the mean of the conditional distribution. Takes priority over
        ``use_observed_lib_size``.
    use_observed_lib_size
        If ``True``, use the observed library size for RNA as the scaling factor in the mean of the
        conditional distribution.
    library_log_means
        :class:`~numpy.ndarray` of shape ``(1, n_batch)`` of means of the log library sizes that
        parameterize the prior on library size if ``use_size_factor_key`` is ``False`` and
        ``use_observed_lib_size`` is ``False``.
    library_log_vars
        :class:`~numpy.ndarray` of shape ``(1, n_batch)`` of variances of the log library sizes
        that parameterize the prior on library size if ``use_size_factor_key`` is ``False`` and
        ``use_observed_lib_size`` is ``False``.
    var_activation
        Callable used to ensure positivity of the variance of the variational distribution. Passed
        into :class:`~scvi.nn.Encoder`. Defaults to :func:`~torch.exp`.
    extra_encoder_kwargs
        Additional keyword arguments passed into :class:`~scvi.nn.Encoder`.
    extra_decoder_kwargs
        Additional keyword arguments passed into :class:`~scvi.nn.DecoderSCVI`.
    batch_embedding_kwargs
        Keyword arguments passed into :class:`~scvi.nn.Embedding` if ``batch_representation`` is
        set to ``"embedding"``.

    Notes
    -----
    Lifecycle: argument ``batch_representation`` is experimental in v1.2.
    """

    def __init__(
        self,
        n_input: int,
        n_batch: int = 0,
        n_labels: int = 0,
        n_hidden: int = 128,
        n_latent: int = 10,
        n_layers: int = 1,
        n_continuous_cov: int = 0,
        n_cats_per_cov: list[int] | None = None,
        dropout_rate: float = 0.1,
        dispersion: Literal["gene", "gene-batch", "gene-label", "gene-cell"] = "gene",
        log_variational: bool = True,
        gene_likelihood: Literal["zinb", "nb", "poisson"] = "zinb",
        latent_distribution: Literal["normal", "ln"] = "normal",
        encode_covariates: bool = False,
        deeply_inject_covariates: bool = True,
        batch_representation: Literal["one-hot", "embedding"] = "one-hot",
        use_batch_norm: Literal["encoder", "decoder", "none", "both"] = "both",
        use_layer_norm: Literal["encoder", "decoder", "none", "both"] = "none",
        use_size_factor_key: bool = False,
        use_observed_lib_size: bool = True,
        library_log_means: np.ndarray | None = None,
        library_log_vars: np.ndarray | None = None,
        var_activation: Callable[[torch.Tensor], torch.Tensor] = None,
        extra_encoder_kwargs: dict | None = None,
        extra_decoder_kwargs: dict | None = None,
        batch_embedding_kwargs: dict | None = None,
    ):
        from scvi.nn import DecoderSCVI, Encoder

        super().__init__()

        self.dispersion = dispersion
        self.n_latent = n_latent
        self.log_variational = log_variational
        self.gene_likelihood = gene_likelihood
        self.n_batch = n_batch
        self.n_labels = n_labels
        self.latent_distribution = latent_distribution
        self.encode_covariates = encode_covariates
        self.use_size_factor_key = use_size_factor_key
        self.use_observed_lib_size = use_size_factor_key or use_observed_lib_size

        if not self.use_observed_lib_size:
            if library_log_means is None or library_log_vars is None:
                raise ValueError(
                    "If not using observed_lib_size, " "must provide library_log_means and library_log_vars."
                )

            self.register_buffer("library_log_means", torch.from_numpy(library_log_means).float())
            self.register_buffer("library_log_vars", torch.from_numpy(library_log_vars).float())

        if self.dispersion == "gene":
            self.px_r = torch.nn.Parameter(torch.randn(n_input))
        elif self.dispersion == "gene-batch":
            self.px_r = torch.nn.Parameter(torch.randn(n_input, n_batch))
        elif self.dispersion == "gene-label":
            self.px_r = torch.nn.Parameter(torch.randn(n_input, n_labels))
        elif self.dispersion == "gene-cell":
            pass
        else:
            raise ValueError("`dispersion` must be one of 'gene', 'gene-batch', 'gene-label', 'gene-cell'.")

        self.batch_representation = batch_representation
        if self.batch_representation == "embedding":
            self.init_embedding(REGISTRY_KEYS.BATCH_KEY, n_batch, **(batch_embedding_kwargs or {}))
            batch_dim = self.get_embedding(REGISTRY_KEYS.BATCH_KEY).embedding_dim
        elif self.batch_representation != "one-hot":
            raise ValueError("`batch_representation` must be one of 'one-hot', 'embedding'.")

        use_batch_norm_encoder = use_batch_norm == "encoder" or use_batch_norm == "both"
        use_batch_norm_decoder = use_batch_norm == "decoder" or use_batch_norm == "both"
        use_layer_norm_encoder = use_layer_norm == "encoder" or use_layer_norm == "both"
        use_layer_norm_decoder = use_layer_norm == "decoder" or use_layer_norm == "both"

        n_input_encoder = n_input + n_continuous_cov * encode_covariates
        if self.batch_representation == "embedding":
            n_input_encoder += batch_dim * encode_covariates
            cat_list = list([] if n_cats_per_cov is None else n_cats_per_cov)
        else:
            cat_list = [n_batch] + list([] if n_cats_per_cov is None else n_cats_per_cov)

        encoder_cat_list = cat_list if encode_covariates else None
        _extra_encoder_kwargs = extra_encoder_kwargs or {}
        self.z_encoder = Encoder(
            n_input_encoder,
            n_latent,
            n_cat_list=encoder_cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            distribution=latent_distribution,
            inject_covariates=deeply_inject_covariates,
            use_batch_norm=use_batch_norm_encoder,
            use_layer_norm=use_layer_norm_encoder,
            var_activation=var_activation,
            return_dist=True,
            **_extra_encoder_kwargs,
        )
        # l encoder goes from n_input-dimensional data to 1-d library size
        self.l_encoder = Encoder(
            n_input_encoder,
            1,
            n_layers=1,
            n_cat_list=encoder_cat_list,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            inject_covariates=deeply_inject_covariates,
            use_batch_norm=use_batch_norm_encoder,
            use_layer_norm=use_layer_norm_encoder,
            var_activation=var_activation,
            return_dist=True,
            **_extra_encoder_kwargs,
        )
        n_input_decoder = n_latent + n_continuous_cov
        if self.batch_representation == "embedding":
            n_input_decoder += batch_dim

        _extra_decoder_kwargs = extra_decoder_kwargs or {}
        self.decoder = DecoderSCVI(
            n_input_decoder,
            n_input,
            n_cat_list=cat_list,
            n_layers=n_layers,
            n_hidden=n_hidden,
            inject_covariates=deeply_inject_covariates,
            use_batch_norm=use_batch_norm_decoder,
            use_layer_norm=use_layer_norm_decoder,
            scale_activation="softplus" if use_size_factor_key else "softmax",
            **_extra_decoder_kwargs,
        )

    def _get_inference_input(
        self,
        tensors: dict[str, torch.Tensor | None],
        full_forward_pass: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        """Get input tensors for the inference process."""
        if full_forward_pass or self.minified_data_type is None:
            loader = "full_data"
        elif self.minified_data_type in [
            ADATA_MINIFY_TYPE.LATENT_POSTERIOR,
            ADATA_MINIFY_TYPE.LATENT_POSTERIOR_WITH_COUNTS,
        ]:
            loader = "minified_data"
        else:
            raise NotImplementedError(f"Unknown minified-data type: {self.minified_data_type}")

        if loader == "full_data":
            return {
                MODULE_KEYS.X_KEY: tensors[REGISTRY_KEYS.X_KEY],
                MODULE_KEYS.BATCH_INDEX_KEY: tensors[REGISTRY_KEYS.BATCH_KEY],
                MODULE_KEYS.CONT_COVS_KEY: tensors.get(REGISTRY_KEYS.CONT_COVS_KEY, None),
                MODULE_KEYS.CAT_COVS_KEY: tensors.get(REGISTRY_KEYS.CAT_COVS_KEY, None),
            }
        else:
            return {
                MODULE_KEYS.QZM_KEY: tensors[REGISTRY_KEYS.LATENT_QZM_KEY],
                MODULE_KEYS.QZV_KEY: tensors[REGISTRY_KEYS.LATENT_QZV_KEY],
                REGISTRY_KEYS.OBSERVED_LIB_SIZE: tensors[REGISTRY_KEYS.OBSERVED_LIB_SIZE],
            }

    def _get_generative_input(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | Distribution | None],
    ) -> dict[str, torch.Tensor | None]:
        """Get input tensors for the generative process."""
        size_factor = tensors.get(REGISTRY_KEYS.SIZE_FACTOR_KEY, None)
        if size_factor is not None:
            size_factor = torch.log(size_factor)

        return {
            MODULE_KEYS.Z_KEY: inference_outputs[MODULE_KEYS.Z_KEY],
            MODULE_KEYS.LIBRARY_KEY: inference_outputs[MODULE_KEYS.LIBRARY_KEY],
            MODULE_KEYS.BATCH_INDEX_KEY: tensors[REGISTRY_KEYS.BATCH_KEY],
            MODULE_KEYS.Y_KEY: tensors[REGISTRY_KEYS.LABELS_KEY],
            MODULE_KEYS.CONT_COVS_KEY: tensors.get(REGISTRY_KEYS.CONT_COVS_KEY, None),
            MODULE_KEYS.CAT_COVS_KEY: tensors.get(REGISTRY_KEYS.CAT_COVS_KEY, None),
            MODULE_KEYS.SIZE_FACTOR_KEY: size_factor,
        }

    def _compute_local_library_params(
        self,
        batch_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes local library parameters.

        Compute two tensors of shape (batch_index.shape[0], 1) where each
        element corresponds to the mean and variances, respectively, of the
        log library sizes in the batch the cell corresponds to.
        """
        from torch.nn.functional import linear

        n_batch = self.library_log_means.shape[1]
        local_library_log_means = linear(one_hot(batch_index.squeeze(-1), n_batch).float(), self.library_log_means)

        local_library_log_vars = linear(one_hot(batch_index.squeeze(-1), n_batch).float(), self.library_log_vars)

        return local_library_log_means, local_library_log_vars

    @auto_move_data
    def _regular_inference(
        self,
        x: torch.Tensor,
        batch_index: torch.Tensor,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        n_samples: int = 1,
    ) -> dict[str, torch.Tensor | Distribution | None]:
        """Run the regular inference process."""
        x_ = x
        if self.use_observed_lib_size:
            library = torch.log(x.sum(1)).unsqueeze(1)
        if self.log_variational:
            x_ = torch.log1p(x_)

        if cont_covs is not None and self.encode_covariates:
            encoder_input = torch.cat((x_, cont_covs), dim=-1)
        else:
            encoder_input = x_
        if cat_covs is not None and self.encode_covariates:
            categorical_input = torch.split(cat_covs, 1, dim=1)
        else:
            categorical_input = ()

        if self.batch_representation == "embedding" and self.encode_covariates:
            batch_rep = self.compute_embedding(REGISTRY_KEYS.BATCH_KEY, batch_index)
            encoder_input = torch.cat([encoder_input, batch_rep], dim=-1)
            qz, z = self.z_encoder(encoder_input, *categorical_input)
        else:
            qz, z = self.z_encoder(encoder_input, batch_index, *categorical_input)

        ql = None
        if not self.use_observed_lib_size:
            if self.batch_representation == "embedding":
                ql, library_encoded = self.l_encoder(encoder_input, *categorical_input)
            else:
                ql, library_encoded = self.l_encoder(encoder_input, batch_index, *categorical_input)
            library = library_encoded

        if n_samples > 1:
            untran_z = qz.sample((n_samples,))
            z = self.z_encoder.z_transformation(untran_z)
            if self.use_observed_lib_size:
                library = library.unsqueeze(0).expand((n_samples, library.size(0), library.size(1)))
            else:
                library = ql.sample((n_samples,))

        return {
            MODULE_KEYS.Z_KEY: z,
            MODULE_KEYS.QZ_KEY: qz,
            MODULE_KEYS.QL_KEY: ql,
            MODULE_KEYS.LIBRARY_KEY: library,
        }

    @auto_move_data
    def _cached_inference(
        self,
        qzm: torch.Tensor,
        qzv: torch.Tensor,
        observed_lib_size: torch.Tensor,
        n_samples: int = 1,
    ) -> dict[str, torch.Tensor | None]:
        """Run the cached inference process."""
        from torch.distributions import Normal

        qz = Normal(qzm, qzv.sqrt())
        # use dist.sample() rather than rsample because we aren't optimizing the z here
        untran_z = qz.sample() if n_samples == 1 else qz.sample((n_samples,))
        z = self.z_encoder.z_transformation(untran_z)
        library = torch.log(observed_lib_size)
        if n_samples > 1:
            library = library.unsqueeze(0).expand((n_samples, library.size(0), library.size(1)))

        return {
            MODULE_KEYS.Z_KEY: z,
            MODULE_KEYS.QZ_KEY: qz,
            MODULE_KEYS.QL_KEY: None,
            MODULE_KEYS.LIBRARY_KEY: library,
        }

    @auto_move_data
    def generative(
        self,
        z: torch.Tensor,
        library: torch.Tensor,
        batch_index: torch.Tensor,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        size_factor: torch.Tensor | None = None,
        y: torch.Tensor | None = None,
        transform_batch: torch.Tensor | None = None,
    ) -> dict[str, Distribution | None]:
        """Run the generative process."""
        from torch.nn.functional import linear

        from scvi.distributions import (
            NegativeBinomial,
            Normal,
            Poisson,
            ZeroInflatedNegativeBinomial,
        )

        # TODO: refactor forward function to not rely on y
        # Likelihood distribution
        if cont_covs is None:
            decoder_input = z
        elif z.dim() != cont_covs.dim():
            decoder_input = torch.cat([z, cont_covs.unsqueeze(0).expand(z.size(0), -1, -1)], dim=-1)
        else:
            decoder_input = torch.cat([z, cont_covs], dim=-1)

        if cat_covs is not None:
            categorical_input = torch.split(cat_covs, 1, dim=1)
        else:
            categorical_input = ()

        if transform_batch is not None:
            batch_index = torch.ones_like(batch_index) * transform_batch

        if not self.use_size_factor_key:
            size_factor = library

        if self.batch_representation == "embedding":
            batch_rep = self.compute_embedding(REGISTRY_KEYS.BATCH_KEY, batch_index)
            decoder_input = torch.cat([decoder_input, batch_rep], dim=-1)
            px_scale, px_r, px_rate, px_dropout = self.decoder(
                self.dispersion,
                decoder_input,
                size_factor,
                *categorical_input,
                y,
            )
        else:
            px_scale, px_r, px_rate, px_dropout = self.decoder(
                self.dispersion,
                decoder_input,
                size_factor,
                batch_index,
                *categorical_input,
                y,
            )

        if self.dispersion == "gene-label":
            px_r = linear(
                one_hot(y.squeeze(-1), self.n_labels).float(), self.px_r
            )  # px_r gets transposed - last dimension is nb genes
        elif self.dispersion == "gene-batch":
            px_r = linear(one_hot(batch_index.squeeze(-1), self.n_batch).float(), self.px_r)
        elif self.dispersion == "gene":
            px_r = self.px_r

        px_r = torch.exp(px_r)

        if self.gene_likelihood == "zinb":
            px = ZeroInflatedNegativeBinomial(
                mu=px_rate,
                theta=px_r,
                zi_logits=px_dropout,
                scale=px_scale,
            )
        elif self.gene_likelihood == "nb":
            px = NegativeBinomial(mu=px_rate, theta=px_r, scale=px_scale)
        elif self.gene_likelihood == "poisson":
            px = Poisson(rate=px_rate, scale=px_scale)
        elif self.gene_likelihood == "normal":
            px = Normal(px_rate, px_r, normal_mu=px_scale)

        # Priors
        if self.use_observed_lib_size:
            pl = None
        else:
            (
                local_library_log_means,
                local_library_log_vars,
            ) = self._compute_local_library_params(batch_index)
            pl = Normal(local_library_log_means, local_library_log_vars.sqrt() + 1e-3)
        pz = Normal(torch.zeros_like(z), torch.ones_like(z))

        return {
            MODULE_KEYS.PX_KEY: px,
            MODULE_KEYS.PL_KEY: pl,
            MODULE_KEYS.PZ_KEY: pz,
        }

    @unsupported_if_adata_minified
    def loss(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | Distribution | None],
        generative_outputs: dict[str, Distribution | None],
        kl_weight: torch.tensor | float = 1.0,
    ) -> LossOutput:
        """Compute the loss."""
        from torch.distributions import kl_divergence

        x = tensors[REGISTRY_KEYS.X_KEY]
        kl_divergence_z = kl_divergence(
            inference_outputs[MODULE_KEYS.QZ_KEY], generative_outputs[MODULE_KEYS.PZ_KEY]
        ).sum(dim=-1)
        if not self.use_observed_lib_size:
            kl_divergence_l = kl_divergence(
                inference_outputs[MODULE_KEYS.QL_KEY], generative_outputs[MODULE_KEYS.PL_KEY]
            ).sum(dim=1)
        else:
            kl_divergence_l = torch.zeros_like(kl_divergence_z)

        reconst_loss = -generative_outputs[MODULE_KEYS.PX_KEY].log_prob(x).sum(-1)

        kl_local_for_warmup = kl_divergence_z
        kl_local_no_warmup = kl_divergence_l

        weighted_kl_local = kl_weight * kl_local_for_warmup + kl_local_no_warmup

        loss = torch.mean(reconst_loss + weighted_kl_local)

        return LossOutput(
            loss=loss,
            reconstruction_loss=reconst_loss,
            kl_local={
                MODULE_KEYS.KL_L_KEY: kl_divergence_l,
                MODULE_KEYS.KL_Z_KEY: kl_divergence_z,
            },
            extra_metrics={
                "z": inference_outputs["z"],
                "batch": tensors[REGISTRY_KEYS.BATCH_KEY],
                "labels": tensors[REGISTRY_KEYS.LABELS_KEY],
            },
        )

    @torch.inference_mode()
    def sample(
        self,
        tensors: dict[str, torch.Tensor],
        n_samples: int = 1,
        max_poisson_rate: float = 1e8,
    ) -> torch.Tensor:
        r"""Generate predictive samples from the posterior predictive distribution.

        The posterior predictive distribution is denoted as :math:`p(\hat{x} \mid x)`, where
        :math:`x` is the input data and :math:`\hat{x}` is the sampled data.

        We sample from this distribution by first sampling ``n_samples`` times from the posterior
        distribution :math:`q(z \mid x)` for a given observation, and then sampling from the
        likelihood :math:`p(\hat{x} \mid z)` for each of these.

        Parameters
        ----------
        tensors
            Dictionary of tensors passed into :meth:`~scvi.module.VAE.forward`.
        n_samples
            Number of Monte Carlo samples to draw from the distribution for each observation.
        max_poisson_rate
            The maximum value to which to clip the ``rate`` parameter of
            :class:`~scvi.distributions.Poisson`. Avoids numerical sampling issues when the
            parameter is very large due to the variance of the distribution.

        Returns
        -------
        Tensor on CPU with shape ``(n_obs, n_vars)`` if ``n_samples == 1``, else
        ``(n_obs, n_vars,)``.
        """
        from scvi.distributions import Poisson

        inference_kwargs = {"n_samples": n_samples}
        _, generative_outputs = self.forward(tensors, inference_kwargs=inference_kwargs, compute_loss=False)

        dist = generative_outputs[MODULE_KEYS.PX_KEY]
        if self.gene_likelihood == "poisson":
            # TODO: NEED TORCH MPS FIX for 'aten::poisson'
            dist = (
                Poisson(torch.clamp(dist.rate.to("cpu"), max=max_poisson_rate))
                if self.device.type == "mps"
                else Poisson(torch.clamp(dist.rate, max=max_poisson_rate))
            )

        # (n_obs, n_vars) if n_samples == 1, else (n_samples, n_obs, n_vars)
        samples = dist.sample()
        # (n_samples, n_obs, n_vars) -> (n_obs, n_vars, n_samples)
        samples = torch.permute(samples, (1, 2, 0)) if n_samples > 1 else samples

        return samples.cpu()

    @torch.inference_mode()
    @auto_move_data
    def marginal_ll(
        self,
        tensors: dict[str, torch.Tensor],
        n_mc_samples: int,
        return_mean: bool = False,
        n_mc_samples_per_pass: int = 1,
    ):
        """Compute the marginal log-likelihood of the data under the model.

        Parameters
        ----------
        tensors
            Dictionary of tensors passed into :meth:`~scvi.module.VAE.forward`.
        n_mc_samples
            Number of Monte Carlo samples to use for the estimation of the marginal log-likelihood.
        return_mean
            Whether to return the mean of marginal likelihoods over cells.
        n_mc_samples_per_pass
            Number of Monte Carlo samples to use per pass. This is useful to avoid memory issues.
        """
        from torch import logsumexp
        from torch.distributions import Normal

        batch_index = tensors[REGISTRY_KEYS.BATCH_KEY]

        to_sum = []
        if n_mc_samples_per_pass > n_mc_samples:
            warnings.warn(
                "Number of chunks is larger than the total number of samples, setting it to the " "number of samples",
                RuntimeWarning,
                stacklevel=settings.warnings_stacklevel,
            )
            n_mc_samples_per_pass = n_mc_samples
        n_passes = int(np.ceil(n_mc_samples / n_mc_samples_per_pass))
        for _ in range(n_passes):
            # Distribution parameters and sampled variables
            inference_outputs, _, losses = self.forward(
                tensors,
                inference_kwargs={"n_samples": n_mc_samples_per_pass},
                get_inference_input_kwargs={"full_forward_pass": True},
            )
            qz = inference_outputs[MODULE_KEYS.QZ_KEY]
            ql = inference_outputs[MODULE_KEYS.QL_KEY]
            z = inference_outputs[MODULE_KEYS.Z_KEY]
            library = inference_outputs[MODULE_KEYS.LIBRARY_KEY]

            # Reconstruction Loss
            reconst_loss = losses.dict_sum(losses.reconstruction_loss)

            # Log-probabilities
            p_z = Normal(torch.zeros_like(qz.loc), torch.ones_like(qz.scale)).log_prob(z).sum(dim=-1)
            p_x_zl = -reconst_loss
            q_z_x = qz.log_prob(z).sum(dim=-1)
            log_prob_sum = p_z + p_x_zl - q_z_x

            if not self.use_observed_lib_size:
                (
                    local_library_log_means,
                    local_library_log_vars,
                ) = self._compute_local_library_params(batch_index)

                p_l = Normal(local_library_log_means, local_library_log_vars.sqrt()).log_prob(library).sum(dim=-1)
                q_l_x = ql.log_prob(library).sum(dim=-1)

                log_prob_sum += p_l - q_l_x
            if n_mc_samples_per_pass == 1:
                log_prob_sum = log_prob_sum.unsqueeze(0)

            to_sum.append(log_prob_sum)
        to_sum = torch.cat(to_sum, dim=0)
        batch_log_lkl = logsumexp(to_sum, dim=0) - np.log(n_mc_samples)
        if return_mean:
            batch_log_lkl = torch.mean(batch_log_lkl).item()
        else:
            batch_log_lkl = batch_log_lkl.cpu()
        return batch_log_lkl


class LDVAE(VAE):
    """Linear-decoded Variational auto-encoder model.

    Implementation of :cite:p:`Svensson20`.

    This model uses a linear decoder, directly mapping the latent representation
    to gene expression levels. It still uses a deep neural network to encode
    the latent representation.

    Compared to standard VAE, this model is less powerful, but can be used to
    inspect which genes contribute to variation in the dataset. It may also be used
    for all scVI tasks, like differential expression, batch correction, imputation, etc.
    However, batch correction may be less powerful as it assumes a linear model.

    We also add functionality to perform neural NMF, when weights_positive is set to ``True``.

    Parameters
    ----------
    n_input
        Number of input genes
    n_batch
        Number of batches
    n_labels
        Number of labels
    n_hidden
        Number of nodes per hidden layer (for encoder)
    n_latent
        Dimensionality of the latent space
    n_layers_encoder
        Number of hidden layers used for encoder NNs
    dropout_rate
        Dropout rate for neural networks
    dispersion
        One of the following

        * ``'gene'`` - dispersion parameter of NB is constant per gene across cells
        * ``'gene-batch'`` - dispersion can differ between different batches
        * ``'gene-label'`` - dispersion can differ between different labels
        * ``'gene-cell'`` - dispersion can differ for every gene in every cell
    log_variational
        Log(data+1) prior to encoding for numerical stability. Not normalization.
    gene_likelihood
        One of

        * ``'nb'`` - Negative binomial distribution
        * ``'zinb'`` - Zero-inflated negative binomial distribution
        * ``'poisson'`` - Poisson distribution
    use_batch_norm
        Bool whether to use batch norm in decoder
    bias
        Bool whether to have bias term in linear decoder
    latent_distribution
        One of

        * ``'normal'`` - Isotropic normal
        * ``'ln'`` - Logistic normal with normal params N(0, 1)
    use_observed_lib_size
        Use observed library size for RNA as scaling factor in mean of conditional distribution.
    weights_positive
        If ``True``, weights in the linear decoder are constrained to be positive.
    decorrelation_loss_weight
        Weight for the decorrelation loss, which encourages ldvae loadings to be decorrelated. Default is 120.
    min_cor
        Minimum correlation for the decorrelation loss. If set to a positive value, the decorrelation loss
        will only be applied if the correlation between loadings is above this value. This can help
        avoid over-penalizing loadings that are already well-separated.


    **kwargs
    """

    def __init__(
        self,
        n_input: int,
        n_batch: int = 0,
        n_labels: int = 0,
        n_hidden: int = 128,
        n_latent: int = 10,
        n_layers_encoder: int = 1,
        dropout_rate: float = 0.1,
        dispersion: str = "gene",
        log_variational: bool = True,
        gene_likelihood: str = "nb",
        use_batch_norm: bool = True,
        bias: bool = False,
        latent_distribution: str = "normal",
        use_observed_lib_size: bool = True,
        weights_positive: bool = False,
        softmax_z: bool = False,
        decorrelation_loss_weight=120,
        min_cor=0,
        decor_center: bool = False,
        **kwargs,
    ):
        from scvi.nn import Encoder, LinearDecoderSCVI

        
        super().__init__(
            n_input=n_input,
            n_batch=n_batch,
            n_labels=n_labels,
            n_hidden=n_hidden,
            n_latent=n_latent,
            n_layers=n_layers_encoder,
            dropout_rate=dropout_rate,
            dispersion=dispersion,
            log_variational=log_variational,
            gene_likelihood=gene_likelihood,
            latent_distribution=latent_distribution,
            use_observed_lib_size=use_observed_lib_size,
            **kwargs,
        )
        self.use_batch_norm = use_batch_norm
        self.softmax_z=softmax_z
        self.z_encoder = Encoder(
            n_input,
            n_latent,
            n_layers=n_layers_encoder,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            distribution=latent_distribution,
            use_batch_norm=True,
            use_layer_norm=False,
            return_dist=True,
        )
        self.l_encoder = Encoder(
            n_input,
            1,
            n_layers=1,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=True,
            use_layer_norm=False,
            return_dist=True,
        )
        self.decoder = LinearDecoderSCVI(
            n_latent,
            n_input,
            n_cat_list=[n_batch],
            use_batch_norm=use_batch_norm,
            use_layer_norm=False,
            bias=bias,
            weights_positive=weights_positive,
        )
        self.weights_positive = weights_positive
        self.decorrelation_loss_weight = decorrelation_loss_weight
        self.min_cor = min_cor
        self.decor_center = decor_center
        
        
    def generative(self, z, *args, **kwargs):
        """
        Override the generative step to apply the Simplex constraint.
        """
        # If we are in NMF mode, apply Softmax to z.
        # This ensures sum(z) = 1 for every cell.
        # Result: z represents PROPORTIONS, not magnitude.
        
        if self.softmax_z:
             z = torch.nn.functional.softmax(z, dim=-1)
        
        return super().generative(z, *args, **kwargs)

    @torch.inference_mode()
    def get_loadings(self) -> np.ndarray:
        """Extract per-gene weights in the linear decoder."""
        # This is BW, where B is diag(b) batch norm, W is weight matrix
        if self.use_batch_norm is True:
            w = self._positive_loadings()
            bn = self.decoder.factor_regressor.fc_layers[0][1]
            sigma = torch.sqrt(bn.running_var + bn.eps)
            gamma = bn.weight
            b = gamma / sigma
            b_identity = torch.diag(b)
            loadings = torch.matmul(b_identity, w)
        else:
            loadings = self._positive_loadings()

        loadings = loadings.detach().cpu().numpy()
        if self.n_batch > 1 and not self.weights_positive:
            loadings = loadings[:, : -self.n_batch]

        return loadings

    # def row_distribution_kl(self, W, eps=1e-8):
    #     row_sums = W.sum(dim=1)
    #     p = row_sums / row_sums.sum().clamp(min=eps)
    #     log_p = torch.log(p + eps)
    #     entropy = -torch.sum(p * log_p)
    #     k = W.shape[0]
    #     kl = math.log(k) - entropy
    #     return kl

    # def row_min_max_ratio(self, W, eps=1e-8):
    #     row_sums = W.sum(dim=1)
    #     min_row_sum = row_sums.min().clamp(min=eps)
    #     max_row_sum = row_sums.max().clamp(min=eps)
    #     ratio = max_row_sum / min_row_sum - 1
    #     return ratio

    def row_min_max_ratio(self, W, threshold=0.5, scale=20.0, eps=1e-6):
        # Sigmoid approximates the step function
        W_threshold = torch.quantile(W, threshold)  # .detach()
        support_prob = torch.sigmoid(scale * (W - W_threshold))  # shape: [n_rows, n_cols]
        support_soft_counts = support_prob.sum(dim=1)  # [n_rows]

        min_support = support_soft_counts.min().clamp(min=eps)
        max_support = support_soft_counts.max().clamp(min=eps)

        return (max_support / min_support) - 1

    def _positive_loadings(self):
        """Raw non-negative loadings [G, K] (before BN scaling). Handles the structural decoder
        (``SemanticPositiveLinear``, which has no ``.weight``)."""
        layer = self.decoder.factor_regressor.fc_layers[0][0]
        x = layer.X_layer if self.weights_positive else layer
        if hasattr(x, "effective_weight"):
            return x.effective_weight()
        return torch.nn.functional.softplus(x.weight) if self.weights_positive else x.weight

    @torch.inference_mode()
    def loadings_for_genes(self, semantic_map_new) -> np.ndarray:
        """Zero-shot loadings [G_new, K] for genes absent from the training gene set.

        Only the structural decoder can do this: ``W = softplus(s_k cos(S, alpha_k) - b_k)`` is a
        function of the frozen gene embedding, so a gene that was never seen still has a row. The
        threshold ``b_k`` is held at its training-gene value (see ``SemanticPositiveLinear.b_eff``).
        """
        mode = getattr(self, "decoder_mode", "penalty")
        if mode == "additive":
            return self.decoder.betas_for(semantic_map_new).detach().cpu().numpy()
        if mode != "structural":
            raise ValueError(
                "loadings_for_genes() requires decoder_mode='structural' or 'additive'; a free-W "
                "decoder has no row for an unseen gene."
            )
        if self.use_batch_norm is True:
            raise ValueError(
                "loadings_for_genes() requires use_batch_norm=False: the decoder BatchNorm is over "
                "the gene axis, so unseen genes have no running statistics."
            )
        layer = self.decoder.factor_regressor.fc_layers[0][0].X_layer
        return layer.weights_for(semantic_map_new).detach().cpu().numpy()

    @torch.inference_mode()
    def get_factor_usage(self, z):
        """Gauge-invariant per-factor amplitude and effective number of factors.

        ``px_scale = softmax_genes(W z + offset)``, so adding a constant to a column of ``W`` has no
        effect on the likelihood, and rescaling column ``k`` by ``c`` while scaling ``z_k`` by ``1/c``
        has none either. The identifiable amplitude of factor ``k`` is therefore

            u_k = std_cells(z_k) * std_genes(W[:, k])

        Using an L1/L2 column norm instead would count the softmax **null direction**: a near-constant
        column looks huge while contributing almost nothing, which is exactly the pathology of the
        structural decoder's "unknown gene" dump factor. Any usage-based metric or regularizer must use
        the spread, not the norm.

        Parameters
        ----------
        z
            Cells x K latent representation (posterior means).

        Returns
        -------
        dict with ``usage`` [K] (normalized to sum 1), ``amplitude`` [K] (unnormalized u_k),
        ``z_std`` [K], ``w_std`` [K], ``w_null_ratio`` [K] (``mean_genes/std_genes``, >1 means the
        column lives mostly in the softmax kernel), ``entropy``, ``eff_n_factors`` = ``exp(entropy)``.
        """
        z = torch.as_tensor(np.asarray(z), dtype=torch.float32) if not torch.is_tensor(z) else z.float()
        W = self._positive_loadings().detach().cpu()
        if W.shape[1] != z.shape[1]:
            raise ValueError(f"loadings have {W.shape[1]} factors but z has {z.shape[1]}")
        w_std, w_mean = W.std(0), W.mean(0)
        amp = z.std(0).cpu() * w_std
        p = amp / amp.sum().clamp(min=1e-12)
        entropy = -(p * (p + 1e-12).log()).sum()
        return {
            "usage": p.numpy(),
            "amplitude": amp.numpy(),
            "z_std": z.std(0).cpu().numpy(),
            "w_std": w_std.numpy(),
            "w_null_ratio": (w_mean / w_std.clamp(min=1e-12)).numpy(),
            "entropy": float(entropy),
            "eff_n_factors": float(entropy.exp()),
        }

    def decorrelation_loss(self, W):
        # factor-factor (dim=0 -> [K,K]) for the structural decoder; else gene-gene (dim=1 -> [G,G])
        dim = 0 if getattr(self, "_decor_factor_factor", False) else 1
        if dim == 0 and getattr(self, "decor_center", False):
            # every structural column carries a large positive softplus floor, so raw column cosines
            # are dominated by that shared floor and the term mostly pushes the floor down instead of
            # decorrelating anything. Centering makes it act on the identifiable part of the column.
            W = W - W.mean(dim=0, keepdim=True)
        W_normalized = torch.nn.functional.normalize(W, p=2, dim=dim)
        gram = W_normalized.T @ W_normalized if dim == 0 else W_normalized @ W_normalized.T
        off_diag = gram - torch.eye(gram.shape[0], device=W.device)
        cor_loss = (off_diag**2).mean()

        cor_loss = torch.clamp(cor_loss, min=self.min_cor)
        # row_sum_loss = torch.clamp(row_sum_loss, min=0.3)
        return cor_loss  # + row_sum_loss * 1e-2

    def loss(self, *args, kl_weight: float = 1.0, **kwargs):
        # `kl_weight` must be a named parameter: scvi's TrainingPlan only passes the KL-warmup weight
        # when "kl_weight" appears in `signature(module.loss)`, so a bare (*args, **kwargs) silently
        # trained every LDVAE / SemanticLDVAE at kl_weight=1 from epoch 0 (n_epochs_kl_warmup no-op).
        loss_output = super().loss(*args, kl_weight=kl_weight, **kwargs)
        if self.decorrelation_loss_weight != 0 and self.weights_positive:
            decor_loss = self.decorrelation_loss(self._positive_loadings())
            # NOTE: (off_diag**2).mean() is taken over K^2 entries for the structural decoder vs G^2
            # for the penalty one, so the same `decorrelation_loss_weight` means very different things
            # in the two modes (measured on haniffa_cd8: 0.9 vs 13.7 against an ELBO of ~460). Logged
            # so the asymmetry is visible in the training curves rather than inferred.
            loss_output.extra_metrics["decorrelation_loss"] = decor_loss
            object.__setattr__(loss_output, "loss", loss_output.loss + decor_loss * self.decorrelation_loss_weight)
        return loss_output

class SemanticLDVAE(LDVAE):
    """
    Multi-Mode Semantic LDVAE.
    Supports five types of semantic enforcement (``loss_mode``):
    1. 'centroid':  Penalizes genes far from the center of their assigned factor.
    2. 'geometric': Matches the gene-gene loading Gram to the embedding Gram (MSE).
    3. 'cka':       Proper linear CKA — centers BOTH Grams and compares scale-invariantly.
    4. 'laplacian': netNMF-sc graph-Laplacian prior Tr(W^T L W) over the kNN gene graph.
    5. 'jaccard':   Local kNN-neighborhood-overlap prior — matches each gene's top-k
                    neighbors in the double-centered loading Gram to its top-k neighbors
                    in the double-centered embedding Gram (differentiable soft-Jaccard or
                    contrastive relaxation; see ``jaccard_relax``).
    """
    def __init__(
        self,
        n_input: int,
        semantic_map: torch.Tensor,
        coherence_weight: float = 10.0,
        loss_mode: str = 'centroid', # centroid | geometric | cka | laplacian | jaccard
        n_gene_sample: int = 1024,
        use_importance_sampling: bool = True, # only for geometric mode
        use_huber_loss: bool = False,         # <--- NEW SWITCH
        huber_delta: float = 0.1,             # <--- NEW PARAMETER
        center_similarity: bool = False,      # I1: double-center target Gram (strip global anisotropy)
        neighbor_topk: int | None = None,     # I2: restrict loss to each gene's top-k neighbors
        target_eig_rank: int | None = None,   # I3: low-rank target (top-r eigen-approx; r ~ n_latent)
        mask_semantic_missing: bool = False,  # I4: drop zero-filled (zero-norm) genes from the loss
        jaccard_topk: int = 10,               # jaccard: neighbors per gene (k)
        jaccard_temp: float = 0.1,            # jaccard: sigmoid/logit temperature (T)
        jaccard_relax: str = 'soft',          # jaccard: soft | contrastive | softsort_jml | lovasz | hard
        decoder_mode: str = 'penalty',        # 'penalty' (all loss_mode terms) | 'structural' (embedding-parameterized W)
        factor_temp: float = 1.0,             # structural: tau in softplus(S @ alpha.T / tau - b); 'raw' scale_mode only
        alpha_init: str = 'kmeans',           # structural: 'kmeans' | 'kmeans_expr' | 'random' factor-embedding init
        alpha_init_weights: torch.Tensor | None = None,  # structural: per-gene k-means weights for 'kmeans_expr'
        learn_alpha: bool = True,             # structural: whether alpha is trainable
        scale_mode: str = 'raw',              # structural: 'raw' (||alpha|| free) | 'decoupled' (bounded s_k)
        logit_scale_init: float = 15.0,       # structural: initial s_k in decoupled mode
        logit_scale_min: float = 5.0,
        logit_scale_max: float = 30.0,
        learn_scale: bool = True,
        b_mode: str = 'free',                 # structural: 'free' | 'quantile' (breadth as an explicit knob)
        b_quantile: float = 0.98,
        b_slack: float = 0.0,
        b_detach: bool = True,                # structural: detach the quantile threshold (see below)
        proj_dim: int | None = None,          # structural: learned [D, proj_dim] map applied to S
        missing_residual: bool = False,       # structural: free bounded logits for vocab-missing genes
        missing_residual_max: float = 3.0,
        usage_balance_weight: float = 0.0,    # structural: anti-collapse term on gauge-invariant usage
        usage_balance_mode: str = 'entropy',  # 'entropy' | 'switch'
        gate_mode: str | None = None,         # structural: None | 'gene' | 'gene_factor' L0 gates on W
        gate_l0_weight: float = 5.0,          # structural: weight on the expected open-gate fraction
        gate_init: float = 3.0,               # structural: initial gate logit (open)
        activity: str | None = None,          # 'signed' (z) | 'softplus' (h = softplus(z) >= 0)
        background_init: torch.Tensor | None = None,  # additive: initial background logits [G]
        logit_norm: str | None = None,        # additive: None | 'std' (per-factor cosine standardisation)
        min_eff_genes: float = 0.0,           # additive: width floor m on each program's effective genes
        width_weight: float = 0.0,            # additive: weight on mean_k relu(log m - log eff_k)^2
        alpha_init_centers: torch.Tensor | None = None,  # alpha_init='nmf': [K, D] initial directions
        residual: bool = False,               # structural/additive: free per-gene x factor logit residual
        residual_weight: float = 0.0,         # weight on mean|residual| (0 = unpenalized, i.e. free programs)
        **kwargs,
    ):
        if "weights_positive" not in kwargs:
            kwargs["weights_positive"] = True
            
        super().__init__(n_input=n_input, **kwargs)

        # `semantic_map` round-trips through `init_params_`, and `BaseModelClass.load` reads that
        # pickle with `map_location=<accelerator device>` — so on reload it arrives on cuda while
        # everything derived from `adata` (e.g. `alpha_init_weights`) is on cpu, and the mixed-device
        # indexing below raised. Buffers are moved to the accelerator later anyway, so pin the whole
        # init to cpu: same result, and load no longer fails into a silent retrain.
        semantic_map = semantic_map.detach().cpu()
        self.register_buffer("semantic_map", semantic_map)
        self.coherence_weight = coherence_weight
        self.loss_mode = loss_mode
        if loss_mode not in ('centroid', 'geometric', 'cka', 'laplacian', 'jaccard'):
            raise ValueError(
                f"loss_mode must be one of centroid/geometric/cka/laplacian/jaccard, got {loss_mode!r}"
            )
        self.n_gene_sample = n_gene_sample
        self.use_importance_sampling = use_importance_sampling
        self.use_huber_loss = use_huber_loss
        self.huber_delta = huber_delta
        self.center_similarity = center_similarity
        self.neighbor_topk = neighbor_topk
        self.target_eig_rank = target_eig_rank
        self.mask_semantic_missing = mask_semantic_missing
        self.jaccard_topk = jaccard_topk
        self.jaccard_temp = jaccard_temp
        if jaccard_relax not in ('soft', 'contrastive', 'softsort_jml', 'lovasz', 'hard'):
            raise ValueError(
                f"jaccard_relax must be one of soft/contrastive/softsort_jml/lovasz/hard, "
                f"got {jaccard_relax!r}"
            )
        self.jaccard_relax = jaccard_relax

        # This buffer is updated by the SemanticWarmupCallback
        self.register_buffer("semantic_loss_scale", torch.tensor(1.0))

        gene_norms = torch.norm(semantic_map, p=2, dim=1)
        valid = gene_norms > 0
        self.register_buffer("valid_gene_mask", valid, persistent=False)
        probs = gene_norms + 1e-6
        if mask_semantic_missing:
            probs = torch.where(valid, probs, torch.zeros_like(probs))
        self.register_buffer("sampling_probs", probs / probs.sum())

        # --- Semantic-loss target precomputes (functions of the fixed semantic_map) ---
        # Centering is NOT baked in here: for cka / centered geometric it is applied to BOTH
        # Grams on the SAMPLED submatrix inside loss() (a slice of a full-G-centered matrix is
        # not the centered slice). sem_target carries only the low-rank (eig) target.
        self._use_target_precompute = target_eig_rank is not None
        _need_sim = (
            self._use_target_precompute
            or (neighbor_topk is not None)
            or (loss_mode == 'laplacian')
            or (loss_mode == 'jaccard')
        )
        if _need_sim:
            _S = torch.nn.functional.normalize(semantic_map, p=2, dim=1)
            _sim_full = _S @ _S.t()  # raw gene-gene cosine [G, G]
        if loss_mode == 'jaccard':
            # Directed per-row top-k neighbor mask from the DOUBLE-CENTERED embedding Gram
            # (strip the identity floor + dominant anisotropy before ranking). Fixed target.
            _cen = self._double_center(_sim_full)
            if mask_semantic_missing:  # keep zero-filled (missing) genes out of target sets
                _cen = _cen.masked_fill(~valid.view(1, -1), float("-inf"))
            k = min(int(jaccard_topk), max(_cen.shape[0] - 1, 1))
            _c = _cen.masked_fill(
                torch.eye(_cen.shape[0], dtype=torch.bool, device=_cen.device), float("-inf")
            )
            _nn = _c.topk(k, dim=1).indices
            _t = torch.zeros(_cen.shape, dtype=torch.bool, device=_cen.device)
            _t.scatter_(1, _nn, True)  # exactly k neighbors per row
            self.register_buffer("sem_jaccard_target", _t, persistent=False)
        if (neighbor_topk is not None) or (loss_mode == 'laplacian'):
            if neighbor_topk is None:
                raise ValueError("loss_mode='laplacian' requires neighbor_topk (kNN graph size).")
            k = min(int(neighbor_topk), max(_sim_full.shape[0] - 1, 1))
            _s = _sim_full.clone()
            _s.fill_diagonal_(float("-inf"))
            _nn = _s.topk(k, dim=1).indices
            _mask = torch.zeros_like(_sim_full, dtype=torch.bool)
            _mask.scatter_(1, _nn, True)
            _adj = _mask | _mask.t()  # symmetric kNN adjacency
            self.register_buffer("sem_neighbor_mask", _adj, persistent=False)
        if self._use_target_precompute:
            r = min(int(target_eig_rank), _sim_full.shape[0])
            evals, evecs = torch.linalg.eigh(_sim_full)  # ascending eigenvalues
            Vr = evecs[:, -r:]
            _t = (Vr * evals[-r:]) @ Vr.t()
            self.register_buffer("sem_target", _t, persistent=False)
        if loss_mode == 'laplacian':
            # Symmetric-normalized graph Laplacian L = I - D^-1/2 A D^-1/2 (dense [G, G];
            # ~O(G^2) memory, fine at G~2.5k — use a sparse graph if G >> 5k).
            _A = _adj.float()
            _d = _A.sum(dim=1)
            _dinv = torch.where(_d > 0, _d.rsqrt(), torch.zeros_like(_d))
            _L = torch.eye(_A.shape[0], device=_A.device) - _dinv.unsqueeze(1) * _A * _dinv.unsqueeze(0)
            self.register_buffer("sem_laplacian", _L, persistent=False)

        # --- Structural decoder: parameterize loadings as W = softplus(S @ alpha.T / tau - b) ---
        # --- Additive decoder: rate = beta_0 + sum_k h_k beta_k, beta_k = softmax_g(s_k cos) ---
        self.decoder_mode = decoder_mode
        self._decor_factor_factor = decoder_mode in ('structural', 'additive')
        self.usage_balance_weight = usage_balance_weight
        self.usage_balance_mode = usage_balance_mode
        self.gate_mode = gate_mode
        self.gate_l0_weight = gate_l0_weight
        self.min_eff_genes = float(min_eff_genes)
        self.width_weight = float(width_weight)
        self.residual = bool(residual)
        self.residual_weight = float(residual_weight)
        if residual and decoder_mode not in ('structural', 'additive'):
            raise ValueError("residual requires decoder_mode='structural' or 'additive'")
        if decoder_mode != 'additive' and (logit_norm is not None or width_weight):
            raise ValueError("logit_norm / width_weight require decoder_mode='additive'")
        if width_weight and min_eff_genes <= 1:
            raise ValueError("width_weight needs min_eff_genes > 1")
        if decoder_mode not in ('penalty', 'structural', 'additive'):
            raise ValueError(
                f"decoder_mode must be 'penalty', 'structural' or 'additive', got {decoder_mode!r}"
            )
        if usage_balance_mode not in ('entropy', 'switch'):
            raise ValueError(f"usage_balance_mode must be 'entropy' or 'switch', got {usage_balance_mode!r}")
        if gate_mode is not None and decoder_mode != 'structural':
            raise ValueError("gate_mode requires decoder_mode='structural'")
        # the additive decoder mixes programs in rate space, which needs non-negative activities
        activity = activity or ('softplus' if decoder_mode == 'additive' else 'signed')
        if activity not in ('signed', 'softplus'):
            raise ValueError(f"activity must be 'signed' or 'softplus', got {activity!r}")
        if decoder_mode == 'additive' and activity != 'softplus':
            raise ValueError("decoder_mode='additive' requires activity='softplus'")
        self.activity = activity
        if decoder_mode in ('structural', 'additive'):
            from sklearn.cluster import KMeans

            from scvi.nn._base_components import SemanticAdditiveDecoder, SemanticPositiveLinear

            # the semantic penalty is not used at all in these modes (the embedding is baked into
            # the decoder), so say so instead of letting these silently do nothing
            ignored = [
                name for name, value, default in (
                    ("loss_mode", loss_mode, 'centroid'),
                    ("coherence_weight", coherence_weight, 10.0),
                    ("n_gene_sample", n_gene_sample, 1024),
                    ("center_similarity", center_similarity, False),
                    ("neighbor_topk", neighbor_topk, None),
                    ("target_eig_rank", target_eig_rank, None),
                    ("mask_semantic_missing", mask_semantic_missing, False),
                ) if value != default
            ]
            if ignored:
                logger.warning(
                    f"decoder_mode={decoder_mode!r} ignores the semantic-penalty settings "
                    f"{ignored} (no gene-gene loss term exists in this mode)."
                )
            if scale_mode == 'decoupled' and factor_temp != 1.0:
                logger.warning(
                    f"factor_temp={factor_temp} is ignored when scale_mode='decoupled' — tau and "
                    "||alpha|| are the same knob, which is why the raw mode's sharpness ran away."
                )

            K = self.n_latent
            if alpha_init in ('kmeans', 'kmeans_expr'):
                S = torch.nn.functional.normalize(semantic_map.float(), p=2, dim=1)
                Sv = S[valid].cpu().numpy()
                w = None
                if alpha_init == 'kmeans_expr':
                    if alpha_init_weights is None:
                        raise ValueError("alpha_init='kmeans_expr' requires alpha_init_weights [G]")
                    w = alpha_init_weights.detach().cpu().float()
                    if w.numel() != semantic_map.shape[0]:
                        raise ValueError(
                            f"alpha_init_weights has {w.numel()} entries, expected {semantic_map.shape[0]}"
                        )
                    w = w[valid].clamp(min=1e-6).numpy()
                centers = KMeans(n_clusters=K, random_state=0, n_init=10).fit(
                    Sv, sample_weight=w
                ).cluster_centers_
                a0 = torch.nn.functional.normalize(
                    torch.as_tensor(centers, dtype=torch.float32), p=2, dim=1
                )
            elif alpha_init == 'nmf':
                if alpha_init_centers is None:
                    raise ValueError("alpha_init='nmf' requires alpha_init_centers [K, D]")
                a0 = torch.nn.functional.normalize(
                    torch.as_tensor(alpha_init_centers, dtype=torch.float32).cpu(), p=2, dim=1
                )
            elif alpha_init == 'random':
                a0 = None
            else:
                raise ValueError(
                    f"alpha_init must be 'kmeans', 'kmeans_expr', 'nmf' or 'random', got {alpha_init!r}"
                )
            if decoder_mode == 'additive':
                if self.use_batch_norm:
                    raise ValueError("decoder_mode='additive' requires use_batch_norm=False")
                self.decoder = SemanticAdditiveDecoder(
                    K, n_input, semantic_map, n_cat_list=[self.n_batch],
                    background_init=background_init, alpha_init=a0, logit_norm=logit_norm,
                    residual=residual,
                    scale_mode=scale_mode, logit_scale_init=logit_scale_init,
                    logit_scale_min=logit_scale_min, logit_scale_max=logit_scale_max,
                    learn_scale=learn_scale, proj_dim=proj_dim, tau=factor_temp,
                )
                topic_layer = self.decoder.topics
            else:
                dl = self.decoder.factor_regressor.fc_layers[0][0]
                dl.X_layer = SemanticPositiveLinear(
                    semantic_map, K, tau=factor_temp, alpha_init=a0,
                    scale_mode=scale_mode, logit_scale_init=logit_scale_init,
                    logit_scale_min=logit_scale_min, logit_scale_max=logit_scale_max,
                    learn_scale=learn_scale, b_mode=b_mode, b_quantile=b_quantile, b_slack=b_slack,
                    b_detach=b_detach, proj_dim=proj_dim,
                    missing_residual=missing_residual, missing_residual_max=missing_residual_max,
                    bias=kwargs.get("bias", False), gate_mode=gate_mode, gate_init=gate_init,
                    full_residual=residual,
                )
                topic_layer = dl.X_layer
            if not learn_alpha:
                topic_layer.alpha.requires_grad_(False)

    def load_state_dict(self, state_dict, strict: bool = True):
        """Tolerate the two intentional schema changes to the structural decoder.

        ``X_layer.S`` used to be a persistent buffer (~11 MB of a 38 MB checkpoint) and is now rebuilt
        from ``semantic_map``; and the new ``scale_mode``/``b_mode``/residual/bias parameters are absent
        from older checkpoints. Both are handled narrowly rather than with ``strict=False``, which would
        also hide genuine mismatches.
        """
        state_dict = dict(state_dict)
        own = self.state_dict()
        for key in [k for k in state_dict if k not in own and k.endswith("X_layer.S")]:
            state_dict.pop(key)
            logger.info(f"dropping legacy persistent buffer {key} (now rebuilt from semantic_map)")
        missing = [k for k in own if k not in state_dict]
        if missing:
            logger.info(f"keeping initialized values for parameters absent from the checkpoint: {missing}")
            for k in missing:
                state_dict[k] = own[k]
        return super().load_state_dict(state_dict, strict=strict)

    def generative(self, z, *args, **kwargs):
        # 'softplus' activities: the decoder sees h = softplus(z) >= 0, so a factor can only add its
        # program (log-linear: raise its genes; additive: add counts), never encode "below baseline".
        if getattr(self, "activity", "signed") == "softplus":
            z = torch.nn.functional.softplus(z)
        return super().generative(z, *args, **kwargs)

    def _positive_loadings(self):
        if getattr(self, "decoder_mode", "penalty") == "additive":
            return self.decoder.beta()
        return super()._positive_loadings()

    def _topic_layer(self):
        if self.decoder_mode == "additive":
            return self.decoder.topics
        return self.decoder.factor_regressor.fc_layers[0][0].X_layer

    @torch.inference_mode()
    def prior_loadings(self) -> np.ndarray:
        """Loadings as the embedding alone defines them: ungated W (structural) or β (additive).

        :meth:`loadings_for_genes` on the training genes must reproduce this exactly -- the check
        that the decoder really is a function of the semantic map.
        """
        if self.decoder_mode == "additive":
            return self.decoder.beta_prior().detach().cpu().numpy()
        if self.decoder_mode != "structural":
            raise ValueError("prior_loadings() needs decoder_mode='structural' or 'additive'")
        layer = self._topic_layer()
        w = layer.prior_weight() if layer.full_residual is not None else layer.ungated_weight()
        return w.detach().cpu().numpy()

    def residual_mass(self):
        """Share of each program's mass the residual moved off the embedding prior (total variation
        between column-normalized final and prior loadings), mean over factors; 0 without residual."""
        if self.decoder_mode == "additive":
            full, prior = self.decoder.beta(), self.decoder.beta_prior()
        else:
            layer = self._topic_layer()
            full, prior = layer.ungated_weight(), layer.prior_weight()
            full = full / full.sum(0, keepdim=True).clamp_min(1e-12)
            prior = prior / prior.sum(0, keepdim=True).clamp_min(1e-12)
        return 0.5 * (full - prior).abs().sum(0).mean()

    @torch.inference_mode()
    def logit_scale(self) -> np.ndarray:
        """Per-factor sharpness s_k in force (structural / additive)."""
        return self._topic_layer().logit_scale().detach().cpu().numpy()

    @torch.inference_mode()
    def gate_open_fraction(self) -> float | None:
        """Fraction of structural loadings whose gate is open (eval gate > 0), or None."""
        g = self._topic_layer().gates() if self.decoder_mode == "structural" else None
        return None if g is None else float((g > 0).float().mean())

    def get_effective_loadings(self):
        """
        Extracts the effective weights used for prediction.
        Math: W_effective = W_raw * (Gamma / Sigma)
        """
        w_raw = self._positive_loadings()

        if self.use_batch_norm:
            bn = self.decoder.factor_regressor.fc_layers[0][1]
            
            gamma = bn.weight
            sigma = torch.sqrt(bn.running_var + bn.eps)
            
            scale = (gamma / sigma).unsqueeze(1)
            w_effective = w_raw * scale
        else:
            w_effective = w_raw
            
        return w_effective

    @staticmethod
    def _double_center(M):
        """Double-center a square Gram: M - row_mean - col_mean + grand_mean."""
        return M - M.mean(dim=1, keepdim=True) - M.mean(dim=0, keepdim=True) + M.mean()

    @staticmethod
    def _lovasz_grad(t_sorted):
        """Lovász gradient of the Jaccard set-loss (Berman et al. 2018), per row.

        ``t_sorted``: [..., N] binary {0,1} targets sorted (last dim) by DECREASING error.
        Returns the per-position Lovász gradient (same shape) used as fixed coefficients on the
        sorted errors — depends only on the (fixed) targets, so it carries no autograd history.
        """
        gts = t_sorted.sum(dim=-1, keepdim=True)                 # #positives per row (= k)
        intersection = gts - t_sorted.cumsum(dim=-1)
        union = gts + (1.0 - t_sorted).cumsum(dim=-1)
        jaccard = 1.0 - intersection / union
        jaccard[..., 1:] = jaccard[..., 1:] - jaccard[..., :-1]  # discrete derivative
        return jaccard

    def _softsort_topk_membership(self, s, topk_vals, temp, chunk: int = 256):
        """SoftSort soft top-k membership (Prillo & Eisenschlos 2020).

        ``p_ij = sum_{r=1..k} softmax_j(-|s_(r),i - s_ij| / temp)``: sum of the top-k rows of the
        soft-sort matrix. Non-saturating — every candidate gets softmax mass (hence gradient), so
        distant target neighbors can be recruited. Chunked over rows to bound the [chunk, k, G]
        intermediate. ``s`` has -inf on the diagonal => softmax weight 0 there (self excluded).
        """
        parts = []
        for lo in range(0, s.shape[0], chunk):
            sb = s[lo:lo + chunk]                                # [b, G]
            tv = topk_vals[lo:lo + chunk]                        # [b, k]
            d = (tv.unsqueeze(2) - sb.unsqueeze(1)).abs()        # [b, k, G]
            p = torch.softmax(-d / temp, dim=2).sum(dim=1)       # sum k soft-sort rows -> [b, G]
            parts.append(p)
        return torch.cat(parts, dim=0)

    def _add_usage_balance(self, loss_output, *args, **kwargs):
        """Anti-collapse term on the *gauge-invariant* factor usage.

        ``u_k = std_cells(z_k) * std_genes(W_k)``. The gene-side term must be the spread, not an L1/L2
        column norm: under the ``softmax_genes`` link a near-constant column is pure null space, so an
        L1-based balance loss is satisfied by inflating that null space — it would optimize the
        pathology instead of curing it.

        Two forms, both minimized at uniform usage:
        ``'entropy'``  subtracts H(p) (max ln K), the marginal-entropy pattern also used by
                       SemanticSCVIVA's gate;
        ``'switch'``   the Switch-Transformer auxiliary load-balance loss K * sum_k f_k P_k (f = hard
                       argmax share, detached; P = mean soft share), == 1 at balance.

        Gated by ``semantic_loss_scale`` so ``SemanticWarmupCallback`` finally does something in
        structural mode: balancing from epoch 0 gives K equally-used *garbage* factors, so the factor
        directions must be allowed to form first.
        """
        inference_outputs = kwargs.get("inference_outputs")
        if inference_outputs is None and len(args) > 1:
            inference_outputs = args[1]
        qz = inference_outputs.get(MODULE_KEYS.QZ_KEY) if inference_outputs else None
        if qz is None:
            return loss_output
        z = qz.loc
        W = self._positive_loadings()
        amp = z.std(0) * W.std(0)                                   # [K], both terms gauge-invariant
        p = amp / amp.sum().clamp(min=1e-8)
        entropy = -(p * (p + 1e-8).log()).sum()
        if self.usage_balance_mode == 'entropy':
            term = -entropy                                          # maximize H(p)
        else:
            f = torch.nn.functional.one_hot(
                W.argmax(dim=1), num_classes=W.shape[1]
            ).float().mean(0).detach()
            term = W.shape[1] * (f * p).sum()
        weighted = self.semantic_loss_scale * self.usage_balance_weight * term
        loss_output.extra_metrics["usage_entropy"] = entropy
        loss_output.extra_metrics["effective_k"] = entropy.exp()
        loss_output.extra_metrics["max_usage_share"] = p.max()
        object.__setattr__(loss_output, "loss", loss_output.loss + weighted)
        return loss_output

    def loss(self, *args, kl_weight: float = 1.0, **kwargs):
        # named `kl_weight` for the same reason as LDVAE.loss (KL warmup is otherwise never applied)
        kwargs["kl_weight"] = kl_weight
        # Structural / additive decoders: the embedding is baked into the decoder, so no gene-gene
        # penalty term. Parent LDVAE.loss already adds ELBO + (factor-factor) decorrelation.
        if getattr(self, "decoder_mode", "penalty") in ("structural", "additive"):
            loss_output = super().loss(*args, **kwargs)
            if self.decoder_mode == "structural" and getattr(self, "usage_balance_weight", 0.0):
                loss_output = self._add_usage_balance(loss_output, *args, **kwargs)
            if getattr(self, "gate_mode", None) is not None and self.gate_l0_weight:
                # gated by semantic_loss_scale so SemanticWarmupCallback lets the factor directions
                # form before pruning starts: gating from epoch 0 prunes against random directions
                pen = self._topic_layer().l0_penalty()
                loss_output.extra_metrics["gate_open_frac"] = pen
                object.__setattr__(loss_output, "loss", loss_output.loss
                                   + self.semantic_loss_scale * self.gate_l0_weight * pen)
            if getattr(self, "residual", False):
                l1 = self._topic_layer().residual_l1() if self.decoder_mode == "structural" \
                    else self.decoder.residual_l1()
                loss_output.extra_metrics["residual_l1"] = l1
                loss_output.extra_metrics["residual_mass"] = self.residual_mass().detach()
                if self.residual_weight:
                    object.__setattr__(loss_output, "loss", loss_output.loss
                                       + self.semantic_loss_scale * self.residual_weight * l1)
            if self.decoder_mode == "additive" and getattr(self, "width_weight", 0.0):
                # width floor: a program that concentrates on 1-2 genes (an alpha aligned with one
                # gene's embedding) is penalized until it spans >= min_eff_genes genes
                eff = self.decoder.eff_genes()
                pen = torch.relu(math.log(self.min_eff_genes) - eff.log()).pow(2).mean()
                loss_output.extra_metrics["min_eff_genes"] = eff.min()
                loss_output.extra_metrics["width_pen"] = pen
                object.__setattr__(loss_output, "loss", loss_output.loss
                                   + self.semantic_loss_scale * self.width_weight * pen)
            return loss_output

        loss_output = super().loss(*args, **kwargs) # get original LDVAE loss

        # --- FIX: Use Effective Loadings instead of Raw Weights ---
        W = self.get_effective_loadings()
        
        weighted_loss = torch.tensor(0.0, device=self.device)

        if self.loss_mode == 'centroid': 
            # Normalized probabilities
            W_prob = W / (W.sum(dim=0, keepdim=True) + 1e-6)
            
            centroids = torch.matmul(W_prob.T, self.semantic_map)
            distances = (self.semantic_map.unsqueeze(1) - centroids.unsqueeze(0)).pow(2).sum(dim=2)
            
            raw_loss = (W_prob * distances).sum()
            weighted_loss = self.semantic_loss_scale * self.coherence_weight * raw_loss

        elif self.loss_mode in ('geometric', 'cka'):
            n_genes = self.semantic_map.shape[0]
            curr_sample = min(self.n_gene_sample, n_genes)

            if self.use_importance_sampling:
                indices = torch.multinomial(
                    self.sampling_probs,
                    num_samples=curr_sample,
                    replacement=False,
                )
            elif self.mask_semantic_missing:
                valid_idx = self.valid_gene_mask.nonzero(as_tuple=True)[0]
                perm = torch.randperm(valid_idx.numel(), device=self.device)
                indices = valid_idx[perm[:curr_sample]]
            else:
                indices = torch.randperm(n_genes, device=self.device)[:curr_sample]

            W_sub = W[indices]
            W_norm = torch.nn.functional.normalize(W_sub, p=2, dim=1)
            sim_W = torch.mm(W_norm, W_norm.t())

            # Target gene-gene similarity (optional low-rank / eig correction)
            if self._use_target_precompute:
                sim_S = self.sem_target[indices][:, indices]
            else:
                S_norm = torch.nn.functional.normalize(self.semantic_map[indices], p=2, dim=1)
                sim_S = torch.mm(S_norm, S_norm.t())

            if self.loss_mode == 'cka':
                # Proper linear CKA: center BOTH Grams on the sampled submatrix, compare
                # scale-invariantly (1 - CKA). Centering cancels the constant positive floor of
                # the non-negative-loading cosine; normalization removes scale, so a rank-<=K
                # non-negative sim_W can align to the target's RELATIVE structure. Uses all
                # sampled pairs (neighbor_topk is ignored in cka).
                cW = self._double_center(sim_W)
                cS = self._double_center(sim_S)
                raw_loss = 1.0 - (cW * cS).sum() / (cW.norm() * cS.norm() + 1e-8)
            else:  # geometric
                if self.center_similarity:
                    # Two-sided centering (fixed I1): center BOTH Grams, not just the target.
                    sim_W = self._double_center(sim_W)
                    sim_S = self._double_center(sim_S)
                # Entry selection: kNN neighbors, off-diagonal (centered/low-rank), or full matrix
                if self.neighbor_topk is not None:
                    sel = self.sem_neighbor_mask[indices][:, indices]
                    pred, tgt = sim_W[sel], sim_S[sel]
                elif self.center_similarity or self._use_target_precompute:
                    offdiag = ~torch.eye(sim_W.shape[0], dtype=torch.bool, device=sim_W.device)
                    pred, tgt = sim_W[offdiag], sim_S[offdiag]
                else:
                    pred, tgt = sim_W, sim_S

                if pred.numel() == 0:
                    raw_loss = sim_W.sum() * 0.0
                elif self.use_huber_loss:
                    raw_loss = torch.nn.functional.huber_loss(pred, tgt, delta=self.huber_delta)
                else:
                    raw_loss = torch.nn.functional.mse_loss(pred, tgt)

            weighted_loss = self.semantic_loss_scale * self.coherence_weight * raw_loss

        elif self.loss_mode == 'laplacian':
            # netNMF-sc graph-Laplacian prior on the loadings: Tr(W_hat^T L_sym W_hat) / G,
            # L_sym = symmetric-normalized Laplacian of the kNN gene graph. Full-graph (sampling
            # would cut edges); O(G^2 K) is cheap at G~2.5k. Row-normalized W_hat => the penalty
            # acts on loading DIRECTION, pulling kNN-neighbor genes toward parallel loadings.
            W_hat = torch.nn.functional.normalize(W, p=2, dim=1)
            raw_loss = (W_hat * (self.sem_laplacian @ W_hat)).sum() / W_hat.shape[0]
            weighted_loss = self.semantic_loss_scale * self.coherence_weight * raw_loss

        elif self.loss_mode == 'jaccard':
            # Local kNN-neighborhood-overlap prior. Full gene set (like laplacian; sampling
            # would truncate neighborhoods). Build the double-centered cosine Gram of the
            # loadings and compare each gene's top-k neighborhood to the fixed embedding
            # top-k neighborhood (sem_jaccard_target) via a differentiable relaxation.
            Wn = torch.nn.functional.normalize(W, p=2, dim=1)
            sim_W = self._double_center(Wn @ Wn.t())  # [G, G], differentiable in W
            t = self.sem_jaccard_target.float()
            eye = torch.eye(sim_W.shape[0], dtype=torch.bool, device=sim_W.device)
            if self.jaccard_relax == 'soft':
                # Soft-Jaccard: replace the hard top-k indicator with a smooth per-row
                # membership sigmoid((sim - tau)/T); tau = detached k-th similarity fixes the
                # ~k budget while gradients still flow through sim_W.
                s = sim_W.masked_fill(eye, float("-inf"))  # exclude self (sigmoid(-inf)=0)
                tau = s.topk(self.jaccard_topk, dim=1).values[:, -1:].detach()
                p = torch.sigmoid((s - tau) / self.jaccard_temp)
                inter = (p * t).sum(dim=1)                 # soft |A ∩ B|
                union = (p + t - p * t).sum(dim=1)         # soft |A ∪ B|
                raw_loss = 1.0 - (inter / (union + 1e-6)).mean()
            elif self.jaccard_relax == 'contrastive':
                # per-row BCE, target neighbors positive vs the rest
                pos_weight = torch.tensor(
                    max(sim_W.shape[0] - 1 - self.jaccard_topk, 1) / max(self.jaccard_topk, 1),
                    device=sim_W.device,
                )  # correct the k-vs-(G-k) class imbalance
                raw_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    (sim_W / self.jaccard_temp)[~eye], t[~eye], pos_weight=pos_weight
                )
            elif self.jaccard_relax == 'softsort_jml':
                # SoftSort differentiable top-k membership (non-saturating: softmax over ALL
                # candidates, so distant target neighbors still get gradient) -> Jaccard Metric
                # Loss (a metric: minimized iff p == t; = soft-IoU on hard targets, better
                # conditioned). k target neighbors per row from sem_jaccard_target.
                s = sim_W.masked_fill(eye, float("-inf"))          # exclude self
                k = min(self.jaccard_topk, s.shape[1] - 1)
                topk_vals = s.topk(k, dim=1).values                # [G, k], differentiable
                p = self._softsort_topk_membership(s, topk_vals, self.jaccard_temp)  # [G, G]
                inter = (p * t).sum(dim=1)                         # <p, t>
                l1 = (p - t).abs().sum(dim=1)                      # ||p - t||_1
                raw_loss = (1.0 - inter / (inter + l1 + 1e-6)).mean()
            elif self.jaccard_relax == 'hard':
                # Fully hard kNN-Jaccard: forward AND backward use the EXACT hard top-k membership
                # of the loadings ({0,1}, exactly k per row). The top-k/scatter op is piecewise-
                # constant in W, so its gradient is IDENTICALLY ZERO (a.e.) -> the semantic term is
                # reported but contributes NO gradient and can never move the loadings. This is the
                # honest hard objective (no straight-through surrogate): it cannot be optimized.
                s = sim_W.masked_fill(eye, float("-inf"))          # exclude self
                k = min(self.jaccard_topk, s.shape[1] - 1)
                idx = s.topk(k, dim=1).indices                     # non-differentiable (integer)
                p = torch.zeros_like(s)
                p.scatter_(1, idx, 1.0)                            # {0,1}, exactly k per row; no path to W
                inter = (p * t).sum(dim=1)                         # |A ∩ B|
                union = (p + t - p * t).sum(dim=1)                 # |A ∪ B|
                raw_loss = 1.0 - (inter / (union + 1e-6)).mean()   # requires_grad=False by construction
            else:  # lovasz: exact convex extension of the Jaccard set-loss (dense gradient)
                # Per gene-row binary problem: foreground = the k target neighbors. Lovász grad
                # is never locally constant along the sorted errors -> recruits distant neighbors.
                p = torch.sigmoid(sim_W / self.jaccard_temp).masked_fill(eye, 0.0)  # drop self
                errors = (t - p).abs()                             # [G, G], m_ij in [0, 1]
                m_sorted, perm = torch.sort(errors, dim=1, descending=True)
                t_sorted = torch.gather(t, 1, perm)
                grad = self._lovasz_grad(t_sorted)                 # fixed coefficients (no grad)
                raw_loss = (torch.relu(m_sorted) * grad).sum(dim=1).mean()
            weighted_loss = self.semantic_loss_scale * self.coherence_weight * raw_loss

        new_total_loss = loss_output.loss + weighted_loss
        object.__setattr__(loss_output, "loss", new_total_loss)
        
        loss_output.extra_metrics["coherence_loss"] = weighted_loss
        loss_output.extra_metrics["semantic_scale"] = self.semantic_loss_scale

        return loss_output