"""SemanticSCVIVA: scVIVA on one cell type with a semantic (gene-embedding) linear program decoder.

``SemanticSCVIVA`` is the single-cell-type model (``_model_st``). ``SemanticSCVIVAv2`` (``_model_v2``) is kept: the
single-type decoder builds on its ``AdditiveProgramDecoder`` and the SemanticSCVI benchmark uses it as a single-cell arm.
"""
from ._model_st import SemanticSCVIVAst
from ._model_v2 import SemanticSCVIVAv2
from ._module_st import SemanticNicheVAEst
from ._module_v2 import SemanticNicheVAEv2

SemanticSCVIVA = SemanticSCVIVAst

__all__ = [
    "SemanticSCVIVA",
    "SemanticSCVIVAst",
    "SemanticNicheVAEst",
    "SemanticSCVIVAv2",
    "SemanticNicheVAEv2",
]
