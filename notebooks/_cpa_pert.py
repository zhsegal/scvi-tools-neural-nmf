"""Learned compositional perturbation model on a *frozen* VAE latent (CPA-lite).

CPA (theislab/CPA) composes the latent additively:
    z = z_basal + z_pert(drug) * dose + z_cov
with a learned perturbation network + covariate embeddings and an adversarial classifier that
keeps z_basal perturbation-free. Here the encoder is FROZEN (SemanticSCVI / scVI / LDVAE+); we
never retrain the VAE. We only learn the additive shift on top of its latent:

    z_hat_i = b + P[p_i] * dose_i + C_ct[ct_i] + C_donor[donor_i]

P's control row contributes a zero shift (PBS anchor). Fit by MSE(z_hat, z) over TRAIN cells; the
learned per-perturbation shift P[c] pools across covariates, so it can transfer to *unseen*
(perturbation x covariate) combinations — the OOD claim. Prediction adds the learned P[c*] to a
held-out combo's control-cell latents; decoding + metrics reuse `_pert_utils` (`sample_lognorm`,
`r2_latent`, `r2_lfc`, ...).

Encoder frozen => no adversarial-on-encoder disentanglement (that shapes CPA's basal latent);
additivity of the shift model carries the transfer. An optional adversarial head on the residual
is left as a future knob and is not implemented here.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CompositionalPerturbation(nn.Module):
    """Additive latent-shift model over a frozen VAE latent (CPA `z_pert + z_cov` arm).

    Parameters
    ----------
    n_latent : latent dimension L of the frozen encoder.
    n_pert, n_ct, n_donor : cardinalities of perturbation / cell-type / donor category codes.
    ctrl_pert_idx : integer code of the control perturbation (e.g. PBS); its shift is pinned to 0.
    hidden : if >0, a nonlinear pert-net MLP on (embedding, dose) with this hidden width; else the
        shift is the linear `embedding * dose` (default, CPA's dose scaling).
    dropout : dropout for the optional pert-net.
    """

    def __init__(self, n_latent, n_pert, n_ct, n_donor, ctrl_pert_idx,
                 hidden: int = 0, dropout: float = 0.0):
        super().__init__()
        self.n_latent = int(n_latent)
        self.ctrl_pert_idx = int(ctrl_pert_idx)
        self.bias = nn.Parameter(torch.zeros(n_latent))
        self.P = nn.Embedding(n_pert, n_latent)
        self.C_ct = nn.Embedding(n_ct, n_latent)
        self.C_donor = nn.Embedding(n_donor, n_latent)
        for emb in (self.P, self.C_ct, self.C_donor):
            nn.init.zeros_(emb.weight)
        self.hidden = int(hidden)
        self.pert_net = (
            nn.Sequential(nn.Linear(n_latent + 1, hidden), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(hidden, n_latent))
            if hidden else None
        )

    def pert_shift(self, pert_idx: torch.Tensor, dose: torch.Tensor) -> torch.Tensor:
        """Latent shift contributed by the perturbation (control -> 0). Shape (N, L)."""
        e = self.P(pert_idx)
        if self.pert_net is None:
            shift = e * dose.unsqueeze(-1)
        else:
            shift = self.pert_net(torch.cat([e, dose.unsqueeze(-1)], dim=-1))
        is_ctrl = (pert_idx == self.ctrl_pert_idx).unsqueeze(-1)
        return torch.where(is_ctrl, torch.zeros_like(shift), shift)

    def forward(self, pert_idx, ct_idx, donor_idx, dose) -> torch.Tensor:
        return (self.bias
                + self.pert_shift(pert_idx, dose)
                + self.C_ct(ct_idx)
                + self.C_donor(donor_idx))


def fit_compositional(z, pert_idx, ct_idx, donor_idx, dose, *, n_pert, n_ct, n_donor,
                      ctrl_pert_idx, hidden: int = 0, epochs: int = 300, lr: float = 1e-2,
                      weight_decay: float = 0.0, batch_size: int = 4096, device=None,
                      seed: int = 0, verbose: bool = False) -> CompositionalPerturbation:
    """Fit the additive shift model on frozen latents by MSE(z_hat, z). Light — runs in-notebook.

    z : (N, L) frozen latents. pert_idx/ct_idx/donor_idx : (N,) int category codes. dose : (N,)
    float (1.0 for single-dose data). Only TRAIN cells should be passed (held-out combos excluded).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    z = np.asarray(z)
    model = CompositionalPerturbation(z.shape[1], n_pert, n_ct, n_donor, ctrl_pert_idx,
                                      hidden=hidden).to(device)
    z_t = torch.as_tensor(z, dtype=torch.float32, device=device)
    p_t = torch.as_tensor(np.asarray(pert_idx), dtype=torch.long, device=device)
    ct_t = torch.as_tensor(np.asarray(ct_idx), dtype=torch.long, device=device)
    dn_t = torch.as_tensor(np.asarray(donor_idx), dtype=torch.long, device=device)
    d_t = torch.as_tensor(np.asarray(dose), dtype=torch.float32, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = z_t.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g, device=device)
        tot = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            zhat = model(p_t[idx], ct_t[idx], dn_t[idx], d_t[idx])
            loss = ((zhat - z_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
        if verbose and (ep % 50 == 0 or ep == epochs - 1):
            print(f"    ep{ep:>3d} mse={tot / n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def learned_shift(model: CompositionalPerturbation, pert_c_idx: int, dose: float = 1.0) -> np.ndarray:
    """The learned latent-shift vector for a single perturbation code. Returns (L,) numpy."""
    device = next(model.parameters()).device
    p = torch.tensor([int(pert_c_idx)], dtype=torch.long, device=device)
    d = torch.tensor([float(dose)], dtype=torch.float32, device=device)
    return model.pert_shift(p, d).cpu().numpy()[0]


def predict_compositional(model, z_ctrl, pert_c_idx: int, dose: float = 1.0):
    """z_pred = z_ctrl + learned_shift(pert_c_idx). z_ctrl: (N, L) frozen control latents.

    Returns (z_pred (N, L), shift (L,)). Hand the z_pred to `_pert_utils.sample_lognorm` to decode.
    """
    shift = learned_shift(model, pert_c_idx, dose)
    return np.asarray(z_ctrl) + shift[None, :], shift


# ---------------------------------------------------------------------------
# Combination perturbations (Norman 2019): perturbation = multi-hot over single
# genes so a held-out double is predicted additively from its single-gene shifts
# (z_hat = b + M @ Pg + C_ct + C_donor). This is CPA's combination-prediction arm
# — the single-index `CompositionalPerturbation` above cannot predict an unseen
# `A+B` row (it never trains), so combinations need the gene-level embedding here.
# ---------------------------------------------------------------------------


def parse_perturbation(label: str, ctrl_label: str, sep: str = "+"):
    """Perturbation string -> sorted list of target genes (control -> [])."""
    if str(label) == str(ctrl_label):
        return []
    return sorted(g for g in str(label).split(sep) if g and g != ctrl_label)


def build_multihot(pert_strings, gene_vocab, *, ctrl_label: str, sep: str = "+"):
    """(N,) perturbation strings -> (N, n_genes) float multi-hot over `gene_vocab`.

    Control rows (and any gene not in `gene_vocab`) contribute nothing, so the
    control shift is exactly zero. `gene_vocab` fixes the column order = the
    embedding-row order of `CombinationPerturbation`.
    """
    vi = {g: i for i, g in enumerate(gene_vocab)}
    M = np.zeros((len(pert_strings), len(gene_vocab)), dtype=np.float32)
    for r, s in enumerate(pert_strings):
        for g in parse_perturbation(s, ctrl_label, sep):
            j = vi.get(g)
            if j is not None:
                M[r, j] = 1.0
    return M


class CombinationPerturbation(nn.Module):
    """Additive gene-level latent-shift model (CPA combination arm) on a frozen latent.

    z_hat = bias + M @ Pg + C_ct[ct] + C_donor[donor], where `M` is the (N, n_genes)
    perturbation multi-hot and `Pg` a per-**gene** embedding (zero-init). A double
    `A+B` therefore shifts by `Pg[A] + Pg[B]`; control (all-zero row) shifts by 0.
    """

    def __init__(self, n_latent, n_genes, n_ct, n_donor):
        super().__init__()
        self.n_latent = int(n_latent)
        self.bias = nn.Parameter(torch.zeros(n_latent))
        self.Pg = nn.Embedding(n_genes, n_latent)
        self.C_ct = nn.Embedding(n_ct, n_latent)
        self.C_donor = nn.Embedding(n_donor, n_latent)
        for emb in (self.Pg, self.C_ct, self.C_donor):
            nn.init.zeros_(emb.weight)

    def pert_shift(self, multihot: torch.Tensor) -> torch.Tensor:
        """Additive latent shift M @ Pg. Shape (N, L)."""
        return multihot @ self.Pg.weight

    def forward(self, multihot, ct_idx, donor_idx) -> torch.Tensor:
        return (self.bias
                + self.pert_shift(multihot)
                + self.C_ct(ct_idx)
                + self.C_donor(donor_idx))


def fit_combinational(z, multihot, ct_idx, donor_idx, *, n_ct, n_donor,
                      epochs: int = 400, lr: float = 1e-2, weight_decay: float = 0.0,
                      batch_size: int = 4096, device=None, seed: int = 0,
                      verbose: bool = False) -> CombinationPerturbation:
    """Fit the gene-level additive shift by MSE(z_hat, z) over TRAIN cells.

    z : (N, L) frozen latents. multihot : (N, n_genes) float. ct_idx/donor_idx : (N,)
    int codes. Only TRAIN cells (held-out doubles excluded) should be passed.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    z = np.asarray(z)
    M = np.asarray(multihot, dtype=np.float32)
    model = CombinationPerturbation(z.shape[1], M.shape[1], n_ct, n_donor).to(device)
    z_t = torch.as_tensor(z, dtype=torch.float32, device=device)
    m_t = torch.as_tensor(M, dtype=torch.float32, device=device)
    ct_t = torch.as_tensor(np.asarray(ct_idx), dtype=torch.long, device=device)
    dn_t = torch.as_tensor(np.asarray(donor_idx), dtype=torch.long, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = z_t.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g, device=device)
        tot = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            zhat = model(m_t[idx], ct_t[idx], dn_t[idx])
            loss = ((zhat - z_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
        if verbose and (ep % 50 == 0 or ep == epochs - 1):
            print(f"    ep{ep:>3d} mse={tot / n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def combo_shift(model: CombinationPerturbation, gene_idx) -> np.ndarray:
    """Learned additive shift for a set of gene column-indices. Returns (L,) numpy."""
    gi = np.asarray(list(gene_idx), dtype=int)
    if gi.size == 0:
        return np.zeros(model.n_latent, dtype=np.float32)
    W = model.Pg.weight.detach().cpu().numpy()
    return W[gi].sum(0)


def predict_combination(model, z_ctrl, gene_idx):
    """z_pred = z_ctrl + Σ Pg[gene_idx]. Returns (z_pred (N, L), shift (L,))."""
    shift = combo_shift(model, gene_idx)
    return np.asarray(z_ctrl) + shift[None, :], shift


def enumerate_ood_doubles(obs, *, pert_key: str, ctrl_label: str, sep: str = "+",
                          anchors: int = 2, combos_per: int = 3, min_cells: int = 30):
    """Held-out double perturbations for the CPA combination test.

    Picks `anchors` anchor genes, each paired with up to `combos_per` partner genes,
    such that (a) the double has >= `min_cells` cells and (b) BOTH its single genes
    appear as their own single perturbation with >= `min_cells` cells — so the
    additive prediction `Pg[a]+Pg[b]` is recoverable from TRAIN singles. Anchors are
    the genes participating in the most such recoverable doubles. Returns a list of
    dicts: {"pert": <obs label>, "genes": (a, b), "anchor": a, "n_stim": int}.
    """
    labels = obs[pert_key].astype(str).to_numpy()
    uniq, counts = np.unique(labels, return_counts=True)
    n_by_label = dict(zip(uniq.tolist(), counts.tolist()))

    singles, doubles = {}, {}   # gene -> n_cells ; frozenset(a,b) -> (label, n_cells)
    for lab in uniq:
        genes = parse_perturbation(lab, ctrl_label, sep)
        if len(genes) == 1 and n_by_label[lab] >= min_cells:
            singles[genes[0]] = n_by_label[lab]
        elif len(genes) == 2 and n_by_label[lab] >= min_cells:
            doubles[frozenset(genes)] = (lab, n_by_label[lab])

    # recoverable doubles: both singles present in TRAIN
    recoverable = [(fs, lab, n) for fs, (lab, n) in doubles.items()
                   if all(g in singles for g in fs)]
    if not recoverable:
        return []

    # rank candidate anchors by how many recoverable doubles they participate in
    part_count = {}
    for fs, _, _ in recoverable:
        for g in fs:
            part_count[g] = part_count.get(g, 0) + 1
    anchor_genes = [g for g, _ in sorted(part_count.items(),
                                         key=lambda kv: (-kv[1], kv[0]))][:anchors]

    out, used = [], set()
    for a in anchor_genes:
        cand = sorted((n, lab, fs) for fs, lab, n in recoverable
                      if a in fs and lab not in used)[::-1]
        for n, lab, fs in cand[:combos_per]:
            b = next(iter(fs - {a}))
            out.append({"pert": lab, "genes": (a, b), "anchor": a, "n_stim": int(n)})
            used.add(lab)
    return out


def enumerate_ood_combos(obs, *, pert_key: str, ct_key: str, ctrl_label: str,
                         min_cells: int = 30, k: int = 6):
    """Leave-combination-out units: (perturbation, cell-type) pairs to hold out for OOD transfer.

    Chosen on a diagonal sweep so every held-out perturbation still appears with >=1 TRAIN cell type
    and every held-out cell type still appears with >=1 TRAIN perturbation (additivity is
    recoverable). A combo is eligible only if it has >= `min_cells` stimulated cells AND its cell
    type has >= `min_cells` control cells. Returns up to `k` dicts, most-abundant-first within the
    diagonal order.
    """
    p_arr = obs[pert_key].astype(str).to_numpy()
    c_arr = obs[ct_key].astype(str).to_numpy()
    perts = sorted(p for p in np.unique(p_arr) if p != ctrl_label)
    cts = sorted(np.unique(c_arr).tolist())
    n_ct = len(cts)

    def n_stim(p, ct):
        return int(((p_arr == p) & (c_arr == ct)).sum())

    def n_ctrl(ct):
        return int(((p_arr == ctrl_label) & (c_arr == ct)).sum())

    removed_per_pert = {p: 0 for p in perts}
    removed_per_ct = {c: 0 for c in cts}
    out = []
    # diagonal: perturbation i paired with cell type (i + offset) mod n_ct
    for offset in range(n_ct):
        for i, p in enumerate(perts):
            if len(out) >= k:
                break
            ct = cts[(i + offset) % n_ct]
            # keep >=1 train cell type per pert and >=1 train pert per cell type
            if removed_per_pert[p] >= n_ct - 1 or removed_per_ct[ct] >= len(perts) - 1:
                continue
            if any(o["pert"] == p and o["celltype"] == ct for o in out):
                continue
            if n_stim(p, ct) < min_cells or n_ctrl(ct) < min_cells:
                continue
            out.append({"pert": p, "celltype": ct,
                        "n_stim": n_stim(p, ct), "n_ctrl": n_ctrl(ct)})
            removed_per_pert[p] += 1
            removed_per_ct[ct] += 1
        if len(out) >= k:
            break
    return out[:k]
