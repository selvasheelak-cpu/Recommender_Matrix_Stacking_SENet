from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def squash(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    norm_sq = (x * x).sum(dim=dim, keepdim=True)
    scale = norm_sq / (1.0 + norm_sq)
    return scale * x / torch.sqrt(norm_sq + eps)


class CapsuleSEBlock(nn.Module):
    """
    Structured-feature interpretation of the manuscript's Capsule SENet block.

    Input:  [batch, input_dim]
    Output: [batch, embedding_dim]
    """
    def __init__(
        self,
        input_dim: int,
        projection_dim: int = 128,
        capsule_count: int = 8,
        capsule_dim: int = 16,
        routing_iterations: int = 3,
        se_reduction_ratio: int = 4,
        embedding_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if projection_dim != capsule_count * capsule_dim:
            projection_dim = capsule_count * capsule_dim
        self.capsule_count = capsule_count
        self.capsule_dim = capsule_dim
        self.routing_iterations = routing_iterations

        self.proj = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.routing = nn.Parameter(
            torch.eye(capsule_count).unsqueeze(0)
        )
        hidden = max(1, capsule_count // se_reduction_ratio)
        self.se = nn.Sequential(
            nn.Linear(capsule_count, hidden),
            nn.ReLU(),
            nn.Linear(hidden, capsule_count),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.Linear(projection_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        h = self.proj(x)
        caps = h.view(-1, self.capsule_count, self.capsule_dim)
        caps = squash(caps)

        # Lightweight routing-style capsule interaction.
        # The matrix begins at identity and is learned jointly.
        route = self.routing.squeeze(0)
        for _ in range(max(1, self.routing_iterations)):
            coeff = torch.softmax(route, dim=-1)
            caps = torch.einsum("ij,bjd->bid", coeff, caps)
            caps = squash(caps)

        # Squeeze: aggregate each capsule vector.
        z = caps.mean(dim=-1)  # [B, C]
        gates = self.se(z)     # Excitation: [B, C]
        recalibrated = caps * gates.unsqueeze(-1)
        flat = recalibrated.reshape(recalibrated.size(0), -1)
        embedding = self.out(flat)
        logit = self.classifier(embedding).squeeze(-1)
        if return_attention:
            return logit, embedding, gates
        return logit, embedding


@dataclass
class CapsuleTrainResult:
    model: CapsuleSEBlock
    history: list[dict]
    best_validation_loss: float


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_capsule_senet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict,
    seed: int,
) -> CapsuleTrainResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = _device()
    model = CapsuleSEBlock(
        input_dim=X_train.shape[1],
        projection_dim=int(cfg["input_projection_dim"]),
        capsule_count=int(cfg["capsule_count"]),
        capsule_dim=int(cfg["capsule_dim"]),
        routing_iterations=int(cfg["routing_iterations"]),
        se_reduction_ratio=int(cfg["se_reduction_ratio"]),
        embedding_dim=int(cfg["embedding_dim"]),
        dropout=float(cfg["dropout"]),
    ).to(device)

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
        torch.tensor(sample_weight, dtype=torch.float32),
    )
    loader = DataLoader(
        ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    Xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    yv = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_state = None
    best_loss = float("inf")
    patience = int(cfg["early_stopping_patience"])
    stale = 0
    history = []

    for epoch in range(int(cfg["epochs"])):
        model.train()
        losses = []
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = (criterion(logits, yb) * wb).sum() / wb.sum().clamp_min(1e-8)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            vlogit, _ = model(Xv)
            vloss = float(nn.functional.binary_cross_entropy_with_logits(vlogit, yv).cpu())

        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)) if losses else None,
            "validation_loss": vloss,
        }
        history.append(row)

        if vloss + 1e-8 < best_loss:
            best_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return CapsuleTrainResult(model=model, history=history, best_validation_loss=best_loss)


def extract_embeddings(
    model: CapsuleSEBlock,
    X: np.ndarray,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = _device()
    model = model.to(device)
    model.eval()
    all_prob, all_emb, all_attn = [], [], []
    for start in range(0, len(X), batch_size):
        xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
        with torch.no_grad():
            logit, emb, attn = model(xb, return_attention=True)
            prob = torch.sigmoid(logit)
        all_prob.append(prob.cpu().numpy())
        all_emb.append(emb.cpu().numpy())
        all_attn.append(attn.cpu().numpy())
    return (
        np.concatenate(all_prob) if all_prob else np.array([]),
        np.vstack(all_emb) if all_emb else np.empty((0, model.out[0].out_features)),
        np.vstack(all_attn) if all_attn else np.empty((0, model.capsule_count)),
    )
