#!/usr/bin/env python3
"""Evaluate a ProbeTargetNet checkpoint on a tabular probe-target dataset.

This script intentionally avoids PyTorch Lightning at inference time. The
training checkpoint stores the actual model weights under ``model.*`` keys, so
we reconstruct the inference module directly with torch.nn and load that
sub-state-dict.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


class CNNBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_filters: list[int] | None = None,
        kernel_size: list[int] | None = None,
    ) -> None:
        super().__init__()
        num_filters = num_filters or [512, 128, 64]
        kernel_size = kernel_size or [5, 5, 5]
        in_ch = [input_dim] + num_filters
        self.conv1 = nn.Conv1d(in_channels=in_ch[0], out_channels=in_ch[1], kernel_size=kernel_size[0])
        self.bn1 = nn.BatchNorm1d(in_ch[1])
        self.conv2 = nn.Conv1d(in_channels=in_ch[1], out_channels=in_ch[2], kernel_size=kernel_size[1])
        self.bn2 = nn.BatchNorm1d(in_ch[2])
        self.conv3 = nn.Conv1d(in_channels=in_ch[2], out_channels=in_ch[3], kernel_size=kernel_size[2])
        self.bn3 = nn.BatchNorm1d(in_ch[3])

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        v = v.transpose(2, 1)
        v = self.bn1(F.relu(self.conv1(v)))
        v = self.bn2(F.relu(self.conv2(v)))
        v = self.bn3(F.relu(self.conv3(v)))
        return v.mean(-1)


class MLPDecoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, binary: int = 1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)
        self.fc4 = nn.Linear(out_dim, binary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(F.relu(self.fc1(x)))
        x = self.bn2(F.relu(self.fc2(x)))
        x = self.bn3(F.relu(self.fc3(x)))
        return self.fc4(x)


class ProbeTargetNet(nn.Module):
    def __init__(
        self,
        adapter_model_name: str,
        embedding_dim: int = 768,
        latent_dim: int = 64,
        embed_dim: int = 640,
    ) -> None:
        super().__init__()
        self.model_probe = AutoModel.from_pretrained(adapter_model_name, trust_remote_code=True)
        self.model_target = AutoModel.from_pretrained(adapter_model_name, trust_remote_code=True)
        self.cnn1 = CNNBlock(input_dim=embedding_dim)
        self.cnn2 = CNNBlock(input_dim=embedding_dim)
        self.fused_dim = 5 * 64
        self.eff_encoder = nn.Sequential(
            nn.Linear(1, embed_dim // 4),
            nn.LeakyReLU(),
            nn.Linear(embed_dim // 4, embed_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(embed_dim // 2, embed_dim),
            nn.LeakyReLU(),
        )
        self.eff_mu = nn.Linear(embed_dim, latent_dim)
        self.mlp = MLPDecoder(in_dim=self.fused_dim, hidden_dim=128, out_dim=64)

    def efficiency_encode(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.eff_mu(self.eff_encoder(input_tensor))

    def forward(
        self,
        input_probe: torch.Tensor,
        input_target: torch.Tensor,
        identity: torch.Tensor,
    ) -> torch.Tensor:
        input_probe = self.model_probe(input_probe)[0]
        input_target = self.model_target(input_target)[0]
        probe_embedding = self.cnn1(input_probe)
        target_embedding = self.cnn2(input_target)
        identity_embedding = self.efficiency_encode(identity.float().unsqueeze(-1))
        fused = torch.cat(
            [
                probe_embedding,
                target_embedding,
                torch.abs(probe_embedding - target_embedding),
                probe_embedding * target_embedding,
                identity_embedding,
            ],
            dim=-1,
        )
        return self.mlp(fused)


def disable_dnabert_flash_attention(model: nn.Module) -> int:
    """Force DNABERT-2 to use its PyTorch attention fallback.

    The cached DNABERT-2 remote code ships an older Triton kernel that calls
    ``tl.dot(..., trans_b=True)``. Newer Triton versions removed that keyword,
    so inference can fail before any predictions are produced. DNABERT-2
    already has a PyTorch attention path guarded by ``self.p_dropout``; setting
    a tiny non-zero value selects that path while ``model.eval()`` keeps the
    actual dropout module inactive.
    """

    updated = 0
    for module in model.modules():
        if hasattr(module, "p_dropout") and getattr(module, "p_dropout") == 0:
            setattr(module, "p_dropout", 1e-12)
            updated += 1
    return updated


class ProbeTargetDataset(Dataset):
    def __init__(
        self,
        table_path: Path,
        tokenizer: AutoTokenizer,
        probe_col: str,
        hit_col: str,
        label_col: str,
        identity_col: str,
        probe_max_length: int,
        hit_max_length: int,
        limit: int | None = None,
    ) -> None:
        if table_path.suffix.lower() == ".xlsx":
            df = pd.read_excel(table_path)
        elif table_path.suffix.lower() == ".csv":
            df = pd.read_csv(table_path)
        else:
            df = pd.read_csv(table_path, sep="\t")
        if limit is not None:
            df = df.head(limit).copy()
        missing = [c for c in [probe_col, hit_col, label_col, identity_col] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in {table_path}: {missing}")
        self.df = df[[probe_col, hit_col, label_col, identity_col]].copy()
        self.tokenizer = tokenizer
        self.probe_col = probe_col
        self.hit_col = hit_col
        self.label_col = label_col
        self.identity_col = identity_col
        self.probe_max_length = probe_max_length
        self.hit_max_length = hit_max_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        return {
            "probe": str(row[self.probe_col]),
            "hit": str(row[self.hit_col]),
            "label": float(row[self.label_col]),
            "identity": float(row[self.identity_col]),
        }

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        probes = [row["probe"] for row in batch]
        hits = [row["hit"] for row in batch]
        probe_tokens = self.tokenizer(
            probes,
            truncation=True,
            padding="max_length",
            max_length=self.probe_max_length,
            return_tensors="pt",
        )["input_ids"]
        hit_tokens = self.tokenizer(
            hits,
            truncation=True,
            padding="max_length",
            max_length=self.hit_max_length,
            return_tensors="pt",
        )["input_ids"]
        return {
            "probe": probe_tokens,
            "hit": hit_tokens,
            "identity": torch.tensor([row["identity"] for row in batch], dtype=torch.float32),
            "label": torch.tensor([row["label"] for row in batch], dtype=torch.float32),
        }


def _load_hparams(checkpoint: dict[str, Any]) -> dict[str, Any]:
    hparams = checkpoint.get("hyper_parameters", {})
    if hasattr(hparams, "__dict__"):
        hparams = vars(hparams)
    return dict(hparams)


def _model_state_dict(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    state_dict = checkpoint.get("state_dict")
    if not state_dict:
        raise ValueError("Checkpoint does not contain a state_dict.")
    model_state = {}
    for key, value in state_dict.items():
        if key.startswith("model."):
            model_state[key[len("model.") :]] = value
    if not model_state:
        raise ValueError("No model.* keys found in checkpoint state_dict.")
    return model_state


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "pearson": float(pearsonr(y_true, y_pred).statistic),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Prediction TSV output path.")
    parser.add_argument("--metrics-out", required=True, type=Path)
    parser.add_argument("--adapter-model-name", default=None)
    parser.add_argument("--probe-col", default=None)
    parser.add_argument("--hit-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--identity-col", default=None)
    parser.add_argument("--probe-max-length", default=120, type=int)
    parser.add_argument("--hit-max-length", default=150, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", default=None, type=int, help="Evaluate only the first N rows.")
    parser.add_argument(
        "--use-flash-attn",
        action="store_true",
        help="Use DNABERT-2's Triton flash-attention path. Defaults to PyTorch attention for compatibility.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    hparams = _load_hparams(checkpoint)

    adapter_model_name = args.adapter_model_name or hparams.get("adapter_model_name")
    if not adapter_model_name:
        raise ValueError("Missing adapter model name. Pass --adapter-model-name.")

    probe_col = args.probe_col or hparams.get("probe") or "QuerySeq"
    hit_col = args.hit_col or hparams.get("hit") or "HitSeq"
    label_col = args.label_col or hparams.get("Depth") or "Depth"
    identity_col = args.identity_col or hparams.get("indentity") or "Identity"

    device = _resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Adapter model: {adapter_model_name}")
    print(f"Columns: probe={probe_col}, hit={hit_col}, label={label_col}, identity={identity_col}")

    tokenizer = AutoTokenizer.from_pretrained(adapter_model_name, trust_remote_code=True)
    dataset = ProbeTargetDataset(
        args.data,
        tokenizer=tokenizer,
        probe_col=probe_col,
        hit_col=hit_col,
        label_col=label_col,
        identity_col=identity_col,
        probe_max_length=args.probe_max_length,
        hit_max_length=args.hit_max_length,
        limit=args.limit,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=dataset.collate_fn,
    )

    model = ProbeTargetNet(adapter_model_name=adapter_model_name)
    missing, unexpected = model.load_state_dict(_model_state_dict(checkpoint), strict=False)
    if missing or unexpected:
        print(f"load_state_dict missing={missing} unexpected={unexpected}")
    if not args.use_flash_attn:
        updated = disable_dnabert_flash_attention(model)
        print(f"Disabled DNABERT-2 flash attention in {updated} modules")
    model.to(device)
    model.eval()

    labels: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            probe = batch["probe"].to(device)
            hit = batch["hit"].to(device)
            identity = batch["identity"].to(device)
            pred = model(probe, hit, identity).squeeze(-1)
            labels.append(batch["label"].cpu().numpy())
            preds.append(pred.detach().cpu().numpy())
            if step % 50 == 0:
                print(f"Processed {step * args.batch_size} rows")

    y_true = np.concatenate(labels)
    y_pred = np.concatenate(preds)
    metrics = compute_metrics(y_true, y_pred)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": y_true, "prediction": y_pred}).to_csv(args.out, sep="\t", index=False)
    args.metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
