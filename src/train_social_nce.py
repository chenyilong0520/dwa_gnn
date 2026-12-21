#!/usr/bin/env python3
"""Joint Social-NCE and residual-offset training on the existing graph datasets."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from gnn import build_model
from utils import discover_npz_files, load_samples_from_npz, set_seed


def sequence_number(path: str) -> int:
    match = re.search(r"(\d+)$", Path(path).stem)
    if match is None:
        raise ValueError(f"Could not extract a sequence number from {path}")
    return int(match.group(1))


def load_global_states(xml_path: str) -> Tuple[np.ndarray, np.ndarray]:
    root = ET.parse(xml_path).getroot()
    frames = list(root)
    if not frames:
        raise ValueError(f"No frames found in {xml_path}")

    node_count = max(
        int(key.split("_", 1)[1])
        for key in frames[0].attrib
        if key.startswith("x_")
    ) + 1
    positions = np.zeros((len(frames), node_count, 2), dtype=np.float32)
    velocities = np.zeros_like(positions)
    for frame_index, frame in enumerate(frames):
        for node_index in range(node_count):
            positions[frame_index, node_index] = (
                float(frame.attrib.get(f"x_{node_index}", 0.0)),
                float(frame.attrib.get(f"y_{node_index}", 0.0)),
            )
            velocities[frame_index, node_index] = (
                float(frame.attrib.get(f"vx_{node_index}", 0.0)),
                float(frame.attrib.get(f"vy_{node_index}", 0.0)),
            )
    return positions, velocities


def world_to_robot_frame(
    points: np.ndarray, robot_position: np.ndarray, robot_velocity: np.ndarray
) -> np.ndarray:
    relative = points - robot_position
    speed = float(np.linalg.norm(robot_velocity))
    if speed <= 1e-6:
        return relative.astype(np.float32)

    heading = math.atan2(float(robot_velocity[1]), float(robot_velocity[0]))
    rotation = np.array(
        [[math.cos(heading), math.sin(heading)],
         [-math.sin(heading), math.cos(heading)]],
        dtype=np.float32,
    )
    return (rotation @ relative.T).T.astype(np.float32)


class SocialEventBuilder:
    """Attach fixed-size Social-NCE event candidates to saved graph samples."""

    def __init__(
        self,
        horizon_frames: int,
        frame_rate: float,
        comfort_radius: float,
        num_negatives: int,
        event_scale: float,
        jitter: float,
        seed: int,
    ) -> None:
        self.horizon_frames = horizon_frames
        self.frame_rate = frame_rate
        self.comfort_radius = comfort_radius
        self.num_negatives = num_negatives
        self.event_scale = event_scale
        self.jitter = jitter
        self.seed = seed
        self.cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def states(self, xml_path: str) -> Tuple[np.ndarray, np.ndarray]:
        resolved_path = Path(xml_path)
        if not resolved_path.exists():
            resolved_path = Path(__file__).resolve().parent / resolved_path
        resolved_key = str(resolved_path.resolve())
        if not resolved_path.exists():
            raise FileNotFoundError(f"XML path from dataset metadata does not exist: {xml_path}")
        if resolved_key not in self.cache:
            self.cache[resolved_key] = load_global_states(resolved_key)
        return self.cache[resolved_key]

    def attach(self, sample: Data) -> Data | None:
        meta = getattr(sample, "meta", {})
        xml_path = str(meta.get("xml_path", ""))
        frame_index = int(meta.get("t", -1))
        if not xml_path or frame_index < 0:
            raise ValueError("Social-NCE training requires sample metadata with xml_path and t.")

        positions, velocities = self.states(xml_path)
        future_index = frame_index + self.horizon_frames
        if future_index >= len(positions):
            return None

        robot_position = positions[frame_index, 0]
        robot_velocity = velocities[frame_index, 0]
        positive = world_to_robot_frame(
            positions[future_index, 0:1], robot_position, robot_velocity
        )[0]

        # The final XML node is the optional target node used by dataset.py,
        # so Social-NCE negatives use only the pedestrian nodes between robot and target.
        pedestrians = positions[future_index, 1:-1]
        if len(pedestrians) == 0:
            return None
        centers = world_to_robot_frame(pedestrians, robot_position, robot_velocity)

        ring_angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        ring = self.comfort_radius * np.stack(
            [np.cos(ring_angles), np.sin(ring_angles)], axis=1
        )
        negative_pool = (centers[:, None, :] + ring[None, :, :]).reshape(-1, 2)

        # Stable per-sample randomness keeps validation events deterministic.
        token = f"{xml_path}:{frame_index}:{self.seed}"
        rng = np.random.default_rng(sum(token.encode("utf-8")))
        selected = rng.choice(
            len(negative_pool),
            size=self.num_negatives,
            replace=len(negative_pool) < self.num_negatives,
        )
        negatives = negative_pool[selected]
        if self.jitter > 0.0:
            positive = positive + rng.normal(0.0, self.jitter, size=2)
            negatives = negatives + rng.normal(
                0.0, self.jitter, size=negatives.shape
            )

        events = np.concatenate([positive[None, :], negatives], axis=0)
        if bool(meta.get("augmented", False)):
            events[:, 1] *= -1.0

        event_features = np.zeros((len(events), 3), dtype=np.float32)
        event_features[:, 0:2] = events / self.event_scale
        event_features[:, 2] = (
            self.horizon_frames / self.frame_rate
        )
        sample.event_candidates = torch.from_numpy(event_features)
        sample.event_mask = torch.ones(len(event_features), dtype=torch.bool)
        return sample


def build_social_samples(paths: List[str], event_builder: SocialEventBuilder) -> List[Data]:
    samples: List[Data] = []
    skipped = 0
    for path in paths:
        for sample in load_samples_from_npz(path):
            sample = event_builder.attach(sample)
            if sample is None:
                skipped += 1
                continue
            samples.append(sample)
    print(f"Loaded {len(samples)} Social-NCE samples; skipped {skipped} without future pedestrian events.")
    return samples


class SocialNCEHeads(nn.Module):
    def __init__(self, hidden_dim: int, event_dim: int, projection_dim: int) -> None:
        super().__init__()
        self.query = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )
        self.event = nn.Sequential(
            nn.Linear(event_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, embedding: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
        query = F.normalize(self.query(embedding), dim=-1)
        keys = F.normalize(self.event(events), dim=-1)
        return torch.einsum("bd,bnd->bn", query, keys)


def social_nce_loss(
    heads: SocialNCEHeads,
    embedding: torch.Tensor,
    batch: Data,
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size = embedding.shape[0]
    candidates = batch.event_candidates.view(batch_size, -1, 3)
    mask = batch.event_mask.view(batch_size, -1)
    logits = heads(embedding, candidates) / temperature
    logits = logits.masked_fill(~mask, float("-inf"))
    targets = torch.zeros(batch_size, dtype=torch.long, device=embedding.device)
    return F.cross_entropy(logits, targets), (logits.argmax(dim=1) == 0).float().mean()


def regression_loss(prediction: torch.Tensor, target: torch.Tensor, name: str) -> torch.Tensor:
    if name == "mse":
        return F.mse_loss(prediction, target)
    return F.huber_loss(prediction, target, delta=1.0)


def run_epoch(
    model: nn.Module,
    heads: SocialNCEHeads,
    loader: DataLoader,
    device: torch.device,
    social_weight: float,
    temperature: float,
    regression_name: str,
    optimizer: torch.optim.Optimizer | None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    heads.train(training)
    totals = {"offset": 0.0, "social": 0.0, "objective": 0.0, "accuracy": 0.0}
    count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)
            embedding = model.encode(batch)
            prediction = model.head(embedding)
            offset_loss = regression_loss(
                prediction, batch.y.view(-1, 2), regression_name
            )
            contrastive_loss, accuracy = social_nce_loss(
                heads, embedding, batch, temperature
            )
            objective = offset_loss + social_weight * contrastive_loss

            if training:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(heads.parameters()), 5.0
                )
                optimizer.step()

            size = prediction.shape[0]
            count += size
            totals["offset"] += offset_loss.item() * size
            totals["social"] += contrastive_loss.item() * size
            totals["objective"] += objective.item() * size
            totals["accuracy"] += accuracy.item() * size

    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Joint Social-NCE and offset-residual training."
    )
    parser.add_argument("--npz-dir", default="data/data_processed")
    parser.add_argument("--augmented-npz-dir", default="data/data_augmented")
    parser.add_argument("--no-augmented-train", dest="augmented_train", action="store_false")
    parser.add_argument("--no-augmented-val", dest="augmented_val", action="store_false")
    parser.set_defaults(augmented_train=True, augmented_val=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout-p", type=float, default=0.1)
    parser.add_argument("--loss", choices=("huber", "mse"), default="huber")
    parser.add_argument("--social-nce-weight", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--projection-dim", type=int, default=16)
    parser.add_argument("--snce-horizon-frames", type=int, default=60)
    parser.add_argument("--frame-rate", type=float, default=60.0)
    parser.add_argument("--comfort-radius", type=float, default=1.0)
    parser.add_argument("--num-negatives", type=int, default=32)
    parser.add_argument("--event-scale", type=float, default=5.0)
    parser.add_argument("--event-jitter", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", default="gnn_model_social_nce.pt")
    args = parser.parse_args()

    if args.social_nce_weight < 0.0 or args.temperature <= 0.0:
        raise ValueError("social-nce-weight must be non-negative and temperature must be positive.")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = discover_npz_files(args.npz_dir)
    if len(files) < 2:
        raise FileNotFoundError(f"Need at least two datasets in {args.npz_dir}")
    num_val = max(1, round(len(files) * args.val_ratio))
    train_files, val_files = files[:-num_val], files[-num_val:]

    augmented = discover_npz_files(args.augmented_npz_dir)
    if args.augmented_train:
        names = {f"{Path(path).stem}_flip_y.npz" for path in train_files}
        train_files = train_files + [path for path in augmented if Path(path).name in names]
    if args.augmented_val:
        names = {f"{Path(path).stem}_flip_y.npz" for path in val_files}
        val_files = val_files + [path for path in augmented if Path(path).name in names]

    event_builder = SocialEventBuilder(
        args.snce_horizon_frames, args.frame_rate, args.comfort_radius,
        args.num_negatives, args.event_scale, args.event_jitter, args.seed,
    )
    train_samples = build_social_samples(train_files, event_builder)
    val_samples = build_social_samples(val_files, event_builder)
    if not train_samples or not val_samples:
        raise ValueError("No valid Social-NCE samples were constructed.")

    train_loader = DataLoader(train_samples, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_samples, batch_size=args.batch_size, shuffle=False)
    model = build_model(
        "SocialNCEOffsetGNN", hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, dropout_p=args.dropout_p,
    ).to(device)
    heads = SocialNCEHeads(args.hidden_dim, 3, args.projection_dim).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(heads.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, heads, train_loader, device, args.social_nce_weight,
            args.temperature, args.loss, optimizer,
        )
        val_metrics = run_epoch(
            model, heads, val_loader, device, args.social_nce_weight,
            args.temperature, args.loss, None,
        )
        scheduler.step(val_metrics["objective"])
        print(
            f"Epoch {epoch:03d} | "
            f"train_offset={train_metrics['offset']:.6f} "
            f"train_snce={train_metrics['social']:.6f} "
            f"train_top1={train_metrics['accuracy']:.3f} | "
            f"val_offset={val_metrics['offset']:.6f} "
            f"val_snce={val_metrics['social']:.6f} "
            f"val_top1={val_metrics['accuracy']:.3f}"
        )
        if val_metrics["objective"] < best_val:
            best_val = val_metrics["objective"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "model_name": "SocialNCEOffsetGNN",
                    "val_loss": best_val,
                    "loss_name": args.loss,
                    "social_nce": {
                        "weight": args.social_nce_weight,
                        "temperature": args.temperature,
                        "horizon_frames": args.snce_horizon_frames,
                        "comfort_radius": args.comfort_radius,
                        "num_negatives": args.num_negatives,
                    },
                },
                args.save_path,
            )
            print(f"Saved best offset model to {args.save_path}")

    report_path = f"{args.save_path}.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump({"args": vars(args), "best_val_objective": best_val}, handle, indent=2)
    print(f"Saved training configuration to {report_path}")


if __name__ == "__main__":
    main()
