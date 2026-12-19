"""Train MRHA-Net on group images and frozen detector outputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
import yaml

from mrha.model import MRHANet
from mrha.verification import Verifier, online_objective
from mrha.recovery import recover
from mrha.supervision import Supervision, associate


def prepare(manifest, config):
    rows = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["image"] = manifest.parent / row["image"]
        with Image.open(row["image"]) as im:
            row["boxes"], row["risk"], row["fallback"] = recover(row, *im.size, config)
        rows.append(row)
    return rows


def transform(im, augment):
    im = im.resize((128, 256), Image.Resampling.BICUBIC)
    if augment and random.random() < 0.5:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1
    if augment:
        x = F.pad(x, (10,) * 4, value=-1)
        y, u = random.randint(0, 20), random.randint(0, 20)
        x = x[:, y : y + 256, u : u + 128]
        if random.random() < 0.5:
            for _ in range(10):
                area = random.uniform(0.02, 0.4) * 256 * 128
                ratio = random.uniform(0.3, 1 / 0.3)
                h, w = round((area * ratio) ** 0.5), round((area / ratio) ** 0.5)
                if 0 < h < 256 and 0 < w < 128:
                    i, j = random.randint(0, 256 - h), random.randint(0, 128 - w)
                    fill = x.new_tensor([123.675, 116.28, 103.53]) / 127.5 - 1
                    x[:, i : i + h, j : j + w] = fill[:, None, None]
                    break
    return x


def inputs(rows, device, augment=False):
    crops = []
    images = []
    risks = []
    for row in rows:
        with Image.open(row["image"]) as source:
            im = source.convert("RGB")
        images.append(transform(im, augment))
        crops.append(
            torch.stack([transform(im.crop(box), augment) for box in row["boxes"]]).to(
                device
            )
        )
        risks.append(torch.tensor(row["risk"], device=device, dtype=torch.float))
    return crops, risks, torch.stack(images).to(device), [r["fallback"] for r in rows]


def sample(rows, config):
    """Include cross-image positives from four different groups per UAV batch."""
    groups = defaultdict(list)
    labels = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group"]].append(i)
        for j, y in enumerate(r["ids"]):
            if y >= 0:
                labels[y].append((i, j))
    candidates = defaultdict(list)
    for points in labels.values():
        if len(points) >= 2:
            candidates[rows[points[0][0]]["group"]].append(points)
    k = config["instances"]
    size = config["batch_size"] // k
    if (
        len(candidates) < 4
        or size < 4
        or size > len(groups)
        or k < 2
        or size * k != config["batch_size"]
    ):
        raise ValueError(
            "Need four groups with pseudo pairs and a full identity-balanced batch"
        )
    while True:
        paired = random.sample(list(candidates), 4)
        other = random.sample([g for g in groups if g not in paired], size - 4)
        batch = []
        pairs = []
        start = 0
        for g in paired + other:
            chosen = []
            if g in paired:
                (a, i), (b, j) = random.sample(random.choice(candidates[g]), 2)
                chosen = [a, b]
                pairs.append((start + i, start + len(rows[a]["boxes"]) + j))
            rest = [i for i in groups[g] if i not in chosen] or groups[g]
            take = k - len(chosen)
            chosen.extend(
                random.sample(rest, take)
                if len(rest) >= take
                else random.choices(rest, k=take)
            )
            batch.extend(chosen)
            start += sum(len(rows[i]["boxes"]) for i in chosen)
        yield batch, pairs


def train(args):
    cfg = yaml.safe_load(args.config.read_text())
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    device = args.device
    rows = prepare(args.train, cfg)
    groups = {g: i for i, g in enumerate(sorted({r["group"] for r in rows}))}
    prototypes, cannot = associate(rows)
    sampler = sample(rows, cfg)
    steps = len(rows) // cfg["batch_size"]
    if not steps:
        raise ValueError("Need at least one complete batch")
    model = MRHANet(cfg["epsilon"], cfg["beta"])
    model.encoder.load_pretrained(args.pretrained)
    model.to(device)
    criterion = Supervision(len(groups), prototypes, cannot).to(device)
    verifier = Verifier().to(device)
    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.SGD(
        params, lr=cfg["learning_rate"], momentum=0.9, weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["min_lr"]
    )
    head_optimizer = torch.optim.AdamW(
        verifier.parameters(), lr=cfg["verifier_lr"], weight_decay=1e-4
    )
    for epoch in range(cfg["epochs"]):
        rng = np.random.RandomState(seed + 3001 + epoch)
        for step in range(steps):
            update = epoch * steps + step
            if update <= 30:
                optimizer.param_groups[0]["lr"] = cfg["learning_rate"] * (
                    0.01 + 0.99 * update / 30
                )
            batch, pairs = next(sampler)
            records = [rows[i] for i in batch]
            y = torch.tensor([groups[r["group"]] for r in records], device=device)
            ids = torch.tensor([i for r in records for i in r["ids"]], device=device)
            frames = torch.tensor(
                [i for i in batch for _ in rows[i]["ids"]], device=device
            )
            optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            out = model(*inputs(records, device, True))
            loss = criterion(
                out, y, ids, frames, torch.tensor(pairs, device=device), model.neck
            )
            loss = loss + online_objective(
                verifier, out[1], F.normalize(out[0], dim=-1), y, rng
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            torch.nn.utils.clip_grad_norm_(verifier.parameters(), 5.0)
            head_optimizer.step()
        scheduler.step()
        print(f"Epoch {epoch+1}  last batch loss {loss.item():.4f}", flush=True)
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(model=model.state_dict(), verifier=verifier.state_dict(), config=cfg),
        args.save,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/mrha.yml"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--save", type=Path, required=True)
    train(p.parse_args())
