"""Member encoding and reliability-guided group aggregation."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

D = 768


class Block(nn.Module):
    """Pre-norm ViT block with an optional log prior on attention keys."""

    def __init__(self, drop):
        super().__init__()
        self.drop = float(drop)
        self.norm1 = nn.LayerNorm(D, eps=1e-6)
        self.norm2 = nn.LayerNorm(D, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(D, 3 * D), proj=nn.Linear(D, D)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(D, 4 * D), fc2=nn.Linear(4 * D, D)))

    def residual(self, x):
        if not self.training or not self.drop:
            return x
        keep = 1 - self.drop
        return x * x.new_empty(len(x), 1, 1).bernoulli_(keep) / keep

    def forward(self, x, prior=None):
        b, n, _ = x.shape
        q, k, v = (
            self.attn.qkv(self.norm1(x)).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4)
        )
        s = (q @ k.transpose(-2, -1)) / 8
        if prior is not None:
            s = s + prior[:, None, None, :]
        y = (s.softmax(-1) @ v).transpose(1, 2).reshape(b, n, D)
        x = x + self.residual(self.attn.proj(y))
        return x + self.residual(self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x)))))


def blocks(n):
    return nn.ModuleList(Block(0.1 * i / (n - 1)) for i in range(n))


class MemberEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, D, 16, 16)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.randn(1, 129, D) * 0.02)
        self.blocks = blocks(12)
        self.norm = nn.LayerNorm(D, eps=1e-6)
        self.module1 = nn.ModuleDict(
            dict(
                part_norm=nn.LayerNorm(D),
                local_proj=nn.Linear(D, D, bias=False),
                global_proj=nn.Linear(3 * D, D, bias=False),
                global_norm=nn.LayerNorm(D),
            )
        )
        with torch.no_grad():
            self.module1.local_proj.weight.copy_(torch.eye(D))
            self.module1.global_proj.weight.copy_(torch.eye(D).repeat(1, 3))

    def forward(self, crops, q):
        x = self.patch_embed.proj(crops).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1) + self.pos_embed
        for layer in self.blocks:
            x = checkpoint(layer, x, use_reentrant=False) if self.training else layer(x)
        grid = self.norm(x)[:, 1:].reshape(-1, 16, 8, D)
        parts = torch.stack([band.mean((1, 2)) for band in grid.split((7, 4, 5), 1)], 1)
        m = self.module1
        local = m.local_proj(m.part_norm(parts))
        weighted = local * (q / q.sum(-1, keepdim=True)).unsqueeze(-1)
        return m.global_norm(m.global_proj(weighted.flatten(1))), local

    def load_pretrained(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        state = {
            k: v
            for k, v in state.items()
            if k in self.state_dict() and not k.startswith("module1.")
        }
        pos = state["pos_embed"]
        if pos.shape[1] != 129:
            side = int((pos.shape[1] - 1) ** 0.5)
            grid = pos[:, 1:].reshape(1, side, side, D).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, (16, 8), mode="bilinear", align_corners=False)
            state["pos_embed"] = torch.cat(
                [pos[:, :1], grid.flatten(2).transpose(1, 2)], 1
            )
        missing, _ = self.load_state_dict(state, strict=False)
        if any(not k.startswith("module1.") for k in missing):
            raise ValueError(missing)


class Hierarchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = blocks(4)
        self.token = nn.Parameter(torch.zeros(1, 1, D))
        self.count_embed = nn.Parameter(torch.randn(160, 1, D) * 0.02)
        self.part = nn.Parameter(torch.zeros(3, D))
        self.member = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 32), nn.GELU(), nn.Linear(32, D)
        )
        nn.init.zeros_(self.member[-1].weight)
        nn.init.zeros_(self.member[-1].bias)
        self.norm = nn.LayerNorm(D, eps=1e-6)

    def forward(self, f, local, q, mass, count):
        b, n, _ = f.shape
        local = local + self.part + 0.1 * self.member(f).unsqueeze(2)
        x = torch.cat((f[:, :, None], local), 2).reshape(b * n, 4, D)
        within = F.pad(q, (1, 0), value=1).reshape(b * n, 4).log()
        for block in self.blocks[:2]:
            x = block(x, within)
        parts = x[:, 1:].reshape(b, n, 3, D).transpose(1, 2).reshape(b * 3, n, D)
        cls = self.token + self.count_embed[count.clamp_max(19) * 4 - 1]
        x = torch.cat((cls.repeat_interleave(3, 0), parts), 1)
        across = (
            (mass[..., None] * q * count[:, None, None])
            .transpose(1, 2)
            .reshape(b * 3, n)
        )
        bias = F.pad(across.clamp_min(1e-12).log(), (1, 0))
        for block in self.blocks[2:]:
            x = block(x, bias)
        return self.norm(x)[:, 0].reshape(b, 3, D).mean(1)


class MRHANet(nn.Module):
    def __init__(self, epsilon=0.2, beta=0.9):
        super().__init__()
        self.epsilon, self.beta = epsilon, beta
        self.encoder = MemberEncoder()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.group_embed = nn.Parameter(torch.randn(20, 1, D) * 0.02)
        self.blocks = blocks(4)
        self.norm = nn.LayerNorm(D, eps=1e-6)
        self.local = Hierarchy()
        self.neck = nn.BatchNorm1d(D)
        self.neck.bias.requires_grad_(False)

    def forward(self, crops, risks, images, fallback):
        """One variable-length crop tensor per group. Inputs are normalized RGB."""
        sizes = [len(x) for x in crops]
        count = images.new_tensor(sizes, dtype=torch.long)
        q = (1 - torch.cat(risks)).clamp(self.epsilon, 1)
        f, regions = self.encoder(torch.cat(crops), q)
        # Fallback uses the full frame once and contributes no verifier evidence.
        aux = [i for i, val in enumerate(fallback) if not val]
        if aux:
            whole, parts = self.encoder(images[aux], q.new_ones(len(aux), 3))
        items = []
        evidence = []
        valid = []
        tokens = []
        j = 0
        for a, l, r, empty in zip(
            f.split(sizes), regions.split(sizes), q.split(sizes), fallback
        ):
            n = len(a)
            mass = a.new_full((n,), (1 if empty else self.beta) / n)
            tokens.append(F.normalize(torch.cat((a[:, None], l), 1), dim=-1))
            evidence.append(torch.cat((r, mass[:, None]), 1))
            valid.append(torch.full((n,), not empty, dtype=torch.bool, device=a.device))
            if not empty:
                a = torch.cat((a, whole[j : j + 1]))
                l = torch.cat((l, parts[j : j + 1]))
                mass = F.pad(mass, (0, 1), value=1 - self.beta)
                r = F.pad(r, (0, 0, 0, 1), value=1)
                j += 1
            items.append((a, l, mass, r))
        a, l, mass, r = [
            pad_sequence(rows, batch_first=True, padding_value=1 if i == 3 else 0)
            for i, rows in enumerate(zip(*items))
        ]
        cls = self.cls_token + self.group_embed[count.clamp_max(19)]
        y = torch.cat((cls, a), 1)
        bias = F.pad((mass * count[:, None]).clamp_min(1e-12).log(), (1, 0))
        for layer in self.blocks:
            y = layer(y, bias)
        g = self.norm(y)[:, 0]
        local = self.local(a, l, r, mass, count)
        bank = dict(
            x=pad_sequence(tokens, True),
            evidence=pad_sequence(evidence, True),
            valid=pad_sequence(valid, True),
        )
        return self.neck(g + local), bank, g, local, f
