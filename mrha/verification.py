import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(768, 32, bias=False)
        self.member = nn.Sequential(nn.LayerNorm(132), nn.Linear(132, 64), nn.GELU())
        self.compare = nn.Sequential(nn.Linear(132, 32), nn.GELU())
        self.output = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, bank, a, b):
        xa, xb = bank["x"][a], bank["x"][b]
        ea, eb = bank["evidence"][a], bank["evidence"][b]
        va, vb = bank["valid"][a], bank["valid"][b]
        aa = self.member(torch.cat((self.projection(xa).flatten(2), ea), 2))
        bb = self.member(torch.cat((self.projection(xb).flatten(2), eb), 2))
        aa, bb = F.normalize(aa, dim=-1), F.normalize(bb, dim=-1)
        s = torch.bmm(aa, bb.transpose(1, 2)) / 0.1
        s = s.masked_fill(~(va[:, :, None] & vb[:, None, :]), -1e4)
        # A null column/row allows unmatched evidence. Mutual soft support
        # limits many-to-one matches, without inventing member labels.
        ra = torch.cat((s, s.new_zeros(len(s), s.shape[1], 1)), 2).softmax(2)[:, :, :-1]
        rb = torch.cat((s, s.new_zeros(len(s), 1, s.shape[2])), 1).softmax(1)[:, :-1, :]
        mutual = (ra * rb).clamp_min(1e-12).sqrt() * (va[:, :, None] & vb[:, None, :])
        ma = mutual.sum(2)
        mb = mutual.sum(1)
        ab = torch.bmm(mutual, bb) / ma[:, :, None].clamp_min(1e-6)
        ba = torch.bmm(mutual.transpose(1, 2), aa) / mb[:, :, None].clamp_min(1e-6)

        def summarize(x, matched, confidence, evidence, valid):
            z = self.compare(
                torch.cat(
                    (
                        (x - matched).abs(),
                        x * matched,
                        confidence[:, :, None],
                        evidence[:, :, :3],
                    ),
                    2,
                )
            )
            avg = (z * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(
                1
            )
            maximum = z.masked_fill(~valid[:, :, None], -1e4).amax(1)
            maximum = torch.where(
                valid.any(1)[:, None], maximum, torch.zeros_like(maximum)
            )
            return torch.cat((avg, maximum), 1)

        left = summarize(aa, ab, ma, ea, va)
        right = summarize(bb, ba, mb, eb, vb)
        # Exact swap symmetry; no candidate rank or source filename input.
        pooled = torch.cat(((left + right) / 2, (left - right).abs()), 1)
        result = self.output(pooled).flatten()
        return torch.where(va.any(1) & vb.any(1), result, torch.zeros_like(result))


def online_objective(head, bank, z, targets, rng):

    labels = targets.detach().cpu().numpy()
    pairs = []
    ys = []
    with torch.no_grad():
        mask = bank["valid"].float()
        coarse = (bank["x"] * mask[:, :, None, None]).sum(1) / mask.sum(1)[
            :, None, None
        ].clamp_min(1)
        coarse = F.normalize(coarse.flatten(1), dim=1)
        cs = (coarse @ coarse.T).cpu().numpy()
        gs = (z.detach() @ z.detach().T).cpu().numpy()
    for a in range(len(labels)):
        pp = np.flatnonzero((labels == labels[a]) & (np.arange(len(labels)) != a))
        nn = np.flatnonzero(labels != labels[a])
        hard = np.unique(
            np.r_[
                nn[np.argsort(-cs[a, nn], kind="stable")[:8]],
                nn[np.argsort(-gs[a, nn], kind="stable")[:8]],
            ]
        )
        donors = np.r_[rng.choice(pp), rng.choice(hard, 4, replace=False)]
        rng.shuffle(donors)
        pairs.extend((a, int(b)) for b in donors)
        ys.append(labels[donors] == labels[a])
    ids = torch.tensor(pairs, device=z.device)
    yy = torch.as_tensor(np.array(ys), device=z.device, dtype=torch.float)
    logits = head(bank, ids[:, 0], ids[:, 1]).reshape(-1, 5)
    ce = F.cross_entropy(logits, yy.argmax(1), label_smoothing=0.1)
    bce = F.binary_cross_entropy_with_logits(logits, yy)
    cos = (z[ids[:, 0]] * z[ids[:, 1]]).sum(1).reshape(-1, 5)
    ranking = F.cross_entropy((cos + 0.1 * torch.tanh(logits / 2)) / 0.05, yy.argmax(1))
    aux = 0.1 * (ce + 0.1 * bce + ranking)
    return aux


def rerank(features, bank, verifier, query, gallery):
    """Return gallery indices for each query. Query and gallery must be disjoint."""
    z = F.normalize(features.double(), dim=-1)
    sim = z[query] @ z[gallery].T
    order = sim.argsort(dim=1, descending=True, stable=True)
    k = min(10, len(gallery))
    top = order[:, :k]
    a = query.repeat_interleave(k)
    b = gallery[top.flatten()]
    logits = torch.cat(
        [verifier(bank, i, j) for i, j in zip(a.split(256), b.split(256))]
    ).view_as(top)
    scores = sim.gather(1, top) + 0.1 * torch.tanh(logits / 2)
    order[:, :k] = top.gather(1, scores.argsort(dim=1, descending=True, stable=True))
    return gallery[order]
