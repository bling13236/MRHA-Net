import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def edges_for(features, train, off, mask):
    per_image = [
        np.arange(off[i], off[i + 1])[mask[off[i] : off[i + 1]]]
        for i in range(len(train))
    ]
    by_group = {}
    for i, group in enumerate(train):
        by_group.setdefault(group, []).append(i)
    edges = []
    blocked_images = set()
    mutual_pairs = score_pass = 0
    for images in by_group.values():
        for ix, i in enumerate(images):
            ia = per_image[i]
            for j in images[ix + 1 :]:
                ib = per_image[j]
                if len(ia) < 2 or len(ib) < 2:
                    if len(ia):
                        blocked_images.add(i)
                    if len(ib):
                        blocked_images.add(j)
                    continue
                s = features[ia] @ features[ib].T
                right, left = s.argmax(1), s.argmax(0)
                for ai, bj in enumerate(right):
                    if left[bj] != ai:
                        continue
                    mutual_pairs += 1
                    score = float(s[ai, bj])
                    if score < 0.7:
                        continue
                    score_pass += 1
                    margin = min(
                        score - float(np.partition(s[ai], -2)[-2]),
                        score - float(np.partition(s[:, bj], -2)[-2]),
                    )
                    if margin >= 0.03:
                        edges.append((score, int(ia[ai]), int(ib[bj])))
    return edges, dict(
        eligible_crops=int(mask.sum()),
        mutual_candidate_pairs=mutual_pairs,
        similarity_pass_pairs=score_pass,
        margin_pass_pairs=len(edges),
        images_in_pairs_without_two_alternatives=len(blocked_images),
    )


def labels_from_edges(edges, image_for, groups):
    parent = list(range(len(image_for)))
    images = [{int(i)} for i in image_for]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    accepted, conflicts = [], 0
    for score, a, b in sorted(edges, reverse=True):
        a, b = int(a), int(b)
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if images[ra] & images[rb]:
            conflicts += 1
            continue
        parent[rb] = ra
        images[ra] |= images[rb]
        accepted.append((a, b))
    comps = {}
    for a, b in accepted:
        for x in (a, b):
            comps.setdefault(find(x), set()).add(x)
    by_group = {}
    for comp in comps.values():
        gid = groups[next(iter(comp))]
        assert all(groups[x] == gid for x in comp)
        assert len({image_for[x] for x in comp}) == len(comp)
        by_group.setdefault(gid, []).append(sorted(comp))
    labels = np.full(len(image_for), -1, dtype=np.int64)
    classes = 0
    for gid, cc in sorted(by_group.items()):
        for comp in sorted(cc, key=lambda x: x[0]):
            labels[comp] = classes
            classes += 1
    return labels, dict(
        candidate_edges=len(edges),
        accepted_edges=len(accepted),
        rejected_conflict_merges=conflicts,
        pseudo_classes=classes,
    )


def associate(rows):
    """Match training anchors to retained crops by coordinates only."""
    features = []
    groups = []
    offsets = [0]
    mapping = []
    for row in rows:
        start = len(features)
        selected = []
        for p in sorted(row["person_instances"], key=lambda p: -p["score"]):
            if p["score"] < 0.45:
                continue
            x, y, u, v = p["box"]
            x0, y0, x1, y1 = row.get("roi", (-np.inf, -np.inf, np.inf, np.inf))
            if not (x0 <= (x + u) / 2 <= x1 and y0 <= (y + v) / 2 <= y1):
                continue
            area = (u - x) * (v - y)
            duplicate = False
            for a, b, c, d in selected:
                other = (c - a) * (d - b)
                inter = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
                if inter >= min(0.5 * (area + other - inter), 0.7 * min(area, other)):
                    duplicate = True
                    break
            if not duplicate:
                selected.append(p["box"])
                features.append(p["feature"])
        mapping.append(
            [
                next(
                    (
                        start + i
                        for i, b in enumerate(selected)
                        if max(abs(a - c) for a, c in zip(box, b)) < 0.02
                    ),
                    -1,
                )
                for box in row["boxes"]
            ]
        )
        offsets.append(len(features))
        groups.append(row["group"])
    if not features:
        raise ValueError("Training requires anchor descriptors")
    f = F.normalize(torch.as_tensor(np.asarray(features), dtype=torch.float32), dim=1)
    offsets = np.array(offsets)
    images = np.repeat(np.arange(len(rows)), np.diff(offsets))
    edges, _ = edges_for(f.numpy(), groups, offsets, np.ones(len(f), bool))
    labels, info = labels_from_edges(edges, images, np.array(groups)[images])
    if not info["pseudo_classes"]:
        raise ValueError("No cross-image member matches")
    classes = info["pseudo_classes"]
    prototypes = torch.zeros(classes, f.shape[1])
    ok = labels >= 0
    prototypes.index_add_(0, torch.as_tensor(labels[ok]), f[ok])
    cannot = torch.zeros(classes, classes, dtype=torch.bool)
    for row, index in zip(rows, mapping):
        row["ids"] = [int(labels[j]) if j >= 0 else -1 for j in index]
        known = torch.tensor([i for i in row["ids"] if i >= 0], dtype=torch.long)
        cannot[known[:, None], known[None, :]] = True
    cannot.fill_diagonal_(False)
    return F.normalize(prototypes, dim=1), cannot


def triplet(x, pos, neg):
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return x.sum() * 0
    d = torch.cdist(x, x)
    return F.relu(
        0.3
        + d.masked_fill(~pos, -torch.inf).amax(1)[valid]
        - d.masked_fill(~neg, torch.inf).amin(1)[valid]
    ).mean()


def classify(logits, y, allowed=None):
    positive = F.one_hot(y, logits.shape[1]).bool()
    if allowed is None:
        allowed = torch.ones_like(positive)
    neg = allowed & ~positive
    valid = neg.any(1)
    if not valid.any():
        return logits.sum() * 0
    logp = logits.masked_fill(~allowed, -torch.inf).log_softmax(1)
    smooth = -logp.masked_fill(~neg, 0).sum(1) / neg.sum(1).clamp_min(1)
    return (0.9 * -logp[positive] + 0.1 * smooth)[valid].mean()


class Supervision(nn.Module):
    def __init__(self, groups, prototypes, cannot):
        super().__init__()
        self.shared = nn.Linear(768, groups, bias=False)
        self.local = nn.Sequential(
            nn.BatchNorm1d(768), nn.Linear(768, groups, bias=False)
        )
        self.person = nn.Sequential(
            nn.BatchNorm1d(768), nn.Linear(768, len(prototypes), bias=False)
        )
        self.register_buffer("cannot", cannot)
        self.register_buffer("allowed", (prototypes @ prototypes.T < 0.7) | cannot)
        self.allowed.fill_diagonal_(True)

    def forward(self, out, y, ids, frames, pairs, neck):
        z, _, g, l, f = out
        same = y[:, None] == y

        def group(logits, x):
            return classify(logits, y) + triplet(x, same, ~same)

        loss = 0.5 * group(self.shared(z), g + l) + group(self.local(l), l)
        aux = F.batch_norm(
            g, None, None, neck.weight, neck.bias, training=True, eps=neck.eps
        )
        loss = loss + 0.5 * group(self.shared(aux), g)
        valid = ids >= 0
        if valid.sum() >= 2:
            x, t, idx = f[valid], ids[valid], frames[valid]
            pos = (t[:, None] == t) & (idx[:, None] != idx)
            neg = self.cannot[t[:, None], t]
            loss = (
                loss
                + classify(self.person(x), t, self.allowed[t])
                + triplet(x, pos, neg)
            )
        a, b = pairs.T
        return loss + (1 - F.cosine_similarity(f[a], f[b])).mean()
