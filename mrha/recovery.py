import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def iou(a, b):
    return inter(a, b) / max(1e-8, area(a) + area(b) - inter(a, b))


def duplicate(a, b):
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    dist = ((a[0] + a[2] - b[0] - b[2]) / (2 * max(1, min(aw, bw)))) ** 2 + (
        (a[1] + a[3] - b[1] - b[3]) / (2 * max(1, min(ah, bh)))
    ) ** 2
    return (
        iou(a, b) >= 0.75
        and dist <= 0.04
        and min(aw, bw) / max(1, aw, bw) >= 0.7
        and min(ah, bh) / max(1, ah, bh) >= 0.7
    )


def clip(b, w, h):
    return [
        max(0, min(w, b[0])),
        max(0, min(h, b[1])),
        max(0, min(w, b[2])),
        max(0, min(h, b[3])),
    ]


def pool(proposals, visible, w, h, budget=24):
    persons = []
    for p in sorted(proposals, key=lambda p: (-p["score"], p["view"], p["query"])):
        b = p["box"]
        if (
            area(b) < 4
            or any(duplicate(b, v) for v in visible)
            or any(duplicate(b, q["box"]) for q in persons)
        ):
            continue
        persons.append(p)
    # Breadth first: keep up to half budget distinct person centers before
    # context variants; paired interleaving makes budgets nested.
    out = []
    for p in persons:
        b = p["box"]
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        context = clip(
            [
                cx - 0.6 * (b[2] - b[0]),
                cy - 0.6 * (b[3] - b[1]),
                cx + 0.6 * (b[2] - b[0]),
                cy + 0.6 * (b[3] - b[1]),
            ],
            w,
            h,
        )
        out.append(dict(p, kind="tight"))
        if iou(b, context) < 0.98:
            out.append(dict(p, box=context, kind="context1.2"))
        if len(out) >= budget:
            break
    return out[:budget]


def stable_rank(values):
    import numpy as np

    a = np.asarray(values)
    order = np.argsort(-a, kind="stable")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.linspace(1.0, 0.0, len(a)) if len(a) > 1 else 1.0
    return ranks


def _rectangle_union_area(rectangles):
    """Exact union area for a small set of axis-aligned rectangles."""
    if not rectangles:
        return 0.0
    x_edges = sorted({edge for rect in rectangles for edge in (rect[0], rect[2])})
    area = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        intervals = sorted(
            (top, bottom)
            for x1, top, x2, bottom in rectangles
            if x1 < right and x2 > left and bottom > top
        )
        covered = 0.0
        if intervals:
            start, end = intervals[0]
            for top, bottom in intervals[1:]:
                if top > end:
                    covered += end - start
                    start, end = top, bottom
                else:
                    end = max(end, bottom)
            covered += end - start
        area += (right - left) * covered
    return area


def _geometry_overlap_ratios(boxes_xywh, member_indices):
    """Return per-member, per-band box-overlap risk without using masks."""
    band_edges = (0.0, 7 / 16, 11 / 16, 1.0)
    selected = set(member_indices)
    results = {}
    for member_idx in member_indices:
        x, y, width, height = map(float, boxes_xywh[member_idx])
        x1, x2 = x, x + max(width, 0.0)
        y_edges = [y + max(height, 0.0) * edge for edge in band_edges]
        ratios = []
        for band in range(3):
            top, bottom = y_edges[band], y_edges[band + 1]
            band_area = max((x2 - x1) * (bottom - top), 1e-6)
            intersections = []
            for other_idx, other_box in enumerate(boxes_xywh):
                if other_idx == member_idx or other_idx not in selected:
                    continue
                ox, oy, ow, oh = map(float, other_box)
                left = max(x1, ox)
                right = min(x2, ox + max(ow, 0.0))
                overlap_top = max(top, oy)
                overlap_bottom = min(bottom, oy + max(oh, 0.0))
                if right > left and overlap_bottom > overlap_top:
                    intersections.append((left, overlap_top, right, overlap_bottom))
            ratios.append(min(1.0, _rectangle_union_area(intersections) / band_area))
        results[member_idx] = ratios
    return results


def recover(record, w, h, config):
    """Select xyxy crops in image coordinates, optionally inside a group ROI."""
    left, top, right, bottom = record.get("roi", (0, 0, w, h))

    def inside(p):
        x, y, u, v = p["box"]
        return left <= (x + u) / 2 <= right and top <= (y + v) / 2 <= bottom

    boxes = [
        p["box"]
        for p in record["person_instances"]
        if p["score"] >= config["tau"] and inside(p)
    ]
    if len(boxes) <= config["trigger"]:
        proposals = [p for p in record["proposals"] if inside(p)]
        candidates = [
            p for p in pool(proposals, boxes, w, h, 24) if p["kind"] == "tight"
        ]
        if candidates:
            d = stable_rank([p["score"] for p in candidates])
            r = stable_rank([p["recovery"] for p in candidates])
            size = np.clip([(p["box"][3] - p["box"][1]) / 32 for p in candidates], 0, 1)
            score = (0.7 * d + 0.3 * r) * (0.5 + 0.5 * size)
            boxes.extend(
                candidates[i]["box"]
                for i in np.argsort(-score, kind="stable")[: config["budget"]]
            )
    fallback = not boxes
    boxes = boxes or [[0, 0, w, h]]
    xywh = [[x, y, u - x, v - y] for x, y, u, v in boxes]
    risk = _geometry_overlap_ratios(xywh, range(len(boxes)))
    return boxes, list(risk.values()), fallback


class CandidateHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)


def distillation_loss(pred, target, valid):
    # Per-image normalization avoids giving larger pools more weight.
    point = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    point = ((point * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
    difference = target[:, :, None] - target[:, None, :]
    mask = valid[:, :, None] & valid[:, None, :] & (difference > 0)
    pair = F.softplus(-(pred[:, :, None] - pred[:, None, :]))
    pair = ((pair * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).mean()
    return point + pair
