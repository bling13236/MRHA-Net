# MRHA-Net

PyTorch core implementation for **Group Re-Identification under Low Detection Coverage in Consumer UAV Imagery for Public-Safety Monitoring**.

MRHA-Net recovers candidate members from object queries, estimates regional reliability from box overlap, aggregates members hierarchically, and verifies the first ten retrieval candidates through bidirectional matching.

## What is included

| File | Purpose |
| --- | --- |
| [recovery.py](mrha/recovery.py) | Query scoring head, rank distillation loss, candidate selection and exact box-union coverage |
| [model.py](mrha/model.py) | ViT-B/16 member encoder, aligned 7/4/5 regions, full-image context and group aggregation |
| [supervision.py](mrha/supervision.py) | Reciprocal matching, conflict-aware pseudo identities and training losses |
| [verification.py](mrha/verification.py) | Bidirectional verifier, hard negative sampling and top-10 reranking |
| [train_net.py](train_net.py) | Reference training entry point for prepared detector outputs |
| [mrha.yml](configs/mrha.yml) | Core settings for the UAV training recipe |

This compact implementation starts from frozen detector outputs. Dataset preparation, detector execution, teacher training and benchmark-specific evaluation are external. No images, annotations, split lists, checkpoints or experiment logs are distributed.

## Environment

Use Python 3.10 or newer and a PyTorch build compatible with your device.

```bash
python -m pip install -r requirements.txt
python train_net.py --help
```

## Prepare inputs

Use a JSON Lines manifest with one object per group image. Each box uses absolute pixel coordinates in the order `[left, top, right, bottom]`. Keep the original detector order. Supply your own training and evaluation partitions.

| Field | Contents |
| --- | --- |
| `image` | RGB image path relative to the manifest |
| `group` | Group identity, with a consistent type across training records |
| `roi` | Optional group rectangle. Defaults to the entire image |
| `person_instances` | List of detections with `box` and `score`. Training anchors with score at least 0.45 also require a fixed-length `feature` vector from a frozen crop encoder |
| `proposals` | List of candidates with `box`, detector `score`, source `view`, integer `query` index and scalar `recovery` logit |

**Recovery scores.** Extract the 256-dimensional decoder features entering the frozen detector's final classification head. Use the same query indices as the candidate boxes. Train `CandidateHead` separately on training images using `distillation_loss(logits, target, valid)`. Each argument has shape [batch, candidates]. The target is a teacher's within-image rank scaled to [0, 1], with the highest score mapped to 1. The Boolean mask excludes padding. Cache one raw logit per candidate before retrieval training. The retrieval trainer consumes these scores directly.

**Member supervision.** Compute anchor features on training crops only. The code normalizes the descriptors, matches members across images of the same group with reciprocal cosine similarity of at least 0.70 and a two-way margin of at least 0.03, and rejects merges that would put two observations from one image in the same identity. The 0.45 anchor threshold is independent of the 0.25 retrieval threshold.

## Train

Provide a ViT-B/16 ImageNet state dictionary with standard patch projection, class token, position embedding, transformer blocks and final normalization keys. The loader resizes the patch position grid to 16 by 8.

```bash
python train_net.py --config configs/mrha.yml \
  --train /path/to/train.jsonl \
  --pretrained /path/to/vit_base_patch16_224.pth \
  --save /path/to/mrha.pth
```

The default batch contains eight groups with four images per group. At least four groups must have cross-image pseudo-member pairs. Training uses a separate AdamW optimizer for the verifier and SGD for the retrieval network. The command saves the final retrieval and verifier parameters together.

## Retrieve

The following example ranks a small, disjoint gallery for a single query. Put the query first in a manifest followed by the gallery images. No anchor features or identity labels are needed here.

```python
from pathlib import Path
import torch
from train_net import prepare, inputs
from mrha.model import MRHANet
from mrha.verification import Verifier, rerank

device = "cuda" if torch.cuda.is_available() else "cpu"
state = torch.load("mrha.pth", map_location="cpu", weights_only=True)
cfg = state["config"]
model = MRHANet(cfg["epsilon"], cfg["beta"])
head = Verifier()
model.load_state_dict(state["model"])
head.load_state_dict(state["verifier"])
model.to(device).eval()
head.to(device).eval()

rows = prepare(Path("retrieval.jsonl"), cfg)
with torch.inference_mode():
    z, bank, *_ = model(*inputs(rows, device))
    query = torch.tensor([0], device=device)
    gallery = torch.arange(1, len(rows), device=device)
    order = rerank(z, bank, head, query, gallery)
print([rows[i]["image"] for i in order[0].tolist()])
```

For larger galleries, encode images in batches and pad member banks to the same member dimension before concatenation. Exclude self-matches before shortlisting.

## Scope and acknowledgments

The core model uses a 0.20 reliability floor and assigns 0.90 of the group mass to member crops when full-image context is available. If no crop survives recovery, the full image is encoded once and excluded from verifier evidence.

The training entry point simplifies sampling, augmentation and optimizer parameter groups, and saves the final epoch. Exact reproduction of benchmark scores also depends on the original data partitions, frozen detector and teacher outputs, and checkpoint selection protocol.

The implementation builds on ideas from [PB-SOT](https://github.com/CQRhinoZ/PBSOT), [FastReID](https://github.com/JDAI-CV/fast-reid), [Vision Transformer](https://github.com/google-research/vision_transformer) and [Mask DINO](https://github.com/IDEA-Research/MaskDINO).
