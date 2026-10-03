# radaug

Data augmentations for 3D medical image segmentation and object detection that run on CPU and GPU.

Pure PyTorch (no other runtime dependency). The augmentations run on whatever device the input
image lives on.

These data augmentations are based on [batchgenerators](https://github.com/MIC-DKFZ/batchgenerators)
and [RadYOLO](https://github.com/FraunhoferMEVIS/RadYOLO).

## Usage

```python
import torch
from radaug import GIN, GaussianNoise, Pipeline, Zoom

image = torch.randn(2, 64, 96, 80, device="cuda")
boxes = torch.tensor([[10.0, 12, 8, 40, 50, 30]], device="cuda")
labels = torch.tensor([1], device="cuda")

# Parameters are keyword-only constructor arguments; see each class for the defaults.
zoom = Zoom(prob=1.0, min_zoom=0.8, max_zoom=1.2)
image, boxes, labels, masks = zoom.apply(image, boxes, labels)  # masks=None

image, *_ = GaussianNoise(prob=0.5, sigma_range=(0.0, 0.05)).apply(image)

# The default full pipeline; replace a step, or pass None to drop it.
pipeline = Pipeline(zoom=Zoom(prob=0.3), gin=GIN(prob=0.2), cutout=None)
image, boxes, labels, masks = pipeline.apply(image, boxes, labels)
```

## Augmentations

Geometric: `Zoom`, `Rotation`, `Cutout`, `Mirror`, `MinBoxExtent`.
Intensity: `GaussianNoise`, `GaussianBlur`, `MultiplicativeBrightness`, `AdditiveBrightness`,
`Contrast`, `LowResolution`, `Gamma`, `GIN`, `ChannelDropout`.
Each is a frozen, keyword-only dataclass whose fields are its parameters. Intensity augmentations
that act per channel have a `synchronize_channels` option (one random draw for all channels, or an
independent one per channel).

Notes:

* `Rotation` rotates the image in voxel space, so image and boxes stay consistent for non-cubic
  volumes, and it also rotates images without boxes or masks.
* `Cutout` guards against zero-sized cutouts on very small volumes.
* Patch extraction and centre cropping are not included.

## Conventions

| Input    | Shape / format                                                             |
|----------|----------------------------------------------------------------------------|
| `image`  | float `(C, D, H, W)`                                                       |
| `boxes`  | float `(N, 6)`, `[x1, y1, z1, x2, y2, z2]` in voxels (x ↔ W, y ↔ H, z ↔ D) |
| `labels` | `(N,)`                                                                     |
| `masks`  | per-instance `(N, D, H, W)`                                                |

`boxes`, `labels` and `masks` are optional and only used by geometric augmentations; intensity
augmentations pass them through untouched. Randomness comes from the global torch RNG
(`torch.manual_seed`).

### In-place operation

For speed and low memory use, augmentations **modify their inputs in place** wherever possible
(the original image is normally not needed after augmentation in training). Always continue with
the returned `Sample` and do not reuse the inputs; call `sample.clone()` (or `image.clone()`)
first if you need the original.

| Augmentation | Behaviour |
|---|---|
| `GaussianNoise`, `MultiplicativeBrightness`, `AdditiveBrightness`, `Contrast`, `Gamma`, `ChannelDropout`, `Cutout` | image modified in place and returned; no full-size temporaries |
| `GaussianBlur`, `LowResolution`, `GIN` | image modified in place, computed channel by channel (temporaries of one channel) |
| `Rotation` | returns a new image, uses the input as scratch space (do not reuse it); masks are rotated in place |
| `Zoom`, `Mirror` | return new image and mask tensors (the output size differs / a flip cannot be done in place) |
| boxes | updated in place by `Mirror` and `MinBoxExtent`; instances dropped by a filter produce new tensors |

### Half precision

Images may be `float16` or `bfloat16`: every augmentation keeps the image dtype (masks stay integer,
boxes stay float32) and computes in it, which halves the memory traffic. Where half precision would
be unsafe the computation is done carefully: GIN accumulates its norms in float32 (a half norm
overflows above 65504), the rotation grid is built in float32 before it is cast, and integer masks
are resampled natively instead of through float32.

The speed-up is a **GPU effect**: PyTorch's CPU kernels for half precision are usually much slower
than float32, so use float32 on the CPU.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ty check
```

The `scripts/` folder contains a visual sanity check and speed benchmarks for the augmentations,
see [scripts/README.md](scripts/README.md).
