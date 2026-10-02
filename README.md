# radaug

Data augmentations for 3D medical image segmentation and object detection that run on CPU and GPU.

Pure PyTorch (no other runtime dependency). The augmentations re-implement those of
[RadYOLO](../RadYOLO) and run on whatever device the input image lives on.

## Conventions

| Input    | Shape / format                                                                      |
|----------|-------------------------------------------------------------------------------------|
| `image`  | float `(C, D, H, W)`                                                                |
| `boxes`  | float `(N, 6)`, `[x1, y1, z1, x2, y2, z2]` in voxels (x ↔ W, y ↔ H, z ↔ D)          |
| `labels` | `(N,)`                                                                              |
| `masks`  | per-instance `(N, D, H, W)`                                                         |

`boxes`, `labels` and `masks` are optional and only used by geometric augmentations; intensity
augmentations pass them through untouched. Inputs are never modified in place. Randomness comes
from the global torch RNG (`torch.manual_seed`).

## Usage

```python
import torch
from radaug import GIN, GaussianNoise, Pipeline, Zoom

image = torch.randn(2, 64, 96, 80, device="cuda")
boxes = torch.tensor([[10.0, 12, 8, 40, 50, 30]], device="cuda")
labels = torch.tensor([1], device="cuda")

# Parameters are keyword-only constructor arguments; defaults match RadYOLO's config.yaml.
zoom = Zoom(prob=1.0, min_zoom=0.8, max_zoom=1.2)
image, boxes, labels, masks = zoom.apply(image, boxes, labels)  # masks=None

image, *_ = GaussianNoise(prob=0.5, sigma_range=(0.0, 0.05)).apply(image)

# RadYOLO's full pipeline and order; replace a step, or pass None to drop it.
pipeline = Pipeline(zoom=Zoom(prob=0.3), gin=GIN(prob=0.2), cutout=None)
image, boxes, labels, masks = pipeline.apply(image, boxes, labels)
```

## Augmentations

Geometric: `Zoom`, `Rotation`, `Cutout`, `Mirror`, `MinBoxExtent`.
Intensity: `GaussianNoise`, `GaussianBlur`, `MultiplicativeBrightness`, `AdditiveBrightness`,
`Contrast`, `LowResolution`, `Gamma`, `GIN`, `ChannelDropout`.
Each is a frozen, keyword-only dataclass whose fields are its parameters and whose defaults are RadYOLO's.

Differences from RadYOLO:

* `Rotation` rotates the image in voxel space, so image and boxes stay consistent for non-cubic
  volumes (RadYOLO rotates in normalised coordinates, which is only correct for cubes), and it also
  rotates images without boxes or masks.
* `Cutout` guards against zero-sized cutouts on very small volumes.
* Not included: RadYOLO's per-augmentation device routing and patch extraction / centre cropping.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ty check
```
