# RadAug

Data augmentations for 3D medical image segmentation and object detection in radiology that run on CPU and GPU.

The package only is implemented using PyTorch needing no other runtime dependency. The augmentations run on whatever device the input image lives on.
The implemented data augmentations are based on [batchgenerators](https://github.com/MIC-DKFZ/batchgenerators) and [RadYOLO](https://github.com/FraunhoferMEVIS/RadYOLO).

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
`Contrast`, `LowResolution`, `Gamma`, `GIN` ([Ouyang et al., 2023](https://doi.org/10.1109/TMI.2022.3224067)),
`ChannelDropout`.

Intensity augmentations that act per channel have a `synchronize_channels` option (one random draw for all channels, or an independent one per channel).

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

For speed and low memory use, augmentations **modify their inputs in place** wherever possible (the original image is normally not needed after augmentation in training).

### Half precision

Images may be `float16` or `bfloat16`, which halves the memory traffic.
Every augmentation keeps the image dtype (masks stay integer, boxes stay float32) and computes in it.
The speed-up is a **GPU effect**: PyTorch's CPU kernels for half precision are usually much slower than float32, so use float32 on the CPU.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ty check
```

The `scripts/` folder contains a visual sanity check and speed benchmarks for the augmentations,
see [scripts/README.md](scripts/README.md).

## Disclaimer

The software is not qualified for use as a medical product or as part thereof. Provided 'as is' without specific verification or validation.

## License

RadAug is licensed under the \<todo> license.

## Contact

Kai Geissler, kai.geissler\<at>mevis.fraunhofer.de, Fraunhofer Institute for Digital Medicine MEVIS, Germany
