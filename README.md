# RadAug

Data augmentations for 3D medical image segmentation and object detection in radiology that run on CPU and GPU.

The package is implemented using PyTorch needing no other runtime dependencies. The augmentations run on whatever device the input image lives on.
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

### Calling augmentations and the `Sample` result

An augmentation is called with `apply(image, boxes, labels, masks)` or, equivalently, directly as
`augmentation(image, boxes, labels, masks)`. Only `image` is required. The result is a `Sample`, a
named tuple `(image, boxes, labels, masks)` that can be unpacked or accessed by name; targets that
were not passed come back as `None`. Geometric augmentations return the targets of the surviving
instances (boxes that leave the image are dropped from `boxes`, `labels` and `masks` together).

```python
sample = Mirror(prob=1.0)(image, boxes, labels, masks)
sample.image, sample.boxes  # access by name
image, boxes, labels, masks = sample  # or unpack

backup = sample.clone()  # a deep copy, as augmentations may modify their inputs (see below)
```

### Combining augmentations with `Compose`

`Compose` runs a sequence of augmentations in the given order and returns the final `Sample`.
Use it to build a custom pipeline; `Pipeline` is the ready-made one with a fixed order. Your own
augmentation only needs to subclass `Augmentation` and implement `apply`.

```python
from radaug import Compose, GaussianBlur, Mirror, Rotation

augment = Compose([Mirror(), Rotation(prob=0.3), GaussianBlur(prob=0.5)])
image, boxes, labels, masks = augment(image, boxes, labels, masks)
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
Every augmentation keeps the image dtype and computes in it; boxes keep their own floating point dtype and masks keep their dtype (bool or integer).
The speed-up is a **GPU effect**: PyTorch's CPU kernels for half precision are usually much slower than float32, so use float32 on the CPU.

## Development

```bash
uv sync
uv run pytest
uv run pytest --cov=radaug --cov-report=term-missing  # test coverage, with the uncovered lines
uv run ruff check
uv run ty check
```

The `scripts/` folder contains a visual sanity check and speed benchmarks for the augmentations,
see [scripts/README.md](scripts/README.md).

## Disclaimer

The software is not qualified for use as a medical product or as part thereof. Provided 'as is' without specific verification or validation.

## License

RadAug is licensed under the [Apache 2.0](LICENSE.txt) license.

## Contact

Kai Geissler, kai.geissler\<at>mevis.fraunhofer.de, Fraunhofer Institute for Digital Medicine MEVIS, Germany
