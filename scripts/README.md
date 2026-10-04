# Scripts

Helper scripts to check and measure the augmentations. Run them from the repository root with
`uv run scripts/<name>.py`. Their outputs (`augmentation_samples/`, `benchmark_results/`) are
ignored by git. `matplotlib` is part of the `dev` dependency group, so `uv sync` installs it.

| Script | Purpose |
|---|---|
| `visualize_augmentations.py` | one image per augmentation to inspect its effect |
| `benchmark_augmentations.py` | execution time of every augmentation on CPU and GPU |
| `benchmark_batchgeneratorsv2.py` | the same benchmark for batchgeneratorsv2 (CPU), for comparison |
| `benchmark_common.py` | shared code of the benchmark scripts (not run directly) |

## Visual sanity check

`visualize_augmentations.py` writes one PNG per augmentation (and one for the default pipeline) to
`augmentation_samples/`. It augments a synthetic two-channel phantom (lesions with boxes and masks,
an L-shaped orientation marker) several times with probability 1. Each row shows four axial slices,
a coronal and a sagittal slice with the boxes and mask contours overlaid, plus the intensity
histogram against the original; the number of kept boxes is in the row label.

```bash
uv run scripts/visualize_augmentations.py                       # all augmentations
uv run scripts/visualize_augmentations.py --only zoom rotation --samples 6 --seed 1
uv run scripts/visualize_augmentations.py --device cuda         # run the augmentations on the GPU
```

## Benchmark

`benchmark_augmentations.py` times every augmentation (probability 1, default parameters) on random
multi-channel volumes with boxes and masks, on CPU and GPU. For each device and volume size it
writes the mean and standard deviation of the execution time (and min/max, and the peak extra GPU
memory) to `benchmark_results/benchmark_cpu.csv` and `benchmark_gpu.csv`. Next to them,
`metadata_radaug.json` records the environment: Python, torch and CUDA versions, the CPU (model,
cores, threads), the RAM (size, type, speed and modules where the OS exposes them) and the GPU.

```bash
uv run scripts/benchmark_augmentations.py                               # 128^3, 256^3, 384^3 on CPU and GPU
uv run scripts/benchmark_augmentations.py --sizes 128 256 --repeats 5
uv run scripts/benchmark_augmentations.py --devices cuda                # GPU only (or: --devices cpu)
uv run scripts/benchmark_augmentations.py --per-channel                 # also the unsynchronised variants
uv run scripts/benchmark_augmentations.py --devices cuda --dtype float16   # half precision (GPU)
uv run scripts/benchmark_augmentations.py --list                        # names of the cases
```

How the measurement works:

* Every case runs `--warmup` untimed and then `--repeats` timed calls of `apply`. Each run uses a
  different seed, so the spread includes the variation of the random parameters. On CUDA the device
  is synchronised before and after each call.
* The inputs are created beforehand (no host-to-device transfer in the timings). The augmentations
  work in place, so each timed run gets a fresh copy of the data that is made outside the timed
  region.
* Out-of-memory errors and other failures are written to the `status` column instead of aborting
  the run; rows are written as the benchmark progresses.
* `--dtype float16` (or `bfloat16`) uses half-precision images; the dtype is a column in the CSV.
  Half precision only pays off on the GPU, on the CPU it is usually much slower than float32.
* The timings of a busy machine vary a lot between runs: use more `--repeats` and compare the
  `min_s` column when comparing runs.

CSV columns: `library, device, dtype, volume_size, augmentation, status, repeats, mean_s, std_s`
(sample standard deviation, n-1)`, min_s, max_s, peak_extra_gpu_mem_mb` (GPU only: peak allocation
on top of the inputs).

Example (RTX 4070 Ti, 256^3 volume, 2 channels, 4 instance masks): float16 compared to float32 makes
rotation, noise, brightness, contrast and GIN 1.7-2x faster and gamma 5x, and cuts their peak memory
by a third to a half. Zoom (uint8 masks are unaffected) and blur (cuDNN has no fast half-precision
convolution for a single channel) gain only 1.1-1.3x; cutout, mirror, channel dropout and min box
extent touch little data and do not change.

### Comparison with batchgeneratorsv2

`benchmark_batchgeneratorsv2.py` is the CPU counterpart for
[batchgeneratorsv2](https://github.com/MIC-DKFZ/batchgeneratorsv2): same volumes, case names,
parameters, CSV columns and timing procedure, writing `benchmark_batchgeneratorsv2_cpu.csv`. The two
result files can be joined on `volume_size` and `augmentation`. The library is installed through a
separate dependency group:

```bash
uv run --group compare scripts/benchmark_batchgeneratorsv2.py
uv run --group compare scripts/benchmark_batchgeneratorsv2.py --sizes 128 256 --repeats 5
```

The docstring of the script lists how each case maps to batchgeneratorsv2. Differences to keep in
mind when comparing:

* GIN, channel dropout, min box extent and bounding boxes do not exist in batchgeneratorsv2.
* batchgeneratorsv2 transforms one segmentation label map, radaug transforms `--instances` binary
  instance masks plus boxes (use `--instances 1` for radaug to narrow the gap).
* Zoom and rotation resample once onto the output grid in batchgeneratorsv2, radaug rescales and
  then crops or pads.
* batchgeneratorsv2 draws the cutout rectangles independently per channel.
* batchgeneratorsv2 does not support all transforms in float16 (`--dtype float16` records those
  cases as `error:RuntimeError`).
