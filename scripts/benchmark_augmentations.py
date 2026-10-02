"""Benchmark the execution time of every augmentation on CPU and GPU.

Each augmentation (probability 1, default parameters) and the full pipeline is applied to a random
multi-channel volume with boxes, labels and instance masks. For every device and volume size the
time of ``apply`` is measured ``--repeats`` times after ``--warmup`` untimed runs; each run uses a
different seed, so the spread includes the variation caused by random parameters. On CUDA the
device is synchronised before and after every call. Input data is created beforehand, so
host-to-device transfer is not part of the timings.

One CSV per device is written to ``--out`` (``benchmark_cpu.csv``, ``benchmark_gpu.csv``) together
with ``metadata.json``. Rows are appended as the benchmark progresses; out-of-memory errors and
other failures are recorded in the ``status`` column instead of aborting the run.

CSV columns: device, volume_size, augmentation, status, repeats, mean_s, std_s (sample standard
deviation, n-1), min_s, max_s, peak_extra_gpu_mem_mb (GPU only: peak allocation on top of the
inputs).

Usage:
    uv run scripts/benchmark_augmentations.py                         # 128/256/384, CPU and GPU
    uv run scripts/benchmark_augmentations.py --sizes 128 256 --repeats 5
    uv run scripts/benchmark_augmentations.py --devices cuda --only zoom rotation gin
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from radaug import (
    GIN,
    AdditiveBrightness,
    ChannelDropout,
    Contrast,
    Cutout,
    Gamma,
    GaussianBlur,
    GaussianNoise,
    LowResolution,
    MinBoxExtent,
    Mirror,
    MultiplicativeBrightness,
    Pipeline,
    Rotation,
    Sample,
    Zoom,
)

if sys.platform == "win32":
    import winreg

if TYPE_CHECKING:
    from radaug import Augmentation

COLUMNS = (
    "device",
    "volume_size",
    "augmentation",
    "status",
    "repeats",
    "mean_s",
    "std_s",
    "min_s",
    "max_s",
    "peak_extra_gpu_mem_mb",
)
MIB = 2**20


# ------------------------------------------------------------------------------------- inputs


def make_inputs(
    size: int, channels: int, instances: int, seed: int, device: torch.device
) -> Sample:
    """Random ``(channels, size, size, size)`` volume with cuboid instances (boxes + masks)."""
    generator = torch.Generator().manual_seed(seed)
    image = torch.randn(channels, size, size, size, generator=generator)
    masks = torch.zeros(instances, size, size, size, dtype=torch.uint8)
    boxes = []
    for i in range(instances):
        extent = torch.randint(size // 8, size // 4 + 1, (3,), generator=generator)  # x, y, z
        low = torch.tensor(
            [int(torch.randint(0, size - int(e) + 1, (1,), generator=generator)) for e in extent]
        )
        high = low + extent
        boxes.append([*low.tolist(), *high.tolist()])
        masks[i, low[2] : high[2], low[1] : high[1], low[0] : high[0]] = 1
    return Sample(
        image.to(device),
        torch.tensor(boxes, dtype=torch.float32, device=device),
        torch.arange(instances, device=device),
        masks.to(device),
    )


# ------------------------------------------------------------------------------ augmentations


def build_augmentations(channels: int, per_channel: bool) -> dict[str, Augmentation]:
    """All augmentations at probability 1 (default parameters) plus the complete pipeline."""
    dropout = ChannelDropout(probabilities=(0.5,) * channels)
    augmentations: dict[str, Augmentation] = {
        "zoom": Zoom(prob=1.0),
        "rotation": Rotation(prob=1.0),
        "cutout": Cutout(prob=1.0),
        "mirror": Mirror(prob=1.0),
        "min_box_extent": MinBoxExtent(),
        "gaussian_noise": GaussianNoise(prob=1.0),
        "gaussian_blur": GaussianBlur(prob=1.0),
        "multiplicative_brightness": MultiplicativeBrightness(prob=1.0),
        "additive_brightness": AdditiveBrightness(prob=1.0),
        "contrast": Contrast(prob=1.0),
        "low_resolution": LowResolution(prob=1.0),
        "gamma": Gamma(prob=1.0),
        "gin": GIN(prob=1.0),
        "channel_dropout": dropout,
    }
    if per_channel:
        augmentations |= {
            "gaussian_noise_per_channel": GaussianNoise(prob=1.0, synchronize_channels=False),
            "gaussian_blur_per_channel": GaussianBlur(prob=1.0, synchronize_channels=False),
            "multiplicative_brightness_per_channel": MultiplicativeBrightness(
                prob=1.0, synchronize_channels=False
            ),
            "additive_brightness_per_channel": AdditiveBrightness(
                prob=1.0, synchronize_channels=False
            ),
            "contrast_per_channel": Contrast(prob=1.0, synchronize_channels=False),
            "low_resolution_per_channel": LowResolution(prob=1.0, synchronize_channels=False),
            "gamma_per_channel": Gamma(prob=1.0, synchronize_channels=False),
            "gin_per_channel": GIN(prob=1.0, synchronize_channels=False),
        }
    augmentations["pipeline_all_steps"] = Pipeline(
        zoom=Zoom(prob=1.0),
        rotation=Rotation(prob=1.0),
        cutout=Cutout(prob=1.0),
        mirror=Mirror(prob=1.0),
        noise=GaussianNoise(prob=1.0),
        blur=GaussianBlur(prob=1.0),
        multiplicative_brightness=MultiplicativeBrightness(prob=1.0),
        additive_brightness=AdditiveBrightness(prob=1.0),
        contrast=Contrast(prob=1.0),
        low_resolution=LowResolution(prob=1.0),
        gamma=Gamma(prob=1.0),
        gin=GIN(prob=1.0),
        channel_dropout=dropout,
    )
    return augmentations


# ------------------------------------------------------------------------------------ timing


def time_once(augmentation: Augmentation, sample: Sample, device: torch.device) -> float:
    """Wall-clock seconds of one ``apply`` call (device synchronised before and after)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    augmentation.apply(*sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def measure(
    name: str,
    augmentation: Augmentation,
    sample: Sample,
    device: torch.device,
    size: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> dict[str, object]:
    """Time one augmentation and return a CSV row (failures become a ``status`` entry)."""
    row: dict[str, object] = dict.fromkeys(COLUMNS, "")
    row |= {"device": device.type, "volume_size": size, "augmentation": name, "repeats": repeats}
    times: list[float] = []
    peak_extra: float | None = None
    status = "ok"
    try:
        for i in range(warmup):
            torch.manual_seed(seed - 1 - i)
            time_once(augmentation, sample, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(repeats):
            torch.manual_seed(seed + i)
            times.append(time_once(augmentation, sample, device))
        if device.type == "cuda":
            peak_extra = (torch.cuda.max_memory_allocated(device) - baseline) / MIB
    except (torch.cuda.OutOfMemoryError, MemoryError):
        status, times = "oom", []
    except Exception as error:  # noqa: BLE001 - keep a long experiment alive, record the failure
        traceback.print_exc()
        status, times = f"error:{type(error).__name__}", []
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    row["status"] = status
    if times:
        row |= {
            "mean_s": f"{statistics.fmean(times):.6f}",
            "std_s": f"{statistics.stdev(times) if len(times) > 1 else 0.0:.6f}",
            "min_s": f"{min(times):.6f}",
            "max_s": f"{max(times):.6f}",
        }
    if peak_extra is not None and times:
        row["peak_extra_gpu_mem_mb"] = f"{peak_extra:.1f}"
    return row


# ---------------------------------------------------------------------------------------- main


def _run(command: list[str]) -> str | None:
    """Stdout of ``command``, or ``None`` if it is unavailable or fails."""
    try:
        result = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, timeout=15, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def describe_cpu() -> dict[str, object]:
    """CPU model name and core counts (best effort; falls back to ``platform.processor()``)."""
    name: str | None = None
    physical: str | None = None
    if sys.platform == "win32":
        try:
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        except OSError:
            pass
        physical = _run(  # sum over sockets
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum",
            ]
        )
    elif sys.platform == "darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        physical = _run(["sysctl", "-n", "hw.physicalcpu"])
    else:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(errors="replace").splitlines():
                if line.startswith("model name"):
                    name = line.partition(":")[2]
                    break
        topology = _run(["lscpu", "-p=CORE,SOCKET"])
        if topology:
            physical = str(len({ln for ln in topology.splitlines() if not ln.startswith("#")}))
    return {
        "name": " ".join((name or platform.processor() or "unknown").split()),
        "physical_cores": int(physical) if physical and physical.isdigit() else None,
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }


def write_metadata(path: Path, args: argparse.Namespace, devices: list[torch.device]) -> None:
    """Record the environment and settings next to the CSV files."""
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": describe_cpu(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_devices": [torch.cuda.get_device_name(d) for d in devices if d.type == "cuda"],
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    path.write_text(json.dumps(meta, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 384], help="cube edge")
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--repeats", type=int, default=10, help="timed runs per measurement")
    parser.add_argument("--warmup", type=int, default=2, help="untimed runs before timing")
    parser.add_argument("--channels", type=int, default=2, help="image channels")
    parser.add_argument("--instances", type=int, default=4, help="boxes / instance masks")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first timed run")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch default)")
    parser.add_argument(
        "--per-channel", action="store_true", help="also time the unsynchronised variants"
    )
    parser.add_argument(
        "--only", nargs="+", metavar="NAME", help="benchmark only these augmentations"
    )
    parser.add_argument("--out", type=Path, default=Path("benchmark_results"), help="output folder")
    parser.add_argument("--list", action="store_true", help="list augmentation names and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    augmentations = build_augmentations(args.channels, args.per_channel)
    if args.list:
        print("\n".join(augmentations))
        return
    if args.only:
        unknown = set(args.only) - set(augmentations)
        if unknown:
            sys.exit(
                f"unknown augmentation(s) {sorted(unknown)}; choose from {list(augmentations)}"
            )
        augmentations = {k: v for k, v in augmentations.items() if k in args.only}
    if args.threads:
        torch.set_num_threads(args.threads)

    devices = [torch.device(d) for d in args.devices]
    if any(d.type == "cuda" for d in devices) and not torch.cuda.is_available():
        print("CUDA is not available, skipping the GPU benchmark", file=sys.stderr)
        devices = [d for d in devices if d.type != "cuda"]
    if not devices:
        sys.exit("no usable device")

    args.out.mkdir(parents=True, exist_ok=True)
    write_metadata(args.out / "metadata.json", args, devices)

    for device in devices:
        path = args.out / f"benchmark_{'gpu' if device.type == 'cuda' else 'cpu'}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for size in args.sizes:
                print(f"\n== {device.type}, {args.channels} x {size}^3 ==")
                sample = make_inputs(size, args.channels, args.instances, args.seed, device)
                for name, augmentation in augmentations.items():
                    row = measure(
                        name,
                        augmentation,
                        sample,
                        device,
                        size,
                        args.repeats,
                        args.warmup,
                        args.seed,
                    )
                    writer.writerow(row)
                    handle.flush()
                    detail = (
                        f"{float(str(row['mean_s'])):.4f} s +- {float(str(row['std_s'])):.4f}"
                        if row["status"] == "ok"
                        else row["status"]
                    )
                    print(f"{name:40s} {detail}")
                del sample
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
