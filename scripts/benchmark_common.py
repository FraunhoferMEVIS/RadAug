"""Shared code of the benchmark scripts (inputs, timing, CSV output, metadata, CLI).

The scripts ``benchmark_augmentations.py`` (radaug) and ``benchmark_batchgeneratorsv2.py`` write
CSV files with identical columns so that their results can be joined on ``volume_size`` and
``augmentation``:

    library, device, dtype (image dtype), volume_size, augmentation, status, repeats, mean_s,
    std_s (sample standard deviation, n-1), min_s, max_s, peak_extra_gpu_mem_mb (GPU only: peak
    allocation on top of the inputs)

Next to each of these files a ``*_runs.csv`` file holds the individual timed runs (one row per run:
the first six columns above identify the case, then ``run`` (0-based), ``seed`` and ``time_s``).

For every device and volume size, ``--repeats`` timed runs follow ``--warmup`` untimed runs. Every
run uses a different seed, so the spread includes the variation caused by random parameters. On
CUDA the device is synchronised before and after each timed call. Out-of-memory errors and other
failures are recorded in the ``status`` column instead of aborting the run; rows are written as
the benchmark progresses.
"""

from __future__ import annotations

import csv
import ctypes
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if sys.platform == "win32":
    import winreg

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

COLUMNS = (
    "library",
    "device",
    "dtype",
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
RUN_COLUMNS = (*COLUMNS[:5], "run", "seed", "time_s")  # case identification + one timed run
MIB = 2**20
SMALLEST_SIZE = 16  # used to list the available augmentations without building large inputs


# ------------------------------------------------------------------------------------- inputs


class Inputs(NamedTuple):
    """CPU test data: image, boxes ``(N, 6)`` (xyz min/max), labels and instance masks."""

    image: torch.Tensor
    boxes: torch.Tensor
    labels: torch.Tensor
    masks: torch.Tensor


def make_inputs(
    size: int,
    channels: int,
    instances: int,
    seed: int,
    dtype: torch.dtype = torch.float32,
) -> Inputs:
    """Random ``(channels, size, size, size)`` volume with cuboid instances (boxes + masks).

    The image has the given dtype; masks (uint8), boxes and labels are unaffected.
    """
    generator = torch.Generator().manual_seed(seed)
    image = torch.randn(channels, size, size, size, generator=generator).to(dtype)
    masks = torch.zeros(instances, size, size, size, dtype=torch.uint8)
    boxes = []
    for i in range(instances):
        extent = torch.randint(max(1, size // 8), max(2, size // 4 + 1), (3,), generator=generator)
        low = torch.tensor(
            [int(torch.randint(0, size - int(e) + 1, (1,), generator=generator)) for e in extent]
        )
        high = low + extent
        boxes.append([*low.tolist(), *high.tolist()])
        masks[i, low[2] : high[2], low[1] : high[1], low[0] : high[0]] = 1
    return Inputs(
        image,
        torch.tensor(boxes, dtype=torch.float32),
        torch.arange(instances),
        masks,
    )


# ------------------------------------------------------------------------------------ timing


@dataclass(frozen=True)
class Runner:
    """One benchmark case. ``setup`` (not timed) prepares the state that ``run`` (timed) uses."""

    run: Callable[[Any], object]
    setup: Callable[[], Any] = lambda: None


def seed_everything(seed: int) -> None:
    """Seed torch (and numpy, which ``batchgeneratorsv2`` uses for some random draws)."""
    torch.manual_seed(seed)
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        return
    np.random.seed(seed % 2**32)  # noqa: NPY002 - batchgeneratorsv2 draws from the global state


def time_once(runner: Runner, device: torch.device) -> float:
    """Wall-clock seconds of one ``run`` (the device is synchronised before and after)."""
    state = runner.setup()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    runner.run(state)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def measure(
    library: str,
    name: str,
    runner: Runner,
    device: torch.device,
    dtype: str,
    size: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> tuple[dict[str, object], list[float]]:
    """Time one case; return its aggregate CSV row and the individual run times in seconds.

    Failures become a ``status`` entry (and no run times).
    """
    row: dict[str, object] = dict.fromkeys(COLUMNS, "")
    row |= {
        "library": library,
        "device": device.type,
        "dtype": dtype,
        "volume_size": size,
        "augmentation": name,
        "repeats": repeats,
    }
    times: list[float] = []
    peak_extra: float | None = None
    status = "ok"
    try:
        with torch.no_grad():
            for i in range(warmup):
                seed_everything(seed - 1 - i)
                time_once(runner, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                baseline = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            for i in range(repeats):
                seed_everything(seed + i)
                times.append(time_once(runner, device))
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
        if peak_extra is not None:
            row["peak_extra_gpu_mem_mb"] = f"{peak_extra:.1f}"
    return row, times


# --------------------------------------------------------------------------------- metadata


def describe_cpu() -> dict[str, object]:
    """CPU model name and thread counts (best effort; falls back to ``platform.processor()``)."""
    name = None
    if sys.platform == "win32":
        with suppress(OSError):
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
    elif sys.platform == "darwin":
        with suppress(OSError, subprocess.SubprocessError):
            name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],  # noqa: S607
                capture_output=True,
                text=True,
                check=True,
            ).stdout
    else:
        with suppress(OSError):
            for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                if line.startswith("model name"):
                    name = line.partition(":")[2]
                    break
    return {
        "name": " ".join((name or platform.processor() or "unknown").split()),
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }


GIB = 2**30


def total_memory_bytes() -> int | None:
    """Installed physical memory in bytes, or ``None`` if the OS does not tell."""
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            return None

    class MemoryStatus(ctypes.Structure):  # MEMORYSTATUSEX
        _fields_ = (
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        )

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
    return status.ullTotalPhys


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    devices: list[torch.device],
    libraries: dict[str, str],
) -> None:
    """Record the environment and settings next to the CSV files."""
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "libraries": libraries,
        "cpu": describe_cpu(),
        "memory_gib": round((total_memory_bytes() or 0) / GIB, 1) or None,
        "cuda_devices": [torch.cuda.get_device_name(d) for d in devices if d.type == "cuda"],
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    path.write_text(json.dumps(meta, indent=2))


# ------------------------------------------------------------------------------------- driver


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by all benchmark scripts."""
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 384], help="cube edge")
    parser.add_argument("--repeats", type=int, default=10, help="timed runs per measurement")
    parser.add_argument("--warmup", type=int, default=2, help="untimed runs before timing")
    parser.add_argument("--channels", type=int, default=2, help="image channels")
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="image dtype (masks and boxes are unaffected); half precision pays off on GPU",
    )
    parser.add_argument("--instances", type=int, default=4, help="boxes / instance masks")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first timed run")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch default)")
    parser.add_argument(
        "--per-channel", action="store_true", help="also time the unsynchronised variants"
    )
    parser.add_argument("--only", nargs="+", metavar="NAME", help="benchmark only these cases")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results"), help="output folder")
    parser.add_argument("--list", action="store_true", help="list the case names and exit")


def run_benchmark(
    args: argparse.Namespace,
    *,
    library: str,
    library_version: str,
    devices: list[torch.device],
    csv_name: Callable[[torch.device], str],
    make_data: Callable[[int, torch.device], Any],
    make_runners: Callable[[Any], dict[str, Runner]],
) -> None:
    """Run all cases for all devices and sizes and write two CSV files per device.

    One file holds the aggregates per case, the ``*_runs.csv`` file the individual timed runs.

    ``make_data(size, device)`` creates the inputs; ``make_runners(data)`` returns the named cases.
    """
    cpu = torch.device("cpu")
    names = list(make_runners(make_data(SMALLEST_SIZE, cpu)))
    if args.list:
        print("\n".join(names))
        return
    unknown = set(args.only or []) - set(names)
    if unknown:
        sys.exit(f"unknown case(s) {sorted(unknown)}; choose from {names}")
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.dtype != "float32" and any(d.type == "cpu" for d in devices):
        print(
            f"note: {args.dtype} on the CPU is usually much slower than float32 in PyTorch "
            "(few CPUs have native half precision kernels); the speed-up is a GPU effect."
        )
    args.out.mkdir(parents=True, exist_ok=True)
    write_metadata(args.out / f"metadata_{library}.json", args, devices, {library: library_version})
    for device in devices:
        path = args.out / csv_name(device)
        runs_path = path.with_name(f"{path.stem}_runs{path.suffix}")
        with path.open("w", newline="") as handle, runs_path.open("w", newline="") as runs_handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            runs_writer = csv.DictWriter(runs_handle, fieldnames=RUN_COLUMNS)
            runs_writer.writeheader()
            for size in args.sizes:
                print(f"\n== {library}, {device.type}, {args.dtype}, {args.channels} x {size}^3 ==")
                data = make_data(size, device)
                runners = make_runners(data)
                for name, runner in runners.items():
                    if args.only and name not in args.only:
                        continue
                    row, times = measure(
                        library,
                        name,
                        runner,
                        device,
                        args.dtype,
                        size,
                        args.repeats,
                        args.warmup,
                        args.seed,
                    )
                    writer.writerow(row)
                    runs_writer.writerows(
                        {
                            **{column: row[column] for column in COLUMNS[:5]},
                            "run": i,
                            "seed": args.seed + i,
                            "time_s": f"{time:.9f}",
                        }
                        for i, time in enumerate(times)
                    )
                    handle.flush()
                    runs_handle.flush()
                    detail = (
                        f"{float(str(row['mean_s'])):.4f} s +- {float(str(row['std_s'])):.4f}"
                        if row["status"] == "ok"
                        else row["status"]
                    )
                    print(f"{name:40s} {detail}")
                del data, runners
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        print(f"wrote {path} and {runs_path.name}")
