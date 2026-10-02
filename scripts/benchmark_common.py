"""Shared code of the benchmark scripts (inputs, timing, CSV output, metadata, CLI).

The scripts ``benchmark_augmentations.py`` (radaug) and ``benchmark_batchgeneratorsv2.py`` write
CSV files with identical columns so that their results can be joined on ``volume_size`` and
``augmentation``:

    library, device, volume_size, augmentation, status, repeats, mean_s, std_s (sample standard
    deviation, n-1), min_s, max_s, peak_extra_gpu_mem_mb (GPU only: peak allocation on top of the
    inputs)

For every device and volume size, ``--repeats`` timed runs follow ``--warmup`` untimed runs. Every
run uses a different seed, so the spread includes the variation caused by random parameters. On
CUDA the device is synchronised before and after each timed call. Out-of-memory errors and other
failures are recorded in the ``status`` column instead of aborting the run; rows are written as
the benchmark progresses.
"""

from __future__ import annotations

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
SMALLEST_SIZE = 16  # used to list the available augmentations without building large inputs


# ------------------------------------------------------------------------------------- inputs


class Inputs(NamedTuple):
    """CPU test data: image, boxes ``(N, 6)`` (xyz min/max), labels and instance masks."""

    image: torch.Tensor
    boxes: torch.Tensor
    labels: torch.Tensor
    masks: torch.Tensor


def make_inputs(size: int, channels: int, instances: int, seed: int) -> Inputs:
    """Random ``(channels, size, size, size)`` volume with cuboid instances (boxes + masks)."""
    generator = torch.Generator().manual_seed(seed)
    image = torch.randn(channels, size, size, size, generator=generator)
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
    size: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> dict[str, object]:
    """Time one case and return a CSV row (failures become a ``status`` entry)."""
    row: dict[str, object] = dict.fromkeys(COLUMNS, "")
    row |= {
        "library": library,
        "device": device.type,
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
    return row


# --------------------------------------------------------------------------------- metadata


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
    """Run all cases for all devices and sizes and write one CSV per device.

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

    args.out.mkdir(parents=True, exist_ok=True)
    write_metadata(args.out / f"metadata_{library}.json", args, devices, {library: library_version})
    for device in devices:
        path = args.out / csv_name(device)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for size in args.sizes:
                print(f"\n== {library}, {device.type}, {args.channels} x {size}^3 ==")
                data = make_data(size, device)
                runners = make_runners(data)
                for name, runner in runners.items():
                    if args.only and name not in args.only:
                        continue
                    row = measure(
                        library, name, runner, device, size, args.repeats, args.warmup, args.seed
                    )
                    writer.writerow(row)
                    handle.flush()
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
        print(f"wrote {path}")
