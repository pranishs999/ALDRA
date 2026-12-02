#!/usr/bin/env python3
"""
Hardware-aware dependency installer for ALDRA.

CPU-only systems install the official CPU PyTorch wheel automatically.
For NVIDIA CUDA or AMD ROCm, pass the exact PyTorch wheel index URL
shown by the official PyTorch installation selector.

Examples:
    python install_dependencies.py
    python install_dependencies.py --torch-index-url https://download.pytorch.org/whl/cuXXX
    python install_dependencies.py --force-cpu
    python install_dependencies.py --dry-run
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
REQUIREMENTS_FILE = PROJECT_DIR / "requirements.txt"
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def run_command(command: list[str], dry_run: bool = False) -> None:
    """Run a command with the current Python interpreter."""

    print("\n$", " ".join(command))

    if dry_run:
        return

    subprocess.run(command, check=True)


def detect_nvidia_gpu() -> tuple[bool, str]:
    """Return true only when nvidia-smi can see a working NVIDIA driver/GPU."""

    executable = shutil.which("nvidia-smi")
    if executable is None:
        return False, "nvidia-smi was not found"

    result = subprocess.run(
        [
            executable,
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0 or not result.stdout.strip():
        return False, "nvidia-smi could not query an available GPU"

    devices = "; ".join(
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip()
    )
    return True, devices


def detect_rocm_runtime() -> tuple[bool, str]:
    """Detect a usable AMD ROCm runtime, if rocminfo is installed."""

    executable = shutil.which("rocminfo")
    if executable is None:
        return False, "rocminfo was not found"

    result = subprocess.run(
        [executable],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        return False, "rocminfo could not query a usable ROCm runtime"

    return True, "rocminfo detected a usable ROCm runtime"


def install_torch(index_url: str, dry_run: bool) -> None:
    """Install PyTorch from the selected official wheel index."""

    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--index-url",
            index_url,
            "torch",
        ],
        dry_run=dry_run,
    )


def install_project_requirements(dry_run: bool) -> None:
    """Install ALDRA's non-PyTorch dependencies."""

    if not REQUIREMENTS_FILE.is_file():
        raise FileNotFoundError(
            f"Requirements file not found: {REQUIREMENTS_FILE}"
        )

    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "-r",
            str(REQUIREMENTS_FILE),
        ],
        dry_run=dry_run,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect GPU runtime and install ALDRA dependencies."
    )
    parser.add_argument(
        "--torch-index-url",
        help=(
            "Official PyTorch wheel index URL for the detected GPU backend. "
            "Copy it from https://pytorch.org/get-started/locally/."
        ),
    )
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Install CPU-only PyTorch even if a GPU runtime is detected.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print installation commands without executing them.",
    )
    args = parser.parse_args()

    if sys.version_info < (3, 11):
        print(
            "Warning: current PyTorch stable builds require Python 3.11 "
            "or newer. Check the official selector for compatibility."
        )

    if args.force_cpu:
        backend = "CPU (forced by user)"
        torch_index = CPU_TORCH_INDEX
    else:
        nvidia_found, nvidia_info = detect_nvidia_gpu()
        rocm_found, rocm_info = detect_rocm_runtime()

        if nvidia_found:
            backend = f"NVIDIA GPU detected: {nvidia_info}"
            if not args.torch_index_url:
                print(backend)
                print(
                    "\nA GPU was detected, but this script will not guess "
                    "the CUDA wheel. Select the matching Linux/Pip/Python/"
                    "CUDA build at https://pytorch.org/get-started/locally/ "
                    "and rerun with --torch-index-url."
                )
                return 2
            torch_index = args.torch_index_url

        elif rocm_found:
            backend = f"AMD ROCm runtime detected: {rocm_info}"
            if not args.torch_index_url:
                print(backend)
                print(
                    "\nA ROCm runtime was detected, but this script will "
                    "not guess the ROCm wheel. Select the matching ROCm "
                    "build at https://pytorch.org/get-started/locally/ "
                    "and rerun with --torch-index-url."
                )
                return 2
            torch_index = args.torch_index_url

        else:
            backend = (
                "No usable NVIDIA CUDA or AMD ROCm runtime detected; "
                "using CPU-only PyTorch."
            )
            torch_index = CPU_TORCH_INDEX

    print(f"ALDRA installation target: {backend}")

    try:
        install_torch(torch_index, args.dry_run)
        install_project_requirements(args.dry_run)
    except subprocess.CalledProcessError as error:
        print(
            f"\nInstallation command failed with exit code {error.returncode}.",
            file=sys.stderr,
        )
        return error.returncode or 1
    except (OSError, FileNotFoundError) as error:
        print(f"\nInstallation failed: {error}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("\nDry run complete. No packages were installed.")
    else:
        print("\nALDRA dependencies installed.")
        print(
            "Verify PyTorch with: python -c "
            "\"import torch; print(torch.__version__); "
            "print('CUDA available:', torch.cuda.is_available())\""
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
