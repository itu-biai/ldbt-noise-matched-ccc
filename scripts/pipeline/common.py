"""Arguments shared by the pipeline scripts."""

from __future__ import annotations

import argparse
from pathlib import Path


def results_folder(args: argparse.Namespace, name: str) -> Path:
    """Folder below work/results/ with the same layout as results/ of the repository."""
    folder = args.work / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def parser(doc: str, *datasets: str) -> argparse.ArgumentParser:
    """Command-line parser with the dataset arguments a script needs."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if "benchmark" in datasets:
        p.add_argument("--benchmark-set", type=Path, required=True, help="folder with calibration/ and evaluation/")
    if "training" in datasets:
        p.add_argument("--training-set", type=Path, required=True, help="folder with train/ and val/")
    p.add_argument("--work", type=Path, default=Path("work"), help="intermediate files (default: work/)")
    p.add_argument("--backend", choices=("cuda", "torch"), default="cuda", help="TorchTomo backend; torch is for tests")
    return p
