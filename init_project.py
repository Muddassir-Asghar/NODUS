#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Project Initializer (init_project.py)

Creates the canonical directory structure, initializes package boundaries,
and verifies filesystem permissions for Phase 1 data preparation.
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.init")

# Canonical project directories as defined in Phase 1 requirements
REQUIRED_DIRECTORIES = [
    "data/raw",
    "data/labels",
    "data/cpg_json",
    "data/processed",
    "src/data_prep",
    "src/gnn",
    "src/api",
]

# Package directories requiring __init__.py
PACKAGE_DIRECTORIES = [
    "src",
    "src/data_prep",
    "src/gnn",
    "src/api",
]


def check_disk_space(target_path: Path, min_gb_required: float = 5.0) -> None:
    """
    Check if the target partition has sufficient storage for raw datasets and CPG outputs.
    """
    try:
        total, used, free = shutil.disk_usage(target_path)
        free_gb = free / (1024 ** 3)
        logger.info(f"Disk space check on {target_path}: {free_gb:.2f} GB free.")
        if free_gb < min_gb_required:
            logger.warning(
                f"Low disk space detected: {free_gb:.2f} GB available, "
                f"recommended minimum is {min_gb_required} GB for dataset parsing."
            )
    except Exception as e:
        logger.warning(f"Unable to query disk usage on {target_path}: {e}")


def initialize_project_structure(root_dir: Path) -> None:
    """
    Recursively builds directory tree and places necessary .gitkeep / __init__.py files.
    """
    logger.info(f"Initializing Nodus project structure in: {root_dir.resolve()}")
    root_dir.mkdir(parents=True, exist_ok=True)
    check_disk_space(root_dir)

    # 1. Create directories and .gitkeep files
    for rel_path in REQUIRED_DIRECTORIES:
        dir_path = root_dir / rel_path
        dir_path.mkdir(parents=True, exist_ok=True)
        gitkeep_path = dir_path / ".gitkeep"
        if not gitkeep_path.exists():
            gitkeep_path.touch()
        logger.info(f"  [DIR] Created: {rel_path}")

    # 2. Create __init__.py in Python packages
    for pkg_rel_path in PACKAGE_DIRECTORIES:
        pkg_path = root_dir / pkg_rel_path
        pkg_path.mkdir(parents=True, exist_ok=True)
        init_file = pkg_path / "__init__.py"
        if not init_file.exists():
            pkg_name = pkg_rel_path.replace("/", ".")
            init_file.write_text(f'"""Nodus package: {pkg_name}"""\n', encoding="utf-8")
        logger.info(f"  [PKG] Initialized package: {pkg_rel_path}/__init__.py")

    logger.info("Project directory structure initialized successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Initialize Nodus directory structure and package setup."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Target root directory for the Nodus project (defaults to current working directory)."
    )
    args = parser.parse_args()

    target_root = Path(args.root).resolve()
    initialize_project_structure(target_root)


if __name__ == "__main__":
    main()
