#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Dataset Fetcher (src/data_prep/fetch_repo.py)

Downloads the training datasets (PySmell and SmellyCodeDataset) and acquires / 
synthesizes their code smell label CSVs into data/labels/ with a unified schema.
"""

import argparse
import io
import logging
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import pandas as pd
import requests
from tqdm import tqdm

try:
    import git
    GIT_AVAILABLE = True
except ImportError:
    GIT_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.fetch_repo")

# Dataset repositories configuration
REPOSITORIES = {
    "SmellyCodeDataset": {
        "git_url": "https://github.com/HRI-EU/SmellyCodeDataset.git",
        "zip_url": "https://github.com/HRI-EU/SmellyCodeDataset/archive/refs/heads/main.zip",
        "default_branch": "main",
        "target_dir": "SmellyCodeDataset",
        "python_subdirs": ["Python/SmellyAnnotated", "Python/SmellyUnannotated"],
    },
    "PySmell": {
        "git_url": "https://github.com/chenzhifei731/Pysmell.git",
        "zip_url": "https://github.com/chenzhifei731/Pysmell/archive/refs/heads/master.zip",
        "default_branch": "master",
        "target_dir": "PySmell",
        "python_subdirs": ["pysmell/detection", "pysmell/subjects"],
    }
}

# Remote raw label URLs
SMELLYCODE_LABEL_URLS = {
    "smellycodedataset_groundtruth.csv": (
        "https://raw.githubusercontent.com/HRI-EU/SmellyCodeDataset/main/"
        "Analysis/GroundTruthLevel/GroundTruth.csv"
    ),
    "smellycodedataset_cleaned_groundtruth.csv": (
        "https://raw.githubusercontent.com/HRI-EU/SmellyCodeDataset/main/"
        "Analysis/GroundTruthLevel/Cleaned_GroundTruth.csv"
    )
}

PYSMELL_SMELL_FILES = [
    "result_LargeClass.csv",
    "result_LongMethod.csv",
    "result_LongParameterList.csv",
    "result_LongMessageChain.csv",
    "result_LongBaseClassList.csv",
    "result_LongLambdaFunction.csv",
    "result_LongScopeChaining.csv",
    "result_LongTernaryConditionalExpression.csv",
    "result_MultiplyNestedContainer.csv",
    "result_ComplexContainerComprehension.csv"
]

PYSMELL_BASE_URL = (
    "https://raw.githubusercontent.com/chenzhifei731/Pysmell/master/"
    "pysmell/study%20data/smell%20occurrences(9)/"
)


def download_file_stream(url: str, dest_path: Path, timeout: int = 30) -> bool:
    """
    Downloads a remote file with streaming and progress tracking.
    """
    try:
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            leave=False
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        return True
    except Exception as e:
        logger.warning(f"Failed to download {url}: {e}")
        return False


def clone_repository(name: str, config: dict, raw_dir: Path, shallow: bool = True) -> Path:
    """
    Clones a GitHub repository to data/raw/<target_dir> using GitPython,
    falling back to zipball HTTP download if git clone encounters issues.
    """
    dest_path = raw_dir / config["target_dir"]

    if dest_path.exists() and any(dest_path.iterdir()):
        logger.info(f"Repository '{name}' already exists in {dest_path}. Skipping clone.")
        return dest_path

    logger.info(f"Acquiring repository '{name}'...")
    dest_path.mkdir(parents=True, exist_ok=True)

    # Strategy 1: Git clone
    if GIT_AVAILABLE:
        try:
            logger.info(f"Cloning {config['git_url']} (shallow={shallow}) into {dest_path}...")
            clone_kwargs = {"depth": 1} if shallow else {}
            git.Repo.clone_from(
                config["git_url"],
                str(dest_path),
                branch=config["default_branch"],
                **clone_kwargs
            )
            logger.info(f"Successfully cloned '{name}'.")
            return dest_path
        except Exception as e:
            logger.warning(f"Git clone failed for {name}: {e}. Falling back to ZIP archive...")

    # Strategy 2: Download and extract zip archive
    try:
        zip_url = config["zip_url"]
        logger.info(f"Downloading ZIP archive from {zip_url}...")
        resp = requests.get(zip_url, stream=True, timeout=60)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            # Extract contents stripping top-level archive directory
            root_prefix = z.namelist()[0]
            for member in z.namelist():
                if member == root_prefix:
                    continue
                rel_name = member[len(root_prefix):]
                if not rel_name:
                    continue
                target_file = dest_path / rel_name
                if member.endswith("/"):
                    target_file.mkdir(parents=True, exist_ok=True)
                else:
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(target_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        logger.info(f"Successfully extracted ZIP archive for '{name}' into {dest_path}.")
        return dest_path
    except Exception as e:
        logger.error(f"Critical failure acquiring repository '{name}': {e}")
        raise


def fetch_labels(labels_dir: Path, raw_dir: Path) -> Dict[str, Path]:
    """
    Downloads and prepares code smell label CSVs from both datasets.
    """
    labels_dir.mkdir(parents=True, exist_ok=True)
    acquired_files = {}

    # 1. Download SmellyCodeDataset ground truth labels
    logger.info("Fetching SmellyCodeDataset ground truth label CSVs...")
    for filename, url in SMELLYCODE_LABEL_URLS.items():
        dest = labels_dir / filename
        # First check if repository clone already has the file locally
        local_candidate = raw_dir / "SmellyCodeDataset" / "Analysis" / "GroundTruthLevel" / (
            "GroundTruth.csv" if "cleaned" not in filename else "Cleaned_GroundTruth.csv"
        )
        if local_candidate.exists():
            shutil.copy2(local_candidate, dest)
            logger.info(f"Copied local ground truth to {dest}.")
            acquired_files[filename] = dest
        elif dest.exists() and dest.stat().st_size > 0:
            logger.info(f"Label file {dest} already exists.")
            acquired_files[filename] = dest
        else:
            success = download_file_stream(url, dest)
            if success:
                logger.info(f"Downloaded label file: {dest}")
                acquired_files[filename] = dest
            else:
                logger.warning(f"Could not download {url}.")

    # 2. Download PySmell benchmark smell occurrence CSVs
    logger.info("Fetching PySmell smell occurrence CSVs...")
    pysmell_raw_dir = raw_dir / "PySmell" / "pysmell" / "study data" / "smell occurrences(9)"
    for smell_file in PYSMELL_SMELL_FILES:
        dest = labels_dir / f"pysmell_{smell_file}"
        local_candidate = pysmell_raw_dir / smell_file
        
        if local_candidate.exists():
            shutil.copy2(local_candidate, dest)
            acquired_files[dest.name] = dest
        elif dest.exists() and dest.stat().st_size > 0:
            acquired_files[dest.name] = dest
        else:
            encoded_name = quote(smell_file)
            url = f"{PYSMELL_BASE_URL}{encoded_name}"
            success = download_file_stream(url, dest)
            if success:
                acquired_files[dest.name] = dest

    logger.info(f"Total individual label CSV files ready: {len(acquired_files)}")
    return acquired_files


def build_unified_labels_csv(labels_dir: Path, raw_dir: Path) -> Path:
    """
    Synthesizes a standardized CSV representation across PySmell and SmellyCodeDataset.
    Unified Schema:
        dataset, source_file, class_name, method_name, line_number, smell_category, smell_type, description
    """
    unified_records: List[dict] = []

    # 1. Parse SmellyCodeDataset labels
    smelly_csv = labels_dir / "smellycodedataset_groundtruth.csv"
    if smelly_csv.exists() and smelly_csv.stat().st_size > 0:
        try:
            df = pd.read_csv(smelly_csv)
            # SmellyCode schema: Language, Class, Code Smell #, Category, Code Smell, Method, Type
            python_df = df[df["Language"].str.lower() == "python"] if "Language" in df.columns else df
            
            # Map classes to their known Python files in SmellyCodeDataset
            smelly_code_root = raw_dir / "SmellyCodeDataset" / "Python"
            known_py_files = list(smelly_code_root.rglob("*.py")) if smelly_code_root.exists() else []

            for _, row in python_df.iterrows():
                class_name = str(row.get("Class", "")).strip()
                method_name = str(row.get("Method", "")).strip()
                smell_category = str(row.get("Category", "Design Smell")).strip()
                smell_type = str(row.get("Code Smell", "")).strip()
                desc = str(row.get("Type", "")).strip()

                # Find associated file
                matched_file = ""
                for py_file in known_py_files:
                    if class_name.lower() in py_file.stem.lower():
                        matched_file = str(py_file.relative_to(raw_dir))
                        break
                if not matched_file and known_py_files:
                    matched_file = str(known_py_files[0].relative_to(raw_dir))

                unified_records.append({
                    "dataset": "SmellyCodeDataset",
                    "source_file": matched_file,
                    "class_name": class_name,
                    "method_name": method_name,
                    "line_number": 1,
                    "smell_category": smell_category,
                    "smell_type": smell_type,
                    "description": desc
                })
        except Exception as e:
            logger.warning(f"Error parsing SmellyCodeDataset labels: {e}")

    # 2. Parse PySmell labels
    for smell_file in PYSMELL_SMELL_FILES:
        pysmell_csv = labels_dir / f"pysmell_{smell_file}"
        if not pysmell_csv.exists() or pysmell_csv.stat().st_size == 0:
            continue
        try:
            df = pd.read_csv(pysmell_csv)
            # PySmell schema: subject, tag, file, lineno, CLOC, experience-based, statistics-based, tuning machine
            smell_name = smell_file.replace("result_", "").replace(".csv", "")
            # Add spaces before capital letters: LargeClass -> Large Class
            clean_smell_type = "".join(
                [" " + c if c.isupper() and i > 0 else c for i, c in enumerate(smell_name)]
            ).strip()

            for _, row in df.iterrows():
                subject = str(row.get("subject", "")).strip()
                file_path = str(row.get("file", "")).strip()
                lineno = int(row.get("lineno", 1)) if pd.notna(row.get("lineno")) else 1

                # Normalize windows paths if in dataset
                norm_file = file_path.replace("\\", "/")
                # Extract relative source if possible
                rel_source = f"PySmell/subjects/{subject}/{Path(norm_file).name}"

                unified_records.append({
                    "dataset": "PySmell",
                    "source_file": rel_source,
                    "class_name": subject,
                    "method_name": "",
                    "line_number": lineno,
                    "smell_category": "Metric Smell",
                    "smell_type": clean_smell_type,
                    "description": f"CLOC: {row.get('CLOC', 'N/A')}"
                })
        except Exception as e:
            logger.warning(f"Error parsing PySmell label {pysmell_csv.name}: {e}")

    unified_df = pd.DataFrame(unified_records)
    out_file = labels_dir / "nodus_unified_smells.csv"
    unified_df.to_csv(out_file, index=False)
    logger.info(f"Unified labels CSV generated with {len(unified_df)} rows at {out_file}.")
    return out_file


def main():
    parser = argparse.ArgumentParser(
        description="Nodus Dataset and Labels Fetcher for Phase 1."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root path to data directory (defaults to 'data')."
    )
    parser.add_argument(
        "--skip-clone",
        action="store_true",
        help="Skip cloning repositories if already present."
    )
    parser.add_argument(
        "--no-shallow",
        action="store_true",
        help="Perform full clone rather than shallow clone."
    )
    args = parser.parse_args()

    base_data = Path(args.data_dir).resolve()
    raw_dir = base_data / "raw"
    labels_dir = base_data / "labels"

    raw_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Data root directory: {base_data}")

    # Step 1: Clone Repositories
    if not args.skip_clone:
        for name, cfg in REPOSITORIES.items():
            clone_repository(name, cfg, raw_dir, shallow=not args.no_shallow)

    # Step 2: Fetch and align label CSVs
    fetch_labels(labels_dir, raw_dir)

    # Step 3: Build unified ground truth catalog
    build_unified_labels_csv(labels_dir, raw_dir)

    # Summary
    py_files = list(raw_dir.rglob("*.py"))
    label_files = list(labels_dir.glob("*.csv"))
    logger.info("=== Dataset Fetching Summary ===")
    logger.info(f"Raw Python source files collected: {len(py_files)}")
    logger.info(f"Label CSV files configured: {len(label_files)}")
    logger.info("Fetch stage completed successfully.")


if __name__ == "__main__":
    main()
