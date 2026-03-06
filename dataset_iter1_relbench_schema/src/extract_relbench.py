#!/usr/bin/env python3
"""
RelBench Schema Metadata Extraction for RPM Input Dataset.

Loads all 11 RelBench databases, extracts per-table column entropy H(table)
and per-FK-edge average cardinality avg_FK_cardinality_{src→dst}, and outputs
a validated lightweight metadata JSON (data_out.json).

Uses subprocess isolation per database to avoid memory accumulation.
"""

import json
import math
import os
import sys
import resource
import gc
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd
import psutil
from loguru import logger
from scipy.stats import entropy as scipy_entropy

# ─── Logging setup ───────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
logs_dir = WORKSPACE / "logs"
logs_dir.mkdir(exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(logs_dir / "extract_relbench.log"), rotation="30 MB", level="DEBUG")

# ─── Hardware detection (cgroup-aware) ───────────────────────────────────────
def _detect_cpus() -> int:
    """Detect actual CPU allocation (container-aware)."""
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1


def _container_ram_gb() -> float:
    """Read RAM limit from cgroup v2."""
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return psutil.virtual_memory().total / 1e9


NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb()

# ─── Constants ────────────────────────────────────────────────────────────────
DB_IDS = [
    "rel-f1", "rel-stack", "rel-event", "rel-trial",
    "rel-ratebeer", "rel-arxiv", "rel-salt",
    "rel-amazon", "rel-hm", "rel-avito", "rel-mimic"
]

CARDINALITY_SAMPLE = 500_000
ENTROPY_SAMPLE = 50_000
N_HISTOGRAM_BINS = 20

RELBENCH_CACHE_DIR = Path("/data/relbench_cache")
RELBENCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["RELBENCH_CACHE_DIR"] = str(RELBENCH_CACHE_DIR)

# ─── Per-DB worker functions (called in subprocess) ──────────────────────────

def is_id_column(col_name: str) -> bool:
    lower = col_name.lower()
    return lower.endswith("_id") or (lower.endswith("id") and len(lower) <= 10)


def compute_column_entropy(series: pd.Series) -> float:
    series = series.dropna()
    if len(series) == 0:
        return 0.0
    n_unique = series.nunique()
    if n_unique <= 1:
        return 0.0
    dtype = series.dtype
    is_categorical = (
        dtype == "object"
        or dtype.name == "category"
        or dtype == "bool"
        or n_unique <= 20
    )
    if is_categorical:
        counts = series.value_counts(dropna=True).values.astype(float)
        probs = counts / counts.sum()
        H = float(scipy_entropy(probs, base=2))
        H_max = math.log2(n_unique)
        return H / H_max if H_max > 0 else 0.0
    else:
        try:
            series_num = pd.to_numeric(series, errors="coerce").dropna()
            if len(series_num) == 0 or series_num.nunique() <= 1:
                return 0.0
            counts, _ = np.histogram(series_num.values, bins=N_HISTOGRAM_BINS)
            counts = counts.astype(float)
            total = counts.sum()
            if total == 0:
                return 0.0
            probs = counts / total
            probs = probs[probs > 0]
            H = float(scipy_entropy(probs, base=2))
            H_max = math.log2(N_HISTOGRAM_BINS)
            return H / H_max if H_max > 0 else 0.0
        except Exception:
            return 0.0


def compute_table_entropy(df, pkey_col, fkey_cols, time_col, table_name, sample_size=ENTROPY_SAMPLE):
    exclude_cols = set()
    if pkey_col:
        exclude_cols.add(pkey_col)
    exclude_cols.update(fkey_cols)
    if time_col:
        exclude_cols.add(time_col)
    for col in df.columns:
        if is_id_column(col):
            exclude_cols.add(col)
    valid_cols = [c for c in df.columns if c not in exclude_cols]
    if not valid_cols:
        print(f"WARNING: Table '{table_name}': no valid columns for entropy. H=0.0", flush=True)
        return 0.0
    df_sample = df.sample(n=min(len(df), sample_size), random_state=42) if len(df) > sample_size else df
    entropies = []
    for col in valid_cols:
        try:
            h = compute_column_entropy(df_sample[col])
            entropies.append(h)
        except Exception:
            continue
    if not entropies:
        return 0.0
    return max(0.0, min(1.0, float(np.mean(entropies))))


def compute_fk_cardinality(df, fk_col, sample_size=CARDINALITY_SAMPLE):
    if fk_col not in df.columns:
        return 1.0
    df_sample = df.sample(n=min(len(df), sample_size), random_state=42) if len(df) > sample_size else df
    valid = df_sample[fk_col].dropna()
    if len(valid) == 0:
        return 1.0
    n_unique = valid.nunique()
    return float(len(valid) / n_unique) if n_unique > 0 else 1.0


def process_database_worker(db_id: str, output_file: str) -> None:
    """Worker function run in a subprocess to process one database."""
    os.environ["RELBENCH_CACHE_DIR"] = str(RELBENCH_CACHE_DIR)

    # Set per-subprocess memory limit (25 GB)
    ram_limit = int(25e9)
    resource.setrlimit(resource.RLIMIT_AS, (ram_limit * 3, ram_limit * 3))

    print(f"[{db_id}] Starting...", flush=True)
    from relbench.datasets import get_dataset

    dataset = get_dataset(db_id, download=True)
    db = dataset.get_db(upto_test_timestamp=False)
    table_dict = db.table_dict
    table_names = list(table_dict.keys())
    print(f"[{db_id}] Loaded {len(table_names)} tables: {table_names}", flush=True)

    # FK edges
    fk_edges_raw: Dict = {}
    for child_name, table in table_dict.items():
        child_df = table.df
        for fk_col, parent_name in table.fkey_col_to_pkey_table.items():
            key = (parent_name, child_name)
            card = compute_fk_cardinality(child_df, fk_col)
            print(f"[{db_id}] FK: {parent_name}→{child_name} via '{fk_col}', card={card:.2f}", flush=True)
            if key not in fk_edges_raw:
                fk_edges_raw[key] = []
            fk_edges_raw[key].append(card)
        del child_df
        gc.collect()

    fk_edges = []
    for (src, dst), cards in fk_edges_raw.items():
        avg_card = max(0.001, float(np.mean(cards)))
        fk_edges.append({"src": src, "dst": dst, "avg_cardinality": avg_card})

    # Table entropy
    table_entropy = {}
    for t_name, table in table_dict.items():
        print(f"[{db_id}/{t_name}] Computing entropy (rows={len(table.df)})", flush=True)
        fk_cols = list(table.fkey_col_to_pkey_table.keys())
        h = compute_table_entropy(
            df=table.df,
            pkey_col=table.pkey_col,
            fkey_cols=fk_cols,
            time_col=table.time_col,
            table_name=t_name,
        )
        table_entropy[t_name] = h
        print(f"[{db_id}/{t_name}] H={h:.4f}", flush=True)
        # Free memory
        del table
        gc.collect()

    # Cleanup
    del db, dataset, table_dict, fk_edges_raw
    gc.collect()

    result = {
        "tables": table_names,
        "fk_edges": fk_edges,
        "table_entropy": table_entropy,
        "metadata": {
            "n_tables": len(table_names),
            "n_fk_edges": len(fk_edges),
            "entropy_sample_size": ENTROPY_SAMPLE,
            "cardinality_sample_size": CARDINALITY_SAMPLE,
        },
    }
    Path(output_file).write_text(json.dumps(result, indent=2))
    print(f"[{db_id}] Done! Saved to {output_file}", flush=True)


# ─── Main orchestrator ─────────────────────────────────────────────────────────
@logger.catch
def main() -> None:
    logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM")
    logger.info("Starting RelBench metadata extraction (subprocess isolation)")
    logger.info(f"Databases to process: {DB_IDS}")

    partial_dir = WORKSPACE / "temp" / "partial_results"
    partial_dir.mkdir(parents=True, exist_ok=True)

    output: Dict[str, Any] = {}
    python_exe = str(Path(__file__).parent / ".venv" / "bin" / "python")

    for db_id in DB_IDS:
        partial_file = partial_dir / f"{db_id}.json"

        # Check if already done
        if partial_file.exists():
            try:
                data = json.loads(partial_file.read_text())
                if "error" not in data and "tables" in data:
                    output[db_id] = data
                    logger.info(f"✓ {db_id} loaded from cache ({len(data['tables'])} tables)")
                    continue
            except Exception:
                pass

        logger.info(f"Processing {db_id} in subprocess...")

        # Create a wrapper script for subprocess
        wrapper_code = f"""
import sys
sys.path.insert(0, {repr(str(WORKSPACE))})
from extract_relbench import process_database_worker
process_database_worker({repr(db_id)}, {repr(str(partial_file))})
"""
        try:
            result = subprocess.run(
                [python_exe, "-c", wrapper_code],
                timeout=3600,  # 1 hour per database
                capture_output=False,
                text=True,
                env={**os.environ, "RELBENCH_CACHE_DIR": str(RELBENCH_CACHE_DIR)},
            )
            if result.returncode == 0 and partial_file.exists():
                data = json.loads(partial_file.read_text())
                output[db_id] = data
                logger.info(f"✓ {db_id} complete ({data.get('metadata', {}).get('n_tables', '?')} tables)")
            else:
                err_msg = f"returncode={result.returncode}"
                output[db_id] = {"error": err_msg}
                partial_file.write_text(json.dumps({"error": err_msg}))
                logger.warning(f"✗ {db_id} FAILED: {err_msg}")
        except subprocess.TimeoutExpired:
            output[db_id] = {"error": "timeout"}
            partial_file.write_text(json.dumps({"error": "timeout"}))
            logger.warning(f"✗ {db_id} TIMEOUT")
        except Exception as e:
            output[db_id] = {"error": str(e)}
            partial_file.write_text(json.dumps({"error": str(e)}))
            logger.exception(f"✗ {db_id} FAILED: {e}")

        # Check memory
        try:
            mem_gb = int(Path("/sys/fs/cgroup/memory.current").read_text().strip()) / 1e9
            logger.info(f"Memory after {db_id}: {mem_gb:.2f} GB / {TOTAL_RAM_GB:.1f} GB")
        except Exception:
            pass

    # Write combined output
    out_path = WORKSPACE / "data_out.json"
    out_path.write_text(json.dumps(output, indent=2))
    logger.info(f"Saved combined output to {out_path}")

    # Summary
    successes = [k for k, v in output.items() if "error" not in v]
    failures = [k for k, v in output.items() if "error" in v]
    logger.info(f"SUCCESS: {len(successes)}/11 databases: {successes}")
    if failures:
        logger.warning(f"FAILED: {failures}")

    # Validate entropy bounds
    n_invalid = 0
    for db_id, data in output.items():
        if "error" in data:
            continue
        for t_name, h in data.get("table_entropy", {}).items():
            if not (0.0 <= h <= 1.0):
                logger.error(f"INVALID entropy: {db_id}/{t_name} H={h}")
                n_invalid += 1
        for edge in data.get("fk_edges", []):
            if edge.get("avg_cardinality", -1) <= 0:
                logger.error(f"INVALID cardinality: {db_id} {edge}")
                n_invalid += 1

    if n_invalid == 0:
        logger.info("All validations PASSED")
    else:
        logger.error(f"{n_invalid} validation errors found")

    logger.info("Extraction complete!")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        # Called as worker: --worker <db_id> <output_file>
        db_id = sys.argv[1]
        output_file = sys.argv[2]
        process_database_worker(db_id, output_file)
    else:
        main()
