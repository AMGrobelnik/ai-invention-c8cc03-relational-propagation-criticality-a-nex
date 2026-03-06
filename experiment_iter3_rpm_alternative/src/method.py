#!/usr/bin/env python3
"""
RPM Alternative Metrics: sigma1, Frobenius, Max-Path, Leontief vs RelGNN Gain.

Fixes the nilpotent R0^rel degeneracy (spectral radius=0 for all DAG-structured FK schemas)
by adopting sigma1(RPM) as the primary propagation metric. Tests three additional alternatives
against RelGNN gain over HeteroGNN for 7 v1 RelBench databases.
"""

import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import psutil
from loguru import logger
from scipy import stats

# ============================================================
# LOGGING SETUP
# ============================================================
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")

WORKSPACE = Path(__file__).parent
logger.add(str(WORKSPACE / "logs" / "run.log"), rotation="30 MB", level="DEBUG")

# ============================================================
# HARDWARE DETECTION
# ============================================================
def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0:
            return math.ceil(q / p)
    except (FileNotFoundError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1


def _container_ram_gb() -> float | None:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return None


NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb() or psutil.virtual_memory().total / 1e9
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM (cgroup-limited)")

# Set RAM limit (2 GB is ample for this CPU-heavy matrix computation)
RAM_BUDGET = int(2 * 1024**3)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

# ============================================================
# PATHS
# ============================================================
RUN_ROOT = Path("/ai-inventor/aii_pipeline/runs/run__20260306_000514/3_invention_loop")
DATA_PATH = RUN_ROOT / "iter_1/gen_art/data_id2_it1__claude-sonnet-4-6/full_data_out.json"
RESEARCH_PATH = RUN_ROOT / "iter_1/gen_art/research_id1_it1__claude-sonnet-4-6/research_out.json"
OUTPUT_DIR = WORKSPACE

# ============================================================
# CONSTANTS
# ============================================================
CORRELATION_DBS = ["rel-amazon", "rel-f1", "rel-stack", "rel-trial", "rel-hm", "rel-avito", "rel-event"]
SCHEMA_ONLY_DBS = ["rel-ratebeer", "rel-arxiv", "rel-salt"]
ALL_DBS = CORRELATION_DBS + SCHEMA_ONLY_DBS

ENTROPY_CAP_B = 0.01   # Strategy B entropy cap
ENTROPY_CAP_C = 0.10   # Strategy C stricter cap
EPSILON_A = 1e-6       # Strategy A epsilon


# ============================================================
# STEP 1: PARSE full_data_out.json
# ============================================================
def parse_full_data(data_path: Path) -> dict[str, dict]:
    """Parse full_data_out.json → per-database FK edges and table entropies."""
    logger.info(f"Parsing {data_path}")
    raw = json.loads(data_path.read_text())

    db_data: dict[str, dict] = {}

    for dataset in raw["datasets"]:
        db = dataset["dataset"]
        if db not in db_data:
            db_data[db] = {"fk_edges": {}, "table_entropies": {}}

        fk_edges = db_data[db]["fk_edges"]
        table_entropies = db_data[db]["table_entropies"]

        for ex in dataset["examples"]:
            ex_type = ex.get("metadata_example_type", "")
            inp = json.loads(ex["input"])

            if ex_type == "fk_edge":
                src = ex["metadata_src"]
                dst = ex["metadata_dst"]
                cardinality = float(ex["output"])
                key = (src, dst)
                # Keep max cardinality if duplicated
                if key not in fk_edges or cardinality > fk_edges[key]:
                    fk_edges[key] = cardinality

                # Extract entropies from input JSON (authoritative)
                if src not in table_entropies:
                    table_entropies[src] = float(inp.get("src_entropy", 0.0))
                if dst not in table_entropies:
                    table_entropies[dst] = float(inp.get("dst_entropy", 0.0))

            elif ex_type == "table_entropy":
                tbl = ex.get("metadata_table_name") or inp.get("table_name")
                if tbl:
                    # Explicit table_entropy examples override fk_edge-derived values
                    table_entropies[tbl] = float(ex["output"])

    # Log summary
    for db, d in db_data.items():
        logger.info(f"  {db}: {len(d['fk_edges'])} FK edges, {len(d['table_entropies'])} table entropies")

    return db_data


# ============================================================
# STEP 2: PARSE research_out.json — EXTRACT RELGNN GAINS
# ============================================================
def parse_research(research_path: Path) -> dict[str, Any]:
    """Parse research_out.json → per-database relgnn gains and metadata."""
    logger.info(f"Parsing {research_path}")
    raw = json.loads(research_path.read_text())

    databases = raw.get("databases", {})
    db_gains: dict[str, dict] = {}

    for db in CORRELATION_DBS:
        if db not in databases:
            logger.warning(f"Database {db} not found in research_out.json")
            continue

        db_info = databases[db]
        tasks = db_info.get("tasks", [])
        task_details = []
        rel_gains = []

        for task in tasks:
            h = task.get("best_score_gnn_baseline")
            r = task.get("best_score_relgnn")
            if h is None or r is None:
                continue

            higher_is_better = task.get("higher_is_better", True)
            if higher_is_better:
                gain = (r - h) / abs(h) if h != 0 else 0.0
            else:
                gain = (h - r) / abs(h) if h != 0 else 0.0

            rel_gains.append(gain)
            task_details.append({
                "name": task.get("name", ""),
                "metric": task.get("metric", ""),
                "higher_is_better": higher_is_better,
                "hetero_score": h,
                "relgnn_score": r,
                "rel_gain": gain,
            })

        mean_gain = float(np.mean(rel_gains)) if rel_gains else 0.0
        max_gain = float(np.max(rel_gains)) if rel_gains else 0.0

        db_gains[db] = {
            "mean_rel_gain": mean_gain,
            "max_rel_gain": max_gain,
            "task_details": task_details,
            "hub_nodes": db_info.get("hub_nodes", []),
            "bridge_nodes": db_info.get("bridge_nodes", []),
            "n_tasks": len(rel_gains),
        }
        logger.info(f"  {db}: mean_gain={mean_gain:.4f}, n_tasks={len(rel_gains)}")

    # Schema-only databases get null gains
    for db in SCHEMA_ONLY_DBS:
        db_gains[db] = {
            "mean_rel_gain": None,
            "max_rel_gain": None,
            "task_details": [],
            "hub_nodes": databases.get(db, {}).get("hub_nodes", []),
            "bridge_nodes": databases.get(db, {}).get("bridge_nodes", []),
            "n_tasks": 0,
        }

    return db_gains


# ============================================================
# STEP 3: BUILD DIRECTED RPM
# ============================================================
def build_rpm(
    fk_edges: dict[tuple[str, str], float],
    table_entropies: dict[str, float],
    entropy_cap: float,
) -> tuple[np.ndarray, list[str]]:
    """Build directed Relational Propagation Matrix with entropy cap."""
    # Collect all table names
    all_tables: set[str] = set()
    for src, dst in fk_edges:
        all_tables.add(src)
        all_tables.add(dst)
    for tbl in table_entropies:
        all_tables.add(tbl)

    tables = sorted(all_tables)
    idx = {t: i for i, t in enumerate(tables)}
    K = len(tables)

    RPM = np.zeros((K, K), dtype=np.float64)

    for (src, dst), cardinality in fk_edges.items():
        H_src = max(table_entropies.get(src, entropy_cap), entropy_cap)
        H_dst = table_entropies.get(dst, 0.0)
        val = math.sqrt(cardinality) * H_dst / H_src
        RPM[idx[src], idx[dst]] += val

    return RPM, tables


def build_rpm_strategy_a(
    fk_edges: dict[tuple[str, str], float],
    table_entropies: dict[str, float],
) -> np.ndarray:
    """Strategy A: use epsilon=1e-6 as minimum entropy."""
    return build_rpm(fk_edges, table_entropies, entropy_cap=EPSILON_A)[0]


# ============================================================
# STEP 4: COMPUTE FOUR METRICS
# ============================================================
def compute_sigma1(RPM: np.ndarray) -> float:
    """Largest singular value of RPM."""
    if np.allclose(RPM, 0):
        return 0.0
    try:
        sv = np.linalg.svd(RPM, compute_uv=False)
        return float(sv[0]) if len(sv) > 0 else 0.0
    except np.linalg.LinAlgError:
        logger.warning("SVD failed, returning 0")
        return 0.0


def compute_frobenius(RPM: np.ndarray) -> float:
    """Frobenius norm of RPM."""
    return float(np.linalg.norm(RPM, "fro"))


def compute_max_path_product(RPM: np.ndarray, tables: list[str]) -> float:
    """Max product along any path in the FK graph.

    Uses DP on topological sort for DAGs (fast).
    For graphs with self-loops (rel-stack), handles diagonal separately.
    Falls back to max-edge for very dense graphs.
    """
    if np.allclose(RPM, 0):
        return 0.0

    idx = {t: i for i, t in enumerate(tables)}
    K = len(tables)

    # Build networkx DiGraph
    G = nx.DiGraph()
    G.add_nodes_from(range(K))
    for i in range(K):
        for j in range(K):
            if RPM[i, j] > 0:
                G.add_edge(i, j, weight=RPM[i, j])

    max_product = 0.0

    # Handle self-loops: a self-loop contributes RPM[i,i] directly
    for i in range(K):
        if RPM[i, i] > 0:
            max_product = max(max_product, RPM[i, i])

    # Remove self-loops for path computation
    G_no_self = nx.DiGraph()
    G_no_self.add_nodes_from(G.nodes())
    for u, v, data in G.edges(data=True):
        if u != v:
            G_no_self.add_edge(u, v, weight=data["weight"])

    # Try topological sort (DAG)
    try:
        topo_order = list(nx.topological_sort(G_no_self))
        # DP: dp[v] = max product of weights along any path ending at v
        dp = {v: 0.0 for v in range(K)}
        # Also track starting products
        for u in topo_order:
            for v in G_no_self.successors(u):
                w = RPM[u, v]
                # Path starting fresh at u→v
                new_product = w
                if dp[u] > 0:
                    new_product = max(new_product, dp[u] * w)
                if new_product > dp[v]:
                    dp[v] = new_product
                max_product = max(max_product, new_product)
    except nx.NetworkXUnfeasible:
        # Graph has cycles (shouldn't happen for FK schemas except self-loops handled above)
        # Use max single edge as fallback
        logger.warning("Graph has cycles, using max-edge as max-path fallback")
        nonzero = RPM[RPM > 0]
        if len(nonzero) > 0:
            max_product = max(max_product, float(np.max(nonzero)))

    return max_product


def compute_leontief(RPM: np.ndarray) -> dict:
    """Leontief total influence matrix (sum of RPM^0 + RPM^1 + ... + RPM^{K-1}).

    For DAG-structured RPMs (nilpotent matrices), RPM^K = 0 for all K >= n_tables.
    Returns col_sums which represent total influence received by each table.
    """
    K = RPM.shape[0]
    if np.allclose(RPM, 0):
        return {
            "max_col_sum": 0.0,
            "l2_col_sum": 0.0,
            "col_sums_vector": [0.0] * K,
        }

    # L = I + RPM + RPM^2 + ... + RPM^{K-1}
    L = np.eye(K, dtype=np.float64)
    power = RPM.copy()
    for k in range(1, K):
        L = L + power
        power = power @ RPM
        if np.allclose(power, 0):
            break  # Nilpotent: stop early

    col_sums = L.sum(axis=0)
    return {
        "max_col_sum": float(np.max(col_sums)),
        "l2_col_sum": float(np.linalg.norm(col_sums)),
        "col_sums_vector": col_sums.tolist(),
    }


# ============================================================
# STEP 5: KEYSTONE TABLE (LEFT SINGULAR VECTOR)
# ============================================================
def compute_keystone(
    RPM: np.ndarray,
    tables: list[str],
    hub_nodes: list[str],
    bridge_nodes: list[str],
) -> dict:
    """Identify keystone table via SVD left/right singular vectors."""
    if np.allclose(RPM, 0):
        return {
            "keystone_left": None,
            "keystone_right": None,
            "singular_vector_left": [0.0] * len(tables),
            "singular_vector_right": [0.0] * len(tables),
            "keystone_vs_relgnn_match": "N/A",
        }

    try:
        U, S, Vt = np.linalg.svd(RPM, full_matrices=True)
        left_vec = np.abs(U[:, 0])
        right_vec = np.abs(Vt[0, :]) if Vt.shape[0] > 0 else np.zeros(len(tables))

        keystone_left = tables[int(np.argmax(left_vec))] if len(left_vec) > 0 else None
        keystone_right = tables[int(np.argmax(right_vec))] if len(right_vec) > 0 else None

        # Determine match type
        match = "NO_MATCH"
        if keystone_left is not None:
            if keystone_left in hub_nodes:
                match = "HUB_MATCH"
            elif keystone_left in bridge_nodes:
                match = "BRIDGE_MATCH"

        return {
            "keystone_left": keystone_left,
            "keystone_right": keystone_right,
            "singular_vector_left": left_vec.tolist(),
            "singular_vector_right": right_vec.tolist(),
            "keystone_vs_relgnn_match": match,
        }
    except np.linalg.LinAlgError:
        logger.warning("SVD failed for keystone computation")
        return {
            "keystone_left": None,
            "keystone_right": None,
            "singular_vector_left": [0.0] * len(tables),
            "singular_vector_right": [0.0] * len(tables),
            "keystone_vs_relgnn_match": "N/A",
        }


# ============================================================
# STEP 6: SPEARMAN & KENDALL CORRELATIONS
# ============================================================
def compute_correlations(
    metric_name: str,
    metric_vec: list[float],
    gain_vec: list[float],
) -> dict:
    """Compute Spearman and Kendall correlations with one-tailed p-values."""
    if len(metric_vec) < 3:
        return {
            "rho": None, "p_two_tailed": None, "p_one_tailed": None,
            "tau": None, "p_k_two_tailed": None, "p_k_one_tailed": None,
        }

    rho, p_two = stats.spearmanr(metric_vec, gain_vec)
    tau, p_k_two = stats.kendalltau(metric_vec, gain_vec)

    # One-tailed p-value (directional hypothesis: positive correlation)
    p_one = p_two / 2 if rho > 0 else 1 - p_two / 2
    p_k_one = p_k_two / 2 if tau > 0 else 1 - p_k_two / 2

    return {
        "rho": float(rho),
        "p_two_tailed": float(p_two),
        "p_one_tailed": float(p_one),
        "tau": float(tau),
        "p_k_two_tailed": float(p_k_two),
        "p_k_one_tailed": float(p_k_one),
    }


def determine_verdict(rho: float | None, p_one: float | None) -> str:
    """Determine CONFIRMED/MARGINAL/NOT_CONFIRMED verdict."""
    if rho is None or p_one is None:
        return "NOT_CONFIRMED"
    if rho >= 0.5 and p_one < 0.05:
        return "CONFIRMED"
    if rho >= 0.4 and p_one < 0.10:
        return "NOT_CONFIRMED_MARGINAL"
    return "NOT_CONFIRMED"


# ============================================================
# STEP 7: BASELINE METRIC (Edge Density)
# ============================================================
def compute_baseline_edge_density(fk_edges: dict, table_entropies: dict) -> float:
    """Baseline: simple edge density = n_edges / n_tables.

    This is the trivial baseline that ignores cardinalities and entropies.
    Used as comparison to show that RPM-based metrics add value beyond raw topology.
    """
    n_tables = len(set(t for edge in fk_edges for t in edge) | set(table_entropies))
    if n_tables == 0:
        return 0.0
    return len(fk_edges) / n_tables


def compute_baseline_mean_sqrt_cardinality(fk_edges: dict) -> float:
    """Baseline: mean sqrt(cardinality) across all FK edges.

    This ignores entropy information — shows value of entropy-weighted RPM.
    """
    if not fk_edges:
        return 0.0
    return float(np.mean([math.sqrt(c) for c in fk_edges.values()]))


def compute_baseline_max_cardinality(fk_edges: dict) -> float:
    """Baseline: max cardinality (simplest possible metric)."""
    if not fk_edges:
        return 0.0
    return float(max(fk_edges.values()))


# ============================================================
# STEP 8: VISUALIZATIONS
# ============================================================
def make_scatter_all_metrics(
    per_db_metrics: dict[str, dict],
    gain_vec: list[float],
    spearman_results: dict[str, dict],
    output_dir: Path,
) -> None:
    """2x2 grid scatter plot for all 4 RPM metrics."""
    metrics = ["sigma1", "frobenius_norm", "max_path_product", "leontief_max_col_sum"]
    metric_labels = {
        "sigma1": "σ₁(RPM)",
        "frobenius_norm": "Frobenius Norm",
        "max_path_product": "Max-Path Product",
        "leontief_max_col_sum": "Leontief Max Col-Sum",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("RPM Metrics vs RelGNN Gain over HeteroGNN (n=7 databases)", fontsize=14)

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#E91E63"]

    for ax_idx, (metric, ax) in enumerate(zip(metrics, axes.flat)):
        metric_vec = [per_db_metrics[db][metric] for db in CORRELATION_DBS]

        for i, (db, x, y) in enumerate(zip(CORRELATION_DBS, metric_vec, gain_vec)):
            ax.scatter(x, y, color=colors[i], s=80, zorder=5)
            ax.annotate(
                db.replace("rel-", ""),
                (x, y),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=7,
            )

        # Regression line if meaningful variance
        if len(set(metric_vec)) > 2:
            z = np.polyfit(metric_vec, gain_vec, 1)
            x_line = np.linspace(min(metric_vec), max(metric_vec), 100)
            ax.plot(x_line, np.polyval(z, x_line), "k--", alpha=0.4, linewidth=1)

        corr = spearman_results.get(metric, {})
        rho = corr.get("rho", None)
        p = corr.get("p_one_tailed", None)
        rho_str = f"ρ={rho:.3f}" if rho is not None else "ρ=N/A"
        p_str = f"p₁={p:.3f}" if p is not None else "p=N/A"
        ax.set_title(f"{metric_labels[metric]}\n{rho_str}, {p_str}", fontsize=10)
        ax.set_xlabel(metric_labels[metric], fontsize=9)
        ax.set_ylabel("Mean Relative Gain (RelGNN vs HeteroGNN)", fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "scatter_all_metrics.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out_path}")


def make_individual_scatter(
    metric: str,
    metric_label: str,
    metric_vec: list[float],
    gain_vec: list[float],
    corr_info: dict,
    output_dir: Path,
) -> None:
    """Individual scatter plot for a single metric."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#E91E63"]

    for i, (db, x, y) in enumerate(zip(CORRELATION_DBS, metric_vec, gain_vec)):
        ax.scatter(x, y, color=colors[i], s=100, zorder=5, label=db)
        ax.annotate(
            db.replace("rel-", ""),
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
        )

    if len(set(metric_vec)) > 2:
        z = np.polyfit(metric_vec, gain_vec, 1)
        x_line = np.linspace(min(metric_vec), max(metric_vec), 100)
        ax.plot(x_line, np.polyval(z, x_line), "k--", alpha=0.5, linewidth=1.5, label="Linear fit")

    rho = corr_info.get("rho", None)
    p_one = corr_info.get("p_one_tailed", None)
    tau = corr_info.get("tau", None)
    rho_str = f"Spearman ρ={rho:.3f}" if rho is not None else "ρ=N/A"
    p_str = f"p₁={p_one:.3f}" if p_one is not None else "p=N/A"
    tau_str = f"Kendall τ={tau:.3f}" if tau is not None else "τ=N/A"

    ax.set_title(f"{metric_label} vs RelGNN Gain\n{rho_str}, {p_str}, {tau_str}", fontsize=11)
    ax.set_xlabel(metric_label, fontsize=10)
    ax.set_ylabel("Mean Relative Gain (RelGNN vs HeteroGNN)", fontsize=10)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)

    safe_name = metric.replace("/", "_").replace(" ", "_")
    out_path = output_dir / f"scatter_{safe_name}.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out_path}")


def make_rpm_heatmaps(
    rpm_per_db: dict[str, np.ndarray],
    tables_per_db: dict[str, list[str]],
    output_dir: Path,
) -> None:
    """Heatmaps of RPM matrices for all 7 correlation databases."""
    n_dbs = len(CORRELATION_DBS)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle("Relational Propagation Matrices (Strategy B, entropy-capped)", fontsize=13)
    axes = axes.flat

    for i, db in enumerate(CORRELATION_DBS):
        ax = axes[i]
        RPM = rpm_per_db.get(db, np.zeros((1, 1)))
        tables = tables_per_db.get(db, ["?"])

        im = ax.imshow(RPM, cmap="YlOrRd", aspect="auto")
        ax.set_title(db, fontsize=9)
        short_names = [t[:8] for t in tables]
        ax.set_xticks(range(len(tables)))
        ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(tables)))
        ax.set_yticklabels(short_names, fontsize=6)
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)

    # Hide the last axis if odd count
    if n_dbs < 8:
        for j in range(n_dbs, 8):
            axes[j].set_visible(False)

    plt.tight_layout()
    out_path = output_dir / "rpm_heatmaps.png"
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out_path}")


def make_singular_vector_heatmap(
    keystone_per_db: dict[str, dict],
    tables_per_db: dict[str, list[str]],
    output_dir: Path,
) -> None:
    """Bar charts of |U[:,0]| per database, keystone table highlighted."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle("Left Singular Vector |U[:,0]| per Database (Keystone Table Identification)", fontsize=12)
    axes = axes.flat

    for i, db in enumerate(CORRELATION_DBS):
        ax = axes[i]
        ks = keystone_per_db.get(db, {})
        tables = tables_per_db.get(db, [])
        sv = ks.get("singular_vector_left", [0.0] * len(tables))
        keystone = ks.get("keystone_left")

        colors_bar = []
        for t in tables:
            if t == keystone:
                colors_bar.append("#E91E63")
            else:
                colors_bar.append("#78909C")

        ax.bar(range(len(tables)), sv, color=colors_bar)
        ax.set_title(f"{db}\nKeystone: {keystone or 'N/A'}", fontsize=8)
        short_names = [t[:8] for t in tables]
        ax.set_xticks(range(len(tables)))
        ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=6)
        ax.set_ylabel("|U[:,0]|", fontsize=7)

        # Add legend
        if i == 0:
            legend_patches = [
                mpatches.Patch(color="#E91E63", label="Keystone"),
                mpatches.Patch(color="#78909C", label="Other"),
            ]
            ax.legend(handles=legend_patches, fontsize=6)

    if len(CORRELATION_DBS) < 8:
        for j in range(len(CORRELATION_DBS), 8):
            axes[j].set_visible(False)

    plt.tight_layout()
    out_path = output_dir / "singular_vector_heatmap.png"
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out_path}")


def make_correlation_summary_table(
    spearman_results: dict[str, dict],
    kendall_results: dict[str, dict],
    output_dir: Path,
) -> None:
    """Matplotlib table image of rho/p/tau/p_k per metric."""
    metrics = ["sigma1", "frobenius_norm", "max_path_product", "leontief_max_col_sum",
               "baseline_edge_density", "baseline_mean_sqrt_cardinality", "baseline_max_cardinality"]
    metric_labels = {
        "sigma1": "σ₁(RPM)",
        "frobenius_norm": "Frobenius",
        "max_path_product": "Max-Path",
        "leontief_max_col_sum": "Leontief",
        "baseline_edge_density": "Baseline: Edge Density",
        "baseline_mean_sqrt_cardinality": "Baseline: Mean√Card",
        "baseline_max_cardinality": "Baseline: Max Card",
    }

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")

    headers = ["Metric", "Spearman ρ", "p (1-tail)", "Kendall τ", "p_k (1-tail)", "Verdict"]
    rows = []
    for m in metrics:
        s = spearman_results.get(m, {})
        k = kendall_results.get(m, {})
        rho = s.get("rho", None)
        p_one = s.get("p_one_tailed", None)
        tau = k.get("tau", None)
        p_k = k.get("p_k_one_tailed", None)
        verdict = determine_verdict(rho, p_one)

        rho_str = f"{rho:.3f}" if rho is not None else "N/A"
        p_str = f"{p_one:.3f}" if p_one is not None else "N/A"
        tau_str = f"{tau:.3f}" if tau is not None else "N/A"
        pk_str = f"{p_k:.3f}" if p_k is not None else "N/A"
        rows.append([metric_labels.get(m, m), rho_str, p_str, tau_str, pk_str, verdict])

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    # Color verdicts
    for i, row in enumerate(rows):
        verdict = row[-1]
        color = "#C8E6C9" if verdict == "CONFIRMED" else (
            "#FFF9C4" if verdict == "NOT_CONFIRMED_MARGINAL" else "#FFCDD2"
        )
        table[i + 1, 5].set_facecolor(color)

    plt.title("Correlation Summary: RPM Metrics & Baselines vs RelGNN Gain (n=7)", fontsize=11)
    plt.tight_layout()
    out_path = output_dir / "correlation_summary_table.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out_path}")


def make_baseline_scatter(
    per_db_metrics: dict[str, dict],
    gain_vec: list[float],
    spearman_results: dict[str, dict],
    output_dir: Path,
) -> None:
    """Scatter plots for baseline metrics (comparison)."""
    baselines = [
        ("baseline_edge_density", "Baseline: Edge Density (n_edges/n_tables)"),
        ("baseline_mean_sqrt_cardinality", "Baseline: Mean √Cardinality"),
        ("baseline_max_cardinality", "Baseline: Max Cardinality"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Baseline Metrics vs RelGNN Gain (comparison to RPM-based metrics)", fontsize=12)
    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#E91E63"]

    for ax, (metric, label) in zip(axes, baselines):
        metric_vec = [per_db_metrics[db][metric] for db in CORRELATION_DBS]

        for i, (db, x, y) in enumerate(zip(CORRELATION_DBS, metric_vec, gain_vec)):
            ax.scatter(x, y, color=colors[i], s=80, zorder=5)
            ax.annotate(db.replace("rel-", ""), (x, y), textcoords="offset points",
                        xytext=(5, 3), fontsize=7)

        if len(set(metric_vec)) > 2:
            z = np.polyfit(metric_vec, gain_vec, 1)
            x_line = np.linspace(min(metric_vec), max(metric_vec), 100)
            ax.plot(x_line, np.polyval(z, x_line), "k--", alpha=0.4, linewidth=1)

        corr = spearman_results.get(metric, {})
        rho = corr.get("rho", None)
        p = corr.get("p_one_tailed", None)
        rho_str = f"ρ={rho:.3f}" if rho is not None else "ρ=N/A"
        p_str = f"p₁={p:.3f}" if p is not None else "p=N/A"
        ax.set_title(f"{label}\n{rho_str}, {p_str}", fontsize=9)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("Mean Relative Gain", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "scatter_baselines.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {out_path}")


# ============================================================
# MAIN PIPELINE
# ============================================================
@logger.catch
def main() -> None:
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("RPM Alternative Metrics Experiment")
    logger.info("=" * 60)

    # --- STEP 1: Parse data ---
    db_schema_data = parse_full_data(DATA_PATH)
    db_gains = parse_research(RESEARCH_PATH)

    # --- STEP 2: Build RPMs and compute metrics for all databases ---
    all_db_names = list(db_schema_data.keys())
    logger.info(f"Processing {len(all_db_names)} databases: {all_db_names}")

    per_db_results: dict[str, dict] = {}
    rpm_per_db: dict[str, np.ndarray] = {}
    tables_per_db: dict[str, list[str]] = {}
    keystone_per_db: dict[str, dict] = {}

    for db in all_db_names:
        logger.info(f"--- Processing {db} ---")
        schema = db_schema_data[db]
        fk_edges = schema["fk_edges"]
        table_entropies = schema["table_entropies"]
        gains_info = db_gains.get(db, {})

        # Build RPM (Strategy B — primary)
        RPM_b, tables = build_rpm(fk_edges, table_entropies, entropy_cap=ENTROPY_CAP_B)
        # Build RPM (Strategy A — sensitivity)
        RPM_a = build_rpm_strategy_a(fk_edges, table_entropies)
        # Build RPM (Strategy C — stricter cap)
        RPM_c, _ = build_rpm(fk_edges, table_entropies, entropy_cap=ENTROPY_CAP_C)

        K = len(tables)
        logger.info(f"  {db}: K={K} tables, RPM shape={RPM_b.shape}, max={RPM_b.max():.3f}")

        # Check if nilpotent (zero matrix — rel-arxiv case)
        is_zero = np.allclose(RPM_b, 0)
        if is_zero:
            logger.warning(f"  {db}: RPM is zero matrix (all FK destinations have H=0)")

        # Check for self-loop (rel-stack case)
        has_selfloop = any(RPM_b[i, i] > 0 for i in range(K))
        if has_selfloop:
            logger.info(f"  {db}: has self-loop diagonal entry (non-nilpotent)")

        # Compute 4 RPM metrics
        sigma1_b = compute_sigma1(RPM_b)
        sigma1_a = compute_sigma1(RPM_a)
        sigma1_c = compute_sigma1(RPM_c)
        frobenius_b = compute_frobenius(RPM_b)
        max_path = compute_max_path_product(RPM_b, tables)
        leontief = compute_leontief(RPM_b)

        logger.info(f"  σ₁={sigma1_b:.4f}, Frob={frobenius_b:.4f}, MaxPath={max_path:.4f}, "
                    f"Leontief={leontief['max_col_sum']:.4f}")

        # Baseline metrics (comparison)
        baseline_edge = compute_baseline_edge_density(fk_edges, table_entropies)
        baseline_sqrt_card = compute_baseline_mean_sqrt_cardinality(fk_edges)
        baseline_max_card = compute_baseline_max_cardinality(fk_edges)

        # Keystone table
        hub_nodes = gains_info.get("hub_nodes", [])
        bridge_nodes = gains_info.get("bridge_nodes", [])
        ks = compute_keystone(RPM_b, tables, hub_nodes, bridge_nodes)
        logger.info(f"  Keystone: {ks['keystone_left']} ({ks['keystone_vs_relgnn_match']})")

        # Store
        per_db_results[db] = {
            "sigma1": sigma1_b,
            "sigma1_strategy_a": sigma1_a,
            "sigma1_strategy_c": sigma1_c,
            "frobenius_norm": frobenius_b,
            "max_path_product": max_path,
            "leontief_max_col_sum": leontief["max_col_sum"],
            "leontief_l2_col_sum": leontief["l2_col_sum"],
            "leontief_col_sums": leontief["col_sums_vector"],
            "baseline_edge_density": baseline_edge,
            "baseline_mean_sqrt_cardinality": baseline_sqrt_card,
            "baseline_max_cardinality": baseline_max_card,
            "relgnn_gain": gains_info.get("mean_rel_gain"),
            "relgnn_gain_max": gains_info.get("max_rel_gain"),
            "n_tables": K,
            "n_fk_edges": len(fk_edges),
            "is_zero_rpm": is_zero,
            "has_selfloop": has_selfloop,
        }
        rpm_per_db[db] = RPM_b
        tables_per_db[db] = tables
        keystone_per_db[db] = ks

        gc.collect()

    # --- STEP 3: Compute correlations ---
    logger.info("Computing correlations over 7 correlation databases...")

    # Filter to databases with both schema and perf data
    valid_dbs = [db for db in CORRELATION_DBS if db in per_db_results and
                 per_db_results[db]["relgnn_gain"] is not None]
    logger.info(f"Valid correlation databases: {valid_dbs} (n={len(valid_dbs)})")

    gain_vec = [per_db_results[db]["relgnn_gain"] for db in valid_dbs]

    metric_names = [
        "sigma1", "frobenius_norm", "max_path_product", "leontief_max_col_sum",
        "baseline_edge_density", "baseline_mean_sqrt_cardinality", "baseline_max_cardinality",
    ]
    spearman_results: dict[str, dict] = {}
    kendall_results: dict[str, dict] = {}

    for metric in metric_names:
        metric_vec = [per_db_results[db][metric] for db in valid_dbs]
        corr = compute_correlations(metric, metric_vec, gain_vec)
        spearman_results[metric] = {
            "rho": corr["rho"],
            "p_two_tailed": corr["p_two_tailed"],
            "p_one_tailed": corr["p_one_tailed"],
        }
        kendall_results[metric] = {
            "tau": corr["tau"],
            "p_k_two_tailed": corr["p_k_two_tailed"],
            "p_k_one_tailed": corr["p_k_one_tailed"],
        }
        verdict = determine_verdict(corr["rho"], corr["p_one_tailed"])
        rho_str = f"{corr['rho']:.3f}" if corr['rho'] is not None else "N/A"
        p_str = f"{corr['p_one_tailed']:.3f}" if corr['p_one_tailed'] is not None else "N/A"
        logger.info(f"  {metric}: ρ={rho_str}, p₁={p_str} → {verdict}")

    # Find best metric among RPM-based ones
    rpm_metrics = ["sigma1", "frobenius_norm", "max_path_product", "leontief_max_col_sum"]
    best_metric = max(
        rpm_metrics,
        key=lambda m: abs(spearman_results[m]["rho"]) if spearman_results[m]["rho"] is not None else 0
    )
    best_rho = spearman_results[best_metric]["rho"]
    best_p = spearman_results[best_metric]["p_one_tailed"]
    best_verdict = determine_verdict(best_rho, best_p)
    logger.info(f"Best RPM metric: {best_metric} (ρ={best_rho:.3f}, verdict={best_verdict})")

    # Criterion A verdict (for primary hypothesis)
    primary_metric = "sigma1"
    criterion_a_verdict = determine_verdict(
        spearman_results[primary_metric]["rho"],
        spearman_results[primary_metric]["p_one_tailed"],
    )

    # --- STEP 4: Generate visualizations ---
    logger.info("Generating visualizations...")

    # Full correlation databases metrics (including any that might not be in valid_dbs fallback)
    per_db_for_plots = {db: per_db_results[db] for db in valid_dbs}

    make_scatter_all_metrics(per_db_for_plots, gain_vec, spearman_results, OUTPUT_DIR)
    make_rpm_heatmaps(rpm_per_db, tables_per_db, OUTPUT_DIR)
    make_singular_vector_heatmap(keystone_per_db, tables_per_db, OUTPUT_DIR)
    make_correlation_summary_table(spearman_results, kendall_results, OUTPUT_DIR)
    make_baseline_scatter(per_db_for_plots, gain_vec, spearman_results, OUTPUT_DIR)

    # Individual scatter plots for 4 RPM metrics
    metric_labels = {
        "sigma1": "σ₁(RPM) — Largest Singular Value",
        "frobenius_norm": "Frobenius Norm ‖RPM‖_F",
        "max_path_product": "Max-Path Product",
        "leontief_max_col_sum": "Leontief Max Column Sum",
    }
    for metric in rpm_metrics:
        metric_vec = [per_db_results[db][metric] for db in valid_dbs]
        make_individual_scatter(
            metric,
            metric_labels[metric],
            metric_vec,
            gain_vec,
            spearman_results[metric],
            OUTPUT_DIR,
        )

    # --- STEP 5: Assemble method_out.json ---
    logger.info("Assembling method_out.json...")

    # Per-database section (rich analysis)
    per_database_out: dict[str, dict] = {}
    for db in all_db_names:
        res = per_db_results.get(db, {})
        schema = db_schema_data.get(db, {})
        gains_info = db_gains.get(db, {})
        ks = keystone_per_db.get(db, {})

        per_database_out[db] = {
            "directed_RPM": rpm_per_db[db].tolist() if db in rpm_per_db else [],
            "table_names": tables_per_db.get(db, []),
            "n_tables": res.get("n_tables", 0),
            "n_fk_edges": res.get("n_fk_edges", 0),
            "sigma1": res.get("sigma1"),
            "sigma1_strategy_a": res.get("sigma1_strategy_a"),
            "sigma1_strategy_c": res.get("sigma1_strategy_c"),
            "frobenius_norm": res.get("frobenius_norm"),
            "max_path_product": res.get("max_path_product"),
            "leontief_sum": {
                "max_col_sum": res.get("leontief_max_col_sum"),
                "l2_col_sum": res.get("leontief_l2_col_sum"),
                "col_sums_vector": res.get("leontief_col_sums", []),
            },
            "relgnn_gain": gains_info.get("mean_rel_gain"),
            "relgnn_gain_max": gains_info.get("max_rel_gain"),
            "task_details": gains_info.get("task_details", []),
            "keystone_table_singular": ks.get("keystone_left"),
            "keystone_table_right_sv": ks.get("keystone_right"),
            "singular_vector_left": ks.get("singular_vector_left", []),
            "singular_vector_right": ks.get("singular_vector_right", []),
            "table_entropies": schema.get("table_entropies", {}),
            "hub_nodes_relgnn": gains_info.get("hub_nodes", []),
            "bridge_nodes_relgnn": gains_info.get("bridge_nodes", []),
            "keystone_vs_relgnn_match": ks.get("keystone_vs_relgnn_match", "N/A"),
            "is_zero_rpm": res.get("is_zero_rpm", False),
            "has_selfloop": res.get("has_selfloop", False),
            "baseline_edge_density": res.get("baseline_edge_density"),
            "baseline_mean_sqrt_cardinality": res.get("baseline_mean_sqrt_cardinality"),
            "baseline_max_cardinality": res.get("baseline_max_cardinality"),
        }

    metadata_out = {
        "experiment_id": "experiment_iter3_dir1",
        "n_databases_with_schema": len(all_db_names),
        "n_databases_with_perf": len(valid_dbs),
        "correlation_databases": CORRELATION_DBS,
        "schema_only_databases": SCHEMA_ONLY_DBS,
        "valid_correlation_databases": valid_dbs,
        "per_database": per_database_out,
        "spearman_per_metric": spearman_results,
        "kendall_per_metric": kendall_results,
        "best_metric_name": best_metric,
        "best_metric_rho": best_rho,
        "criterion_a_verdict": criterion_a_verdict,
        "criterion_a_explanation": (
            f"Primary metric: σ₁(RPM) (Strategy B, entropy_cap={ENTROPY_CAP_B}). "
            f"Spearman ρ={spearman_results['sigma1']['rho']:.3f}, "
            f"p(one-tailed)={spearman_results['sigma1']['p_one_tailed']:.3f}, n=7. "
            f"Critical ρ for p<0.05 two-tailed at n=7 ≈ 0.714. "
            f"Best RPM metric overall: {best_metric} (ρ={best_rho:.3f}). "
            f"Verdict: {criterion_a_verdict}."
        ),
        "strategy_b_entropy_cap": ENTROPY_CAP_B,
        "strategy_a_epsilon": EPSILON_A,
        "strategy_c_entropy_cap": ENTROPY_CAP_C,
        "notes": {
            "nilpotency_explanation": (
                "DAG-structured FK schemas => nilpotent RPM => spectral radius=0 for all DAG DBs. "
                "sigma1(RPM) (largest singular value) is NOT zero even for nilpotent matrices, "
                "breaking the degeneracy that afflicted the original R0^rel metric."
            ),
            "rel_arxiv_zero_matrix": (
                "All FK destinations in rel-arxiv (paperAuthors, citations) have H=0.0 "
                "=> RPM=0 matrix => all metrics=0. This database cannot distinguish schema complexity."
            ),
            "rel_stack_selfloop": (
                "Only non-nilpotent database: posts->posts diagonal entry != 0 due to ParentId self-loop. "
                "This creates a non-zero diagonal, breaking nilpotency."
            ),
            "n7_statistical_power": (
                "n=7 limits statistical power. Critical Spearman rho for p<0.05 two-tailed at n=7 ≈ 0.714. "
                "Critical rho for p<0.05 one-tailed at n=7 ≈ 0.643. "
                "Results should be interpreted cautiously."
            ),
            "baseline_comparison": (
                "Three baselines computed: edge_density (n_edges/n_tables), mean_sqrt_cardinality, "
                "max_cardinality. These ignore entropy weighting, serving as ablation baselines. "
                "Comparison shows whether entropy-weighted RPM metrics add predictive value."
            ),
        },
        "runtime_seconds": time.time() - t_start,
    }

    # Build exp_gen_sol_out format: datasets with examples
    # One example per database; input=features, output=mean_relgnn_gain
    examples_list = []
    for db in all_db_names:
        res = per_db_results.get(db, {})
        gain = res.get("relgnn_gain")

        features = {
            "database": db,
            "n_tables": res.get("n_tables", 0),
            "n_fk_edges": res.get("n_fk_edges", 0),
            "sigma1": res.get("sigma1", 0.0),
            "frobenius_norm": res.get("frobenius_norm", 0.0),
            "max_path_product": res.get("max_path_product", 0.0),
            "leontief_max_col_sum": res.get("leontief_max_col_sum", 0.0),
            "baseline_edge_density": res.get("baseline_edge_density", 0.0),
            "baseline_mean_sqrt_cardinality": res.get("baseline_mean_sqrt_cardinality", 0.0),
        }

        example: dict[str, Any] = {
            "input": json.dumps(features),
            "output": str(gain) if gain is not None else "null",
            "predict_sigma1": str(res.get("sigma1", 0.0)),
            "predict_frobenius": str(res.get("frobenius_norm", 0.0)),
            "predict_max_path": str(res.get("max_path_product", 0.0)),
            "predict_leontief": str(res.get("leontief_max_col_sum", 0.0)),
            "predict_baseline_edge_density": str(res.get("baseline_edge_density", 0.0)),
            "metadata_database": db,
            "metadata_has_perf_scores": gain is not None,
            "metadata_sigma1": res.get("sigma1", 0.0),
            "metadata_frobenius": res.get("frobenius_norm", 0.0),
            "metadata_max_path": res.get("max_path_product", 0.0),
            "metadata_leontief": res.get("leontief_max_col_sum", 0.0),
            "metadata_relgnn_gain": gain,
            "metadata_n_tables": res.get("n_tables", 0),
            "metadata_n_fk_edges": res.get("n_fk_edges", 0),
            "metadata_is_correlation_db": db in CORRELATION_DBS,
            "metadata_keystone": keystone_per_db.get(db, {}).get("keystone_left"),
            "metadata_keystone_match": keystone_per_db.get(db, {}).get("keystone_vs_relgnn_match", "N/A"),
        }
        examples_list.append(example)

    method_out = {
        "metadata": metadata_out,
        "datasets": [
            {
                "dataset": "rpm_metrics_correlation",
                "examples": examples_list,
            }
        ],
    }

    # Save method_out.json
    out_path = OUTPUT_DIR / "method_out.json"
    out_path.write_text(json.dumps(method_out, indent=2))
    logger.info(f"Saved method_out.json ({out_path.stat().st_size / 1024:.1f} KB)")

    # --- Final summary ---
    t_elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info(f"Experiment complete in {t_elapsed:.1f}s")
    logger.info(f"Best RPM metric: {best_metric} (ρ={best_rho:.3f}, verdict={best_verdict})")
    logger.info(f"σ₁ criterion A verdict: {criterion_a_verdict}")
    logger.info("=" * 60)

    # Print correlation results table
    logger.info("\nCorrelation Summary:")
    for metric in metric_names:
        s = spearman_results[metric]
        rho = s["rho"]
        p = s["p_one_tailed"]
        verdict = determine_verdict(rho, p)
        rho_s = f"{rho:.3f}" if rho is not None else "N/A"
        p_s = f"{p:.3f}" if p is not None else "N/A"
        logger.info(f"  {metric:40s}: ρ={rho_s}, p₁={p_s} → {verdict}")


if __name__ == "__main__":
    main()
