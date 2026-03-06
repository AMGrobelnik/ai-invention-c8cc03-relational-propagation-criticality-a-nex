#!/usr/bin/env python3
"""
Relational Propagation Criticality: RPM Construction, R0^rel Computation & Hypothesis Testing.

Constructs K×K Relational Propagation Matrix (RPM) per database from FK cardinalities
and table entropies, computes spectral radius R0^rel, identifies keystone tables,
and tests three success criteria:
(a) Spearman ρ between R0^rel and normalized RelGNN performance
(b) Structural depth prediction
(c) Subcritical vs supercritical RelGNN gain analysis

Key design choice: BIDIRECTIONAL RPM
  RelGNN performs bidirectional message passing along FK edges. Therefore the RPM
  includes both forward (parent→child, fan-out) and backward (child→parent, fan-in)
  propagation. For FK edge src→dst with cardinality C:
    RPM[src, dst] = sqrt(C) * H_dst / H_src  (forward: C children receive messages)
    RPM[dst, src] = sqrt(C) * H_src / H_dst  (backward: 1 parent aggregates from C children)
  This makes the matrix symmetric in terms of sqrt(C) (not in values due to entropy weights)
  and gives non-zero spectral radius even for DAG-structured FK graphs.

Baseline: Directed unweighted cardinality matrix (no entropy weighting, forward only).

Outputs:
  - method_out.json  (exp_gen_sol_out schema)
  - fig1_r0_bar.png ... fig5_relgnn_gain_by_criticality.png
"""

import json
import math
import resource
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
from loguru import logger
from scipy.stats import mannwhitneyu, spearmanr

# =========================================================
# LOGGING SETUP
# =========================================================
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# =========================================================
# PATHS
# =========================================================
WORKSPACE = Path(__file__).parent
DATA_FILE = Path(
    "/ai-inventor/aii_pipeline/runs/run__20260306_000514"
    "/3_invention_loop/iter_1/gen_art/data_id2_it1__claude-sonnet-4-6"
    "/full_data_out.json"
)
RESEARCH_FILE = Path(
    "/ai-inventor/aii_pipeline/runs/run__20260306_000514"
    "/3_invention_loop/iter_1/gen_art/research_id1_it1__claude-sonnet-4-6"
    "/research_out.json"
)
OUTPUT_DIR = WORKSPACE

# =========================================================
# HARDWARE RESOURCE LIMITS (cgroup-aware)
# =========================================================
def _container_ram_gb() -> float:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return psutil.virtual_memory().total / 1e9


TOTAL_RAM_GB = _container_ram_gb()
RAM_BUDGET = int(min(TOTAL_RAM_GB * 0.6, 16) * 1024**3)  # 60% of container RAM, max 16 GB
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
logger.info(f"Container RAM: {TOTAL_RAM_GB:.1f} GB | Budget: {RAM_BUDGET / 1e9:.1f} GB virtual")

# =========================================================
# V1 DATABASES (with RelGNN performance data)
# =========================================================
V1_DATABASES = ["rel-amazon", "rel-f1", "rel-stack", "rel-trial", "rel-hm", "rel-avito", "rel-event"]
EPS = 1e-6  # Epsilon for zero-entropy guard

# =========================================================
# STEP 1: PARSE full_data_out.json
# =========================================================

def parse_full_data(path: Path) -> dict:
    """Parse full_data_out.json into per-database entropy maps and FK edges."""
    logger.info(f"Parsing data from {path}")
    data = json.loads(path.read_text())
    result = {}

    for db_obj in data["datasets"]:
        db = db_obj["dataset"]
        entropy_map: dict[str, float] = {}
        fk_edges = []
        raw_examples = db_obj["examples"]

        for ex in raw_examples:
            ex_type = ex.get("metadata_example_type", "")

            if ex_type == "table_entropy":
                table = ex["metadata_table_name"]
                entropy_map[table] = float(ex["output"])

            elif ex_type == "fk_edge":
                inp = json.loads(ex["input"])
                fk_edges.append({
                    "src": ex["metadata_src"],
                    "dst": ex["metadata_dst"],
                    "cardinality": float(ex["output"]),
                    "src_entropy": float(inp.get("src_entropy", 0.0)),
                    "dst_entropy": float(inp.get("dst_entropy", 0.0)),
                })

        # Fallback: fill missing table entropies from FK edge data
        for e in fk_edges:
            entropy_map.setdefault(e["src"], e["src_entropy"])
            entropy_map.setdefault(e["dst"], e["dst_entropy"])

        # Guard: replace zero entropy with epsilon
        for t in list(entropy_map):
            if entropy_map[t] == 0.0:
                logger.warning(f"{db}.{t}: H=0, replacing with {EPS}")
                entropy_map[t] = EPS

        result[db] = {
            "entropy_map": entropy_map,
            "fk_edges": fk_edges,
            "raw_examples": raw_examples,
        }
        logger.info(f"  {db}: {len(entropy_map)} tables, {len(fk_edges)} FK edges")

    logger.info(f"Parsed {len(result)} databases")
    return result


# =========================================================
# STEP 2: BUILD RPM FOR EACH DATABASE
# =========================================================

def build_rpm(
    entropy_map: dict[str, float],
    fk_edges: list[dict],
) -> tuple[np.ndarray, list[str], list[dict], dict[tuple, float]]:
    """
    Build K×K Relational Propagation Matrix (bidirectional, entropy-weighted).

    For each FK edge src→dst with cardinality C:
      RPM[src, dst] = sqrt(C) * H_dst / H_src  (forward: fan-out propagation)
      RPM[dst, src] = sqrt(C) * H_src / H_dst  (backward: fan-in aggregation)

    Justification: RelGNN message passing is bidirectional. The bidirectional matrix
    captures information flow in both directions and gives non-zero spectral radius
    even for DAG-structured schemas, making the R0^rel metric meaningful for all databases.
    """
    tables = sorted(entropy_map.keys())
    K = len(tables)
    idx = {t: i for i, t in enumerate(tables)}
    RPM = np.zeros((K, K), dtype=float)

    # Aggregate FK edges: use max cardinality for duplicate (src,dst) pairs
    edge_cardinality: dict[tuple, float] = {}
    for e in fk_edges:
        key = (e["src"], e["dst"])
        edge_cardinality[key] = max(edge_cardinality.get(key, 0.0), e["cardinality"])

    rpm_entries_used = []
    for (src, dst), cardinality in edge_cardinality.items():
        if src not in idx or dst not in idx:
            logger.warning(f"Skipping edge {src}→{dst}: table not in entropy map")
            continue
        H_src = entropy_map[src]
        H_dst = entropy_map[dst]

        # Forward (parent→child fan-out)
        val_fwd = math.sqrt(cardinality) * H_dst / H_src
        # Backward (child→parent fan-in, same cardinality magnitude)
        val_bwd = math.sqrt(cardinality) * H_src / H_dst

        RPM[idx[src], idx[dst]] += val_fwd
        RPM[idx[dst], idx[src]] += val_bwd

        rpm_entries_used.append({
            "src": src, "dst": dst,
            "cardinality": cardinality,
            "H_src": H_src, "H_dst": H_dst,
            "rpm_entry_forward": val_fwd,
            "rpm_entry_backward": val_bwd,
        })

    return RPM, tables, rpm_entries_used, edge_cardinality


def build_rpm_baseline(
    entropy_map: dict[str, float],
    fk_edges: list[dict],
    edge_cardinality: dict[tuple, float],
) -> tuple[np.ndarray, list[dict]]:
    """
    BASELINE: Directed, unweighted cardinality matrix.
    RPM_base[src, dst] = sqrt(cardinality) (forward direction only, no entropy weighting).

    This tests whether bidirectionality and entropy information add value over
    a simple directed cardinality model. For DAG FK graphs, ρ(RPM_base) = 0
    since nilpotent matrices have zero spectral radius.
    """
    tables = sorted(entropy_map.keys())
    K = len(tables)
    idx = {t: i for i, t in enumerate(tables)}
    RPM_base = np.zeros((K, K), dtype=float)

    base_entries = []
    for (src, dst), cardinality in edge_cardinality.items():
        if src not in idx or dst not in idx:
            continue
        val = math.sqrt(cardinality)
        RPM_base[idx[src], idx[dst]] = val
        base_entries.append({
            "src": src, "dst": dst,
            "cardinality": cardinality,
            "rpm_base_entry": val,
        })

    return RPM_base, base_entries


# =========================================================
# STEP 3: COMPUTE R0^rel = spectral radius ρ(RPM)
# =========================================================

def compute_r0(RPM: np.ndarray) -> tuple[float, str, list[float], Optional[float]]:
    """Compute spectral radius and criticality label."""
    try:
        eigenvalues = np.linalg.eigvals(RPM)
    except np.linalg.LinAlgError:
        logger.warning("eigvals failed, falling back to SVD upper bound")
        _, s, _ = np.linalg.svd(RPM)
        rho = float(s[0])
        eigenvalues = np.array([rho])

    rho = float(np.max(np.abs(eigenvalues)))

    if rho < 1.0:
        label = "subcritical"
        pred_depth: Optional[float] = 1.0 / (1.0 - rho)
    elif abs(rho - 1.0) < 1e-10:
        label = "critical"
        pred_depth = None
    else:
        label = "supercritical"
        pred_depth = None

    evals_real = eigenvalues.real.tolist()
    return rho, label, evals_real, pred_depth


# =========================================================
# STEP 4: DOMINANT LEFT EIGENVECTOR (keystone table)
# =========================================================

def compute_left_eigenvector(
    RPM: np.ndarray, tables: list[str]
) -> tuple[dict[str, float], str, list[dict]]:
    """Compute dominant left eigenvector to identify keystone table."""
    try:
        evals, evecs = np.linalg.eig(RPM.T)
        dominant_idx = int(np.argmax(np.abs(evals)))
        raw_vec = np.abs(evecs[:, dominant_idx].real)
    except np.linalg.LinAlgError:
        logger.warning("eig failed for left eigenvector, using uniform distribution")
        raw_vec = np.ones(len(tables))

    total = raw_vec.sum() + 1e-12
    norm_vec = raw_vec / total

    sorted_indices = np.argsort(-norm_vec)
    ranking = [
        {"rank": r + 1, "table": tables[i], "component": float(norm_vec[i])}
        for r, i in enumerate(sorted_indices)
    ]
    keystone = ranking[0]["table"]
    eigvec_dict = {tables[i]: float(norm_vec[i]) for i in range(len(tables))}
    return eigvec_dict, keystone, ranking


# =========================================================
# STEP 5: NORMALIZE PERFORMANCE SCORES (v1 only)
# =========================================================

def normalize_performance(
    research_data: dict,
) -> tuple[dict[str, Optional[float]], dict[str, Optional[float]], list[dict]]:
    """Z-score normalize task performance within type groups across v1 databases."""
    groups: dict[str, list[float]] = {
        "entity_classification": [],
        "entity_regression": [],
        "recommendation": [],
    }
    task_records = []

    for db in V1_DATABASES:
        db_data = research_data.get("databases", {}).get(db, {})
        for task in db_data.get("tasks", []):
            raw = task["best_score_relgnn"]
            # Unify direction: higher=better always
            if not task["higher_is_better"]:
                raw = -raw
            task_type = task.get("type", "entity_classification")
            if task_type not in groups:
                task_type = "entity_classification"
            groups[task_type].append(raw)
            task_records.append({
                "db": db,
                "task": task["name"],
                "type": task_type,
                "raw": raw,
                "gain_pct": task.get("relgnn_vs_hetero_gain_pct", 0),
            })

    # Z-score within each group
    group_stats: dict[str, dict] = {}
    for grp, vals in groups.items():
        mu = float(np.mean(vals)) if vals else 0.0
        sigma = float(np.std(vals)) if len(vals) > 1 else 1.0
        sigma = sigma if sigma > 0 else 1.0
        group_stats[grp] = {"mu": mu, "sigma": sigma, "n": len(vals)}

    for rec in task_records:
        gs = group_stats[rec["type"]]
        rec["z_score"] = float((rec["raw"] - gs["mu"]) / gs["sigma"])

    # Aggregate per database
    db_perf: dict[str, Optional[float]] = {}
    db_gain: dict[str, Optional[float]] = {}
    for db in V1_DATABASES:
        tasks = [r for r in task_records if r["db"] == db]
        if tasks:
            db_perf[db] = float(np.mean([r["z_score"] for r in tasks]))
            db_gain[db] = float(np.mean([r["gain_pct"] for r in tasks]))
        else:
            db_perf[db] = None
            db_gain[db] = None

    logger.info(f"Normalized performance for {sum(1 for v in db_perf.values() if v is not None)} v1 databases")
    for db in V1_DATABASES:
        perf = db_perf[db]
        gain = db_gain[db]
        perf_str = f"{perf:.4f}" if perf is not None else "N/A"
        gain_str = f"{gain:.1f}" if gain is not None else "N/A"
        logger.info(f"  {db}: z_score={perf_str}, gain={gain_str}%")

    return db_perf, db_gain, task_records


# =========================================================
# STEP 6: SPEARMAN CORRELATION (Criterion a)
# =========================================================

def correlation_analysis(
    r0_map: dict[str, float],
    r0_base_map: dict[str, float],
    perf_map: dict[str, Optional[float]],
    max_depth_map: dict[str, int],
) -> dict:
    """Spearman correlation between R0^rel and normalized performance."""
    dbs = [
        db for db in V1_DATABASES
        if perf_map.get(db) is not None and db in r0_map
    ]
    r0_vec = [r0_map[db] for db in dbs]
    r0_base_vec = [r0_base_map.get(db, 0.0) for db in dbs]
    perf_vec = [perf_map[db] for db in dbs]
    depth_vec = [max_depth_map.get(db, 0) for db in dbs]

    rho_r0_perf, p_r0_perf = spearmanr(r0_vec, perf_vec)
    rho_base_perf, p_base_perf = spearmanr(r0_base_vec, perf_vec)
    rho_depth_perf, p_depth_perf = spearmanr(depth_vec, perf_vec)

    n = len(dbs)
    # For n=7, |rho|>=0.786 required for p<0.05 two-tailed
    rho_r0_perf_f = float(rho_r0_perf)
    p_r0_perf_f = float(p_r0_perf)
    if abs(rho_r0_perf_f) >= 0.786 and p_r0_perf_f < 0.05:
        verdict_a = "CONFIRM"
    elif abs(rho_r0_perf_f) >= 0.5:
        verdict_a = "PARTIAL"
    else:
        verdict_a = "DISCONFIRM"

    logger.info(
        f"Criterion (a): Spearman rho(R0^rel, perf)={rho_r0_perf_f:.3f} "
        f"(p={p_r0_perf_f:.3f}), verdict={verdict_a}"
    )
    logger.info(
        f"  Baseline Spearman rho(R0_base, perf)={float(rho_base_perf):.3f} "
        f"(p={float(p_base_perf):.3f})"
    )
    logger.info(
        f"  Depth Spearman rho(depth, perf)={float(rho_depth_perf):.3f} "
        f"(p={float(p_depth_perf):.3f})"
    )

    return {
        "databases_ordered": dbs,
        "r0_vector": r0_vec,
        "r0_baseline_vector": r0_base_vec,
        "normalized_perf_vector": perf_vec,
        "max_join_depth_vector": depth_vec,
        "n_samples": n,
        "spearman_r0_vs_perf": {"rho": float(rho_r0_perf), "p_value": float(p_r0_perf)},
        "spearman_r0_baseline_vs_perf": {"rho": float(rho_base_perf), "p_value": float(p_base_perf)},
        "spearman_maxdepth_vs_perf": {"rho": float(rho_depth_perf), "p_value": float(p_depth_perf)},
        "significance_note": (
            "n=7: |rho|>=0.786 required for p<0.05 two-tailed. "
            "|rho|>=0.5 treated as directional support (PARTIAL)."
        ),
        "criterion_a_verdict": verdict_a,
        "r0_advantage_over_baseline": float(abs(rho_r0_perf) - abs(rho_base_perf)),
    }


# =========================================================
# STEP 7: DEPTH ANALYSIS (Criterion b)
# =========================================================

def depth_analysis(
    r0_map: dict[str, float],
    max_depth_map: dict[str, int],
    pred_depth_map: dict[str, Optional[float]],
) -> dict:
    """Structural depth prediction analysis."""
    subcrit = {
        db: pred_depth_map[db]
        for db in V1_DATABASES
        if db in pred_depth_map and pred_depth_map[db] is not None
    }
    dbs = list(subcrit.keys())

    rho_val: Optional[float] = None
    p_val: Optional[float] = None

    if len(dbs) >= 3:
        pred_vals = [subcrit[db] for db in dbs]
        depth_vals = [max_depth_map.get(db, 1) for db in dbs]
        try:
            rv, pv = spearmanr(pred_vals, depth_vals)
            rho_val = float(rv)
            p_val = float(pv)
        except Exception:
            logger.exception("spearmanr failed for depth analysis")

    return {
        "subcritical_databases": dbs,
        "predicted_effective_depth_map": {db: float(subcrit[db]) for db in dbs},
        "max_join_depth_map": {db: max_depth_map.get(db) for db in dbs},
        "spearman_predicted_vs_maxdepth": {"rho": rho_val, "p_value": p_val},
        "criterion_b_verdict": "CANNOT_EVALUATE",
        "criterion_b_details": (
            "No empirical GNN depth training results in dependency data. "
            "Structural analysis only: predicted effective depth 1/(1-rho) vs max_join_depth."
        ),
    }


# =========================================================
# STEP 8: SUBCRITICAL vs SUPERCRITICAL GAIN (Criterion c)
# =========================================================

def relgnn_gain_analysis(
    r0_map: dict[str, float],
    r0_base_map: dict[str, float],
    gain_map: dict[str, Optional[float]],
) -> dict:
    """Mann-Whitney U test of RelGNN gain by criticality class."""
    subcrit = [
        (db, gain_map[db]) for db in V1_DATABASES
        if db in r0_map and r0_map[db] < 1.0 and gain_map.get(db) is not None
    ]
    supercrit = [
        (db, gain_map[db]) for db in V1_DATABASES
        if db in r0_map and r0_map[db] >= 1.0 and gain_map.get(db) is not None
    ]

    # Baseline criticality split (directed, unweighted)
    subcrit_base = [
        (db, gain_map[db]) for db in V1_DATABASES
        if db in r0_base_map and r0_base_map[db] < 1.0 and gain_map.get(db) is not None
    ]
    supercrit_base = [
        (db, gain_map[db]) for db in V1_DATABASES
        if db in r0_base_map and r0_base_map[db] >= 1.0 and gain_map.get(db) is not None
    ]

    mean_sub = float(np.mean([g for _, g in subcrit])) if subcrit else None
    mean_sup = float(np.mean([g for _, g in supercrit])) if supercrit else None

    u_stat: Optional[float] = None
    u_p: Optional[float] = None
    if len(subcrit) >= 2 and len(supercrit) >= 2:
        try:
            u_stat, u_p = mannwhitneyu(
                [g for _, g in supercrit],
                [g for _, g in subcrit],
                alternative="greater",
            )
            u_stat, u_p = float(u_stat), float(u_p)
        except Exception:
            logger.exception("mannwhitneyu failed")

    # Fall back to Spearman if only one group
    spearman_fallback: Optional[dict] = None
    if len(subcrit) < 2 or len(supercrit) < 2:
        all_dbs = [
            db for db in V1_DATABASES
            if db in r0_map and gain_map.get(db) is not None
        ]
        if len(all_dbs) >= 3:
            r0_vals = [r0_map[db] for db in all_dbs]
            gain_vals = [gain_map[db] for db in all_dbs]
            rv, pv = spearmanr(r0_vals, gain_vals)
            spearman_fallback = {
                "note": "Only one criticality class; using Spearman(R0^rel, gain_pct) instead.",
                "rho": float(rv),
                "p_value": float(pv),
            }

    direction_ok = (mean_sup is not None and mean_sub is not None and mean_sup > mean_sub)

    mean_sub_base = float(np.mean([g for _, g in subcrit_base])) if subcrit_base else None
    mean_sup_base = float(np.mean([g for _, g in supercrit_base])) if supercrit_base else None

    if spearman_fallback is not None:
        verdict_c = "CANNOT_EVALUATE"
    elif direction_ok:
        verdict_c = "CONFIRM"
    else:
        verdict_c = "DISCONFIRM"

    logger.info(
        f"Criterion (c): subcrit_dbs={[db for db, _ in subcrit]}, "
        f"supercrit_dbs={[db for db, _ in supercrit]}"
    )
    logger.info(
        f"  mean_sub={mean_sub}, mean_sup={mean_sup}, "
        f"direction_ok={direction_ok}, verdict={verdict_c}"
    )

    return {
        "subcritical_group": {
            "databases": [db for db, _ in subcrit],
            "mean_gain_pct": mean_sub,
            "individual_gains": [{db: g} for db, g in subcrit],
        },
        "supercritical_group": {
            "databases": [db for db, _ in supercrit],
            "mean_gain_pct": mean_sup,
            "individual_gains": [{db: g} for db, g in supercrit],
        },
        "baseline_subcritical_group": {
            "databases": [db for db, _ in subcrit_base],
            "mean_gain_pct": mean_sub_base,
        },
        "baseline_supercritical_group": {
            "databases": [db for db, _ in supercrit_base],
            "mean_gain_pct": mean_sup_base,
        },
        "direction_supercrit_higher": direction_ok,
        "mann_whitney_u": {"statistic": u_stat, "p_value": u_p},
        "spearman_fallback": spearman_fallback,
        "criterion_c_verdict": verdict_c,
    }


# =========================================================
# STEP 9: VISUALIZATIONS (5 figures)
# =========================================================

def _safe_fig(func):
    """Decorator to catch and log figure errors without stopping pipeline."""
    def wrapper(*args, **kwargs):
        try:
            func(*args, **kwargs)
        except Exception:
            logger.exception(f"{func.__name__} failed, skipping figure")
    return wrapper


@_safe_fig
def plot_r0_bars(r0_map: dict, r0_base_map: dict, output_dir: Path) -> None:
    """Fig 1: Horizontal bar chart of R0^rel per database (our method vs baseline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dbs = sorted(r0_map, key=lambda d: r0_map[d])
    vals_our = [r0_map[d] for d in dbs]
    vals_base = [r0_base_map.get(d, 0.0) for d in dbs]
    colors_our = ["steelblue" if r0_map[d] < 1.0 else "crimson" for d in dbs]

    y = np.arange(len(dbs))
    h = 0.35

    fig, ax = plt.subplots(figsize=(10, 7))
    bars1 = ax.barh(y - h / 2, vals_our, h, color=colors_our, label="Our method (bidir + entropy)", zorder=3)
    ax.barh(y + h / 2, vals_base, h, color="#aaaaaa", alpha=0.7, label="Baseline (directed + raw cardinality)", zorder=3)
    ax.axvline(x=1.0, linestyle="--", color="black", linewidth=1.5, label="Critical threshold (R₀=1)")
    ax.set_yticks(y)
    ax.set_yticklabels(dbs)
    ax.set_xlabel("R₀^rel (spectral radius)", fontsize=12)
    ax.set_title("Relational Basic Reproduction Number R₀^rel per Database\n(Our Method vs Baseline)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3, zorder=0)
    for i, (d, v) in enumerate(zip(dbs, vals_our)):
        label_str = f"{v:.3f}"
        ax.text(v + 0.02, i - h / 2, label_str, va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / "fig1_r0_bar.png", dpi=150)
    plt.close()
    logger.info("Saved fig1_r0_bar.png")


@_safe_fig
def plot_r0_vs_perf(
    r0_map: dict,
    r0_base_map: dict,
    perf_map: dict,
    spearman_result: dict,
    output_dir: Path,
) -> None:
    """Fig 2: Scatter of R0^rel vs normalized performance (our method vs baseline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dbs = spearman_result["databases_ordered"]
    x_our = spearman_result["r0_vector"]
    x_base = spearman_result["r0_baseline_vector"]
    y = spearman_result["normalized_perf_vector"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    configs = [
        (axes[0], x_our, "Our Method (bidir + entropy)", "spearman_r0_vs_perf", "steelblue"),
        (axes[1], x_base, "Baseline (directed + raw cardinality)", "spearman_r0_baseline_vs_perf", "gray"),
    ]

    for ax, x_vals, label, rho_key, color in configs:
        point_colors = ["crimson" if xi >= 1.0 else color for xi in x_vals]
        ax.scatter(x_vals, y, c=point_colors, s=90, zorder=3)
        for db, xi, yi in zip(dbs, x_vals, y):
            ax.annotate(
                db.replace("rel-", ""), (xi, yi),
                textcoords="offset points", xytext=(5, 5), fontsize=8
            )
        if len(set(x_vals)) >= 2:
            m, b_coef = np.polyfit(x_vals, y, 1)
            xr = np.linspace(min(x_vals) - 0.05, max(x_vals) + 0.05, 100)
            ax.plot(xr, m * xr + b_coef, "k--", alpha=0.5, linewidth=1)
        ax.axvline(x=1.0, linestyle=":", color="gray", alpha=0.7, label="R₀=1")
        sp = spearman_result[rho_key]
        ax.text(
            0.05, 0.95,
            f"Spearman ρ={sp['rho']:.3f}\np={sp['p_value']:.3f}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", alpha=0.3)
        )
        ax.set_xlabel("R₀^rel", fontsize=11)
        ax.set_ylabel("Mean Normalized Performance (z-score)", fontsize=11)
        ax.set_title(f"{label}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("R₀^rel vs. Normalized RelGNN Performance — Our Method vs Baseline", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / "fig2_r0_vs_perf.png", dpi=150)
    plt.close()
    logger.info("Saved fig2_r0_vs_perf.png")


@_safe_fig
def plot_rpm_heatmaps(rpm_results: dict, output_dir: Path) -> None:
    """Fig 3: Grid of K×K RPM heatmaps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rpm_results)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = np.array(axes).flatten() if n > 1 else np.array([axes])

    for ax, (db, res) in zip(axes_flat, rpm_results.items()):
        mat = np.array(res["rpm_matrix"])
        nonzero = mat[mat > 0]
        vmax = float(np.percentile(nonzero, 95)) if len(nonzero) > 0 else 1.0
        im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)
        tables = res["table_names"]
        if len(tables) <= 12:
            ax.set_xticks(range(len(tables)))
            ax.set_xticklabels(tables, rotation=45, ha="right", fontsize=5)
            ax.set_yticks(range(len(tables)))
            ax.set_yticklabels(tables, fontsize=5)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(
            f"{db}\nR₀={res['r0_rel']:.3f} ({res['criticality_label']})",
            fontsize=7
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes_flat[n:]:
        ax.axis("off")

    plt.suptitle("Relational Propagation Matrix (RPM) Heatmaps — Bidirectional Entropy-Weighted", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "fig3_rpm_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved fig3_rpm_heatmaps.png")


@_safe_fig
def plot_eigenvector_bars(rpm_results: dict, output_dir: Path) -> None:
    """Fig 4: Left eigenvector components per v1 database, keystone highlighted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v1_results = {db: res for db, res in rpm_results.items() if db in V1_DATABASES}
    n = len(v1_results)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows))
    axes_flat = np.array(axes).flatten() if n > 1 else np.array([axes])

    for ax, (db, res) in zip(axes_flat, v1_results.items()):
        ranking = res["keystone_table_ranking"]
        # Show top 10 for readability
        top = ranking[:10]
        tables = [r["table"] for r in top]
        vals = [r["component"] for r in top]
        keystone = res["keystone_table"]
        colors = ["crimson" if t == keystone else "steelblue" for t in tables]
        ax.barh(tables[::-1], vals[::-1], color=colors[::-1])
        ax.set_title(f"{db}\nKeystone: {keystone}", fontsize=8)
        ax.set_xlabel("Eigvec component", fontsize=7)
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(axis="x", alpha=0.3)

    for ax in axes_flat[n:]:
        ax.axis("off")

    plt.suptitle("Dominant Left Eigenvector of RPM (Keystone Table Identification)", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "fig4_keystone_eigvec.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved fig4_keystone_eigvec.png")


@_safe_fig
def plot_gain_by_criticality(
    gain_analysis_result: dict,
    r0_map: dict,
    gain_map: dict,
    output_dir: Path,
) -> None:
    """Fig 5: RelGNN gain by criticality class + continuous Spearman scatter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: categorical dot plot (subcritical vs supercritical)
    ax = axes[0]
    np.random.seed(42)
    for i, (grp_label, grp_data, color) in enumerate([
        ("Subcritical (R₀<1)", gain_analysis_result["subcritical_group"], "steelblue"),
        ("Supercritical (R₀≥1)", gain_analysis_result["supercritical_group"], "crimson"),
    ]):
        if not grp_data["individual_gains"]:
            continue
        gains = [list(d.values())[0] for d in grp_data["individual_gains"]]
        dbs_g = [list(d.keys())[0] for d in grp_data["individual_gains"]]
        jitter = np.random.uniform(-0.08, 0.08, len(gains))
        ax.scatter([i + j for j in jitter], gains, s=90, zorder=3, color=color, label=grp_label)
        for db, g in zip(dbs_g, gains):
            ax.annotate(
                db.replace("rel-", ""), (i, g),
                textcoords="offset points", xytext=(12, 0), fontsize=8
            )
        mean_val = grp_data["mean_gain_pct"]
        if mean_val is not None:
            ax.hlines(
                mean_val, i - 0.25, i + 0.25,
                colors=color, linewidth=2.5, zorder=4,
                label=f"Mean={mean_val:.1f}%"
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Subcritical\n(R₀<1)", "Supercritical\n(R₀≥1)"])
    ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
    ax.set_ylabel("Mean RelGNN Gain over HeteroGNN (%)", fontsize=11)
    ax.set_title("RelGNN Gains by R₀^rel Criticality Class\n(Our Method: Bidir + Entropy)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Right: continuous R0^rel vs gain Spearman scatter
    ax2 = axes[1]
    all_dbs = [
        db for db in V1_DATABASES
        if db in r0_map and gain_map.get(db) is not None
    ]
    if all_dbs:
        r0_vals = [r0_map[db] for db in all_dbs]
        gain_vals = [gain_map[db] for db in all_dbs]
        colors_pts = ["crimson" if r >= 1.0 else "steelblue" for r in r0_vals]
        ax2.scatter(r0_vals, gain_vals, c=colors_pts, s=90, zorder=3)
        for db, r0_v, g in zip(all_dbs, r0_vals, gain_vals):
            ax2.annotate(
                db.replace("rel-", ""), (r0_v, g),
                textcoords="offset points", xytext=(5, 5), fontsize=8
            )
        if len(set(r0_vals)) >= 2:
            m, b_coef = np.polyfit(r0_vals, gain_vals, 1)
            xr = np.linspace(min(r0_vals) - 0.05, max(r0_vals) + 0.05, 100)
            ax2.plot(xr, m * xr + b_coef, "k--", alpha=0.5)
        if len(all_dbs) >= 3:
            rv, pv = spearmanr(r0_vals, gain_vals)
            ax2.text(
                0.05, 0.95, f"Spearman ρ={rv:.3f}\np={pv:.3f}",
                transform=ax2.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round", alpha=0.3)
            )
        ax2.axvline(x=1.0, linestyle=":", color="gray", alpha=0.7, label="R₀=1 threshold")
        ax2.set_xlabel("R₀^rel", fontsize=11)
        ax2.set_ylabel("Mean RelGNN Gain over HeteroGNN (%)", fontsize=11)
        ax2.set_title("R₀^rel vs RelGNN Gain (Continuous)", fontsize=10)
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

    plt.suptitle("RelGNN Gains by R₀^rel Criticality — Our Method vs Threshold", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / "fig5_relgnn_gain_by_criticality.png", dpi=150)
    plt.close()
    logger.info("Saved fig5_relgnn_gain_by_criticality.png")


# =========================================================
# STEP 10: BUILD OUTPUT SCHEMA (exp_gen_sol_out)
# =========================================================

def build_output_examples(
    db_data: dict,
    rpm_results: dict,
) -> list[dict]:
    """
    Build datasets list matching exp_gen_sol_out schema.

    For FK edge examples:
      predict_our_method = RPM entry (bidirectional entropy-weighted: sqrt(C)*H_dst/H_src)
      predict_baseline   = sqrt(cardinality) (directed, no entropy weighting)

    For table_entropy examples:
      predict_our_method = dominant left eigenvector component (keystone importance score)
      predict_baseline   = global mean entropy (flat prediction)
    """
    datasets = []

    for db, dd in db_data.items():
        examples = []
        res = rpm_results.get(db, {})
        entropy_map = dd["entropy_map"]
        eigvec = res.get("left_eigenvector_normalized", {})

        # Global mean entropy for baseline table_entropy prediction
        mean_entropy = float(np.mean(list(entropy_map.values()))) if entropy_map else 0.5

        for ex in dd["raw_examples"]:
            ex_type = ex.get("metadata_example_type", "")
            out_example: dict = {}

            if ex_type == "fk_edge":
                src = ex.get("metadata_src", "")
                dst = ex.get("metadata_dst", "")
                cardinality = float(ex["output"])
                H_src = entropy_map.get(src, EPS)
                H_dst = entropy_map.get(dst, EPS)

                # Our method: entropy-weighted forward RPM entry
                predict_our = math.sqrt(cardinality) * H_dst / H_src
                # Baseline: sqrt(cardinality) only
                predict_base = math.sqrt(cardinality)

                out_example = {
                    "input": ex["input"],
                    "output": ex["output"],
                    "predict_our_method": str(round(predict_our, 6)),
                    "predict_baseline": str(round(predict_base, 6)),
                }

            elif ex_type == "table_entropy":
                table = ex.get("metadata_table_name", "")
                # Our method: dominant left eigenvector component
                predict_our = eigvec.get(table, mean_entropy)
                # Baseline: global mean entropy
                predict_base = mean_entropy

                out_example = {
                    "input": ex["input"],
                    "output": ex["output"],
                    "predict_our_method": str(round(predict_our, 6)),
                    "predict_baseline": str(round(predict_base, 6)),
                }

            else:
                out_example = {
                    "input": ex["input"],
                    "output": ex["output"],
                    "predict_our_method": "0.0",
                    "predict_baseline": "0.0",
                }

            # Copy all metadata_* fields (schema-compliant)
            for k, v in ex.items():
                if k.startswith("metadata_"):
                    out_example[k] = v

            examples.append(out_example)

        datasets.append({"dataset": db, "examples": examples})

    return datasets


# =========================================================
# MAIN PIPELINE
# =========================================================

@logger.catch
def main() -> None:
    logger.info("=== Relational Propagation Criticality Experiment ===")
    logger.info("Method: Bidirectional entropy-weighted RPM vs. Directed unweighted baseline")

    # 1. Parse data
    db_data = parse_full_data(DATA_FILE)
    research_raw = json.loads(RESEARCH_FILE.read_text())

    # 2. Build RPM + compute R0 + keystone for each database
    rpm_results: dict = {}
    r0_map: dict[str, float] = {}
    r0_base_map: dict[str, float] = {}
    pred_depth_map: dict[str, Optional[float]] = {}
    max_depth_map: dict[str, int] = {}

    for db, dd in db_data.items():
        logger.info(f"Processing {db}...")

        # Our method: bidirectional + entropy-weighted
        RPM, tables, entries, edge_cardinality = build_rpm(dd["entropy_map"], dd["fk_edges"])
        rho, label, evals, pred_depth = compute_r0(RPM)
        eigvec, keystone, ranking = compute_left_eigenvector(RPM, tables)

        # Baseline: directed + unweighted
        RPM_base, base_entries = build_rpm_baseline(dd["entropy_map"], dd["fk_edges"], edge_cardinality)
        rho_base, label_base, _, _ = compute_r0(RPM_base)

        r0_map[db] = rho
        r0_base_map[db] = rho_base
        pred_depth_map[db] = pred_depth

        db_res = research_raw.get("databases", {}).get(db, {})
        max_depth_map[db] = db_res.get("max_join_depth_from_any_table", 1)

        rpm_results[db] = {
            "rpm_matrix": RPM.tolist(),
            "rpm_baseline_matrix": RPM_base.tolist(),
            "table_names": tables,
            "table_entropy_map": dd["entropy_map"],
            "fk_edges_used": entries,
            "r0_rel": rho,
            "r0_rel_baseline": rho_base,
            "criticality_label": label,
            "criticality_label_baseline": label_base,
            "all_eigenvalues_real": evals,
            "predicted_effective_depth": pred_depth,
            "left_eigenvector_normalized": eigvec,
            "keystone_table": keystone,
            "keystone_table_ranking": ranking,
            "max_join_depth": max_depth_map[db],
            "has_performance_data": db in V1_DATABASES,
        }

        logger.info(
            f"  {db}: K={len(tables)}, "
            f"R0^rel={rho:.4f} ({label}), "
            f"R0_base={rho_base:.4f} ({label_base}), "
            f"keystone={keystone}"
        )

    # 3. Normalize performance
    db_perf, db_gain, task_records = normalize_performance(research_raw)

    # 4. Add performance data to rpm_results
    for db in V1_DATABASES:
        if db in rpm_results:
            rpm_results[db]["mean_normalized_perf_relgnn"] = db_perf.get(db)
            rpm_results[db]["mean_relgnn_gain_pct"] = db_gain.get(db)
            rpm_results[db]["tasks_summary"] = [
                {
                    "name": r["task"],
                    "raw_score": r["raw"],
                    "z_score": r["z_score"],
                    "gain_pct": r["gain_pct"],
                }
                for r in task_records if r["db"] == db
            ]

    # 5. Correlation analysis (criterion a)
    corr = correlation_analysis(r0_map, r0_base_map, db_perf, max_depth_map)

    # 6. Depth analysis (criterion b)
    depth = depth_analysis(r0_map, max_depth_map, pred_depth_map)

    # 7. Gain analysis (criterion c)
    gain = relgnn_gain_analysis(r0_map, r0_base_map, db_gain)

    # 8. Overall verdict
    verdicts = [corr["criterion_a_verdict"], gain["criterion_c_verdict"]]
    active_verdicts = [v for v in verdicts if v != "CANNOT_EVALUATE"]
    if not active_verdicts:
        overall = "CANNOT_EVALUATE"
    elif all(v == "CONFIRM" for v in active_verdicts):
        overall = "CONFIRM"
    elif all(v == "DISCONFIRM" for v in active_verdicts):
        overall = "DISCONFIRM"
    else:
        overall = "PARTIAL_CONFIRM"

    logger.info(f"Overall verdict: {overall}")

    # 9. Print summary table
    logger.info("\n" + "=" * 90)
    logger.info(
        f"{'Database':<18} {'K':>4} {'R0^rel':>8} {'Label':<14} "
        f"{'R0_base':>8} {'Keystone':<20} {'Gain%':>6}"
    )
    logger.info("=" * 90)
    for db in sorted(rpm_results):
        res = rpm_results[db]
        gain_pct = res.get("mean_relgnn_gain_pct")
        gain_str = f"{gain_pct:>6.1f}" if gain_pct is not None else f"{'N/A':>6}"
        logger.info(
            f"{db:<18} {len(res['table_names']):>4} {res['r0_rel']:>8.4f} "
            f"{res['criticality_label']:<14} {res['r0_rel_baseline']:>8.4f} "
            f"{res['keystone_table']:<20} {gain_str}"
        )
    logger.info("=" * 90)

    # 10. Generate figures
    logger.info("Generating figures...")
    plot_r0_bars(r0_map, r0_base_map, OUTPUT_DIR)
    plot_r0_vs_perf(r0_map, r0_base_map, db_perf, corr, OUTPUT_DIR)
    plot_rpm_heatmaps(rpm_results, OUTPUT_DIR)
    plot_eigenvector_bars(rpm_results, OUTPUT_DIR)
    plot_gain_by_criticality(gain, r0_map, db_gain, OUTPUT_DIR)

    # 11. Build output datasets (exp_gen_sol_out schema)
    datasets = build_output_examples(db_data, rpm_results)

    # 12. Assemble metadata
    metadata = {
        "experiment": "Relational Propagation Criticality: RPM Construction & Hypothesis Testing",
        "method_description": (
            "Bidirectional entropy-weighted RPM: for each FK edge src→dst with cardinality C, "
            "RPM[src,dst]=sqrt(C)*H_dst/H_src (forward) and RPM[dst,src]=sqrt(C)*H_src/H_dst (backward). "
            "Justification: RelGNN passes messages bidirectionally."
        ),
        "baseline_description": (
            "Directed unweighted cardinality matrix: RPM_base[src,dst]=sqrt(C) "
            "(forward only, no entropy weighting). For DAG FK schemas, ρ(RPM_base)=0 (nilpotent)."
        ),
        "n_databases_total": len(rpm_results),
        "n_databases_v1": len(V1_DATABASES),
        "v1_databases": V1_DATABASES,
        "excluded_databases": ["rel-mimic (BigQuery credentials required)"],
        "rpm_analysis_summary": {
            "r0_values": {db: rpm_results[db]["r0_rel"] for db in rpm_results},
            "r0_baseline_values": {db: rpm_results[db]["r0_rel_baseline"] for db in rpm_results},
            "criticality_labels": {db: rpm_results[db]["criticality_label"] for db in rpm_results},
            "subcritical_databases": [
                db for db in rpm_results if rpm_results[db]["r0_rel"] < 1.0
            ],
            "supercritical_databases": [
                db for db in rpm_results if rpm_results[db]["r0_rel"] >= 1.0
            ],
            "keystone_tables": {db: rpm_results[db]["keystone_table"] for db in rpm_results},
        },
        "correlation_analysis": corr,
        "depth_analysis": depth,
        "relgnn_gain_analysis": gain,
        "overall_verdict": overall,
        "overall_verdict_details": (
            f"Criteria: "
            f"(a) R0^rel-performance Spearman → {corr['criterion_a_verdict']} "
            f"(rho={corr['spearman_r0_vs_perf']['rho']:.3f}, "
            f"p={corr['spearman_r0_vs_perf']['p_value']:.3f}); "
            f"(b) Depth prediction → CANNOT_EVALUATE (no empirical GNN depth data); "
            f"(c) Subcrit/supercrit gain split → {gain['criterion_c_verdict']}."
        ),
        "method_vs_baseline": {
            "our_method_spearman_r0_perf": corr["spearman_r0_vs_perf"]["rho"],
            "baseline_spearman_r0_perf": corr["spearman_r0_baseline_vs_perf"]["rho"],
            "advantage": corr["r0_advantage_over_baseline"],
            "interpretation": (
                "Positive advantage means our entropy-weighted bidirectional R0^rel "
                "correlates better with RelGNN performance than the baseline."
            ),
        },
    }

    # 13. Write method_out.json
    output = {"metadata": metadata, "datasets": datasets}
    out_path = OUTPUT_DIR / "method_out.json"
    out_path.write_text(json.dumps(output, indent=2))
    logger.info(f"Written method_out.json ({out_path.stat().st_size / 1024:.1f} KB)")

    # 14. Verify figures
    figs = [
        "fig1_r0_bar.png", "fig2_r0_vs_perf.png", "fig3_rpm_heatmaps.png",
        "fig4_keystone_eigvec.png", "fig5_relgnn_gain_by_criticality.png",
    ]
    for fig in figs:
        fp = OUTPUT_DIR / fig
        if fp.exists() and fp.stat().st_size > 0:
            logger.info(f"  {fig}: {fp.stat().st_size / 1024:.1f} KB OK")
        else:
            logger.warning(f"  {fig}: MISSING or EMPTY")

    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
