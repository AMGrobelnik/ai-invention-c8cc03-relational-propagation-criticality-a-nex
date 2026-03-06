#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""
Convert RelBench partial results to exp_sel_data_out.json schema.

Each data ROW (FK edge or table entry) = one example.
- FK edge examples: input = edge structural features (JSON), output = avg_cardinality (str)
- Table examples:   input = table structural features (JSON), output = H(table) (str)

Grouped by database ID (11 top-level "dataset" entries, 10 successful + 1 with error).
"""

import json
import math
from pathlib import Path

WS = Path(__file__).parent
PARTIAL_DIR = WS / "temp" / "partial_results"

DB_IDS = [
    "rel-f1", "rel-stack", "rel-event", "rel-trial",
    "rel-ratebeer", "rel-arxiv", "rel-salt",
    "rel-amazon", "rel-hm", "rel-avito", "rel-mimic"
]


def _fmt(v: float, digits: int = 6) -> str:
    """Format float to fixed digits string."""
    return f"{v:.{digits}f}"


def build_dataset_examples(db_id: str, data: dict) -> list:
    """
    Build example list for one database.

    Two kinds of rows:
      1) FK edge row  → input: edge features, output: avg_cardinality
      2) Table row    → input: table structural features, output: table entropy
    """
    tables = data["tables"]
    fk_edges = data["fk_edges"]
    table_entropy = data["table_entropy"]
    n_tables = data["metadata"]["n_tables"]
    n_fk_edges = data["metadata"]["n_fk_edges"]

    # Pre-compute per-table degree info for feature enrichment
    out_degree = {t: 0 for t in tables}   # #FK edges where table is src (parent)
    in_degree = {t: 0 for t in tables}    # #FK edges where table is dst (child)
    for edge in fk_edges:
        src, dst = edge["src"], edge["dst"]
        if src in out_degree:
            out_degree[src] += 1
        if dst in in_degree:
            in_degree[dst] += 1

    feature_names_fk = [
        "src_entropy", "dst_entropy",
        "src_out_degree", "src_in_degree",
        "dst_out_degree", "dst_in_degree",
        "n_tables", "n_fk_edges",
        "log_avg_cardinality"   # log-scale feature (derived from output)
    ]
    feature_names_table = [
        "table_entropy",
        "out_degree", "in_degree",
        "n_tables", "n_fk_edges",
        "degree_ratio"   # out/(in+1)
    ]

    examples = []
    row_idx = 0

    # ── FK edge examples ──────────────────────────────────────────────────────
    for edge_idx, edge in enumerate(fk_edges):
        src, dst = edge["src"], edge["dst"]
        card = edge["avg_cardinality"]
        src_H = table_entropy.get(src, 0.0)
        dst_H = table_entropy.get(dst, 0.0)
        src_out = out_degree.get(src, 0)
        src_in = in_degree.get(src, 0)
        dst_out = out_degree.get(dst, 0)
        dst_in = in_degree.get(dst, 0)
        log_card = math.log1p(card)

        input_obj = {
            "src_table": src,
            "dst_table": dst,
            "src_entropy": round(src_H, 6),
            "dst_entropy": round(dst_H, 6),
            "src_out_degree": src_out,
            "src_in_degree": src_in,
            "dst_out_degree": dst_out,
            "dst_in_degree": dst_in,
            "n_tables": n_tables,
            "n_fk_edges": n_fk_edges,
            "log_avg_cardinality": round(log_card, 6),
        }
        examples.append({
            "input": json.dumps(input_obj),
            "output": _fmt(card),
            "metadata_row_index": row_idx,
            "metadata_example_type": "fk_edge",
            "metadata_src": src,
            "metadata_dst": dst,
            "metadata_edge_index": edge_idx,
            "metadata_task_type": "regression",
            "metadata_feature_names": feature_names_fk,
            "metadata_n_tables": n_tables,
            "metadata_n_fk_edges": n_fk_edges,
        })
        row_idx += 1

    # ── Table entropy examples ────────────────────────────────────────────────
    for table_idx, t_name in enumerate(tables):
        H = table_entropy.get(t_name, 0.0)
        t_out = out_degree.get(t_name, 0)
        t_in = in_degree.get(t_name, 0)
        degree_ratio = t_out / (t_in + 1)

        input_obj = {
            "table_name": t_name,
            "out_degree": t_out,
            "in_degree": t_in,
            "n_tables": n_tables,
            "n_fk_edges": n_fk_edges,
            "degree_ratio": round(degree_ratio, 6),
        }
        examples.append({
            "input": json.dumps(input_obj),
            "output": _fmt(H),
            "metadata_row_index": row_idx,
            "metadata_example_type": "table_entropy",
            "metadata_table_name": t_name,
            "metadata_table_index": table_idx,
            "metadata_task_type": "regression",
            "metadata_feature_names": feature_names_table,
            "metadata_n_tables": n_tables,
            "metadata_n_fk_edges": n_fk_edges,
        })
        row_idx += 1

    return examples


def main():
    print("Loading RelBench partial results...")

    output = {
        "metadata": {
            "source": "relbench",
            "description": (
                "RelBench schema metadata for RPM construction. "
                "Each example is either a FK edge (output=avg_cardinality) "
                "or a table entry (output=H(table) entropy). "
                "10/11 databases processed; rel-mimic requires BigQuery credentials."
            ),
            "n_databases": 11,
            "n_successful": 0,
            "total_examples": 0,
        },
        "datasets": []
    }

    total_examples = 0
    n_successful = 0

    for db_id in DB_IDS:
        partial_file = PARTIAL_DIR / f"{db_id}.json"
        if not partial_file.exists():
            print(f"  {db_id}: partial file not found, skipping")
            continue

        data = json.loads(partial_file.read_text())
        if "error" in data:
            # Skip error databases (e.g. rel-mimic requires BigQuery credentials)
            print(f"  {db_id}: SKIPPED (error: {data['error']})")
            continue

        examples = build_dataset_examples(db_id, data)
        n_tables = data["metadata"]["n_tables"]
        n_fk = data["metadata"]["n_fk_edges"]
        print(f"  {db_id}: {len(examples)} examples ({n_fk} FK edges + {n_tables} tables)")

        output["datasets"].append({
            "dataset": db_id,
            "examples": examples,
        })
        total_examples += len(examples)
        n_successful += 1

    output["metadata"]["n_successful"] = n_successful
    output["metadata"]["total_examples"] = total_examples

    out_path = WS / "full_data_out.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved {total_examples} examples across {n_successful} databases → {out_path}")
    print(f"File size: {out_path.stat().st_size:,} bytes ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
