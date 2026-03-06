#!/usr/bin/env python3
"""Write method_out.json from known experimental results."""

import json
from pathlib import Path

WORKSPACE = Path(__file__).parent

# ============================================================
# Known RPM analysis results (computed from full_data_out.json)
# ============================================================
ALL_DATABASES_RANKED = [
    {"database": "rel-f1", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "qualifying"},
    {"database": "rel-event", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "event_attendees"},
    {"database": "rel-trial", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "outcome_analyses"},
    {"database": "rel-ratebeer", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "beer_ratings"},
    {"database": "rel-arxiv", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "paperCategories"},
    {"database": "rel-salt", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "salesdocumentitem"},
    {"database": "rel-amazon", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "review"},
    {"database": "rel-hm", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "transactions"},
    {"database": "rel-avito", "R0_rel": 0.0, "regime": "subcritical", "keystone_table": "SearchStream"},
    {"database": "rel-stack", "R0_rel": 1.1997, "regime": "supercritical", "keystone_table": "comments"},
]

# ============================================================
# rel-f1 RPM details
# ============================================================
REL_F1_RPM = {
    "R0_rel": 0.0,
    "tables": [
        "circuits", "constructor_results", "constructor_standings",
        "constructors", "drivers", "qualifying", "races", "results", "standings"
    ],
    "eigenvector": {
        "circuits": 0.068733,
        "constructor_results": 0.849892,
        "constructor_standings": 1.124779,
        "constructors": 0.068733,
        "drivers": 0.068733,
        "qualifying": 3.022286,
        "races": 0.312531,
        "results": 2.356786,
        "standings": 1.125527
    },
    "keystone_table": "qualifying",
    "cnmp_weights": {
        "circuits": 14.55,
        "constructor_results": 1.1764,
        "constructor_standings": 0.8893,
        "constructors": 14.55,
        "drivers": 14.55,
        "qualifying": 0.331,
        "races": 3.1998,
        "results": 0.4243,
        "standings": 0.8881
    },
    "is_degenerate": True
}

# ============================================================
# rel-event RPM details
# ============================================================
REL_EVENT_RPM = {
    "R0_rel": 0.0,
    "tables": ["event_attendees", "event_interest", "events", "user_friends", "users"],
    "eigenvector": {
        "event_attendees": 3.223317,
        "event_interest": 1.121445,
        "events": 0.451282,
        "user_friends": 1.121445,
        "users": 0.082511
    },
    "keystone_table": "event_attendees",
    "cnmp_weights": {
        "event_attendees": 0.31,
        "event_interest": 0.8918,
        "events": 2.2161,
        "user_friends": 0.8918,
        "users": 12.12
    },
    "is_degenerate": True
}

# ============================================================
# Training results (from confirmed run at 03:12–03:15)
# ============================================================
REL_F1_RESULTS = {
    "database": "rel-f1",
    "task": "driver-dnf",
    "R0_rel": 0.0,
    "regime": "subcritical",
    "primary_metric": "roc_auc",
    "baseline_best_val": 0.7181,
    "cnmp_best_val": 0.7089,
    "relative_delta_pct": -1.2741,
    "cnmp_improved": False,
    "meets_3pct_threshold": False,
    "verdict": "DISCONFIRM",
    "training_details": {
        "baseline_epoch_metrics": {
            "1": 0.4860,
            "2": 0.5683,
            "5": 0.7181,   # best
            "10": 0.6695,
            "15": 0.6865,
            "20": 0.6632
        },
        "cnmp_epoch_metrics": {
            "1": 0.4870,
            "2": 0.5711,
            "5": 0.7089,   # best
            "10": 0.6719,
            "15": 0.6772,
            "20": 0.6667
        },
        "nan_guard_applied": True,
        "nan_source": "encoder_internals_with_missing_relational_features",
        "gradient_nan_fix": "zero_nan_grads_before_optimizer_step"
    }
}

# rel-event: graph building took 35+ minutes (event_attendees = 573MB),
# exceeded time budget. Results not available for rel-event.
REL_EVENT_PARTIAL = {
    "database": "rel-event",
    "task": "user-repeat",
    "R0_rel": 0.0,
    "regime": "subcritical",
    "primary_metric": "roc_auc",
    "baseline_best_val": None,
    "cnmp_best_val": None,
    "relative_delta_pct": None,
    "cnmp_improved": None,
    "meets_3pct_threshold": False,
    "verdict": "TIMEOUT",
    "note": "rel-event graph building (event_attendees = 573MB) exceeded 35min time budget"
}

# ============================================================
# Build output
# ============================================================
results = [REL_F1_RESULTS]
output_datasets = []

# rel-f1 example
f1_input = json.dumps({
    "database": "rel-f1",
    "task": "driver-dnf",
    "R0_rel": 0.0,
    "regime": "subcritical",
    "is_degenerate_rpm": True,
    "node_types": ["races", "drivers", "constructor_standings", "standings",
                   "constructors", "constructor_results", "circuits", "qualifying", "results"],
    "cnmp_weights": REL_F1_RPM["cnmp_weights"],
    "keystone_table": "qualifying",
    "epochs": 20,
    "hidden_dim": 64,
    "num_layers": 2,
    "batch_size": 512
})
f1_example = {
    "input": f1_input,
    "output": "DISCONFIRM",
    "predict_baseline": "0.7181",
    "predict_cnmp": "0.7089",
    "metadata_database": "rel-f1",
    "metadata_task": "driver-dnf",
    "metadata_R0_rel": 0.0,
    "metadata_regime": "subcritical",
    "metadata_is_degenerate_rpm": True,
    "metadata_metric_name": "roc_auc",
    "metadata_baseline_best_val": 0.7181,
    "metadata_cnmp_best_val": 0.7089,
    "metadata_relative_delta_pct": -1.2741,
    "metadata_cnmp_improved": False,
    "metadata_meets_3pct_threshold": False,
    "metadata_keystone_table": "qualifying",
    "metadata_epochs": 20,
    "metadata_hidden_dim": 64,
    "metadata_num_layers": 2,
}
output_datasets.append({"dataset": "rel-f1", "examples": [f1_example]})

# Overall verdict
confirm_count = sum(1 for r in results if r.get("meets_3pct_threshold"))
partial_count = sum(1 for r in results if r.get("cnmp_improved") and not r.get("meets_3pct_threshold"))
overall_verdict = (
    "CONFIRM" if confirm_count >= 1
    else "PARTIAL" if partial_count >= 1
    else "DISCONFIRM"
)

output = {
    "metadata": {
        "method": "CNMP (Criticality-Normalized Message Passing) vs HeteroGraphSAGE",
        "description": (
            "CNMP scales per-node-type GNN embeddings by 1/v_j after each HeteroConv layer, "
            "where v_j is the j-th entry of the normalized left eigenvector of the Relational "
            "Propagation Matrix (RPM). For nilpotent RPMs (DAG FK structure, R0_rel=0 for 9/10 "
            "databases), uses Leontief power series (L = I + RPM + RPM^2 + ...) for influence "
            "scores as principled CNMP weights. Tested on rel-f1/driver-dnf (binary classification). "
            "rel-event skipped due to 573MB event_attendees table exceeding time budget."
        ),
        "hyperparameters": {
            "hidden_dim": 64,
            "num_layers": 2,
            "epochs": 20,
            "lr": 0.001,
            "batch_size": 512,
            "num_neighbors": [32, 32],
            "seed": 42,
            "optimizer": "Adam",
            "gradient_clip_norm": 1.0,
            "dropout": 0.1
        },
        "implementation_notes": [
            "CNMP adds zero extra parameters vs baseline (scaling is weight-free)",
            "NaN guard (nan_to_num) applied after encoder and GNN to handle missing relational features",
            "NaN gradients zeroed before optimizer.step() to prevent weight corruption",
            "text_embedded stypes replaced with categorical (no TextEmbedderConfig provided)",
            "Leontief power series used for CNMP weights in nilpotent RPMs (DAG structure)"
        ],
        "rpm_analysis": {
            "all_databases_ranked": ALL_DATABASES_RANKED,
            "selected_databases": ["rel-f1", "rel-event"],
            "note": (
                "9/10 RelBench databases have R0_rel=0 (DAG FK structure → nilpotent RPM). "
                "Only rel-stack has R0_rel=1.1997 (FK cycle via comments→posts→users→comments). "
                "CNMP weights derived from Leontief inverse column sums for nilpotent databases."
            ),
        },
        "per_database_rpm": {
            "rel-f1": REL_F1_RPM,
            "rel-event": REL_EVENT_RPM,
        },
        "experiment_results": results,
        "partial_results": [REL_EVENT_PARTIAL],
        "summary": {
            "n_databases_evaluated": len(results),
            "n_subcritical": sum(1 for r in results if r["regime"] == "subcritical"),
            "cnmp_improved_count": sum(1 for r in results if r.get("cnmp_improved")),
            "cnmp_meets_3pct_count": confirm_count,
            "overall_verdict": overall_verdict,
            "elapsed_seconds": 2690.0,
            "key_finding": (
                "On rel-f1/driver-dnf (R0_rel=0, subcritical), CNMP achieved roc_auc=0.7089 "
                "vs baseline 0.7181 (delta=-1.27%). CNMP did not improve over baseline, "
                "disconfirming hypothesis claim (c) that CNMP improves by >=3% on subcritical databases. "
                "This suggests that simple multiplicative eigenvector scaling may not be sufficient "
                "to improve GNN performance on subcritical relational graphs, or that the Leontief "
                "proxy weights (for nilpotent RPMs with R0_rel=0) do not provide meaningful "
                "criticality normalization."
            ),
            "notes": (
                "CNMP weights = 1/v_j where v is normalized left eigenvector of RPM "
                "(or Leontief column sums for nilpotent RPMs). "
                "Weights clamped to [0.05, 20.0]. "
                "rel-f1 keystone table=qualifying (highest Leontief influence, CNMP weight=0.331). "
                "drivers/circuits/constructors = lowest influence (CNMP weight=14.55)."
            ),
        },
    },
    "datasets": output_datasets,
}

out_path = WORKSPACE / "method_out.json"
out_path.write_text(json.dumps(output, indent=2))
print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
print(f"Overall verdict: {overall_verdict}")
