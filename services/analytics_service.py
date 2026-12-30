"""Dataset analytics and scientifically honest ground-truth evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any


def _normalize_scope(scope: str | None, default: str = "uploaded") -> str:
    val = (scope or default).strip().lower()
    if val in ("uploaded", "demo", "all"):
        return val
    return default


def get_dashboard_summary(conn: sqlite3.Connection, scope: str = "all") -> dict[str, Any]:
    """Compute overview KPIs, validation progress, species counts, and activity series."""
    active_scope = _normalize_scope(scope, default="all")
    where_rec = (
        "r.is_demo = 0"
        if active_scope == "uploaded"
        else ("r.is_demo = 1" if active_scope == "demo" else "1 = 1")
    )

    archive_row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_recordings,
            SUM(CASE WHEN is_demo = 0 THEN 1 ELSE 0 END) AS uploaded_recordings,
            SUM(CASE WHEN is_demo = 1 THEN 1 ELSE 0 END) AS demo_recordings
        FROM recordings
        """
    ).fetchone()
    archive_totals = {
        "total_recordings": int(archive_row["total_recordings"] or 0),
        "uploaded_recordings": int(archive_row["uploaded_recordings"] or 0),
        "demo_recordings": int(archive_row["demo_recordings"] or 0),
    }

    totals = conn.execute(
        f"""
        SELECT
            COUNT(*) AS total_recordings,
            SUM(CASE WHEN r.validation_status IN ('approved', 'corrected') THEN 1 ELSE 0 END) AS validated_recordings,
            SUM(CASE WHEN r.validation_status = 'pending' THEN 1 ELSE 0 END) AS pending_recordings,
            SUM(CASE WHEN r.validation_status = 'uncertain' THEN 1 ELSE 0 END) AS uncertain_recordings,
            SUM(CASE WHEN r.validation_status = 'rejected' THEN 1 ELSE 0 END) AS rejected_recordings,
            SUM(CASE WHEN r.validation_status = 'expert_review' THEN 1 ELSE 0 END) AS expert_review_recordings,
            SUM(CASE WHEN r.is_demo = 1 THEN 1 ELSE 0 END) AS demo_recordings,
            SUM(CASE WHEN r.ground_truth_species_id IS NOT NULL THEN 1 ELSE 0 END) AS ground_truth_recordings
        FROM recordings r
        WHERE {where_rec}
        """
    ).fetchone()

    total = int(totals["total_recordings"] or 0)
    validated = int(totals["validated_recordings"] or 0)
    pending = int(totals["pending_recordings"] or 0)
    uncertain = int(totals["uncertain_recordings"] or 0)
    rejected = int(totals["rejected_recordings"] or 0)
    expert_review = int(totals["expert_review_recordings"] or 0)
    demo_count = int(totals["demo_recordings"] or 0)
    gt_count = int(totals["ground_truth_recordings"] or 0)

    # For uploaded scope, never allow is_demo_prediction = 1 placeholders into species labels
    pred_species_expr = (
        "CASE WHEN p1.is_demo_prediction = 0 THEN p1.species_id ELSE NULL END"
        if active_scope == "uploaded"
        else "p1.species_id"
    )

    unique_species_row = conn.execute(
        f"""
        SELECT COUNT(DISTINCT label_id) AS cnt
        FROM (
            SELECT COALESCE(r.validated_species_id, {pred_species_expr}) AS label_id
            FROM recordings r
            LEFT JOIN predictions p1 ON p1.recording_id = r.id AND p1.rank = 1
            WHERE {where_rec}
        )
        WHERE label_id IS NOT NULL
        """
    ).fetchone()
    unique_species = int(unique_species_row["cnt"] or 0)

    species_dist_rows = conn.execute(
        f"""
        SELECT
            s.common_name,
            s.scientific_name,
            s.taxonomic_group,
            COUNT(*) AS recording_count
        FROM recordings r
        LEFT JOIN predictions p1 ON p1.recording_id = r.id AND p1.rank = 1
        JOIN species s ON s.id = COALESCE(r.validated_species_id, {pred_species_expr})
        WHERE {where_rec}
        GROUP BY s.id
        ORDER BY recording_count DESC, s.common_name ASC
        """
    ).fetchall()

    activity_rows = conn.execute(
        f"""
        SELECT r.recorded_date, COUNT(*) AS count
        FROM recordings r
        WHERE {where_rec}
        GROUP BY r.recorded_date
        ORDER BY r.recorded_date ASC
        """
    ).fetchall()

    status_breakdown = {
        "approved": int(
            conn.execute(f"SELECT COUNT(*) FROM recordings r WHERE {where_rec} AND r.validation_status = 'approved'").fetchone()[0]
        ),
        "corrected": int(
            conn.execute(f"SELECT COUNT(*) FROM recordings r WHERE {where_rec} AND r.validation_status = 'corrected'").fetchone()[0]
        ),
        "pending": pending,
        "uncertain": uncertain,
        "rejected": rejected,
        "expert_review": expert_review,
    }

    progress_pct = round((validated / total) * 100.0, 1) if total > 0 else 0.0
    reviewed_total = total - pending
    reviewed_pct = round((reviewed_total / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "scope": active_scope,
        "archive_totals": archive_totals,
        "total_recordings": total,
        "validated_recordings": validated,
        "pending_recordings": pending,
        "uncertain_recordings": uncertain,
        "rejected_recordings": rejected,
        "expert_review_recordings": expert_review,
        "reviewed_recordings": reviewed_total,
        "unique_species": unique_species,
        "demo_recordings": demo_count,
        "uploaded_recordings": total - demo_count,
        "ground_truth_recordings": gt_count,
        "validation_progress_pct": progress_pct,
        "review_progress_pct": reviewed_pct,
        "status_breakdown": status_breakdown,
        "species_distribution": [dict(r) for r in species_dist_rows],
        "recording_activity": [dict(r) for r in activity_rows],
    }


def get_confidence_distribution(conn: sqlite3.Connection, scope: str = "uploaded") -> list[dict[str, Any]]:
    """
    Bucket top-1 confidence scores from genuine model predictions only.
    Excludes demo recordings (is_demo = 1) and demo predictions (is_demo_prediction = 1).
    """
    active_scope = _normalize_scope(scope, default="uploaded")
    if active_scope == "demo":
        return []

    rows = conn.execute(
        """
        SELECT p.confidence
        FROM predictions p
        JOIN recordings r ON r.id = p.recording_id
        WHERE p.rank = 1
          AND r.is_demo = 0
          AND p.is_demo_prediction = 0
        """
    ).fetchall()
    buckets = [
        ("0.00–0.20", 0.0, 0.2),
        ("0.20–0.40", 0.2, 0.4),
        ("0.40–0.60", 0.4, 0.6),
        ("0.60–0.80", 0.6, 0.8),
        ("0.80–1.00", 0.8, 1.01),
    ]
    counts = []
    confs = [float(r["confidence"]) for r in rows]
    for label, lo, hi in buckets:
        cnt = sum(1 for c in confs if lo <= c < hi)
        counts.append({"bin": label, "count": cnt})
    return counts


def compute_evaluation_metrics(conn: sqlite3.Connection) -> dict[str, Any]:
    """
    Compute per-species and macro evaluation metrics ONLY from uploaded recordings
    (is_demo = 0) with genuine model predictions (is_demo_prediction = 0) and an
    independently assigned ground-truth species label (ground_truth_species_id).

    Never treats contributor metadata (Xeno-canto) as ground truth and never fabricates metrics.
    """
    rows = conn.execute(
        """
        SELECT
            r.id AS recording_id,
            gt.common_name AS ground_truth_species,
            pred.common_name AS predicted_species
        FROM recordings r
        JOIN species gt ON gt.id = r.ground_truth_species_id
        JOIN predictions p1 ON p1.recording_id = r.id AND p1.rank = 1
        JOIN species pred ON pred.id = p1.species_id
        WHERE r.ground_truth_species_id IS NOT NULL
          AND r.is_demo = 0
          AND p1.is_demo_prediction = 0
        """
    ).fetchall()

    if not rows:
        return {
            "has_ground_truth": False,
            "sample_count": 0,
            "excluded_demo_scope": False,
            "message": (
                "No independent field ground-truth labels are attached to real uploaded recordings with genuine BirdNET predictions. "
                "Xeno-canto contributor species tags and illustrative demo records are never used as ground truth for accuracy, precision, recall, F1-score, or confusion matrices."
            ),
            "requirements": [
                "Uploaded non-demo recordings (is_demo = 0) with genuine BirdNET predictions (is_demo_prediction = 0)",
                "Independently assigned field ground-truth labels (ground_truth_species_id, separate from Xeno-canto attribution)",
                "Assign independent ground-truth labels in Species Validation to compute live evaluation metrics",
            ],
            "labels": [],
            "confusion_matrix": [],
            "per_species": [],
            "macro": None,
        }

    y_true = [r["ground_truth_species"] for r in rows]
    y_pred = [r["predicted_species"] for r in rows]
    labels = sorted(set(y_true) | set(y_pred))
    label_idx = {name: i for i, name in enumerate(labels)}

    n = len(labels)
    matrix = [[0 for _ in range(n)] for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        matrix[label_idx[t]][label_idx[p]] += 1

    per_species = []
    total_fp = 0
    total_fn = 0
    total_tp = 0
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(n) if r != i)
        fn = sum(matrix[i][c] for c in range(n) if c != i)
        support = sum(matrix[i])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        total_tp += tp
        total_fp += fp
        total_fn += fn
        per_species.append(
            {
                "species": label,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
            }
        )

    macro_precision = sum(s["precision"] for s in per_species) / len(per_species)
    macro_recall = sum(s["recall"] for s in per_species) / len(per_species)
    macro_f1 = sum(s["f1_score"] for s in per_species) / len(per_species)
    accuracy = total_tp / len(rows)

    return {
        "has_ground_truth": True,
        "sample_count": len(rows),
        "excluded_demo_scope": False,
        "labels": labels,
        "confusion_matrix": matrix,
        "per_species": per_species,
        "macro": {
            "accuracy": round(accuracy, 4),
            "precision": round(macro_precision, 4),
            "recall": round(macro_recall, 4),
            "f1_score": round(macro_f1, 4),
            "total_false_positives": total_fp,
            "total_false_negatives": total_fn,
        },
    }


def get_geographic_summary(conn: sqlite3.Connection, scope: str = "uploaded") -> dict[str, Any]:
    """Summarize geographic recording locations, countries, and geo-tagged coordinates for active scope."""
    active_scope = _normalize_scope(scope, default="uploaded")
    where_rec = (
        "r.is_demo = 0"
        if active_scope == "uploaded"
        else ("r.is_demo = 1" if active_scope == "demo" else "1 = 1")
    )

    country_rows = conn.execute(
        f"""
        SELECT
            COALESCE(NULLIF(TRIM(sm.country), ''), NULLIF(TRIM(r.location), ''), 'Unspecified') AS region,
            COUNT(*) AS count
        FROM recordings r
        LEFT JOIN source_metadata sm ON sm.recording_id = r.id
        WHERE {where_rec}
        GROUP BY region
        ORDER BY count DESC, region ASC
        LIMIT 12
        """
    ).fetchall()

    coord_row = conn.execute(
        f"""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN r.latitude IS NOT NULL AND r.longitude IS NOT NULL THEN 1 ELSE 0 END) AS geotagged
        FROM recordings r
        WHERE {where_rec}
        """
    ).fetchone()

    return {
        "regions": [{"region": str(r["region"]), "count": int(r["count"])} for r in country_rows],
        "geotagged_recordings": int(coord_row["geotagged"] or 0),
        "total_recordings": int(coord_row["total"] or 0),
    }


def get_benchmark_summary() -> dict[str, Any] | None:
    """Load read-only 50-recording prototype benchmark report if available on disk."""
    summary_path = Path(__file__).resolve().parent.parent / "demo_dataset" / "evaluation_summary.json"
    if not summary_path.is_file():
        return None
    try:
        with summary_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        overall = data.get("overall_metrics") or {}
        ds = data.get("dataset_verification") or {}
        return {
            "available": True,
            "generated_at_utc": data.get("generated_at_utc"),
            "methodology_note": data.get("methodology_note"),
            "recordings_evaluated": int(ds.get("recordings_evaluated") or 0),
            "unique_species_evaluated": int(ds.get("unique_species_evaluated") or 0),
            "top1_pct": float((overall.get("top1_agreement") or {}).get("pct") or 0.0),
            "top1_count": int((overall.get("top1_agreement") or {}).get("count") or 0),
            "top3_pct": float((overall.get("top3_agreement") or {}).get("pct") or 0.0),
            "top5_pct": float((overall.get("top5_agreement") or {}).get("pct") or 0.0),
            "top5_count": int((overall.get("top5_agreement") or {}).get("count") or 0),
            "avg_confidence": float((overall.get("top1_confidence") or {}).get("average") or 0.0),
            "median_confidence": float((overall.get("top1_confidence") or {}).get("median") or 0.0),
        }
    except Exception:
        return None


def get_full_analytics(conn: sqlite3.Connection, scope: str = "uploaded") -> dict[str, Any]:
    """Combine scoped analytics summary, genuine confidence distribution, and strict ground-truth evaluation."""
    active_scope = "demo" if (scope or "").strip().lower() == "demo" else "uploaded"
    summary = get_dashboard_summary(conn, scope=active_scope)
    conf_bins = get_confidence_distribution(conn, scope=active_scope)
    summary["confidence_distribution"] = conf_bins
    summary["confidence_total_predictions"] = sum(b["count"] for b in conf_bins)
    summary["is_demo_scope"] = active_scope == "demo"
    summary["geographic_summary"] = get_geographic_summary(conn, scope=active_scope)
    summary["benchmark_summary"] = get_benchmark_summary()

    if active_scope == "demo":
        summary["evaluation"] = {
            "has_ground_truth": False,
            "sample_count": 0,
            "excluded_demo_scope": True,
            "message": (
                "Scientific evaluation metrics are excluded in the Illustrative Demo scope. "
                "Seeded demo samples carry synthetic placeholder labels and are never used to measure classifier accuracy, precision, recall, or F1-score."
            ),
            "requirements": [
                "Switch to the Uploaded Records scope to view genuine BirdNET confidence statistics and scientific evaluation",
                "Assign independent field ground-truth labels to uploaded non-demo recordings in Species Validation",
            ],
            "labels": [],
            "confusion_matrix": [],
            "per_species": [],
            "macro": None,
        }
    else:
        summary["evaluation"] = compute_evaluation_metrics(conn)
    return summary


def get_dashboard_api_payload(conn: sqlite3.Connection, scope: str = "all") -> dict[str, Any]:
    """
    Build Dashboard payload exposing uploaded-only, demo-only, and archive-wide metrics
    while ensuring illustrative demo predictions never enter BirdNET confidence stats.
    """
    active_scope = _normalize_scope(scope, default="all")
    payload = get_dashboard_summary(conn, scope=active_scope)
    uploaded = payload if active_scope == "uploaded" else get_dashboard_summary(conn, scope="uploaded")
    demo = payload if active_scope == "demo" else get_dashboard_summary(conn, scope="demo")
    real_conf = get_confidence_distribution(conn, scope="uploaded")
    real_conf_total = sum(b["count"] for b in real_conf)

    uploaded_metrics = {
        **uploaded,
        "confidence_distribution": real_conf,
        "confidence_total_predictions": real_conf_total,
    }
    demo_metrics = {
        **demo,
        "confidence_distribution": [],
        "confidence_total_predictions": 0,
    }

    payload["archive_totals"] = {
        **payload["archive_totals"],
        "uploaded_unique_species": uploaded["unique_species"],
        "demo_unique_species": demo["unique_species"],
    }
    payload["uploaded_metrics"] = uploaded_metrics
    payload["demo_metrics"] = demo_metrics
    payload["confidence_distribution"] = [] if active_scope == "demo" else real_conf
    payload["confidence_total_predictions"] = 0 if active_scope == "demo" else real_conf_total
    return payload
