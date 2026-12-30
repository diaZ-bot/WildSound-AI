"""Human-in-the-loop validation, recording queries, and review history persistence."""

from __future__ import annotations

import sqlite3
from typing import Any

from services.classification_service import get_predictions_for_recording

ACTION_TO_STATUS = {
    "approve": "approved",
    "correct": "corrected",
    "uncertain": "uncertain",
    "reject": "rejected",
    "expert_review": "expert_review",
}


def list_recordings(
    conn: sqlite3.Connection,
    search: str = "",
    species_id: int | None = None,
    status: str = "",
    sort: str = "date_desc",
    origin: str = "",
) -> list[dict[str, Any]]:
    """Return recordings with top prediction, validated species, and latest reviewer info."""
    where_clauses: list[str] = []
    params: list[Any] = []

    if search.strip():
        like = f"%{search.strip()}%"
        where_clauses.append(
            """
            (
                r.recording_code LIKE ?
                OR r.title LIKE ?
                OR r.location LIKE ?
                OR r.original_filename LIKE ?
                OR COALESCE(pred_sp.common_name, '') LIKE ?
                OR COALESCE(val_sp.common_name, '') LIKE ?
            )
            """
        )
        params.extend([like, like, like, like, like, like])

    if species_id is not None:
        where_clauses.append("(COALESCE(r.validated_species_id, p1.species_id) = ?)")
        params.append(species_id)

    if status.strip():
        where_clauses.append("r.validation_status = ?")
        params.append(status.strip())

    origin_norm = (origin or "").strip().lower()
    if origin_norm == "uploaded":
        where_clauses.append("r.is_demo = 0")
    elif origin_norm == "demo":
        where_clauses.append("r.is_demo = 1")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    sort_map = {
        "date_desc": "r.recorded_date DESC, r.id DESC",
        "date_asc": "r.recorded_date ASC, r.id ASC",
        "confidence_desc": "COALESCE(p1.confidence, 0) DESC, r.id DESC",
        "uploaded_desc": "r.uploaded_at DESC, r.id DESC",
    }
    order_sql = sort_map.get(sort, sort_map["date_desc"])

    query = f"""
        SELECT
            r.*,
            p1.id AS top_prediction_id,
            p1.species_id AS predicted_species_id,
            p1.confidence AS predicted_confidence,
            p1.model_name,
            p1.is_demo_prediction,
            pred_sp.common_name AS predicted_species_name,
            pred_sp.scientific_name AS predicted_scientific_name,
            val_sp.common_name AS validated_species_name,
            val_sp.scientific_name AS validated_scientific_name,
            gt_sp.common_name AS ground_truth_species_name,
            sm.source_provider,
            sm.source_recording_id,
            sm.common_name AS source_common_name,
            sm.scientific_name AS source_scientific_name,
            sm.recordist AS source_recordist,
            sm.licence_url AS licence_url,
            (
                SELECT rv.reviewer_name
                FROM reviews rv
                WHERE rv.recording_id = r.id
                ORDER BY rv.reviewed_at DESC, rv.id DESC
                LIMIT 1
            ) AS latest_reviewer,
            (
                SELECT rv.notes
                FROM reviews rv
                WHERE rv.recording_id = r.id
                ORDER BY rv.reviewed_at DESC, rv.id DESC
                LIMIT 1
            ) AS latest_review_notes
        FROM recordings r
        LEFT JOIN predictions p1 ON p1.recording_id = r.id AND p1.rank = 1
        LEFT JOIN species pred_sp ON pred_sp.id = p1.species_id
        LEFT JOIN species val_sp ON val_sp.id = r.validated_species_id
        LEFT JOIN species gt_sp ON gt_sp.id = r.ground_truth_species_id
        LEFT JOIN source_metadata sm ON sm.recording_id = r.id
        {where_sql}
        ORDER BY {order_sql}
    """
    rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_recording_detail(conn: sqlite3.Connection, recording_id: int) -> dict[str, Any] | None:
    """Return full recording record, all ranked predictions, and chronological review history."""
    row = conn.execute(
        """
        SELECT
            r.*,
            p1.id AS top_prediction_id,
            p1.species_id AS predicted_species_id,
            p1.confidence AS predicted_confidence,
            p1.model_name,
            p1.model_version,
            p1.is_demo_prediction,
            pred_sp.common_name AS predicted_species_name,
            pred_sp.scientific_name AS predicted_scientific_name,
            val_sp.common_name AS validated_species_name,
            val_sp.scientific_name AS validated_scientific_name,
            gt_sp.common_name AS ground_truth_species_name
        FROM recordings r
        LEFT JOIN predictions p1 ON p1.recording_id = r.id AND p1.rank = 1
        LEFT JOIN species pred_sp ON pred_sp.id = p1.species_id
        LEFT JOIN species val_sp ON val_sp.id = r.validated_species_id
        LEFT JOIN species gt_sp ON gt_sp.id = r.ground_truth_species_id
        WHERE r.id = ?
        """,
        (recording_id,),
    ).fetchone()

    if row is None:
        return None

    detail = dict(row)
    detail["predictions"] = get_predictions_for_recording(conn, recording_id)
    detail["reviews"] = get_review_history(conn, recording_id)
    src_row = conn.execute(
        "SELECT * FROM source_metadata WHERE recording_id = ?",
        (recording_id,),
    ).fetchone()
    detail["source_metadata"] = dict(src_row) if src_row else None
    return detail


def get_review_history(conn: sqlite3.Connection, recording_id: int | None = None) -> list[dict[str, Any]]:
    """Return audit trail of human validation reviews."""
    where = "WHERE rv.recording_id = ?" if recording_id is not None else ""
    params = (recording_id,) if recording_id is not None else ()
    rows = conn.execute(
        f"""
        SELECT
            rv.*,
            rec.recording_code,
            rec.title AS recording_title,
            rec.location,
            rec.recorded_date,
            rec.is_demo,
            orig_sp.common_name AS original_species_name,
            corr_sp.common_name AS corrected_species_name,
            sm.source_provider,
            sm.source_recording_id,
            sm.common_name AS source_common_name,
            sm.scientific_name AS source_scientific_name,
            sm.recordist AS source_recordist,
            sm.licence_url AS licence_url
        FROM reviews rv
        JOIN recordings rec ON rec.id = rv.recording_id
        LEFT JOIN species orig_sp ON orig_sp.id = rv.original_species_id
        LEFT JOIN species corr_sp ON corr_sp.id = rv.corrected_species_id
        LEFT JOIN source_metadata sm ON sm.recording_id = rec.id
        {where}
        ORDER BY rv.reviewed_at DESC, rv.id DESC
        """,
        params,
    ).fetchall()
    return [dict(row) for row in rows]


def submit_validation(
    conn: sqlite3.Connection,
    recording_id: int,
    action: str,
    reviewer_name: str,
    corrected_species_id: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """
    Record a human validation decision in `reviews` and update `recordings`,
    while preserving the original model prediction intact.
    """
    if action not in ACTION_TO_STATUS:
        raise ValueError(f"Unsupported validation action: {action}")

    reviewer_clean = reviewer_name.strip()
    if not reviewer_clean:
        raise ValueError("Reviewer name is required.")

    rec = conn.execute("SELECT id FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if rec is None:
        raise ValueError(f"Recording {recording_id} not found.")

    top_pred = conn.execute(
        """
        SELECT id, species_id
        FROM predictions
        WHERE recording_id = ?
        ORDER BY rank ASC, confidence DESC
        LIMIT 1
        """,
        (recording_id,),
    ).fetchone()

    original_prediction_id = top_pred["id"] if top_pred else None
    original_species_id = top_pred["species_id"] if top_pred else None

    if action == "approve":
        if original_species_id is None:
            raise ValueError("Cannot approve because no predicted species exists for this recording.")
        final_species_id = original_species_id
    elif action == "correct":
        if corrected_species_id is None:
            raise ValueError("Please select a corrected species label.")
        exists = conn.execute("SELECT id FROM species WHERE id = ?", (corrected_species_id,)).fetchone()
        if exists is None:
            raise ValueError("Selected corrected species does not exist.")
        final_species_id = corrected_species_id
    else:
        final_species_id = None

    # Ensure reviewer exists in reviewers table
    rev_row = conn.execute(
        "SELECT id FROM reviewers WHERE lower(name) = lower(?)",
        (reviewer_clean,),
    ).fetchone()
    if rev_row is None:
        cur = conn.execute(
            "INSERT INTO reviewers (name) VALUES (?)",
            (reviewer_clean,),
        )
        reviewer_id = cur.lastrowid
    else:
        reviewer_id = rev_row["id"]

    new_status = ACTION_TO_STATUS[action]

    conn.execute(
        """
        INSERT INTO reviews (
            recording_id, reviewer_id, reviewer_name,
            original_prediction_id, original_species_id, corrected_species_id,
            action, validation_status, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            recording_id,
            reviewer_id,
            reviewer_clean,
            original_prediction_id,
            original_species_id,
            final_species_id,
            action,
            new_status,
            notes.strip(),
        ),
    )

    conn.execute(
        """
        UPDATE recordings
        SET validation_status = ?,
            validated_species_id = ?,
            updated_at = datetime('now')
        WHERE id = ?
        """,
        (new_status, final_species_id, recording_id),
    )
    conn.commit()
    detail = get_recording_detail(conn, recording_id)
    assert detail is not None
    return detail


def set_ground_truth_label(
    conn: sqlite3.Connection,
    recording_id: int,
    ground_truth_species_id: int | None,
) -> dict[str, Any]:
    """Attach or clear an independent field-verified ground-truth species label."""
    rec = conn.execute("SELECT id FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if rec is None:
        raise ValueError(f"Recording {recording_id} not found.")

    if ground_truth_species_id is not None:
        sp = conn.execute("SELECT id FROM species WHERE id = ?", (ground_truth_species_id,)).fetchone()
        if sp is None:
            raise ValueError("Selected ground-truth species does not exist.")

    conn.execute(
        """
        UPDATE recordings
        SET ground_truth_species_id = ?,
            updated_at = datetime('now')
        WHERE id = ?
        """,
        (ground_truth_species_id, recording_id),
    )
    conn.commit()
    detail = get_recording_detail(conn, recording_id)
    assert detail is not None
    return detail
