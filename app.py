"""WildSound AI — Flask application entry point and API routes."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import uuid
from datetime import date
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from database.db import close_db, get_db, init_db
from services.analytics_service import (
    get_confidence_distribution,
    get_dashboard_api_payload,
    get_dashboard_summary,
    get_full_analytics,
)
from services.audio_service import (
    allowed_file,
    analyze_audio_file,
    extract_audio_metadata,
    get_extension,
)
from services.bulk_import_service import (
    get_bulk_import_status,
    resolve_metadata_csv,
    run_bulk_import,
    start_background_import,
    stop_background_import,
)
from services.classification_service import run_classification_for_recording
from services.validation_service import (
    get_recording_detail,
    get_review_history,
    list_recordings,
    set_ground_truth_label,
    submit_validation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("wildsound.app")


class UploadWorkflowError(Exception):
    """Structured error raised during upload, BirdNET analysis, or DB persistence."""

    def __init__(self, message: str, status_code: int = 400, stage: str = "validation") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.stage = stage


def create_app(test_config: dict | None = None) -> Flask:
    """Create and configure the WildSound AI Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    app.teardown_appcontext(close_db)
    init_db(app)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        max_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return jsonify({"error": f"File exceeds maximum allowed size of {max_mb} MB."}), 413

    @app.context_processor
    def inject_globals():
        nav_counts = {"total": 0, "pending": 0}
        try:
            db = get_db()
            row = db.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN validation_status = 'pending' THEN 1 ELSE 0 END) AS pending
                FROM recordings
                """
            ).fetchone()
            if row:
                nav_counts["total"] = int(row["total"] or 0)
                nav_counts["pending"] = int(row["pending"] or 0)
        except Exception:
            pass
        return {
            "app_name": app.config["APP_NAME"],
            "app_subtitle": app.config["APP_SUBTITLE"],
            "max_upload_mb": app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
            "classifier_backend": app.config["CLASSIFIER_BACKEND"],
            "nav_counts": nav_counts,
        }

    # ------------------------------------------------------------------
    # Page Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def landing_page():
        db = get_db()
        stats = get_dashboard_api_payload(db, scope="uploaded")
        return render_template(
            "landing.html",
            active_page="home",
            page_title="Discover the Voices of the Wild",
            stats=stats,
        )

    @app.route("/dashboard")
    def dashboard_page():
        db = get_db()
        summary = get_dashboard_summary(db)
        summary["confidence_distribution"] = get_confidence_distribution(db)
        recent = list_recordings(db, sort="date_desc")[:6]
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            page_title="Research Dashboard",
            summary=summary,
            recent_recordings=recent,
        )

    def _process_recording_upload() -> dict:
        """Validate form + audio file, save to disk, run BirdNET/classifier, and persist to SQLite."""
        logger.info("Form submission received on %s", request.path)

        if "audio_file" not in request.files:
            raise UploadWorkflowError("No audio file provided in request.", 400, "file_validation")

        file = request.files["audio_file"]
        if not file or not file.filename:
            raise UploadWorkflowError("Please select an audio file to upload.", 400, "file_validation")

        logger.info("Uploaded filename: %s", file.filename)

        allowed_ext = app.config["ALLOWED_EXTENSIONS"]
        if not allowed_file(file.filename, allowed_ext):
            exts = ", ".join(sorted(e.upper() for e in allowed_ext))
            raise UploadWorkflowError(
                f"Unsupported file format for '{file.filename}'. Allowed formats: {exts}.",
                400,
                "file_validation",
            )

        location = (request.form.get("location") or "").strip()
        recorded_date = (request.form.get("recorded_date") or "").strip()
        title = (request.form.get("title") or "").strip()
        habitat = (request.form.get("habitat") or "").strip()
        device_info = (request.form.get("device_info") or "").strip()
        notes = (request.form.get("notes") or "").strip()

        if not location:
            raise UploadWorkflowError("Recording location is required.", 400, "metadata_validation")
        if not recorded_date:
            raise UploadWorkflowError("Recording date is required.", 400, "metadata_validation")

        lat_val = _parse_optional_float(request.form.get("latitude"))
        lon_val = _parse_optional_float(request.form.get("longitude"))

        original_name = secure_filename(file.filename)
        ext = get_extension(original_name)
        unique_name = f"rec_{uuid.uuid4().hex[:12]}.{ext}"
        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / unique_name

        file.save(str(dest_path))
        size_bytes = dest_path.stat().st_size
        if size_bytes == 0:
            dest_path.unlink(missing_ok=True)
            raise UploadWorkflowError("Uploaded file is empty (0 bytes).", 400, "file_save")
        if size_bytes > app.config["MAX_CONTENT_LENGTH"]:
            dest_path.unlink(missing_ok=True)
            raise UploadWorkflowError("File exceeds maximum allowed size.", 413, "file_save")

        logger.info("Audio file saved successfully: %s (%d bytes)", dest_path, size_bytes)

        meta = extract_audio_metadata(dest_path, default_sr=app.config["DEFAULT_SAMPLE_RATE"])
        if not meta.get("decodable", True):
            dest_path.unlink(missing_ok=True)
            raise UploadWorkflowError(
                f"Unable to decode audio file '{original_name}': {meta.get('decode_warning')}",
                422,
                "audio_decode",
            )

        db = get_db()
        next_num = db.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM recordings").fetchone()[0]
        rec_code = f"WS-{date.today().year}-{int(next_num):03d}"
        if not title:
            title = Path(original_name).stem.replace("_", " ").replace("-", " ").title()

        csv_out_dir = Path(app.config["BIRDNET_OUTPUT_FOLDER"])
        csv_out_path = csv_out_dir / f"{rec_code}_{dest_path.stem}_birdnet.csv"

        try:
            cur = db.execute(
                """
                INSERT INTO recordings (
                    recording_code, title, filename, original_filename, file_format,
                    file_size_bytes, duration_seconds, sample_rate, channels,
                    location, latitude, longitude, recorded_date, habitat,
                    device_info, notes, validation_status, is_demo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0)
                """,
                (
                    rec_code,
                    title,
                    unique_name,
                    original_name,
                    ext,
                    meta["file_size_bytes"],
                    meta["duration_seconds"],
                    meta["sample_rate"],
                    meta["channels"],
                    location,
                    lat_val,
                    lon_val,
                    recorded_date,
                    habitat,
                    device_info,
                    notes,
                ),
            )
            recording_id = cur.lastrowid

            classification_result = run_classification_for_recording(
                db,
                recording_id=recording_id,
                audio_path=dest_path,
                backend=app.config["CLASSIFIER_BACKEND"],
                csv_out_path=csv_out_path,
                min_confidence=app.config["BIRDNET_MIN_CONFIDENCE"],
                top_k=app.config["BIRDNET_TOP_K"],
            )
            db.commit()
            logger.info("Database insertion completed for %s (id=%d)", rec_code, recording_id)
        except Exception as exc:
            db.rollback()
            dest_path.unlink(missing_ok=True)
            logger.exception("Processing failed during upload for '%s'", original_name)
            raise UploadWorkflowError(str(exc), 422, "birdnet_analysis") from exc

        detail = get_recording_detail(db, recording_id)
        preds = classification_result["predictions"]
        top_pred = preds[0] if preds else None
        return {
            "message": (
                f"Uploaded {rec_code} and completed {classification_result['model_name']} analysis."
            ),
            "recording": detail,
            "predictions": preds,
            "raw_detections": classification_result["raw_detections"],
            "analysis_status": classification_result["analysis_status"],
            "model_name": classification_result["model_name"],
            "model_version": classification_result["model_version"],
            "is_demo": classification_result["is_demo"],
            "csv_filename": (
                f"birdnet_outputs/{classification_result['csv_filename']}"
                if classification_result.get("csv_filename")
                else None
            ),
            "summary": {
                "species_detected": top_pred["common_name"] if top_pred else "No species detected above threshold",
                "scientific_name": top_pred["scientific_name"] if top_pred else "",
                "confidence": top_pred["confidence"] if top_pred else 0.0,
                "start_timestamp": top_pred["start_timestamp"] if top_pred else "00:00.0",
                "end_timestamp": top_pred["end_timestamp"] if top_pred else "00:00.0",
                "total_detections": len(classification_result["raw_detections"]) or len(preds),
            },
            "decode_warning": meta.get("decode_warning"),
        }

    @app.route("/recordings", methods=["GET", "POST"])
    def recordings_page():
        db = get_db()
        upload_error = None
        upload_result = None
        form_values = {
            "title": "",
            "location": "",
            "recorded_date": date.today().isoformat(),
            "habitat": "",
            "latitude": "",
            "longitude": "",
            "device_info": "",
            "notes": "",
        }

        if request.method == "POST":
            for key in form_values:
                form_values[key] = request.form.get(key, "")
            try:
                upload_result = _process_recording_upload()
            except UploadWorkflowError as exc:
                upload_error = exc.message
            except Exception as exc:
                logger.exception("Unhandled error in POST /recordings")
                upload_error = f"Unexpected error: {exc}"

        search = request.args.get("search", "")
        status = request.args.get("status", "")
        origin = request.args.get("origin", "")
        species_raw = request.args.get("species_id", "")
        species_id = int(species_raw) if species_raw.isdigit() else None
        sort = request.args.get("sort", "date_desc")

        recordings = list_recordings(
            db, search=search, species_id=species_id, status=status, sort=sort, origin=origin
        )
        species_list = db.execute("SELECT * FROM species ORDER BY common_name ASC").fetchall()
        return render_template(
            "recordings.html",
            active_page="recordings",
            page_title="Recording Library & Upload",
            recordings=recordings,
            species_list=[dict(r) for r in species_list],
            filters={"search": search, "status": status, "origin": origin, "species_id": species_raw, "sort": sort},
            today_iso=date.today().isoformat(),
            form_values=form_values,
            upload_error=upload_error,
            upload_result=upload_result,
        )

    @app.route("/analysis")
    @app.route("/analysis/<int:recording_id>")
    def analysis_page(recording_id: int | None = None):
        db = get_db()
        recordings = list_recordings(db, sort="date_desc")
        selected = None
        if recording_id is not None:
            selected = get_recording_detail(db, recording_id)
        elif recordings:
            selected = get_recording_detail(db, recordings[0]["id"])
        return render_template(
            "analysis.html",
            active_page="analysis",
            page_title="Audio Analysis",
            recordings=recordings,
            selected=selected,
        )

    @app.route("/validation")
    @app.route("/validation/<int:recording_id>")
    def validation_page(recording_id: int | None = None):
        db = get_db()
        status = request.args.get("status", "")
        search = request.args.get("search", "")
        recordings = list_recordings(db, search=search, status=status, sort="date_desc")
        selected = None
        if recording_id is not None:
            selected = get_recording_detail(db, recording_id)
        elif recordings:
            # Prefer first pending recording when entering validation queue
            pending_first = next((r for r in recordings if r["validation_status"] == "pending"), recordings[0])
            selected = get_recording_detail(db, pending_first["id"])

        species_list = [dict(r) for r in db.execute("SELECT * FROM species ORDER BY common_name ASC").fetchall()]
        reviewers = [dict(r) for r in db.execute("SELECT * FROM reviewers ORDER BY name ASC").fetchall()]
        return render_template(
            "validation.html",
            active_page="validation",
            page_title="Species Validation",
            recordings=recordings,
            selected=selected,
            species_list=species_list,
            reviewers=reviewers,
            filters={"status": status, "search": search},
        )

    @app.route("/analytics")
    def analytics_page():
        db = get_db()
        scope = request.args.get("scope", "uploaded").strip().lower()
        if scope not in ("uploaded", "demo"):
            scope = "uploaded"
        analytics = get_full_analytics(db, scope=scope)
        return render_template(
            "analytics.html",
            active_page="analytics",
            page_title="Dataset Analytics",
            analytics=analytics,
        )

    @app.route("/export")
    def export_page():
        db = get_db()
        summary = get_dashboard_summary(db)
        reviews = get_review_history(db)[:12]
        return render_template(
            "export.html",
            active_page="export",
            page_title="Export Centre",
            summary=summary,
            recent_reviews=reviews,
        )

    @app.route("/bulk-import")
    def bulk_import_page():
        db = get_db()
        status_data = get_bulk_import_status(db)
        audio_dir = Path(app.config["XENO_CANTO_AUDIO_DIR"])
        csv_path = resolve_metadata_csv(audio_dir, Path(app.config["XENO_CANTO_METADATA_CSV"]))
        return render_template(
            "bulk_import.html",
            active_page="bulk_import",
            page_title="Bulk Xeno-canto Import",
            bulk_status=status_data,
            audio_dir=str(audio_dir),
            metadata_csv=str(csv_path),
        )

    @app.route("/about")
    def about_page():
        return render_template(
            "about.html",
            active_page="about",
            page_title="About Project",
        )

    @app.route("/favicon.ico")
    def favicon_redirect():
        return send_from_directory(
            Path(app.static_folder), "favicon.svg", mimetype="image/svg+xml"
        )

    @app.route("/uploads/<path:filename>")
    def serve_upload(filename: str):
        return send_from_directory(str(app.config["UPLOAD_FOLDER"]), filename)

    # ------------------------------------------------------------------
    # JSON API Routes
    # ------------------------------------------------------------------
    @app.route("/api/dashboard")
    def api_dashboard():
        db = get_db()
        scope = request.args.get("scope", "all").strip().lower()
        if scope not in ("uploaded", "demo", "all"):
            scope = "all"
        return jsonify(get_dashboard_api_payload(db, scope=scope))

    @app.route("/api/recordings")
    def api_recordings():
        db = get_db()
        search = request.args.get("search", "")
        status = request.args.get("status", "")
        origin = request.args.get("origin", "")
        species_raw = request.args.get("species_id", "")
        species_id = int(species_raw) if species_raw.isdigit() else None
        sort = request.args.get("sort", "date_desc")
        rows = list_recordings(db, search=search, species_id=species_id, status=status, sort=sort, origin=origin)
        return jsonify({"recordings": rows, "count": len(rows)})

    @app.route("/api/recordings/upload", methods=["POST"])
    def api_upload_recording():
        try:
            result = _process_recording_upload()
            return jsonify(result), 201
        except UploadWorkflowError as exc:
            return jsonify({"error": exc.message, "stage": exc.stage}), exc.status_code
        except Exception as exc:
            logger.exception("Unhandled error in /api/recordings/upload")
            return jsonify({"error": f"Server error: {exc}", "stage": "server"}), 500

    @app.route("/api/recordings/<int:recording_id>", methods=["GET"])
    def api_recording_detail(recording_id: int):
        db = get_db()
        detail = get_recording_detail(db, recording_id)
        if detail is None:
            return jsonify({"error": "Recording not found."}), 404
        return jsonify(detail)

    @app.route("/api/recordings/<int:recording_id>", methods=["DELETE"])
    def api_delete_recording(recording_id: int):
        db = get_db()
        rec = db.execute("SELECT id, filename FROM recordings WHERE id = ?", (recording_id,)).fetchone()
        if rec is None:
            return jsonify({"error": "Recording not found."}), 404
        file_path = Path(app.config["UPLOAD_FOLDER"]) / rec["filename"]
        db.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
        db.commit()
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        return jsonify({"message": "Recording deleted.", "id": recording_id})

    @app.route("/api/recordings/<int:recording_id>/analysis")
    def api_recording_analysis(recording_id: int):
        db = get_db()
        rec = db.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
        if rec is None:
            return jsonify({"error": "Recording not found."}), 404

        audio_path = Path(app.config["UPLOAD_FOLDER"]) / rec["filename"]
        try:
            analysis = analyze_audio_file(
                audio_path,
                target_sr=app.config["DEFAULT_SAMPLE_RATE"],
                waveform_bins=app.config["WAVEFORM_BINS"],
                spec_time_bins=app.config["SPECTROGRAM_TIME_BINS"],
                spec_freq_bins=app.config["SPECTROGRAM_FREQ_BINS"],
            )
            return jsonify({"recording": dict(rec), "analysis": analysis})
        except Exception as exc:
            return jsonify(
                {
                    "error": f"Audio signal analysis failed for '{rec['original_filename']}': {exc}",
                    "recording": dict(rec),
                }
            ), 422

    @app.route("/api/recordings/<int:recording_id>/classify", methods=["POST"])
    def api_reclassify(recording_id: int):
        db = get_db()
        rec = db.execute(
            "SELECT id, recording_code, filename FROM recordings WHERE id = ?",
            (recording_id,),
        ).fetchone()
        if rec is None:
            return jsonify({"error": "Recording not found."}), 404

        audio_path = Path(app.config["UPLOAD_FOLDER"]) / rec["filename"]
        csv_out_path = (
            Path(app.config["BIRDNET_OUTPUT_FOLDER"])
            / f"{rec['recording_code']}_{audio_path.stem}_birdnet.csv"
        )
        try:
            res = run_classification_for_recording(
                db,
                recording_id=recording_id,
                audio_path=audio_path,
                backend=app.config["CLASSIFIER_BACKEND"],
                csv_out_path=csv_out_path,
                min_confidence=app.config["BIRDNET_MIN_CONFIDENCE"],
                top_k=app.config["BIRDNET_TOP_K"],
            )
            return jsonify(
                {
                    "message": f"Classification completed via {res['model_name']}.",
                    "predictions": res["predictions"],
                    "raw_detections": res["raw_detections"],
                    "analysis_status": res["analysis_status"],
                    "model_name": res["model_name"],
                }
            )
        except Exception as exc:
            logger.exception("Re-classification failed for recording %s", recording_id)
            return jsonify({"error": str(exc)}), 422

    @app.route("/api/recordings/<int:recording_id>/validate", methods=["POST"])
    def api_validate_recording(recording_id: int):
        payload = request.get_json(silent=True) or {}
        action = (payload.get("action") or "").strip()
        reviewer_name = (payload.get("reviewer_name") or "").strip()
        notes = (payload.get("notes") or "").strip()
        corr_raw = payload.get("corrected_species_id")
        corrected_species_id = int(corr_raw) if corr_raw not in (None, "", "null") else None

        db = get_db()
        try:
            updated = submit_validation(
                db,
                recording_id=recording_id,
                action=action,
                reviewer_name=reviewer_name,
                corrected_species_id=corrected_species_id,
                notes=notes,
            )
            return jsonify({"message": "Validation recorded successfully.", "recording": updated})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/recordings/<int:recording_id>/ground-truth", methods=["POST"])
    def api_set_ground_truth(recording_id: int):
        payload = request.get_json(silent=True) or {}
        gt_raw = payload.get("ground_truth_species_id")
        gt_id = int(gt_raw) if gt_raw not in (None, "", "null") else None

        db = get_db()
        try:
            updated = set_ground_truth_label(db, recording_id=recording_id, ground_truth_species_id=gt_id)
            return jsonify({"message": "Ground-truth reference label updated.", "recording": updated})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/analytics")
    def api_analytics():
        db = get_db()
        scope = request.args.get("scope", "uploaded").strip().lower()
        if scope not in ("uploaded", "demo"):
            scope = "uploaded"
        return jsonify(get_full_analytics(db, scope=scope))

    @app.route("/api/species", methods=["GET", "POST"])
    def api_species():
        db = get_db()
        if request.method == "GET":
            rows = db.execute("SELECT * FROM species ORDER BY common_name ASC").fetchall()
            return jsonify({"species": [dict(r) for r in rows]})

        payload = request.get_json(silent=True) or {}
        common = (payload.get("common_name") or "").strip()
        scientific = (payload.get("scientific_name") or "").strip()
        group = (payload.get("taxonomic_group") or "Bird").strip()
        status = (payload.get("conservation_status") or "Least Concern").strip()
        description = (payload.get("description") or "").strip()
        if not common or not scientific:
            return jsonify({"error": "Both common_name and scientific_name are required."}), 400
        try:
            cur = db.execute(
                """
                INSERT INTO species (common_name, scientific_name, taxonomic_group, conservation_status, description)
                VALUES (?, ?, ?, ?, ?)
                """,
                (common, scientific, group, status, description),
            )
            db.commit()
            row = db.execute("SELECT * FROM species WHERE id = ?", (cur.lastrowid,)).fetchone()
            return jsonify({"species": dict(row)}), 201
        except Exception as exc:
            return jsonify({"error": f"Could not add species: {exc}"}), 400

    @app.route("/api/reviewers")
    def api_reviewers():
        db = get_db()
        rows = db.execute("SELECT * FROM reviewers ORDER BY name ASC").fetchall()
        return jsonify({"reviewers": [dict(r) for r in rows]})

    # ------------------------------------------------------------------
    # Bulk Xeno-canto Import Routes
    # ------------------------------------------------------------------
    @app.route("/api/bulk-import/status")
    def api_bulk_import_status():
        db = get_db()
        return jsonify(get_bulk_import_status(db))

    @app.route("/api/bulk-import/dry-run", methods=["POST"])
    def api_bulk_import_dry_run():
        try:
            report = run_bulk_import(
                db_path=Path(app.config["DATABASE_PATH"]),
                schema_path=Path(app.config["SCHEMA_PATH"]),
                upload_dir=Path(app.config["UPLOAD_FOLDER"]),
                birdnet_output_dir=Path(app.config["BIRDNET_OUTPUT_FOLDER"]),
                audio_dir=Path(app.config["XENO_CANTO_AUDIO_DIR"]),
                metadata_csv=Path(app.config["XENO_CANTO_METADATA_CSV"]),
                backup_dir=Path(app.config["DATABASE_BACKUP_DIR"]),
                allowed_extensions=set(app.config["ALLOWED_EXTENSIONS"]),
                default_sr=int(app.config["DEFAULT_SAMPLE_RATE"]),
                min_confidence=float(app.config["BIRDNET_MIN_CONFIDENCE"]),
                top_k=int(app.config["BIRDNET_TOP_K"]),
                dry_run=True,
            )
            return jsonify(report)
        except Exception as exc:
            logger.exception("Bulk dry-run failed")
            return jsonify({"error": str(exc)}), 422

    @app.route("/api/bulk-import/start", methods=["POST"])
    def api_bulk_import_start():
        payload = request.get_json(silent=True) or {}
        limit_raw = payload.get("limit")
        limit = int(limit_raw) if limit_raw not in (None, "", "null") else None
        try:
            res = start_background_import(app.config, limit=limit, dry_run=False)
            return jsonify(res), 202
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:
            logger.exception("Could not start bulk import")
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/bulk-import/stop", methods=["POST"])
    def api_bulk_import_stop():
        stopped = stop_background_import()
        return jsonify({"stop_requested": stopped})

    # ------------------------------------------------------------------
    # CSV Export Routes
    # ------------------------------------------------------------------
    source_export_headers = [
        "source_provider",
        "source_recording_id",
        "source_common_name",
        "source_scientific_name",
        "source_recordist",
        "licence_url",
    ]

    def _source_export_cells(row: dict) -> list[str]:
        return [
            row.get("source_provider") or "",
            row.get("source_recording_id") or "",
            row.get("source_common_name") or "",
            row.get("source_scientific_name") or "",
            row.get("source_recordist") or "",
            row.get("licence_url") or "",
        ]

    @app.route("/api/export/dataset.csv")
    def export_full_dataset():
        db = get_db()
        rows = list_recordings(db, sort="date_desc")
        headers = [
            "recording_id",
            "recording_code",
            "title",
            "species_name",
            "original_prediction",
            "prediction_confidence",
            "is_demo_prediction",
            "corrected_label",
            "ground_truth_label",
            "validation_status",
            "reviewer",
            "location",
            "recording_date",
            "duration_seconds",
            "sample_rate_hz",
            "file_format",
            "reviewer_notes",
            "record_origin",
            *source_export_headers,
        ]
        data = [
            [
                r["id"],
                r["recording_code"],
                r["title"],
                r["validated_species_name"] or r["predicted_species_name"] or "",
                r["predicted_species_name"] or "",
                r["predicted_confidence"] if r["predicted_confidence"] is not None else "",
                "demo" if r["is_demo_prediction"] else "model",
                r["validated_species_name"] or "",
                r["ground_truth_species_name"] or "",
                r["validation_status"],
                r["latest_reviewer"] or "",
                r["location"],
                r["recorded_date"],
                r["duration_seconds"],
                r["sample_rate"],
                r["file_format"],
                r["latest_review_notes"] or "",
                "demo" if r["is_demo"] else "uploaded",
                *_source_export_cells(r),
            ]
            for r in rows
        ]
        return _csv_response("wildsound_complete_dataset.csv", headers, data)

    @app.route("/api/export/validated.csv")
    def export_validated_dataset():
        db = get_db()
        rows = [
            r
            for r in list_recordings(db, sort="date_desc")
            if r["validation_status"] in ("approved", "corrected")
        ]
        headers = [
            "recording_id",
            "recording_code",
            "species_name",
            "scientific_name",
            "original_prediction",
            "corrected_label",
            "validation_status",
            "reviewer",
            "location",
            "recording_date",
            "reviewer_notes",
            "record_origin",
            *source_export_headers,
        ]
        data = [
            [
                r["id"],
                r["recording_code"],
                r["validated_species_name"] or "",
                r["validated_scientific_name"] or "",
                r["predicted_species_name"] or "",
                r["validated_species_name"] if r["validation_status"] == "corrected" else "",
                r["validation_status"],
                r["latest_reviewer"] or "",
                r["location"],
                r["recorded_date"],
                r["latest_review_notes"] or "",
                "demo" if r["is_demo"] else "uploaded",
                *_source_export_cells(r),
            ]
            for r in rows
        ]
        return _csv_response("wildsound_validated_labels.csv", headers, data)

    @app.route("/api/export/metadata.csv")
    def export_metadata():
        db = get_db()
        rows = list_recordings(db, sort="date_desc")
        headers = [
            "recording_id",
            "recording_code",
            "title",
            "original_filename",
            "file_format",
            "file_size_bytes",
            "duration_seconds",
            "sample_rate_hz",
            "channels",
            "location",
            "latitude",
            "longitude",
            "recording_date",
            "habitat",
            "device_info",
            "validation_status",
            "is_demo_sample",
            "uploaded_at",
            "record_origin",
            *source_export_headers,
        ]
        data = [
            [
                r["id"],
                r["recording_code"],
                r["title"],
                r["original_filename"],
                r["file_format"],
                r["file_size_bytes"],
                r["duration_seconds"],
                r["sample_rate"],
                r["channels"],
                r["location"],
                r["latitude"] if r["latitude"] is not None else "",
                r["longitude"] if r["longitude"] is not None else "",
                r["recorded_date"],
                r["habitat"],
                r["device_info"],
                r["validation_status"],
                "yes" if r["is_demo"] else "no",
                r["uploaded_at"],
                "demo" if r["is_demo"] else "uploaded",
                *_source_export_cells(r),
            ]
            for r in rows
        ]
        return _csv_response("wildsound_recording_metadata.csv", headers, data)

    @app.route("/api/export/reviews.csv")
    def export_reviews():
        db = get_db()
        rows = get_review_history(db)
        headers = [
            "review_id",
            "recording_id",
            "recording_code",
            "recording_title",
            "location",
            "recording_date",
            "reviewer",
            "action",
            "validation_status",
            "original_prediction",
            "corrected_label",
            "notes",
            "reviewed_at",
            "record_origin",
            *source_export_headers,
        ]
        data = [
            [
                rv["id"],
                rv["recording_id"],
                rv["recording_code"],
                rv["recording_title"],
                rv["location"],
                rv["recorded_date"],
                rv["reviewer_name"],
                rv["action"],
                rv["validation_status"],
                rv["original_species_name"] or "",
                rv["corrected_species_name"] or "",
                rv["notes"],
                rv["reviewed_at"],
                "demo" if rv.get("is_demo") else "uploaded",
                *_source_export_cells(rv),
            ]
            for rv in rows
        ]
        return _csv_response("wildsound_review_history.csv", headers, data)

    @app.route("/api/export/locations.geojson")
    def export_locations_geojson():
        db = get_db()
        rows = list_recordings(db, sort="date_desc")
        features = []
        for r in rows:
            lat = r.get("latitude")
            lon = r.get("longitude")
            if lat is None or lon is None:
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                    "properties": {
                        "recording_id": r["id"],
                        "recording_code": r["recording_code"],
                        "title": r["title"],
                        "location": r["location"],
                        "recorded_date": r["recorded_date"],
                        "species_name": r["validated_species_name"] or r["predicted_species_name"] or "",
                        "original_prediction": r["predicted_species_name"] or "",
                        "prediction_confidence": r["predicted_confidence"],
                        "validation_status": r["validation_status"],
                        "record_origin": "demo" if r["is_demo"] else "uploaded",
                        "source_provider": r.get("source_provider") or "",
                        "source_recording_id": r.get("source_recording_id") or "",
                        "source_common_name": r.get("source_common_name") or "",
                        "source_scientific_name": r.get("source_scientific_name") or "",
                    },
                }
            )
        payload = json.dumps({"type": "FeatureCollection", "features": features}, indent=2)
        return Response(
            payload,
            mimetype="application/geo+json; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=wildsound_locations.geojson"},
        )

    @app.route("/api/recordings/<int:recording_id>/raven.txt")
    def export_recording_raven_table(recording_id: int):
        db = get_db()
        detail = get_recording_detail(db, recording_id)
        if detail is None:
            return jsonify({"error": "Recording not found."}), 404

        lines = [
            "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tCommon Name\tScientific Name\tConfidence\tModel\tOrigin"
        ]
        sel_idx = 1
        origin_label = "demo" if detail.get("is_demo") else "uploaded"
        for pred in detail.get("predictions", []):
            windows = pred.get("detection_windows") or [
                {
                    "start_time_sec": pred.get("play_start_sec", 0.0),
                    "end_time_sec": pred.get("play_end_sec", 0.0),
                    "confidence": pred.get("confidence", 0.0),
                }
            ]
            for win in windows:
                lines.append(
                    "\t".join(
                        [
                            str(sel_idx),
                            "Spectrogram 1",
                            "1",
                            f"{float(win.get('start_time_sec') or 0.0):.3f}",
                            f"{float(win.get('end_time_sec') or 0.0):.3f}",
                            "150",
                            "12000",
                            str(pred.get("common_name") or ""),
                            str(pred.get("scientific_name") or ""),
                            f"{float(win.get('confidence') if win.get('confidence') is not None else pred.get('confidence') or 0.0):.4f}",
                            str(pred.get("model_name") or ""),
                            origin_label,
                        ]
                    )
                )
                sel_idx += 1

        safe_code = re.sub(r"[^A-Za-z0-9_-]+", "_", str(detail.get("recording_code") or recording_id))
        return Response(
            "\n".join(lines) + "\n",
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename={safe_code}_raven_selections.txt"},
        )

    return app


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or not str(value).strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _csv_response(filename: str, headers: list[str], rows: list[list]) -> Response:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(headers)
    writer.writerows(rows)
    return Response(
        buffer.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
