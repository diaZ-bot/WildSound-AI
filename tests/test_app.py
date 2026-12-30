"""End-to-end tests for WildSound AI."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from app import create_app


def _make_wav_bytes(freq_hz: float = 2600.0, duration: float = 1.0, sr: int = 22050) -> bytes:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    samples = (0.5 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": tmp_path / "test_wildsound.db",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "CLASSIFIER_BACKEND": "demo",
        }
    )
    with app.test_client() as test_client:
        yield test_client


def test_all_pages_load(client):
    for route in ["/", "/dashboard", "/recordings", "/analysis", "/validation", "/analytics", "/export", "/bulk-import", "/about"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"

    intro_html = client.get("/").data.decode("utf-8")
    assert "Discover the Voices of the Wild." in intro_html
    assert "Listen. Analyze. Identify." in intro_html
    assert "Exploring biodiversity through AI-powered bird sound identification." in intro_html
    assert "Explore Dashboard" in intro_html
    assert "Every sound tells a story." in intro_html
    assert "From sound to species." in intro_html
    assert "Turning recordings into insights." in intro_html
    assert "Ready to explore the wild?" in intro_html
    assert 'href="/dashboard"' in intro_html
    assert "/static/css/landing.css" in intro_html
    assert "/static/js/landing.js" in intro_html

    dash_html = client.get("/dashboard").data.decode("utf-8")
    assert "Research Dashboard" in dash_html
    assert "Intro / Home" in dash_html
    assert 'href="/"' in dash_html


def test_seeded_dashboard_and_empty_ground_truth_analytics(client):
    dash = client.get("/api/dashboard").get_json()
    assert dash["total_recordings"] == 8
    assert dash["demo_recordings"] == 8
    assert dash["ground_truth_recordings"] == 0

    analytics = client.get("/api/analytics").get_json()
    assert analytics["evaluation"]["has_ground_truth"] is False
    assert analytics["evaluation"]["sample_count"] == 0


def test_upload_validation_and_audio_analysis(client):
    # Invalid extension
    bad = client.post(
        "/api/recordings/upload",
        data={
            "audio_file": (io.BytesIO(b"hello"), "notes.txt"),
            "location": "Test Plot",
            "recorded_date": "2026-12-14",
        },
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400

    # Valid WAV upload
    wav_data = _make_wav_bytes(freq_hz=2800.0, duration=1.2)
    resp = client.post(
        "/api/recordings/upload",
        data={
            "audio_file": (io.BytesIO(wav_data), "field_robin_test.wav"),
            "title": "Field Robin Test",
            "location": "Test Woodland Plot Z",
            "recorded_date": "2026-12-14",
            "habitat": "Mixed Forest",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201
    payload = resp.get_json()
    rec_id = payload["recording"]["id"]
    assert len(payload["predictions"]) == 3
    assert payload["predictions"][0]["is_demo_prediction"] == 1

    # Signal analysis computes real peak frequency near 2800 Hz
    analysis_resp = client.get(f"/api/recordings/{rec_id}/analysis")
    assert analysis_resp.status_code == 200
    analysis = analysis_resp.get_json()["analysis"]
    assert 2600.0 <= analysis["peak_frequency_hz"] <= 3000.0
    assert len(analysis["waveform"]["max"]) > 0
    assert len(analysis["spectrogram"]["matrix"]) > 0


def test_human_validation_preserves_original_prediction(client):
    recs = client.get("/api/recordings").get_json()["recordings"]
    target = next(r for r in recs if r["validation_status"] == "pending")
    orig_species_id = target["predicted_species_id"]

    species = client.get("/api/species").get_json()["species"]
    alt_species = next(s for s in species if s["id"] != orig_species_id)

    val_resp = client.post(
        f"/api/recordings/{target['id']}/validate",
        json={
            "action": "correct",
            "reviewer_name": "Dr. Test Reviewer",
            "corrected_species_id": alt_species["id"],
            "notes": "Confirmed via harmonic structure.",
        },
    )
    assert val_resp.status_code == 200
    updated = val_resp.get_json()["recording"]
    assert updated["validation_status"] == "corrected"
    assert updated["validated_species_id"] == alt_species["id"]
    # Original model prediction remains untouched
    assert updated["predictions"][0]["species_id"] == orig_species_id
    assert updated["reviews"][0]["original_species_id"] == orig_species_id
    assert updated["reviews"][0]["corrected_species_id"] == alt_species["id"]


def test_ground_truth_metrics_and_csv_exports(tmp_path: Path, monkeypatch):
    from services import classification_service as cs

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": tmp_path / "gt_export.db",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )

    def fake_run(cmd, **_kwargs):
        csv_idx = cmd.index("--csv-out") + 1
        csv_path = Path(cmd[csv_idx])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text(
            'input,start_time,end_time,species_name,confidence\n'
            '"owl.wav","00:00:00.00","00:00:03.00","Asio otus_Long-eared Owl",0.920000\n',
            encoding="utf-8",
        )
        class Proc:
            returncode = 0
            stdout = '{"status": "ok"}'
            stderr = ""
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)

    with app.test_client() as client:
        # Attaching ground truth to a seeded demo record must NOT enter scientific evaluation
        recs = client.get("/api/recordings").get_json()["recordings"]
        demo_rec = next(r for r in recs if r["is_demo"] == 1)
        assert client.post(
            f"/api/recordings/{demo_rec['id']}/ground-truth",
            json={"ground_truth_species_id": demo_rec["predicted_species_id"]},
        ).status_code == 200
        demo_excluded = client.get("/api/analytics").get_json()
        assert demo_excluded["evaluation"]["has_ground_truth"] is False
        assert demo_excluded["evaluation"]["sample_count"] == 0

        # Upload a non-demo recording with genuine BirdNET predictions (is_demo_prediction=0)
        up = client.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(_make_wav_bytes(600.0, 1.0)), "owl.wav"),
                "title": "Real Owl Upload",
                "location": "Forest Grid 1",
                "recorded_date": "2026-12-14",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        real_rec = up.get_json()["recording"]

        # Assign independent ground truth and validate the uploaded recording
        assert client.post(
            f"/api/recordings/{real_rec['id']}/ground-truth",
            json={"ground_truth_species_id": real_rec["predicted_species_id"]},
        ).status_code == 200
        assert client.post(
            f"/api/recordings/{real_rec['id']}/validate",
            json={"action": "approve", "reviewer_name": "Dr. Test Reviewer"},
        ).status_code == 200

        # Uploaded-only analytics must see exactly the 1 uploaded BirdNET record, excluding all 8 demo predictions
        analytics = client.get("/api/analytics").get_json()
        assert analytics["scope"] == "uploaded"
        assert analytics["total_recordings"] == 1
        assert analytics["confidence_total_predictions"] == 1
        assert analytics["evaluation"]["has_ground_truth"] is True
        assert analytics["evaluation"]["sample_count"] == 1
        assert analytics["evaluation"]["macro"]["precision"] == 1.0
        assert analytics["evaluation"]["macro"]["recall"] == 1.0

        for export_url in [
            "/api/export/dataset.csv",
            "/api/export/validated.csv",
            "/api/export/metadata.csv",
            "/api/export/reviews.csv",
        ]:
            csv_resp = client.get(export_url)
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.content_type
            text = csv_resp.data.decode("utf-8")
            assert len(text.splitlines()) >= 2

        # Validated CSV preserves existing columns + demo rows and identifies record_origin
        import csv as _csv
        val_rows = list(_csv.DictReader(io.StringIO(client.get("/api/export/validated.csv").data.decode("utf-8"))))
        origins = {row["recording_code"]: row["record_origin"] for row in val_rows}
        assert origins[real_rec["recording_code"]] == "uploaded"
        assert any(orig == "demo" for orig in origins.values())


def test_post_recordings_preserves_metadata_on_error(client):
    resp = client.post(
        "/recordings",
        data={
            "audio_file": (io.BytesIO(b"not audio"), "bad.txt"),
            "title": "Preserved Owl Survey",
            "location": "Antwerpen Forest Grid",
            "recorded_date": "2026-12-14",
            "notes": "Keep these notes on failure",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Unsupported file format" in html
    assert "Preserved Owl Survey" in html
    assert "Antwerpen Forest Grid" in html
    assert "Keep these notes on failure" in html


def test_birdnet_csv_parsing_and_species_registration(tmp_path: Path, monkeypatch):
    from services import classification_service as cs

    assert cs._split_birdnet_species_label("Asio otus_Long-eared Owl") == ("Long-eared Owl", "Asio otus")
    assert cs._parse_birdnet_timestamp("00:00:03.50") == 3.5

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": tmp_path / "bn_test.db",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )

    def fake_run(cmd, **_kwargs):
        csv_idx = cmd.index("--csv-out") + 1
        csv_path = Path(cmd[csv_idx])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text(
            'input,start_time,end_time,species_name,confidence\n'
            '"sample.wav","00:00:00.00","00:00:03.00","Asio otus_Long-eared Owl",0.874200\n'
            '"sample.wav","00:00:03.00","00:00:06.00","Asio otus_Long-eared Owl",0.912500\n',
            encoding="utf-8",
        )
        class Proc:
            returncode = 0
            stdout = '{"status": "ok"}'
            stderr = ""
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)

    with app.test_client() as c:
        wav_data = _make_wav_bytes(freq_hz=500.0, duration=1.0)
        resp = c.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(wav_data), "asio_otus.wav"),
                "title": "Long-eared Owl Call",
                "location": "Bornem, Belgium",
                "recorded_date": "2021-08-11",
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["analysis_status"] == "completed"
        assert data["is_demo"] is False
        assert data["summary"]["species_detected"] == "Long-eared Owl"
        assert data["summary"]["scientific_name"] == "Asio otus"
        assert data["summary"]["confidence"] == 0.9125
        assert data["summary"]["start_timestamp"] == "00:03.0"
        assert data["summary"]["end_timestamp"] == "00:06.0"
        assert len(data["raw_detections"]) == 2


def test_bulk_import_dry_run_duplicate_protection_and_failure_reporting(tmp_path: Path, monkeypatch):
    from services import bulk_import_service as bis
    from services import classification_service as cs

    audio_dir = tmp_path / "xc" / "audio"
    sp_dir = audio_dir / "Anas_acuta"
    inv_dir = audio_dir / "invalid_audio"
    sp_dir.mkdir(parents=True)
    inv_dir.mkdir(parents=True)

    # 1. Valid matched WAV
    (sp_dir / "XC1001-sample.wav").write_bytes(_make_wav_bytes(1800.0, 1.0))
    # 2. Valid WAV missing from metadata.csv
    (sp_dir / "XC9999-missing.wav").write_bytes(_make_wav_bytes(1800.0, 1.0))
    # 3. Quarantined invalid_audio file
    (inv_dir / "XC1002-bad.wav").write_bytes(_make_wav_bytes(1800.0, 1.0))

    csv_path = audio_dir / "metadata.csv"
    csv_path.write_text(
        "id,gen,sp,ssp,en,rec,cnt,loc,lat,lon,alt,type,sex,stage,method,url,file,file-name,lic,q,length,time,date,rmk,dvc,mic,smp\n"
        "1001,Anas,acuta,,Northern Pintail,Jane Doe,India,Lake Test,26.5,77.1,200,call,,,field recording,https://xeno-canto.org/1001,https://xeno-canto.org/1001/download,XC1001-sample.wav,https://creativecommons.org/licenses/by-nc-sa/4.0/,A,0:01,06:30,2025-01-01,,RecorderA,MicA,22050\n"
        "1002,Anas,acuta,,Northern Pintail,Jane Doe,India,, , , ,call,,,field recording,https://xeno-canto.org/1002,https://xeno-canto.org/1002/download,XC1002-bad.wav,https://creativecommons.org/licenses/by-nc-sa/4.0/,B,0:01,,2025-01-02,,,,22050\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "bulk_test.db"
    schema_path = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "XENO_CANTO_AUDIO_DIR": audio_dir,
            "XENO_CANTO_METADATA_CSV": csv_path,
            "DATABASE_BACKUP_DIR": tmp_path / "backups",
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )

    # Dry-run check
    dry_report = bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=True,
    )
    assert dry_report["total_audio_files_found"] == 3
    assert dry_report["birdnet_executed"] is False
    assert dry_report["skipped_invalid_audio_count"] == 1
    assert dry_report["skipped_invalid_audio"][0]["filename"] == "XC1002-bad.wav"
    assert dry_report["files_ready_for_import_count"] == 1
    assert dry_report["files_ready_for_import"][0]["xc_id"] == "1001"
    assert dry_report["matched_count"] == 1
    assert dry_report["missing_metadata_count"] == 1
    assert dry_report["invalid_files_count"] == 1

    # Mock BirdNET failure first: verify NO demo fallback occurs & failure is recorded
    def fail_run(*_args, **_kwargs):
        class Proc:
            returncode = 1
            stdout = ""
            stderr = '{"error": "Simulated BirdNET error"}'
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", fail_run)
    fail_report = bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=False,
    )
    assert fail_report["failed_count"] == 1
    assert fail_report["imported_count"] == 0
    assert Path(fail_report["backup_path"]).exists()

    # Now mock BirdNET success and run import + resume duplicate check
    def ok_run(cmd, **_kwargs):
        csv_idx = cmd.index("--csv-out") + 1
        out = Path(cmd[csv_idx])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            'input,start_time,end_time,species_name,confidence\n'
            '"XC1001-sample.wav","00:00:00.00","00:00:01.00","Anas acuta_Northern Pintail",0.910000\n',
            encoding="utf-8",
        )
        class Proc:
            returncode = 0
            stdout = '{"status": "ok"}'
            stderr = ""
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", ok_run)
    ok_report = bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=False,
    )
    assert ok_report["imported_count"] == 1
    assert ok_report["birdnet_completed_count"] == 1

    # Re-running skips XC1001 as duplicate
    resume_report = bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=True,
    )
    assert resume_report["skipped_duplicates_count"] == 1
    assert resume_report["matched_count"] == 0

    with app.test_client() as c:
        assert c.get("/bulk-import").status_code == 200
        st = c.get("/api/bulk-import/status").get_json()
        assert st["total_xc_imported"] == 1


def test_detection_window_playback_and_validation_preserves_source_metadata(tmp_path: Path, monkeypatch):
    from services import bulk_import_service as bis
    from services import classification_service as cs

    audio_dir = tmp_path / "xc" / "audio"
    sp_dir = audio_dir / "Anas_poecilorhyncha"
    sp_dir.mkdir(parents=True)
    (sp_dir / "XC5551-duck.wav").write_bytes(_make_wav_bytes(1600.0, 2.0))

    csv_path = audio_dir / "metadata.csv"
    csv_path.write_text(
        "id,gen,sp,ssp,en,rec,cnt,loc,lat,lon,alt,type,sex,stage,method,url,file,file-name,lic,q,length,time,date,rmk,dvc,mic,smp\n"
        "5551,Anas,poecilorhyncha,,Indian Spot-billed Duck,Field Recordist,India,Test Wetland,18.5,73.8,550,call,,,field recording,https://xeno-canto.org/5551,https://xeno-canto.org/5551/download,XC5551-duck.wav,https://creativecommons.org/licenses/by-nc-sa/4.0/,A,0:30,07:10,2024-06-15,,,,44100\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "playback_test.db"
    schema_path = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "XENO_CANTO_AUDIO_DIR": audio_dir,
            "XENO_CANTO_METADATA_CSV": csv_path,
            "DATABASE_BACKUP_DIR": tmp_path / "backups",
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )

    # Mallard has 5 windows where highest confidence (0.91) is 24.0-27.0, NOT in first 4 chronological windows
    def multi_window_run(cmd, **_kwargs):
        csv_idx = cmd.index("--csv-out") + 1
        out = Path(cmd[csv_idx])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            'input,start_time,end_time,species_name,confidence\n'
            '"XC5551-duck.wav","00:00:00.00","00:00:03.00","Anas platyrhynchos_Mallard",0.610000\n'
            '"XC5551-duck.wav","00:00:03.00","00:00:06.00","Anas platyrhynchos_Mallard",0.720000\n'
            '"XC5551-duck.wav","00:00:06.00","00:00:09.00","Anas platyrhynchos_Mallard",0.680000\n'
            '"XC5551-duck.wav","00:00:09.00","00:00:12.00","Anas platyrhynchos_Mallard",0.740000\n'
            '"XC5551-duck.wav","00:00:24.00","00:00:27.00","Anas platyrhynchos_Mallard",0.910000\n'
            '"XC5551-duck.wav","00:00:15.00","00:00:18.00","Pavo cristatus_Indian Peafowl",0.950000\n',
            encoding="utf-8",
        )
        class Proc:
            returncode = 0
            stdout = '{"status": "ok"}'
            stderr = ""
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", multi_window_run)
    rep = bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=False,
    )
    rec_id = rep["imported_recordings"][0]["recording_id"]

    with app.test_client() as c:
        detail = c.get(f"/api/recordings/{rec_id}").get_json()
        mallard = next(p for p in detail["predictions"] if p["common_name"] == "Mallard")
        assert mallard["play_start_sec"] == 24.0
        assert mallard["play_end_sec"] == 27.0
        assert len(mallard["detection_windows"]) == 5
        assert mallard["detection_windows"][0]["confidence"] == 0.91

        analysis_html = c.get(f"/analysis/{rec_id}").data.decode("utf-8")
        assert "Play 00:24.0 – 00:27.0" in analysis_html
        assert 'data-start-sec="24.0" data-end-sec="27.0"' in analysis_html

        # Approve, reject, and correct while verifying source_metadata & original predictions stay intact
        for action, corr in [("approve", None), ("reject", None)]:
            r = c.post(
                f"/api/recordings/{rec_id}/validate",
                json={"action": action, "reviewer_name": "Dr. Reviewer", "notes": f"Test {action}"},
            )
            assert r.status_code == 200

        # Register Xeno-canto source species via API (as "Use Source Species" button does) and correct
        sp_resp = c.post(
            "/api/species",
            json={
                "common_name": "Indian Spot-billed Duck",
                "scientific_name": "Anas poecilorhyncha",
                "taxonomic_group": "Bird",
            },
        )
        assert sp_resp.status_code == 201
        spot_billed = sp_resp.get_json()["species"]
        r_corr = c.post(
            f"/api/recordings/{rec_id}/validate",
            json={
                "action": "correct",
                "reviewer_name": "Dr. Reviewer",
                "corrected_species_id": spot_billed["id"],
                "notes": "Matches Xeno-canto field record.",
            },
        )
        assert r_corr.status_code == 200
        after = r_corr.get_json()["recording"]
        assert after["validation_status"] == "corrected"
        assert after["validated_species_name"] == "Indian Spot-billed Duck"
        assert after["predictions"][0]["common_name"] == "Indian Peafowl"
        assert after["source_metadata"]["source_recording_id"] == "5551"
        assert after["source_metadata"]["common_name"] == "Indian Spot-billed Duck"
        assert after["source_metadata"]["recordist"] == "Field Recordist"


def test_analytics_scopes_exclude_demo_and_contributor_metadata(tmp_path: Path):
    db_path = tmp_path / "scope_test.db"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "CLASSIFIER_BACKEND": "demo",
        }
    )

    with app.test_client() as c:
        # Default analytics page and API default to uploaded-only scope (0 uploads on seeded DB)
        up_api = c.get("/api/analytics").get_json()
        assert up_api["scope"] == "uploaded"
        assert up_api["total_recordings"] == 0
        assert up_api["confidence_total_predictions"] == 0
        assert up_api["archive_totals"]["demo_recordings"] == 8
        assert up_api["evaluation"]["has_ground_truth"] is False

        # Demo scope exposes the 8 demo samples clearly but excludes confidence & evaluation
        demo_api = c.get("/api/analytics?scope=demo").get_json()
        assert demo_api["scope"] == "demo"
        assert demo_api["is_demo_scope"] is True
        assert demo_api["total_recordings"] == 8
        assert demo_api["confidence_distribution"] == []
        assert demo_api["evaluation"]["excluded_demo_scope"] is True
        assert demo_api["evaluation"]["has_ground_truth"] is False

        # Uploading with CLASSIFIER_BACKEND=demo produces is_demo_prediction=1 which must stay out of real confidence
        up = c.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(_make_wav_bytes(1900.0, 1.0)), "demo_mode_upload.wav"),
                "title": "Demo Backend Upload",
                "location": "Site X",
                "recorded_date": "2026-12-15",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        rec_id = up.get_json()["recording"]["id"]

        after_demo_pred = c.get("/api/analytics?scope=uploaded").get_json()
        assert after_demo_pred["total_recordings"] == 1
        assert after_demo_pred["confidence_total_predictions"] == 0
        assert after_demo_pred["species_distribution"] == []

        # UI pages render cleanly for both scopes
        html_up = c.get("/analytics").data.decode("utf-8")
        html_demo = c.get("/analytics?scope=demo").data.decode("utf-8")
        assert "Uploaded Records Scope" in html_up
        assert "Illustrative Demo Scope" in html_demo
        assert rec_id > 0


def test_recent_recordings_source_attribution_and_birdnet_distinction(tmp_path: Path, monkeypatch):
    from services import bulk_import_service as bis
    from services import classification_service as cs

    audio_dir = tmp_path / "xc" / "audio"
    sp_dir = audio_dir / "Anas_poecilorhyncha"
    sp_dir.mkdir(parents=True)
    (sp_dir / "XC7771-duck.wav").write_bytes(_make_wav_bytes(1600.0, 1.0))

    csv_path = audio_dir / "metadata.csv"
    csv_path.write_text(
        "id,gen,sp,ssp,grp,en,rec,cnt,loc,lat,lon,alt,type,method,url,file,file-name,lic,q,length,time,date,smp,remarks\n"
        "7771,Anas,poecilorhyncha,,birds,Indian Spot-billed Duck,Field Rec,India,Bharatpur,27.1,77.5,180,call,field,https://xeno-canto.org/7771,https://xeno-canto.org/7771/download,XC7771-duck.wav,https://creativecommons.org/licenses/by-nc-sa/4.0/,A,0:05,08:00,2026-12-18,44100,Chorus test\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "recent_attr.db"
    schema_path = Path("database/schema.sql")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )

    def multi_species_run(cmd, **_kwargs):
        csv_idx = cmd.index("--csv-out") + 1
        out_p = Path(cmd[csv_idx])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            'input,start_time,end_time,species_name,confidence\n'
            '"sample.wav","00:00:00.00","00:00:03.00","Pavo cristatus_Indian Peafowl",0.942000\n',
            encoding="utf-8",
        )
        class Proc:
            returncode = 0
            stdout = '{"status":"ok"}'
            stderr = ""
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", multi_species_run)

    # Case 1: Imported XC recording with source_metadata != BirdNET Top-1
    bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=False,
    )

    with app.test_client() as client:
        # Case 2: Uploaded recording without source_metadata
        up = client.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(_make_wav_bytes(1200.0, 1.0)), "no_source_meta.wav"),
                "title": "Manual Clip No Source Meta",
                "location": "Field Plot B",
                "recorded_date": "2026-12-19",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201

        recs = client.get("/api/recordings?sort=date_desc").get_json()["recordings"]
        xc_rec = next(r for r in recs if r["recording_code"] == "XC-7771")
        manual_rec = next(r for r in recs if r["title"] == "Manual Clip No Source Meta")
        demo_rec = next(r for r in recs if r["is_demo"] == 1)

        # Verify API exposes source attribution separately from BirdNET prediction
        assert xc_rec["source_common_name"] == "Indian Spot-billed Duck"
        assert xc_rec["source_scientific_name"] == "Anas poecilorhyncha"
        assert xc_rec["source_recording_id"] == "7771"
        assert xc_rec["predicted_species_name"] == "Indian Peafowl"
        assert xc_rec["is_demo_prediction"] == 0

        assert manual_rec["source_common_name"] is None
        assert manual_rec["source_scientific_name"] is None
        assert manual_rec["predicted_species_name"] == "Indian Peafowl"
        assert manual_rec["is_demo_prediction"] == 0

        assert demo_rec["source_common_name"] is None
        assert demo_rec["is_demo"] == 1

        # Verify SSR dashboard HTML renders explicit headers, source attribution, "Not provided", and "Illustrative Demo"
        dash_html = client.get("/dashboard").data.decode("utf-8")
        assert "Source Attribution (Xeno-canto)" in dash_html
        assert "BirdNET Top-1 Prediction" in dash_html
        assert "Indian Spot-billed Duck" in dash_html
        assert "Indian Peafowl" in dash_html
        assert "Not provided" in dash_html
        assert "Illustrative Demo" in dash_html


def test_standardized_csv_exports_and_scoped_dashboard_api(tmp_path: Path, monkeypatch):
    import csv as _csv
    from services import bulk_import_service as bis
    from services import classification_service as cs

    audio_dir = tmp_path / "xc" / "audio"
    sp_dir = audio_dir / "Tadorna_ferruginea"
    sp_dir.mkdir(parents=True)
    (sp_dir / "XC8881-shelduck.wav").write_bytes(_make_wav_bytes(1400.0, 1.0))

    csv_path = audio_dir / "metadata.csv"
    csv_path.write_text(
        "id,gen,sp,ssp,grp,en,rec,cnt,loc,lat,lon,alt,type,method,url,file,file-name,lic,q,length,time,date,smp,remarks\n"
        "8881,Tadorna,ferruginea,,birds,Ruddy Shelduck,Alice Rec,India,Pong Dam,32.0,76.0,420,call,field,https://xeno-canto.org/8881,https://xeno-canto.org/8881/download,XC8881-shelduck.wav,https://creativecommons.org/licenses/by-nc-sa/4.0/,A,0:05,07:30,2026-12-17,44100,Wetland call\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "std_export_dash.db"
    schema_path = Path("database/schema.sql")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "BIRDNET_OUTPUT_FOLDER": tmp_path / "uploads" / "birdnet_outputs",
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )

    def bn_run(cmd, **_kwargs):
        csv_idx = cmd.index("--csv-out") + 1
        out_p = Path(cmd[csv_idx])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            'input,start_time,end_time,species_name,confidence\n'
            '"sample.wav","00:00:00.00","00:00:03.00","Pavo cristatus_Indian Peafowl",0.910000\n',
            encoding="utf-8",
        )
        class Proc:
            returncode = 0
            stdout = '{"status":"ok"}'
            stderr = ""
        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", bn_run)

    bis.run_bulk_import(
        db_path=db_path,
        schema_path=schema_path,
        upload_dir=tmp_path / "uploads",
        birdnet_output_dir=tmp_path / "uploads" / "birdnet_outputs",
        audio_dir=audio_dir,
        metadata_csv=csv_path,
        backup_dir=tmp_path / "backups",
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=False,
    )

    with app.test_client() as client:
        # Also upload a recording WITHOUT source_metadata
        up = client.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(_make_wav_bytes(1100.0, 1.0)), "manual_clip.wav"),
                "title": "Manual Wetland Clip",
                "location": "Site M",
                "recorded_date": "2026-12-18",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        manual_rec = up.get_json()["recording"]

        # Approve both uploaded clips (so all 3 origins appear in validated.csv & reviews.csv alongside demo)
        recs = client.get("/api/recordings").get_json()["recordings"]
        xc_rec = next(r for r in recs if r["recording_code"] == "XC-8881")
        for rid in (xc_rec["id"], manual_rec["id"]):
            assert client.post(
                f"/api/recordings/{rid}/validate",
                json={"action": "approve", "reviewer_name": "Dr. Audit"},
            ).status_code == 200

        expected_std_cols = [
            "record_origin",
            "source_provider",
            "source_recording_id",
            "source_common_name",
            "source_scientific_name",
            "source_recordist",
            "licence_url",
        ]

        # Inspect all 4 standardized CSV endpoints
        for ep in (
            "/api/export/dataset.csv",
            "/api/export/validated.csv",
            "/api/export/metadata.csv",
            "/api/export/reviews.csv",
        ):
            resp = client.get(ep)
            assert resp.status_code == 200
            reader = _csv.DictReader(io.StringIO(resp.data.decode("utf-8")))
            hdr = reader.fieldnames or []
            for col in expected_std_cols:
                assert col in hdr, f"{ep} missing column {col}"
            rows = list(reader)
            xc_row = next(r for r in rows if r["recording_code"] == "XC-8881")
            manual_row = next(r for r in rows if r["recording_code"] == manual_rec["recording_code"])
            demo_row = next(r for r in rows if r["recording_code"].startswith("WS-DEMO-"))

            assert xc_row["record_origin"] == "uploaded"
            assert xc_row["source_provider"] == "xeno-canto"
            assert xc_row["source_recording_id"] == "8881"
            assert xc_row["source_common_name"] == "Ruddy Shelduck"
            assert xc_row["source_scientific_name"] == "Tadorna ferruginea"
            assert xc_row["source_recordist"] == "Alice Rec"
            assert xc_row["licence_url"] == "https://creativecommons.org/licenses/by-nc-sa/4.0/"

            # LEFT JOIN preserves uploads without source_metadata and keeps demo separated
            assert manual_row["record_origin"] == "uploaded"
            assert manual_row["source_common_name"] == ""
            assert demo_row["record_origin"] == "demo"
            assert demo_row["source_common_name"] == ""

        # Verify /api/dashboard exposes archive_totals, uploaded_metrics, demo_metrics cleanly
        dash = client.get("/api/dashboard").get_json()
        assert dash["archive_totals"]["total_recordings"] == 10
        assert dash["archive_totals"]["uploaded_recordings"] == 2
        assert dash["archive_totals"]["demo_recordings"] == 8
        assert dash["uploaded_metrics"]["total_recordings"] == 2
        assert dash["uploaded_metrics"]["unique_species"] == 1
        assert dash["uploaded_metrics"]["confidence_total_predictions"] == 2
        assert dash["confidence_total_predictions"] == 2
        assert dash["demo_metrics"]["total_recordings"] == 8
        assert dash["demo_metrics"]["confidence_distribution"] == []

        dash_up = client.get("/api/dashboard?scope=uploaded").get_json()
        assert dash_up["scope"] == "uploaded"
        assert dash_up["total_recordings"] == 2
        assert dash_up["unique_species"] == 1
        assert dash_up["confidence_total_predictions"] == 2

        dash_dm = client.get("/api/dashboard?scope=demo").get_json()
        assert dash_dm["scope"] == "demo"
        assert dash_dm["total_recordings"] == 8
        assert dash_dm["confidence_distribution"] == []


def test_prototype_enhancements_offline_exports_filters_and_studio(tmp_path: Path):
    import json as _json

    db_path = tmp_path / "proto_enhancements.db"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "CLASSIFIER_BACKEND": "demo",
        }
    )

    with app.test_client() as client:
        # 1. Offline favicon served with 200 SVG
        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert "svg" in fav.content_type

        # 2. Upload real clip with lat/lon coordinates so GeoJSON + Raven + origin filters work
        up = client.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(_make_wav_bytes(1650.0, 1.2)), "live_field.wav"),
                "title": "Live Geo Field Clip",
                "location": "Keoladeo Wetland Station",
                "recorded_date": "2026-12-20",
                "latitude": "27.1593",
                "longitude": "77.5226",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        rec_id = up.get_json()["recording"]["id"]

        # 3. Origin filter in API and Recordings HTML
        all_recs = client.get("/api/recordings").get_json()["recordings"]
        up_recs = client.get("/api/recordings?origin=uploaded").get_json()["recordings"]
        dm_recs = client.get("/api/recordings?origin=demo").get_json()["recordings"]
        assert len(up_recs) == 1 and all(r["is_demo"] == 0 for r in up_recs)
        assert len(dm_recs) == 8 and all(r["is_demo"] == 1 for r in dm_recs)
        assert len(all_recs) == 9

        rec_html = client.get("/recordings?origin=uploaded").data.decode("utf-8")
        assert "mic-record-btn" in rec_html
        assert "Live Geo Field Clip" in rec_html
        assert "WS-DEMO-001" not in rec_html

        # 4. GeoJSON spatial export
        geo_resp = client.get("/api/export/locations.geojson")
        assert geo_resp.status_code == 200
        geojson = _json.loads(geo_resp.data.decode("utf-8"))
        assert geojson["type"] == "FeatureCollection"
        props = [f["properties"] for f in geojson["features"]]
        live_feat = next(f for f in geojson["features"] if f["properties"]["recording_id"] == rec_id)
        assert live_feat["geometry"]["coordinates"] == [77.5226, 27.1593]
        assert live_feat["properties"]["record_origin"] == "uploaded"
        assert all(p["record_origin"] in ("uploaded", "demo") for p in props)

        # 5. Raven Pro selection table export
        raven_resp = client.get(f"/api/recordings/{rec_id}/raven.txt")
        assert raven_resp.status_code == 200
        raven_lines = raven_resp.data.decode("utf-8").splitlines()
        assert raven_lines[0].startswith("Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)")
        assert len(raven_lines) >= 2
        assert "\tuploaded" in raven_lines[1]
        assert client.get("/api/recordings/999999/raven.txt").status_code == 404

        # 6. Analytics geographic summary & benchmark card isolation
        ana = client.get("/api/analytics?scope=uploaded").get_json()
        assert ana["geographic_summary"]["geotagged_recordings"] == 1
        assert ana["geographic_summary"]["regions"][0]["region"] == "Keoladeo Wetland Station"

        # 7. Analysis bandpass/loop controls & Validation triage shortcuts
        ana_html = client.get(f"/analysis/{rec_id}").data.decode("utf-8")
        assert "data-audio-filter" in ana_html
        assert "data-audio-loop" in ana_html
        assert f"/api/recordings/{rec_id}/raven.txt" in ana_html

        val_html = client.get(f"/validation/{rec_id}").data.decode("utf-8")
        assert "val-autoadvance-toggle" in val_html
        assert "Keyboard shortcuts" in val_html



