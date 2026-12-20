"""Isolated end-to-end tests for WildSound AI (never touches production DB or files)."""

from __future__ import annotations

import csv
import io
import wave
from pathlib import Path

import numpy as np
import pytest

from app import create_app
from config import Config
from services import bulk_import_service as bis
from services import classification_service as cs


def _make_wav_bytes(freq_hz: float = 2600.0, duration: float = 1.5, sr: int = 22050) -> bytes:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    samples = (0.55 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """Build a strictly isolated Flask app & temp storage directories inside tmp_path."""
    db_path = tmp_path / "isolated_e2e.db"
    upload_dir = tmp_path / "isolated_uploads"
    birdnet_out_dir = tmp_path / "isolated_birdnet_outputs"
    backup_dir = tmp_path / "isolated_backups"
    xc_audio_dir = tmp_path / "isolated_xc_audio"
    xc_meta_csv = tmp_path / "isolated_xc_metadata.csv"

    # Guard: assert none of the isolated paths alias production paths
    assert db_path.resolve() != Path(Config.DATABASE_PATH).resolve()
    assert upload_dir.resolve() != Path(Config.UPLOAD_FOLDER).resolve()
    assert birdnet_out_dir.resolve() != Path(Config.BIRDNET_OUTPUT_FOLDER).resolve()
    assert backup_dir.resolve() != Path(Config.DATABASE_BACKUP_DIR).resolve()
    assert xc_audio_dir.resolve() != Path(Config.XENO_CANTO_AUDIO_DIR).resolve()

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "UPLOAD_FOLDER": upload_dir,
            "BIRDNET_OUTPUT_FOLDER": birdnet_out_dir,
            "DATABASE_BACKUP_DIR": backup_dir,
            "XENO_CANTO_AUDIO_DIR": xc_audio_dir,
            "XENO_CANTO_METADATA_CSV": xc_meta_csv,
            "CLASSIFIER_BACKEND": "birdnet",
        }
    )
    return {
        "app": app,
        "tmp_path": tmp_path,
        "db_path": db_path,
        "upload_dir": upload_dir,
        "birdnet_out_dir": birdnet_out_dir,
        "backup_dir": backup_dir,
        "xc_audio_dir": xc_audio_dir,
    }


def _mock_birdnet_success(monkeypatch, detections_csv: str, captured_cmds: list[list[str]] | None = None):
    def fake_run(cmd, **kwargs):
        if captured_cmds is not None:
            captured_cmds.append(list(cmd))
        csv_idx = cmd.index("--csv-out") + 1
        out_path = Path(cmd[csv_idx])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(detections_csv, encoding="utf-8")

        class Proc:
            returncode = 0
            stdout = '{"status": "ok"}'
            stderr = ""

        return Proc()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)


def test_e2e_isolation_guard_and_all_routes(isolated_env):
    app = isolated_env["app"]
    assert isolated_env["db_path"].exists()
    assert isolated_env["upload_dir"].exists()

    with app.test_client() as client:
        for route in [
            "/",
            "/dashboard",
            "/recordings",
            "/analysis",
            "/validation",
            "/analytics",
            "/analytics?scope=demo",
            "/export",
            "/bulk-import",
            "/about",
        ]:
            resp = client.get(route)
            assert resp.status_code == 200, f"Route {route} failed: {resp.status_code}"


def test_e2e_upload_decoding_analysis_and_mocked_birdnet_boundary(isolated_env, monkeypatch):
    app = isolated_env["app"]
    captured_cmds: list[list[str]] = []
    csv_body = (
        "input,start_time,end_time,species_name,confidence\n"
        '"temp.wav","00:00:00.00","00:00:03.00","Pavo cristatus_Indian Peafowl",0.6400\n'
        '"temp.wav","00:00:03.00","00:00:06.00","Pavo cristatus_Indian Peafowl",0.9350\n'
        '"temp.wav","00:00:00.00","00:00:03.00","Anas poecilorhyncha_Indian Spot-billed Duck",0.4120\n'
    )
    _mock_birdnet_success(monkeypatch, csv_body, captured_cmds)

    with app.test_client() as client:
        wav_bytes = _make_wav_bytes(freq_hz=2600.0, duration=1.5, sr=22050)
        up = client.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(wav_bytes), "e2e_peafowl.wav"),
                "title": "E2E Isolated Upload",
                "location": "Isolated Test Plot",
                "recorded_date": "2026-12-16",
                "habitat": "Forest Edge",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        payload = up.get_json()
        rec = payload["recording"]

        # Stored strictly inside temporary isolated directories
        saved_audio = isolated_env["upload_dir"] / rec["filename"]
        assert saved_audio.is_file()
        assert len(captured_cmds) == 1
        csv_out_arg = Path(captured_cmds[0][captured_cmds[0].index("--csv-out") + 1])
        assert isolated_env["birdnet_out_dir"].resolve() in csv_out_arg.resolve().parents

        # Metadata extraction & audio playback
        assert rec["file_format"] == "wav"
        assert rec["sample_rate"] == 22050
        assert 1.4 <= float(rec["duration_seconds"]) <= 1.6
        assert client.get(f"/uploads/{rec['filename']}").status_code == 200
        assert client.get(f"/uploads/{rec['filename']}", headers={"Range": "bytes=0-255"}).status_code in (200, 206)

        # Predictions ranking, confidence range, best detection window, and is_demo_prediction == 0
        preds = payload["predictions"]
        assert [p["rank"] for p in preds] == [1, 2]
        assert preds[0]["common_name"] == "Indian Peafowl"
        assert preds[0]["confidence"] == 0.935
        assert preds[0]["is_demo_prediction"] == 0
        assert all(0.0 <= float(p["confidence"]) <= 1.0 for p in preds)

        detail = client.get(f"/api/recordings/{rec['id']}").get_json()
        assert detail["predictions"][0]["play_start_sec"] == 3.0
        assert detail["predictions"][0]["play_end_sec"] == 6.0

        # Waveform, spectrogram & spectrum analysis API + page
        an_resp = client.get(f"/api/recordings/{rec['id']}/analysis")
        assert an_resp.status_code == 200
        an = an_resp.get_json()["analysis"]
        assert 2400.0 <= float(an["peak_frequency_hz"]) <= 2800.0
        assert len(an["waveform"]["max"]) > 0
        assert len(an["spectrogram"]["matrix"]) > 0
        assert len(an["spectrum"]["frequencies_hz"]) == len(an["spectrum"]["magnitude_db"]) > 0
        assert client.get(f"/analysis/{rec['id']}").status_code == 200

        # Listing, filtering, and sorting endpoints
        filtered = client.get("/api/recordings?search=E2E&status=pending&sort=confidence_desc").get_json()
        assert filtered["count"] == 1
        assert filtered["recordings"][0]["id"] == rec["id"]
        lib_html = client.get("/recordings?search=E2E").data.decode("utf-8")
        assert 'id="library-pagination"' in lib_html


def test_e2e_validation_actions_analytics_scopes_and_csv_exports(isolated_env, monkeypatch):
    app = isolated_env["app"]
    tmp_path = isolated_env["tmp_path"]
    sp_dir = isolated_env["xc_audio_dir"] / "Tadorna_ferruginea"
    sp_dir.mkdir(parents=True)
    (sp_dir / "XC9901-shelduck.wav").write_bytes(_make_wav_bytes(1700.0, 1.2))
    xc_csv = tmp_path / "isolated_xc_metadata.csv"
    xc_csv.write_text(
        "id,gen,sp,ssp,grp,en,rec,cnt,loc,lat,lon,alt,type,method,url,file,file-name,lic,q,length,time,date,smp,remarks\n"
        "9901,Tadorna,ferruginea,,birds,Ruddy Shelduck,Test Rec,India,Pong,32.0,76.0,400,call,field,https://xeno-canto.org/9901,https://xeno-canto.org/9901/download,XC9901-shelduck.wav,https://creativecommons.org/licenses/by-nc-sa/4.0/,A,0:05,08:00,2026-12-10,44100,Isolated test\n",
        encoding="utf-8",
    )

    csv_body = (
        "input,start_time,end_time,species_name,confidence\n"
        '"x.wav","00:00:00.00","00:00:03.00","Tadorna ferruginea_Ruddy Shelduck",0.8800\n'
        '"x.wav","00:00:00.00","00:00:03.00","Anser indicus_Bar-headed Goose",0.3500\n'
    )
    _mock_birdnet_success(monkeypatch, csv_body)

    bis.run_bulk_import(
        db_path=isolated_env["db_path"],
        schema_path=Path("database/schema.sql"),
        upload_dir=isolated_env["upload_dir"],
        birdnet_output_dir=isolated_env["birdnet_out_dir"],
        audio_dir=isolated_env["xc_audio_dir"],
        metadata_csv=xc_csv,
        backup_dir=isolated_env["backup_dir"],
        allowed_extensions={"wav", "mp3", "flac", "ogg", "m4a"},
        dry_run=False,
    )

    with app.test_client() as client:
        # Upload a second recording WITHOUT source_metadata
        up = client.post(
            "/api/recordings/upload",
            data={
                "audio_file": (io.BytesIO(_make_wav_bytes(1900.0, 1.0)), "no_src.wav"),
                "title": "Manual Clip Without Source",
                "location": "Plot Q",
                "recorded_date": "2026-12-16",
            },
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        manual_rec = up.get_json()["recording"]

        recs = client.get("/api/recordings").get_json()["recordings"]
        xc_rec = next(r for r in recs if r["recording_code"] == "XC-9901")
        demo_recs = [r for r in recs if r["is_demo"] == 1]

        # Source attribution alone MUST NOT trigger evaluation metrics
        pre_eval = client.get("/api/analytics").get_json()
        assert pre_eval["scope"] == "uploaded"
        assert pre_eval["evaluation"]["has_ground_truth"] is False
        assert pre_eval["evaluation"]["sample_count"] == 0

        # Exercise all 5 validation actions across isolated records
        species = client.get("/api/species").get_json()["species"]
        alt_sp = next(s for s in species if s["id"] != xc_rec["predicted_species_id"])

        for act, target_id, corr_id in [
            ("uncertain", xc_rec["id"], None),
            ("expert_review", xc_rec["id"], None),
            ("reject", xc_rec["id"], None),
            ("correct", xc_rec["id"], alt_sp["id"]),
            ("approve", manual_rec["id"], None),
        ]:
            vr = client.post(
                f"/api/recordings/{target_id}/validate",
                json={"action": act, "reviewer_name": "E2E Reviewer", "corrected_species_id": corr_id, "notes": f"test {act}"},
            )
            assert vr.status_code == 200

        # Original BirdNET prediction on corrected xc_rec stays untouched
        xc_after = client.get(f"/api/recordings/{xc_rec['id']}").get_json()
        assert xc_after["validation_status"] == "corrected"
        assert xc_after["validated_species_id"] == alt_sp["id"]
        assert xc_after["predictions"][0]["common_name"] == "Ruddy Shelduck"
        assert xc_after["ground_truth_species_id"] is None

        # Assign ground truth ONLY on manual_rec; demo ground truth must be ignored
        client.post(
            f"/api/recordings/{demo_recs[0]['id']}/ground-truth",
            json={"ground_truth_species_id": demo_recs[0]["predicted_species_id"]},
        )
        assert client.get("/api/analytics").get_json()["evaluation"]["has_ground_truth"] is False

        client.post(
            f"/api/recordings/{manual_rec['id']}/ground-truth",
            json={"ground_truth_species_id": manual_rec["predicted_species_id"]},
        )
        an_up = client.get("/api/analytics").get_json()
        assert an_up["total_recordings"] == 2
        assert an_up["confidence_total_predictions"] == 2
        assert an_up["evaluation"]["has_ground_truth"] is True
        assert an_up["evaluation"]["sample_count"] == 1
        assert an_up["evaluation"]["macro"]["precision"] == 1.0

        an_dm = client.get("/api/analytics?scope=demo").get_json()
        assert an_dm["total_recordings"] == 8
        assert an_dm["confidence_distribution"] == []
        assert an_dm["evaluation"]["excluded_demo_scope"] is True

        # Dashboard API uploaded vs demo vs archive
        dash = client.get("/api/dashboard").get_json()
        assert dash["archive_totals"]["total_recordings"] == 10
        assert dash["uploaded_metrics"]["total_recordings"] == 2
        assert dash["uploaded_metrics"]["confidence_total_predictions"] == 2
        assert dash["demo_metrics"]["total_recordings"] == 8
        assert dash["demo_metrics"]["confidence_distribution"] == []

        # Verify all 4 CSV exports preserve origin & LEFT JOIN source attribution cleanly
        for ep in ("/api/export/dataset.csv", "/api/export/validated.csv", "/api/export/metadata.csv", "/api/export/reviews.csv"):
            resp = client.get(ep)
            assert resp.status_code == 200
            rows = list(csv.DictReader(io.StringIO(resp.data.decode("utf-8"))))
            r_xc = next(r for r in rows if r["recording_code"] == "XC-9901")
            r_mn = next(r for r in rows if r["recording_code"] == manual_rec["recording_code"])
            r_dm = next(r for r in rows if r["recording_code"].startswith("WS-DEMO-"))
            assert r_xc["record_origin"] == "uploaded" and r_xc["source_common_name"] == "Ruddy Shelduck"
            assert r_mn["record_origin"] == "uploaded" and r_mn["source_common_name"] == ""
            assert r_dm["record_origin"] == "demo" and r_dm["source_common_name"] == ""


def test_e2e_invalid_audio_and_birdnet_failure_isolation(isolated_env, monkeypatch):
    app = isolated_env["app"]
    before_files = set(isolated_env["upload_dir"].iterdir())

    with app.test_client() as client:
        # 1. Unsupported extension
        bad_ext = client.post(
            "/api/recordings/upload",
            data={"audio_file": (io.BytesIO(b"text"), "notes.txt"), "location": "X", "recorded_date": "2026-12-16"},
            content_type="multipart/form-data",
        )
        assert bad_ext.status_code == 400

        # 2. Corrupt/unreadable WAV bytes
        bad_wav = client.post(
            "/api/recordings/upload",
            data={"audio_file": (io.BytesIO(b"RIFFbadbytes"), "corrupt.wav"), "location": "X", "recorded_date": "2026-12-16"},
            content_type="multipart/form-data",
        )
        assert bad_wav.status_code in (400, 422)

        # 3. BirdNET worker non-zero failure rolls back cleanly
        def fail_run(cmd, **kwargs):
            class Proc:
                returncode = 1
                stdout = ""
                stderr = '{"error": "Simulated worker failure"}'

            return Proc()

        monkeypatch.setattr(cs.subprocess, "run", fail_run)
        bn_fail = client.post(
            "/api/recordings/upload",
            data={"audio_file": (io.BytesIO(_make_wav_bytes()), "valid_but_bn_fails.wav"), "location": "X", "recorded_date": "2026-12-16"},
            content_type="multipart/form-data",
        )
        assert bn_fail.status_code == 422
        assert "Simulated worker failure" in bn_fail.get_json()["error"]

        # Ensure no failed uploads remain on disk or in DB
        assert set(isolated_env["upload_dir"].iterdir()) == before_files
        assert client.get("/api/recordings").get_json()["count"] == 8
