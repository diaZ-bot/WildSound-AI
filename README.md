# WildSound AI — ASIP Problem B11 (Identifying Species by Sound)

A full-stack, light-themed wildlife bioacoustics research prototype built with **Python**, **Flask**, **SQLite**, **Librosa**, **NumPy**, **HTML5/CSS3**, **Vanilla JavaScript**, and **Chart.js**.

## Key Capabilities

- **Dashboard**: SQLite-backed overview of total, validated, and pending recordings, unique species counts, validation progress, species distribution, and recording activity (clearly labelled as demonstration statistics).
- **Recording Library & Audio Upload**: Drag-and-drop or file-browser upload for `WAV`, `MP3`, `FLAC`, `OGG`, and `M4A` files (up to 50 MB) with format/size validation, progress feedback, location/date/habitat/device metadata, search, species/status filtering, date sorting, and delete confirmation.
- **Audio Analysis**: Interactive playback with play/pause and seekable timeline synced to real **Librosa/NumPy** waveform envelopes, STFT spectrograms (dB), and average frequency spectra.
- **AI-Assisted Classification (BirdNET-Ready Adapter)**: Clean `SpeciesClassifierAdapter` interface in `services/classification_service.py`. Currently runs `DemoAcousticClassifier` with clearly labelled **demonstration predictions** (`is_demo_prediction = 1`), ready for future `BirdNETAdapter` integration.
- **Human-in-the-Loop Validation**: Approve, Correct Species, Mark as Uncertain, Reject, or Send for Expert Review. Preserves original AI predictions in SQLite (`predictions`) while logging every reviewer decision in `reviews`.
- **Dataset Analytics**: Species frequency, validation progress, confidence histogram, and **strictly ground-truth-only** evaluation metrics (Precision, Recall, F1-score, False Positives, False Negatives, Confusion Matrix). Shows an informative empty state when no independent ground-truth labels exist.
- **Export Centre**: One-click CSV exports for Complete Dataset, Validated Labels, Recording Metadata, and Human Review History.

## Project Structure

```text
wildsound_ai/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── database/
│   ├── db.py
│   └── schema.sql
├── services/
│   ├── analytics_service.py
│   ├── audio_service.py
│   ├── classification_service.py
│   └── validation_service.py
├── templates/
│   ├── base.html
│   ├── dashboard.html
│   ├── recordings.html
│   ├── analysis.html
│   ├── validation.html
│   ├── analytics.html
│   ├── export.html
│   └── about.html
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   ├── js/charts.js
│   └── images/
├── tests/
│   └── test_app.py
└── uploads/
```

## Installation & Running (Windows PowerShell)

```powershell
cd wildsound_ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

On first launch, `database/db.py` automatically initializes `database/wildsound.db` and synthesizes 8 demonstration acoustic `.wav` files in `uploads/` with species metadata, illustrative demo predictions, and sample review records.

## Running Automated Tests

```powershell
.venv\Scripts\activate
pytest -v
```
