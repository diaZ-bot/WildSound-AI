
import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CSV_PATH = ROOT / "demo_dataset" / "metadata.csv"
DB_PATH = ROOT / "database" / "wildsound.db"

def digits(value):
    return "".join(c for c in str(value) if c.isdigit())

with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
    demo_rows = list(csv.DictReader(f))

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row

source_rows = conn.execute("""
    SELECT
        sm.source_recording_id,
        sm.recording_id,
        sm.common_name,
        r.recording_code
    FROM source_metadata sm
    JOIN recordings r ON r.id = sm.recording_id
    WHERE sm.source_provider LIKE '%xeno%'
""").fetchall()

db_by_id = {}
for row in source_rows:
    key = digits(row["source_recording_id"])
    if key:
        db_by_id.setdefault(key, []).append(row)

matched = 0
missing = []
without_birdnet = []

for demo in demo_rows:
    xc_id = digits(demo["id"])
    matches = db_by_id.get(xc_id, [])

    if not matches:
        missing.append(xc_id)
        continue

    matched += 1

    recording_ids = [r["recording_id"] for r in matches]
    placeholders = ",".join("?" for _ in recording_ids)

    count = conn.execute(f"""
        SELECT COUNT(*)
        FROM predictions
        WHERE recording_id IN ({placeholders})
          AND model_name = 'BirdNET-Analyzer'
          AND is_demo_prediction = 0
    """, recording_ids).fetchone()[0]

    if count == 0:
        without_birdnet.append(xc_id)

print("\n========== DEMO DATABASE CHECK ==========")
print("Demo metadata rows:", len(demo_rows))
print("Found in database:", matched)
print("Missing from database:", len(missing))
print("Without BirdNET predictions:", len(without_birdnet))

print("\nMissing IDs:", missing)
print("Without BirdNET:", without_birdnet)

conn.close()
