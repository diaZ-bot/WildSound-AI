
import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB = ROOT / "database" / "wildsound.db"
CSV = ROOT / "demo_dataset" / "metadata.csv"

with open(CSV, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

target = next(r for r in rows if r["id"] == "149604")

print("========== SOURCE METADATA ==========")
for key in ["id", "en", "gen", "sp", "rec", "file-name", "file"]:
    print(f"{key}: {target.get(key, '')}")

conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

print("\n========== DATABASE SEARCH ==========")

results = conn.execute("""
    SELECT
        r.id,
        r.recording_code,
        r.original_filename,
        r.filename,
        sm.source_recording_id,
        sm.common_name
    FROM recordings r
    LEFT JOIN source_metadata sm ON sm.recording_id = r.id
    WHERE r.recording_code LIKE '%149604%'
       OR r.original_filename LIKE '%Prinia%'
       OR r.filename LIKE '%149604%'
       OR sm.source_recording_id LIKE '%149604%'
""").fetchall()

for row in results:
    print(dict(row))

if not results:
    print("No matching recording found.")

conn.close()
