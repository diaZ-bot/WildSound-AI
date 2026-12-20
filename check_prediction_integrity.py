
import sqlite3

DB_PATH = "database/wildsound.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("========== RANK-1 INTEGRITY CHECK ==========")

# Check for multiple rank-1 predictions per recording
cursor.execute("""
    SELECT recording_id, COUNT(*)
    FROM predictions
    WHERE is_demo_prediction = 0
      AND rank = 1
    GROUP BY recording_id
    HAVING COUNT(*) > 1
""")

duplicates = cursor.fetchall()

if duplicates:
    print("\nMultiple rank-1 predictions found:")
    for row in duplicates:
        print(row)
else:
    print("\nNo duplicate rank-1 predictions found.")

# Check for duplicate ranks per recording
cursor.execute("""
    SELECT recording_id, rank, COUNT(*)
    FROM predictions
    WHERE is_demo_prediction = 0
    GROUP BY recording_id, rank
    HAVING COUNT(*) > 1
""")

rank_duplicates = cursor.fetchall()

if rank_duplicates:
    print("\nDuplicate prediction ranks found:")
    for row in rank_duplicates:
        print(row)
else:
    print("\nNo duplicate prediction ranks found.")

conn.close()

print("\n========== CHECK COMPLETED ==========")
