import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "labguard.db"

def get_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence REAL NOT NULL,
            purple_pct REAL NOT NULL,
            source_type TEXT NOT NULL,
            details TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_detection(status, confidence, purple_pct, source_type="Foto", details=""):
    conn = get_connection()
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO detection_history (timestamp, status, confidence, purple_pct, source_type, details)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (now_str, status, float(confidence), float(purple_pct), source_type, details))
    conn.commit()
    conn.close()

def get_history(limit=50):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM detection_history 
        ORDER BY id DESC 
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows

def get_summary_stats():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM detection_history")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM detection_history WHERE status = 'Menggunakan Jas Lab' OR status = 'Jas Lab Terdeteksi'")
    detected = cursor.fetchone()[0]

    not_detected = total - detected
    compliance_rate = (detected / total * 100.0) if total > 0 else 0.0

    conn.close()
    return {
        "total_scans": total,
        "detected_count": detected,
        "not_detected_count": not_detected,
        "compliance_rate": round(compliance_rate, 1)
    }

def clear_history():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM detection_history")
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at:", DB_PATH)

