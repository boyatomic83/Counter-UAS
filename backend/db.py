"""SQLite persistence for detections and alerts."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    sensor_id TEXT NOT NULL,
    stream_t REAL,
    p_drone REAL NOT NULL,
    p_mambo REAL,
    anomaly REAL,
    level_db REAL,
    state TEXT NOT NULL,
    snr_truth REAL,
    background TEXT,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_sensor_ts ON detections(sensor_id, ts);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sensor_id TEXT NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL,
    peak_conf REAL NOT NULL,
    mean_conf REAL,
    windows INTEGER,
    drone_type TEXT,
    type_conf REAL,
    peak_anomaly REAL,
    status TEXT NOT NULL DEFAULT 'active',     -- active | cleared
    acked INTEGER NOT NULL DEFAULT 0,
    ack_by TEXT,
    ack_ts REAL,
    note TEXT,
    truth TEXT,                                 -- sim only: drone | clutter
    background TEXT,
    threshold REAL,
    rule TEXT,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_alert_start ON alerts(start_ts);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ write
    def add_detection(self, d: dict) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO detections (ts, sensor_id, stream_t, p_drone, p_mambo, anomaly, level_db, state,"
                " snr_truth, background, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (d["ts"], d["sensor_id"], d.get("stream_t"), d["p_drone"], d.get("p_mambo"), d.get("anomaly"),
                 d.get("level_db"), d["state"], d.get("snr_truth"), d.get("background"), d.get("source")))
            self.conn.commit()
            return cur.lastrowid

    def open_alert(self, a: dict) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO alerts (sensor_id, start_ts, end_ts, peak_conf, mean_conf, windows, drone_type, type_conf,"
                " peak_anomaly, status, truth, background, threshold, rule, source)"
                " VALUES (?,?,?,?,?,?,?,?,?,'active',?,?,?,?,?)",
                (a["sensor_id"], a["start_ts"], a["start_ts"], a["peak_conf"], a["peak_conf"], 1, a.get("drone_type"),
                 a.get("type_conf"), a.get("peak_anomaly"), a.get("truth"), a.get("background"),
                 a.get("threshold"), a.get("rule"), a.get("source")))
            self.conn.commit()
            return cur.lastrowid

    def update_alert(self, alert_id: int, **fields):
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.lock:
            self.conn.execute(f"UPDATE alerts SET {cols} WHERE id=?", (*fields.values(), alert_id))
            self.conn.commit()

    def ack_alert(self, alert_id: int, by: str, note: str | None):
        with self.lock:
            cur = self.conn.execute("UPDATE alerts SET acked=1, ack_by=?, ack_ts=?, note=? WHERE id=?",
                                    (by, time.time(), note, alert_id))
            self.conn.commit()
            return cur.rowcount > 0

    def prune(self, keep: int = 50_000):
        with self.lock:
            self.conn.execute("DELETE FROM detections WHERE id <= (SELECT MAX(id) FROM detections) - ?", (keep,))
            self.conn.commit()

    def reset(self):
        with self.lock:
            self.conn.executescript("DELETE FROM detections; DELETE FROM alerts;")
            self.conn.commit()

    # ------------------------------------------------------------------- read
    def query(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def alert(self, alert_id: int) -> dict | None:
        rows = self.query("SELECT * FROM alerts WHERE id=?", (alert_id,))
        return rows[0] if rows else None
