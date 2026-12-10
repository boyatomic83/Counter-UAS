"""Counter-UAS monitoring backend.

* Ingests per-window detector outputs (from real sensors via POST /api/ingest, or from the
  built-in simulator that replays the scenario streams produced by the pipeline).
* Runs the N-of-M alert engine server-side per sensor, so the operator can retune the
  threshold / rule live from the dashboard.
* Persists detections and alerts in SQLite and pushes everything to the UI over WebSocket.

    uvicorn backend.app:app --port 8000          # then open http://localhost:8000
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cuas.alerts import AlertEngine

from .db import Store

ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path(os.environ.get("CUAS_REPORTS", ROOT / "reports"))
FRONTEND = ROOT / "frontend"
DB_PATH = Path(os.environ.get("CUAS_DB", ROOT / "var" / "cuas.sqlite"))
AUTOSTART = os.environ.get("CUAS_SIM_AUTOSTART", "1") == "1"
# Alert correlation: a re-trigger on the same sensor within this many seconds of an alert
# clearing re-opens that alert instead of paging the operator again.
REOPEN_S = float(os.environ.get("CUAS_REOPEN_S", "15"))


def _load_metrics() -> dict | None:
    p = REPORTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def _default_rule():
    m = _load_metrics()
    if m and "operating_point" in m:
        op = m["operating_point"]
        return float(op["threshold"]), int(op["n"]), int(op["m"])
    return 0.6, 3, 5


# --------------------------------------------------------------------------- #
# Hub: alerting + fan-out
# --------------------------------------------------------------------------- #
class Hub:
    def __init__(self, store: Store):
        self.store = store
        thr, n, m = _default_rule()
        self.config = dict(threshold=thr, n=n, m=m)
        self.engines: dict[str, AlertEngine] = {}
        self.open_alerts: dict[str, dict] = {}
        self.last_closed: dict[str, dict] = {}       # sensor -> most recently cleared alert
        self.sensors: dict[str, dict] = {}
        self.recent: dict[str, deque] = {}           # last windows per sensor (incl. spectrogram)
        self.clients: set[WebSocket] = set()
        self.windows_processed = 0

    def engine(self, sensor: str) -> AlertEngine:
        if sensor not in self.engines:
            self.engines[sensor] = AlertEngine(self.config["threshold"], self.config["n"], self.config["m"])
        return self.engines[sensor]

    def set_rule(self, threshold=None, n=None, m=None):
        if threshold is not None:
            self.config["threshold"] = float(threshold)
        if n is not None:
            self.config["n"] = int(n)
        if m is not None:
            self.config["m"] = int(m)
        if self.config["n"] > self.config["m"]:
            self.config["n"] = self.config["m"]
        for e in self.engines.values():
            e.threshold, e.n, e.m = self.config["threshold"], self.config["n"], self.config["m"]

    async def broadcast(self, msg: dict):
        if not self.clients:
            return
        data = json.dumps(msg, separators=(",", ":"))
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def process(self, w: dict):
        """w: sensor_id, p_drone, [p_mambo, anomaly, level_db, stream_t, snr_truth, background, spec, ...]"""
        sensor = w["sensor_id"]
        ts = w.get("ts") or time.time()
        p = float(w["p_drone"])
        pm = w.get("p_mambo")
        dtype = None if pm is None else ("mambo" if pm >= 0.5 else "bebop")
        tconf = None if pm is None else max(pm, 1 - pm)
        eng = self.engine(sensor)
        r = eng.update(ts, p)
        state = r["state"]
        rec = dict(ts=ts, sensor_id=sensor, stream_t=w.get("stream_t"), p_drone=p, p_mambo=pm,
                   anomaly=w.get("anomaly"), level_db=w.get("level_db"), state=state,
                   snr_truth=w.get("snr_truth"), background=w.get("background"), source=w.get("source", "ingest"))
        rec["id"] = self.store.add_detection(rec)
        self.windows_processed += 1
        if self.windows_processed % 5000 == 0:
            self.store.prune()

        alert_msg = None
        prev = self.last_closed.get(sensor)
        if r["event"] == "alert_start" and prev and ts - prev["end_ts"] <= REOPEN_S:
            # correlate with the alert that just cleared: same incident, no new page
            a = prev
            del self.last_closed[sensor]
            a.update(windows=a["windows"] + 1, sum_p=a["sum_p"] + p)
            upd = dict(status="active", end_ts=ts, windows=a["windows"], mean_conf=a["sum_p"] / a["windows"])
            if p > a["peak_conf"]:
                a["peak_conf"] = p
                upd.update(peak_conf=p, drone_type=dtype, type_conf=tconf)
            if w.get("snr_truth") is not None and a.get("truth") != "drone":
                a["truth"] = "drone"
                upd["truth"] = "drone"
            self.store.update_alert(a["id"], **upd)
            self.open_alerts[sensor] = a
            alert_msg = dict(type="alert_update", alert=self.store.alert(a["id"]))
        elif r["event"] == "alert_start":
            a = dict(sensor_id=sensor, start_ts=ts, peak_conf=p, drone_type=dtype, type_conf=tconf,
                     peak_anomaly=w.get("anomaly"), background=w.get("background"),
                     truth="drone" if w.get("snr_truth") is not None else ("clutter" if "snr_truth" in w else None),
                     threshold=self.config["threshold"], rule=f"{self.config['n']}-of-{self.config['m']}",
                     source=rec["source"])
            a["id"] = self.store.open_alert(a)
            a.update(sum_p=p, windows=1)
            self.open_alerts[sensor] = a
            alert_msg = dict(type="alert_start", alert=self.store.alert(a["id"]))
        elif sensor in self.open_alerts:
            a = self.open_alerts[sensor]
            a["windows"] += 1
            a["sum_p"] += p
            upd = dict(end_ts=ts, windows=a["windows"], mean_conf=a["sum_p"] / a["windows"])
            if p > a["peak_conf"]:
                a["peak_conf"] = p
                upd.update(peak_conf=p, drone_type=dtype, type_conf=tconf)
            if w.get("anomaly") is not None and (a.get("peak_anomaly") or 0) < w["anomaly"]:
                a["peak_anomaly"] = w["anomaly"]
                upd["peak_anomaly"] = w["anomaly"]
            if w.get("snr_truth") is not None and a.get("truth") != "drone":
                a["truth"] = "drone"
                upd["truth"] = "drone"
            if r["event"] == "alert_end":
                upd["status"] = "cleared"
                a["end_ts"] = ts
                self.last_closed[sensor] = a
                del self.open_alerts[sensor]
            self.store.update_alert(a["id"], **upd)
            if r["event"] == "alert_end" or self.windows_processed % 2 == 0:
                alert_msg = dict(type="alert_update", alert=self.store.alert(a["id"]))

        s = self.sensors.setdefault(sensor, dict(sensor_id=sensor))
        s.update(last_ts=ts, state=state, p_drone=p, drone_type=dtype, type_conf=tconf,
                 anomaly=w.get("anomaly"), level_db=w.get("level_db"), background=w.get("background"),
                 scenario=w.get("scenario", s.get("scenario")), title=w.get("title", s.get("title")),
                 snr_truth=w.get("snr_truth"))
        msg = dict(type="window", sensor_id=sensor, ts=ts, stream_t=w.get("stream_t"), p_drone=p, p_mambo=pm,
                   title=s.get("title"), scenario=s.get("scenario"),
                   drone_type=dtype, anomaly=w.get("anomaly"), level_db=w.get("level_db"), state=state,
                   hits=r["hits"], snr_truth=w.get("snr_truth"), background=w.get("background"),
                   spec=w.get("spec"))
        self.recent.setdefault(sensor, deque(maxlen=600)).append(msg)
        await self.broadcast(msg)
        if alert_msg:
            await self.broadcast(alert_msg)


# --------------------------------------------------------------------------- #
# Simulator: replays the pipeline's scenario streams as live sensors
# --------------------------------------------------------------------------- #
class Simulator:
    def __init__(self, hub: Hub):
        self.hub = hub
        self.task: asyncio.Task | None = None
        self.speed = 1.0
        self.replays = self._load()
        self.position = 0
        self.t0 = None              # virtual clock: advances one hop per window, at any speed

    def _load(self):
        out = []
        for p in sorted((REPORTS / "replays").glob("*.json")):
            r = json.loads(p.read_text())
            raw = base64.b64decode(r["spec"]["b64"])
            n, sub, mels = r["spec"]["shape"]
            r["_spec"] = [list(raw[i * sub * mels:(i + 1) * sub * mels]) for i in range(n)]
            r["_bg"] = [(b["t"], b["category"]) for b in r.get("background", [])]
            out.append(r)
        return out

    @property
    def running(self):
        return self.task is not None and not self.task.done()

    def info(self):
        return dict(running=self.running, speed=self.speed, position=self.position,
                    sim_time=(self.t0 + self.position * 0.5) if self.t0 else None,
                    scenarios=[dict(key=r["key"], title=r["title"], sensor=r["sensor"], duration=r["duration"],
                                    passes=r["passes"]) for r in self.replays])

    def start(self, speed: float | None = None):
        if speed:
            self.speed = max(0.25, min(float(speed), 20.0))
        if not self.running and self.replays:
            self.task = asyncio.create_task(self._run())

    def stop(self):
        if self.running:
            self.task.cancel()
        self.task = None

    @staticmethod
    def _bg_at(bg, t):
        cur = None
        for (bt, c) in bg:
            if bt <= t:
                cur = c
            else:
                break
        return cur

    async def _run(self):
        n = min(len(r["windows"]["t"]) for r in self.replays)
        hop = self.replays[0].get("hop_s", 0.5)
        if self.t0 is None:
            self.t0 = time.time()
        try:
            while True:
                i = self.position % n
                ts = self.t0 + self.position * hop
                for r in self.replays:
                    W = r["windows"]
                    t = W["t"][i]
                    await self.hub.process(dict(
                        sensor_id=r["sensor"], scenario=r["key"], title=r["title"], stream_t=t, ts=ts,
                        p_drone=W["p"][i], p_mambo=W["p_mambo"][i], anomaly=W["anomaly"][i],
                        level_db=W["level_db"][i], snr_truth=W["snr_truth"][i],
                        background=self._bg_at(r["_bg"], t), spec=r["_spec"][i], source="sim"))
                self.position += 1
                await asyncio.sleep(hop / self.speed)
        except asyncio.CancelledError:
            pass


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
store = Store(DB_PATH)
hub = Hub(store)
sim = Simulator(hub)


@asynccontextmanager
async def lifespan(_app):
    if AUTOSTART:
        sim.start()
    yield
    sim.stop()


app = FastAPI(title="Counter-UAS Acoustic Monitor", version="0.1.0", lifespan=lifespan)


class RuleIn(BaseModel):
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    n: int | None = Field(None, ge=1, le=20)
    m: int | None = Field(None, ge=1, le=20)


class WindowIn(BaseModel):
    sensor_id: str
    p_drone: float = Field(ge=0.0, le=1.0)
    p_mambo: float | None = Field(None, ge=0.0, le=1.0)
    anomaly: float | None = None
    level_db: float | None = None
    stream_t: float | None = None
    ts: float | None = None
    spec: list[int] | None = None


class IngestIn(BaseModel):
    windows: list[WindowIn]


class AckIn(BaseModel):
    operator: str = "operator"
    note: str | None = None


class SimIn(BaseModel):
    speed: float | None = None


@app.get("/api/health")
def health():
    return dict(ok=True, sim=sim.running, windows=hub.windows_processed, clients=len(hub.clients))


@app.get("/api/config")
def get_config():
    return dict(rule=hub.config, sim=sim.info(), has_metrics=(REPORTS / "metrics.json").exists())


@app.put("/api/config")
async def put_config(rule: RuleIn):
    hub.set_rule(rule.threshold, rule.n, rule.m)
    await hub.broadcast(dict(type="config", rule=hub.config))
    return hub.config


@app.get("/api/sensors")
def sensors():
    return list(hub.sensors.values())


@app.get("/api/recent")
def recent(sensor: str | None = None, limit: int = 240):
    out = {}
    for s, dq in hub.recent.items():
        if sensor and s != sensor:
            continue
        out[s] = list(dq)[-limit:]
    return out


@app.get("/api/detections")
def detections(sensor: str | None = None, limit: int = 500, since_id: int = 0):
    q = "SELECT * FROM detections WHERE id > ?"
    args: list = [since_id]
    if sensor:
        q += " AND sensor_id = ?"
        args.append(sensor)
    q += " ORDER BY id DESC LIMIT ?"
    args.append(min(limit, 5000))
    return store.query(q, args)[::-1]


@app.get("/api/alerts")
def alerts(sensor: str | None = None, status: str | None = None, limit: int = 200):
    q, args = "SELECT * FROM alerts WHERE 1=1", []
    if sensor:
        q += " AND sensor_id = ?"
        args.append(sensor)
    if status:
        q += " AND status = ?"
        args.append(status)
    q += " ORDER BY id DESC LIMIT ?"
    args.append(min(limit, 5000))
    return store.query(q, args)


@app.get("/api/alerts.csv")
def alerts_csv():
    rows = store.query("SELECT * FROM alerts ORDER BY id")
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=cuas_alerts.csv"})


@app.post("/api/alerts/{alert_id}/ack")
async def ack(alert_id: int, body: AckIn):
    if not store.ack_alert(alert_id, body.operator, body.note):
        raise HTTPException(404, "alert not found")
    a = store.alert(alert_id)
    await hub.broadcast(dict(type="alert_update", alert=a))
    return a


@app.get("/api/stats")
def stats():
    a = store.query("""SELECT COUNT(*) total, SUM(status='active') active, SUM(acked) acked,
                       SUM(truth='drone') true_alerts, SUM(truth='clutter') false_alerts,
                       AVG(peak_conf) mean_peak FROM alerts""")[0]
    by_sensor = store.query("SELECT sensor_id, COUNT(*) n, SUM(truth='clutter') fa FROM alerts GROUP BY sensor_id")
    span = store.query("SELECT MIN(ts) t0, MAX(ts) t1, COUNT(*) n FROM detections")[0]
    return dict(alerts=a, by_sensor=by_sensor, windows=span["n"],
                span_s=(span["t1"] - span["t0"]) if span["t0"] else 0, rule=hub.config)


@app.get("/api/metrics")
def metrics():
    m = _load_metrics()
    if m is None:
        raise HTTPException(404, "reports/metrics.json not found; run `python -m cuas.pipeline` first")
    return JSONResponse(m)


@app.post("/api/ingest")
async def ingest(body: IngestIn):
    for w in body.windows:
        d = w.model_dump()
        d["source"] = "ingest"
        await hub.process(d)
    return dict(accepted=len(body.windows))


@app.post("/api/sim/start")
def sim_start(body: SimIn | None = None):
    sim.start(body.speed if body else None)
    return sim.info()


@app.post("/api/sim/stop")
def sim_stop():
    sim.stop()
    return sim.info()


@app.post("/api/sim/speed")
def sim_speed(body: SimIn):
    if body.speed:
        sim.speed = max(0.25, min(float(body.speed), 20.0))
    return sim.info()


@app.post("/api/reset")
async def reset():
    store.reset()
    hub.open_alerts.clear()
    hub.last_closed.clear()
    hub.recent.clear()
    for e in hub.engines.values():
        e.reset()
    await hub.broadcast(dict(type="reset"))
    return dict(ok=True)


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    hub.clients.add(websocket)
    try:
        await websocket.send_text(json.dumps(dict(type="hello", rule=hub.config, sim=sim.info())))
        while True:
            await websocket.receive_text()      # keep-alive; client messages ignored
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(websocket)


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
