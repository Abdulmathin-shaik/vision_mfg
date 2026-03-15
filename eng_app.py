"""
eng_app.py — Engineering app, port 8001.
Manages models, datasets, training, and registry for the manufacturing vision system.

Run with: uvicorn eng_app:app --port 8001 --reload
"""

import os
import sys
import json
import uuid
import asyncio
import logging
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, Form, UploadFile, File, BackgroundTasks, Request
from fastapi.responses import (
    HTMLResponse, JSONResponse, StreamingResponse, FileResponse
)
from fastapi.staticfiles import StaticFiles

# ── Bootstrap ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from db import (
    get_conn, init_db, next_version, registry_insert,
    activate_version, job_update, db_insert_inspection
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("eng_app")

app = FastAPI(title="Engineering App", version="1.0")

# ── Constants ──────────────────────────────────────────────────────────────────
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

STATIONS = {
    "Feeder":    ["TV", "Cathode", "Turbo"],
    "Upper":     ["Gas Ring", "Electrical Connection", "Dome"],
    "Main Line": ["AC Box"],
}

FRAMEWORKS = ["yolo", "patchcore", "efficientad", "dinov2_fewshot"]

# MLflow process handle (module-level, one instance)
_mlflow_proc = None

# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    init_db()
    logger.info("Engineering app started on port 8001")


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _part_safe(part: str) -> str:
    return part.replace(" ", "_")


def _dataset_dir(station: str, part: str) -> str:
    return os.path.join(BASE_DIR, "datasets", station, _part_safe(part))


def _count_images(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    return sum(1 for f in os.listdir(directory)
               if Path(f).suffix.lower() in SUPPORTED_EXTS)


def _list_images(directory: str) -> list:
    if not os.path.isdir(directory):
        return []
    return sorted(f for f in os.listdir(directory)
                  if Path(f).suffix.lower() in SUPPORTED_EXTS)


def _rel(path: str) -> str:
    """Make path relative to BASE_DIR for storage in DB."""
    try:
        return os.path.relpath(path, BASE_DIR)
    except ValueError:
        return path


# ══════════════════════════════════════════════════════════════════════════════
#  API — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/eng/api/dashboard")
async def api_dashboard():
    # Production app health
    prod_ok = False
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        prod_ok = True
    except Exception:
        pass

    # MLflow status
    mlflow_running = _mlflow_proc is not None and _mlflow_proc.poll() is None

    # Active models
    with get_conn() as conn:
        active = conn.execute(
            "SELECT station, part, framework, version, threshold FROM model_registry WHERE is_active=1"
        ).fetchall()
        total_jobs = conn.execute("SELECT COUNT(*) FROM training_jobs").fetchone()[0]
        running_jobs = conn.execute(
            "SELECT COUNT(*) FROM training_jobs WHERE status='running'"
        ).fetchone()[0]
        failed_jobs = conn.execute(
            "SELECT COUNT(*) FROM training_jobs WHERE status='failed'"
        ).fetchone()[0]

    return {
        "production_app_ok": prod_ok,
        "mlflow_running": mlflow_running,
        "mlflow_url": "http://localhost:5000",
        "active_models": [dict(r) for r in active],
        "job_counts": {
            "total": total_jobs,
            "running": running_jobs,
            "failed": failed_jobs,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
#  API — MLFLOW
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/eng/api/mlflow/start")
async def mlflow_start():
    global _mlflow_proc
    if _mlflow_proc is not None and _mlflow_proc.poll() is None:
        return {"status": "already_running"}
    import subprocess
    mlruns = os.path.join(BASE_DIR, "mlruns")
    _mlflow_proc = subprocess.Popen(
        ["mlflow", "ui", "--port", "5000", "--backend-store-uri", f"file://{mlruns}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return {"status": "started", "pid": _mlflow_proc.pid}


@app.get("/eng/api/mlflow/status")
async def mlflow_status():
    running = _mlflow_proc is not None and _mlflow_proc.poll() is None
    return {"running": running, "url": "http://localhost:5000" if running else None}


# ══════════════════════════════════════════════════════════════════════════════
#  API — MODELS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/eng/api/models")
async def api_models():
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM model_registry WHERE is_active=1 ORDER BY station, part"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/eng/api/models/{station}/{part}/versions")
async def api_model_versions(station: str, part: str):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM model_registry WHERE station=? AND part=? ORDER BY version DESC",
            (station, part)
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/eng/api/models/{station}/{part}/activate")
async def api_activate_model(station: str, part: str, version_id: int = Form(...)):
    try:
        activate_version(version_id)
        return {"status": "activated", "version_id": version_id}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/eng/api/models/{station}/{part}/manual")
async def api_manual_model(
    station: str, part: str,
    framework: str  = Form(...),
    model_path: str = Form(...),
    threshold: float = Form(0.25),
    notes: str = Form(""),
):
    """Register an existing model file without training."""
    try:
        version = next_version(station, part)
        rid = registry_insert({
            "station": station, "part": part,
            "framework": framework, "version": version,
            "model_path": model_path, "threshold": threshold,
            "notes": notes,
        })
        return {"status": "registered", "registry_id": rid, "version": version}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


# ══════════════════════════════════════════════════════════════════════════════
#  API — DATASETS
# ══════════════════════════════════════════════════════════════════════════════

SPLITS = ["train/good", "train/bad", "test/good", "test/bad"]


@app.get("/eng/api/datasets/{station}/{part}")
async def api_dataset_info(station: str, part: str):
    base = _dataset_dir(station, part)
    result = {}
    for split in SPLITS:
        d = os.path.join(base, split)
        result[split] = {
            "count": _count_images(d),
            "exists": os.path.isdir(d),
        }
    return result


@app.post("/eng/api/datasets/{station}/{part}/upload")
async def api_upload_image(
    station: str, part: str,
    split: str = Form(...),    # e.g. "train/good"
    file: UploadFile = File(...),
):
    if split not in SPLITS:
        return JSONResponse(status_code=400, content={"error": f"Invalid split '{split}'"})

    dest_dir = os.path.join(_dataset_dir(station, part), split)
    os.makedirs(dest_dir, exist_ok=True)

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        return JSONResponse(status_code=400, content={"error": f"Unsupported file type '{ext}'"})

    # Use original name, de-duplicate with uuid prefix if collision
    dest = os.path.join(dest_dir, file.filename)
    if os.path.exists(dest):
        dest = os.path.join(dest_dir, f"{uuid.uuid4().hex[:6]}_{file.filename}")

    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)

    return {"status": "uploaded", "path": _rel(dest), "filename": os.path.basename(dest)}


@app.get("/eng/api/datasets/images/{path:path}")
async def serve_dataset_image(path: str):
    abs_path = os.path.join(BASE_DIR, path)
    if not os.path.exists(abs_path):
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(abs_path)


@app.delete("/eng/api/datasets/images/{path:path}")
async def delete_dataset_image(path: str):
    abs_path = os.path.join(BASE_DIR, path)
    # Safety: must be inside datasets/
    datasets_dir = os.path.join(BASE_DIR, "datasets")
    if not os.path.abspath(abs_path).startswith(os.path.abspath(datasets_dir)):
        return JSONResponse(status_code=403, content={"error": "forbidden"})
    if not os.path.exists(abs_path):
        return JSONResponse(status_code=404, content={"error": "not found"})
    os.remove(abs_path)
    return {"status": "deleted", "path": path}


# ══════════════════════════════════════════════════════════════════════════════
#  API — TRAINING
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/eng/api/training/readiness")
async def api_training_readiness(station: str, part: str, framework: str):
    base = _dataset_dir(station, part)
    counts = {split: _count_images(os.path.join(base, split)) for split in SPLITS}
    warnings = []

    if counts["train/good"] == 0:
        warnings.append("No train/good images — required for all frameworks.")
    elif counts["train/good"] < 20:
        warnings.append(f"Only {counts['train/good']} train/good images — recommend ≥20.")

    if framework == "yolo":
        if counts["train/bad"] == 0:
            warnings.append("YOLO needs annotated bad images in train/bad/ with .txt labels.")
    elif framework in ("patchcore", "efficientad"):
        if counts["test/bad"] == 0:
            warnings.append("PatchCore/EfficientAD benefits from test/bad images for threshold calibration.")

    return {"counts": counts, "warnings": warnings, "ready": counts["train/good"] > 0}


@app.post("/eng/api/training/start")
async def api_training_start(
    background_tasks: BackgroundTasks,
    station: str    = Form(...),
    part: str       = Form(...),
    framework: str  = Form(...),
    hyperparams: str = Form("{}"),
):
    try:
        hp = json.loads(hyperparams)
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "Invalid hyperparams JSON"})

    if framework in ("patchcore", "efficientad"):
        hp["algorithm"] = framework

    log_dir  = os.path.join(BASE_DIR, "training_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{uuid.uuid4().hex[:8]}.log")

    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO training_jobs (station, part, framework, status, hyperparams, log_path, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (station, part, framework, "queued", json.dumps(hp), log_path, datetime.now().isoformat())
        )
        conn.commit()
        job_id = cur.lastrowid

    background_tasks.add_task(_run_training_job, job_id, station, part, framework, hp, log_path)
    return {"status": "queued", "job_id": job_id}


def _run_training_job(job_id: int, station: str, part: str, framework: str, hp: dict, log_path: str):
    """Runs in a FastAPI background thread."""
    try:
        if framework == "yolo":
            from training.train_yolo import run
        elif framework == "dinov2_fewshot":
            from training.train_dinov2 import run
        elif framework in ("patchcore", "efficientad"):
            from training.train_anomalib import run
        else:
            raise ValueError(f"Unknown framework: {framework}")

        artifact_path, mlflow_run_id, metrics, threshold = run(job_id, station, part, hp, log_path)

        # Auto-register in model_registry
        version = next_version(station, part)
        rid = registry_insert({
            "station": station, "part": part,
            "framework": framework, "version": version,
            "model_path": _rel(artifact_path),
            "threshold": threshold,
            "metrics": metrics,
            "mlflow_run_id": mlflow_run_id,
            "training_job_id": job_id,
        })
        logger.info(f"Job {job_id} done → registry #{rid}  version={version}")

    except Exception as e:
        logger.error(f"Training job {job_id} failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  API — JOBS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/eng/api/jobs")
async def api_jobs():
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM training_jobs ORDER BY created_at DESC LIMIT 100"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/eng/api/jobs/{job_id}")
async def api_job_detail(job_id: int):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        return JSONResponse(status_code=404, content={"error": "not found"})
    return dict(row)


@app.get("/eng/api/jobs/{job_id}/logs")
async def api_job_logs_sse(job_id: int):
    """Server-Sent Events stream of the training log file."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT log_path, status FROM training_jobs WHERE id=?", (job_id,)
        ).fetchone()
    if not row:
        return JSONResponse(status_code=404, content={"error": "not found"})

    log_path = row["log_path"]
    status   = row["status"]

    async def event_stream():
        sent = 0
        while True:
            if os.path.exists(log_path):
                with open(log_path, "r") as f:
                    lines = f.readlines()
                new_lines = lines[sent:]
                for line in new_lines:
                    yield f"data: {line.rstrip()}\n\n"
                sent = len(lines)

            # Check if job is still running
            with get_conn() as conn:
                row = conn.execute(
                    "SELECT status FROM training_jobs WHERE id=?", (job_id,)
                ).fetchone()
            current_status = row["status"] if row else "unknown"

            if current_status not in ("queued", "running"):
                yield f"data: [DONE] Job finished with status: {current_status}\n\n"
                break

            await asyncio.sleep(1)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/eng/api/jobs/{job_id}")
async def api_delete_job(job_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM training_jobs WHERE id=?", (job_id,))
        conn.commit()
    return {"status": "deleted", "job_id": job_id}


# ══════════════════════════════════════════════════════════════════════════════
#  API — MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/eng/api/registry")
async def api_registry(station: str = None, part: str = None, framework: str = None):
    query = "SELECT * FROM model_registry WHERE 1=1"
    params = []
    if station:
        query += " AND station=?"; params.append(station)
    if part:
        query += " AND part=?";    params.append(part)
    if framework:
        query += " AND framework=?"; params.append(framework)
    query += " ORDER BY created_at DESC"
    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


@app.post("/eng/api/registry/{registry_id}/activate")
async def api_registry_activate(registry_id: int):
    try:
        activate_version(registry_id)
        return {"status": "activated", "registry_id": registry_id}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.patch("/eng/api/registry/{registry_id}/notes")
async def api_registry_notes(registry_id: int, notes: str = Form(...)):
    with get_conn() as conn:
        conn.execute("UPDATE model_registry SET notes=? WHERE id=?", (notes, registry_id))
        conn.commit()
    return {"status": "updated"}


# ══════════════════════════════════════════════════════════════════════════════
#  HTML PAGES
# ══════════════════════════════════════════════════════════════════════════════

NAV = """
<nav style="background:#1e293b;padding:12px 24px;display:flex;gap:16px;align-items:center;font-family:sans-serif;">
  <span style="color:#38bdf8;font-weight:700;font-size:1.1em;margin-right:16px;">⚙ Engineering</span>
  <a href="/eng/" style="color:#cbd5e1;text-decoration:none;padding:6px 12px;border-radius:6px;" onmouseover="this.style.background='#334155'" onmouseout="this.style.background='transparent'">Dashboard</a>
  <a href="/eng/models" style="color:#cbd5e1;text-decoration:none;padding:6px 12px;border-radius:6px;" onmouseover="this.style.background='#334155'" onmouseout="this.style.background='transparent'">Models</a>
  <a href="/eng/datasets" style="color:#cbd5e1;text-decoration:none;padding:6px 12px;border-radius:6px;" onmouseover="this.style.background='#334155'" onmouseout="this.style.background='transparent'">Datasets</a>
  <a href="/eng/training" style="color:#cbd5e1;text-decoration:none;padding:6px 12px;border-radius:6px;" onmouseover="this.style.background='#334155'" onmouseout="this.style.background='transparent'">Training</a>
  <a href="/eng/jobs" style="color:#cbd5e1;text-decoration:none;padding:6px 12px;border-radius:6px;" onmouseover="this.style.background='#334155'" onmouseout="this.style.background='transparent'">Jobs</a>
  <a href="/eng/registry" style="color:#cbd5e1;text-decoration:none;padding:6px 12px;border-radius:6px;" onmouseover="this.style.background='#334155'" onmouseout="this.style.background='transparent'">Registry</a>
  <span style="flex:1"></span>
  <a href="http://localhost:8000" target="_blank" style="color:#94a3b8;font-size:0.85em;">Production ↗</a>
</nav>
"""

BASE_STYLE = """
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f172a; color: #e2e8f0; min-height: 100vh; }
  .page { padding: 28px 32px; max-width: 1400px; margin: 0 auto; }
  h1 { font-size: 1.6em; margin-bottom: 20px; color: #f1f5f9; }
  h2 { font-size: 1.15em; margin-bottom: 12px; color: #cbd5e1; }
  .card { background: #1e293b; border-radius: 10px; padding: 20px; margin-bottom: 16px; }
  .badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.78em; font-weight:600; }
  .badge-yolo       { background:#1d4ed8; color:#bfdbfe; }
  .badge-patchcore  { background:#065f46; color:#a7f3d0; }
  .badge-efficientad{ background:#7c3aed; color:#e9d5ff; }
  .badge-dinov2_fewshot { background:#92400e; color:#fde68a; }
  .badge-pass { background:#064e3b; color:#6ee7b7; }
  .badge-fail { background:#7f1d1d; color:#fca5a5; }
  .badge-running { background:#1e3a5f; color:#93c5fd; }
  .badge-done    { background:#064e3b; color:#6ee7b7; }
  .badge-failed  { background:#7f1d1d; color:#fca5a5; }
  .badge-queued  { background:#374151; color:#d1d5db; }
  .btn { padding:8px 18px; border:none; border-radius:7px; cursor:pointer; font-size:0.9em; font-weight:600; }
  .btn-primary { background:#3b82f6; color:#fff; }
  .btn-primary:hover { background:#2563eb; }
  .btn-success { background:#10b981; color:#fff; }
  .btn-success:hover { background:#059669; }
  .btn-danger { background:#ef4444; color:#fff; }
  .btn-danger:hover { background:#dc2626; }
  .btn-ghost { background:#334155; color:#cbd5e1; }
  .btn-ghost:hover { background:#475569; }
  input, select, textarea {
    background:#0f172a; color:#e2e8f0; border:1px solid #334155;
    border-radius:6px; padding:8px 12px; font-size:0.9em; width:100%;
  }
  input:focus, select:focus, textarea:focus { outline:none; border-color:#3b82f6; }
  label { font-size:0.85em; color:#94a3b8; margin-bottom:4px; display:block; }
  table { width:100%; border-collapse:collapse; font-size:0.88em; }
  th { background:#0f172a; color:#94a3b8; padding:10px 12px; text-align:left; }
  td { padding:10px 12px; border-top:1px solid #1e293b; }
  tr:hover td { background:#1e293b44; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .grid-3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; }
  .grid-4 { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
  .stat-box { background:#1e293b; border-radius:10px; padding:18px; text-align:center; }
  .stat-num { font-size:2em; font-weight:700; color:#38bdf8; }
  .stat-lbl { font-size:0.8em; color:#64748b; margin-top:4px; }
  .warn { background:#431407; border:1px solid #7c2d12; border-radius:8px; padding:10px 14px;
          color:#fbd38d; font-size:0.88em; margin:8px 0; }
  .ok   { background:#052e16; border:1px solid #14532d; border-radius:8px; padding:10px 14px;
          color:#86efac; font-size:0.88em; margin:8px 0; }
  #log-box { background:#020617; border:1px solid #1e293b; border-radius:8px; padding:14px;
             font-family:monospace; font-size:0.8em; height:380px; overflow-y:auto;
             white-space:pre-wrap; color:#94a3b8; }
</style>
"""


# ── 1. Dashboard ───────────────────────────────────────────────────────────────

@app.get("/eng/", response_class=HTMLResponse)
async def page_dashboard():
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>Engineering — Dashboard</title>
{BASE_STYLE}</head><body>{NAV}
<div class="page">
  <h1>Dashboard</h1>
  <div class="grid-4" id="stats">
    <div class="stat-box"><div class="stat-num" id="prod-status">…</div><div class="stat-lbl">Production App</div></div>
    <div class="stat-box"><div class="stat-num" id="mlflow-status">…</div><div class="stat-lbl">MLflow</div></div>
    <div class="stat-box"><div class="stat-num" id="active-models">…</div><div class="stat-lbl">Active Models</div></div>
    <div class="stat-box"><div class="stat-num" id="running-jobs">…</div><div class="stat-lbl">Running Jobs</div></div>
  </div>

  <div class="grid-2" style="margin-top:20px;">
    <div class="card">
      <h2>Active Models</h2>
      <table><thead><tr><th>Station</th><th>Part</th><th>Framework</th><th>Version</th><th>Threshold</th></tr></thead>
      <tbody id="active-tbl"></tbody></table>
    </div>
    <div class="card">
      <h2>Quick Actions</h2>
      <div style="display:flex;flex-direction:column;gap:10px;">
        <button class="btn btn-primary" onclick="startMlflow()">▶ Start MLflow UI</button>
        <a id="mlflow-link" href="http://localhost:5000" target="_blank" class="btn btn-ghost" style="text-align:center;display:none">Open MLflow ↗</a>
        <a href="/eng/training" class="btn btn-success" style="text-align:center">+ Start Training</a>
        <a href="/eng/registry" class="btn btn-ghost" style="text-align:center">View Model Registry</a>
      </div>
      <div id="job-summary" style="margin-top:16px;"></div>
    </div>
  </div>
</div>

<script>
async function load() {{
  const d = await fetch('/eng/api/dashboard').then(r=>r.json());
  document.getElementById('prod-status').textContent = d.production_app_ok ? '✓' : '✗';
  document.getElementById('prod-status').style.color = d.production_app_ok ? '#22c55e' : '#ef4444';
  document.getElementById('mlflow-status').textContent = d.mlflow_running ? '✓' : '✗';
  document.getElementById('mlflow-status').style.color = d.mlflow_running ? '#22c55e' : '#ef4444';
  document.getElementById('active-models').textContent = d.active_models.length;
  document.getElementById('running-jobs').textContent = d.job_counts.running;
  if (d.mlflow_running) document.getElementById('mlflow-link').style.display = 'block';

  const tbl = document.getElementById('active-tbl');
  tbl.innerHTML = d.active_models.map(m=>`<tr>
    <td>${{m.station}}</td><td>${{m.part}}</td>
    <td><span class="badge badge-${{m.framework}}">${{m.framework}}</span></td>
    <td>v${{m.version}}</td><td>${{m.threshold}}</td>
  </tr>`).join('') || '<tr><td colspan=5 style="color:#475569">No active models</td></tr>';

  document.getElementById('job-summary').innerHTML = `
    <div style="color:#64748b;font-size:0.85em">
      Jobs: <b style="color:#e2e8f0">${{d.job_counts.total}}</b> total /
            <b style="color:#93c5fd">${{d.job_counts.running}}</b> running /
            <b style="color:#fca5a5">${{d.job_counts.failed}}</b> failed
    </div>`;
}}

async function startMlflow() {{
  const r = await fetch('/eng/api/mlflow/start', {{method:'POST'}}).then(r=>r.json());
  alert(r.status === 'started' ? 'MLflow started on port 5000' : 'MLflow is already running');
  load();
}}

load();
setInterval(load, 10000);
</script>
</body></html>""")


# ── 2. Model Manager ───────────────────────────────────────────────────────────

@app.get("/eng/models", response_class=HTMLResponse)
async def page_models():
    stations_json = json.dumps(STATIONS)
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>Engineering — Models</title>
{BASE_STYLE}</head><body>{NAV}
<div class="page">
  <h1>Model Manager</h1>

  <div class="card" id="active-section">
    <h2>Active Models per Station/Part</h2>
    <table>
      <thead><tr><th>Station</th><th>Part</th><th>Framework</th><th>Version</th>
        <th>Threshold</th><th>MLflow</th><th>Actions</th></tr></thead>
      <tbody id="active-tbl"></tbody>
    </table>
  </div>

  <div class="card" style="margin-top:20px;">
    <h2>Manual Model Override</h2>
    <div class="grid-2">
      <div>
        <label>Station</label>
        <select id="m-station" onchange="updateParts('m-station','m-part')">
          <option value="">— select —</option>
        </select>
      </div>
      <div>
        <label>Part</label>
        <select id="m-part"><option value="">— select station first —</option></select>
      </div>
      <div>
        <label>Framework</label>
        <select id="m-fw">
          <option value="yolo">YOLO</option>
          <option value="patchcore">PatchCore</option>
          <option value="efficientad">EfficientAD</option>
          <option value="dinov2_fewshot">DINOv2 Few-Shot</option>
        </select>
      </div>
      <div>
        <label>Threshold</label>
        <input id="m-thresh" type="number" step="0.01" value="0.25">
      </div>
      <div style="grid-column:1/-1">
        <label>Model Path (relative to project root)</label>
        <input id="m-path" placeholder="e.g. trained_models/Feeder/TV/yolo/abc12345/train/weights/best.pt">
      </div>
      <div style="grid-column:1/-1">
        <label>Notes</label>
        <input id="m-notes" placeholder="Optional notes">
      </div>
    </div>
    <div style="margin-top:12px;">
      <button class="btn btn-primary" onclick="registerManual()">Register Model</button>
    </div>
    <div id="m-msg" style="margin-top:10px;"></div>
  </div>

  <div class="card" id="versions-section" style="display:none;margin-top:20px;">
    <h2 id="versions-title">Version History</h2>
    <table>
      <thead><tr><th>ID</th><th>Version</th><th>Framework</th><th>Threshold</th>
        <th>Metrics</th><th>MLflow</th><th>Created</th><th>Active</th><th>Actions</th></tr></thead>
      <tbody id="versions-tbl"></tbody>
    </table>
  </div>
</div>

<script>
const STATIONS = {stations_json};

function populateStations(sid) {{
  const sel = document.getElementById(sid);
  sel.innerHTML = '<option value="">— select —</option>' +
    Object.keys(STATIONS).map(s=>`<option value="${{s}}">${{s}}</option>`).join('');
}}

function updateParts(stationId, partId) {{
  const s = document.getElementById(stationId).value;
  const p = document.getElementById(partId);
  p.innerHTML = s
    ? STATIONS[s].map(x=>`<option value="${{x}}">${{x}}</option>`).join('')
    : '<option>— select station first —</option>';
}}

async function loadActive() {{
  const rows = await fetch('/eng/api/models').then(r=>r.json());
  const tbl = document.getElementById('active-tbl');
  tbl.innerHTML = rows.map(r=>`<tr>
    <td>${{r.station}}</td><td>${{r.part}}</td>
    <td><span class="badge badge-${{r.framework}}">${{r.framework}}</span></td>
    <td>v${{r.version}}</td><td>${{r.threshold}}</td>
    <td>${{r.mlflow_run_id ? `<a href="http://localhost:5000" target="_blank" style="color:#38bdf8">↗</a>` : '—'}}</td>
    <td><button class="btn btn-ghost" onclick="showVersions('${{r.station}}','${{r.part}}')">History</button></td>
  </tr>`).join('') || '<tr><td colspan=7 style="color:#475569">No active models</td></tr>';
}}

async function showVersions(station, part) {{
  const rows = await fetch(`/eng/api/models/${{encodeURIComponent(station)}}/${{encodeURIComponent(part)}}/versions`).then(r=>r.json());
  const sec = document.getElementById('versions-section');
  sec.style.display = 'block';
  document.getElementById('versions-title').textContent = `Version History — ${{station}} / ${{part}}`;
  document.getElementById('versions-tbl').innerHTML = rows.map(r=>`<tr>
    <td>#${{r.id}}</td><td>v${{r.version}}</td>
    <td><span class="badge badge-${{r.framework}}">${{r.framework}}</span></td>
    <td>${{r.threshold}}</td>
    <td style="font-size:0.8em;color:#64748b">${{r.metrics || '{{}}'}}</td>
    <td>${{r.mlflow_run_id ? `<a href="http://localhost:5000" target="_blank" style="color:#38bdf8">↗</a>` : '—'}}</td>
    <td style="font-size:0.8em;color:#64748b">${{r.created_at?.slice(0,16)}}</td>
    <td>${{r.is_active ? '<span class="badge badge-done">Active</span>' : ''}}</td>
    <td><button class="btn btn-success" onclick="activateModel(${{r.id}},'${{station}}','${{part}}')">Activate</button></td>
  </tr>`).join('');
  sec.scrollIntoView({{behavior:'smooth'}});
}}

async function activateModel(id, station, part) {{
  const fd = new FormData(); fd.append('version_id', id);
  const r = await fetch(`/eng/api/models/${{encodeURIComponent(station)}}/${{encodeURIComponent(part)}}/activate`, {{method:'POST',body:fd}}).then(r=>r.json());
  alert(r.status === 'activated' ? 'Model activated! Production app will use this model.' : r.error);
  loadActive(); showVersions(station, part);
}}

async function registerManual() {{
  const station = document.getElementById('m-station').value;
  const part    = document.getElementById('m-part').value;
  const fw      = document.getElementById('m-fw').value;
  const path    = document.getElementById('m-path').value;
  const thresh  = document.getElementById('m-thresh').value;
  const notes   = document.getElementById('m-notes').value;
  if (!station || !part || !path) {{ alert('Fill station, part, and model path'); return; }}
  const fd = new FormData();
  fd.append('framework', fw); fd.append('model_path', path);
  fd.append('threshold', thresh); fd.append('notes', notes);
  const r = await fetch(`/eng/api/models/${{encodeURIComponent(station)}}/${{encodeURIComponent(part)}}/manual`, {{method:'POST',body:fd}}).then(r=>r.json());
  const msg = document.getElementById('m-msg');
  if (r.registry_id) {{ msg.innerHTML = `<div class="ok">✓ Registered as v${{r.version}} (registry #${{r.registry_id}})</div>`; loadActive(); }}
  else msg.innerHTML = `<div class="warn">Error: ${{r.error}}</div>`;
}}

populateStations('m-station');
loadActive();
</script>
</body></html>""")


# ── 3. Dataset Browser ─────────────────────────────────────────────────────────

@app.get("/eng/datasets", response_class=HTMLResponse)
async def page_datasets():
    stations_json = json.dumps(STATIONS)
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>Engineering — Datasets</title>
{BASE_STYLE}
<style>
.thumb-grid {{ display:flex; flex-wrap:wrap; gap:8px; }}
.thumb-wrap {{ position:relative; }}
.thumb-wrap img {{ width:100px; height:100px; object-fit:cover; border-radius:6px; border:2px solid #1e293b; }}
.thumb-wrap .del-btn {{ position:absolute; top:2px; right:2px; background:#ef444488; color:#fff;
  border:none; border-radius:4px; cursor:pointer; font-size:0.75em; padding:1px 5px; display:none; }}
.thumb-wrap:hover .del-btn {{ display:block; }}
.split-tab {{ padding:6px 16px; border:none; border-radius:6px; cursor:pointer;
  background:#334155; color:#cbd5e1; font-size:0.85em; margin-right:6px; }}
.split-tab.active {{ background:#3b82f6; color:#fff; }}
.drop-zone {{ border:2px dashed #334155; border-radius:10px; padding:30px; text-align:center;
  color:#475569; cursor:pointer; transition:border-color .2s; }}
.drop-zone.over {{ border-color:#3b82f6; color:#93c5fd; }}
</style>
</head><body>{NAV}
<div class="page">
  <h1>Dataset Browser</h1>
  <div class="grid-2" style="margin-bottom:20px;">
    <div>
      <label>Station</label>
      <select id="ds-station" onchange="onStationChange()">
        <option value="">— select —</option>
      </select>
    </div>
    <div>
      <label>Part</label>
      <select id="ds-part" onchange="loadDataset()">
        <option value="">— select station —</option>
      </select>
    </div>
  </div>

  <div id="ds-content" style="display:none;">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
        <div id="split-tabs">
          <button class="split-tab active" onclick="showSplit('train/good',this)">train/good <span id="cnt-train-good" class="badge badge-pass"></span></button>
          <button class="split-tab" onclick="showSplit('train/bad',this)">train/bad <span id="cnt-train-bad" class="badge badge-fail"></span></button>
          <button class="split-tab" onclick="showSplit('test/good',this)">test/good <span id="cnt-test-good" class="badge badge-pass"></span></button>
          <button class="split-tab" onclick="showSplit('test/bad',this)">test/bad <span id="cnt-test-bad" class="badge badge-fail"></span></button>
        </div>
      </div>

      <div class="drop-zone" id="drop-zone"
           ondragover="event.preventDefault();this.classList.add('over')"
           ondragleave="this.classList.remove('over')"
           ondrop="handleDrop(event)"
           onclick="document.getElementById('file-input').click()">
        ↑ Drop images here or click to upload (to <b id="current-split-label">train/good</b>)
      </div>
      <input type="file" id="file-input" style="display:none" multiple accept="image/*" onchange="uploadFiles(this.files)">
      <div id="upload-progress" style="margin-top:8px;font-size:0.85em;color:#64748b;"></div>

      <div class="thumb-grid" id="thumb-grid" style="margin-top:16px;"></div>
    </div>
  </div>
</div>

<script>
const STATIONS = {stations_json};
let currentStation = '', currentPart = '', currentSplit = 'train/good';

(function init() {{
  const sel = document.getElementById('ds-station');
  sel.innerHTML = '<option value="">— select —</option>' +
    Object.keys(STATIONS).map(s=>`<option value="${{s}}">${{s}}</option>`).join('');
}})();

function onStationChange() {{
  const s = document.getElementById('ds-station').value;
  const p = document.getElementById('ds-part');
  p.innerHTML = s ? STATIONS[s].map(x=>`<option value="${{x}}">${{x}}</option>`).join('')
                  : '<option>— select station —</option>';
  if (s) loadDataset();
}}

async function loadDataset() {{
  currentStation = document.getElementById('ds-station').value;
  currentPart    = document.getElementById('ds-part').value;
  if (!currentStation || !currentPart) return;
  document.getElementById('ds-content').style.display = 'block';
  const info = await fetch(`/eng/api/datasets/${{encodeURIComponent(currentStation)}}/${{encodeURIComponent(currentPart)}}`).then(r=>r.json());
  document.getElementById('cnt-train-good').textContent = info['train/good'].count;
  document.getElementById('cnt-train-bad').textContent  = info['train/bad'].count;
  document.getElementById('cnt-test-good').textContent  = info['test/good'].count;
  document.getElementById('cnt-test-bad').textContent   = info['test/bad'].count;
  showSplit(currentSplit, null);
}}

async function showSplit(split, btn) {{
  currentSplit = split;
  document.getElementById('current-split-label').textContent = split;
  document.querySelectorAll('.split-tab').forEach(b=>b.classList.remove('active'));
  if (btn) btn.classList.add('active');

  if (!currentStation || !currentPart) return;
  const prefix = `datasets/${{currentStation}}/${{currentPart.replace(/ /g,'_')}}/${{split}}`;
  const res = await fetch(`/eng/api/datasets/${{encodeURIComponent(currentStation)}}/${{encodeURIComponent(currentPart)}}`).then(r=>r.json());
  const count = res[split]?.count || 0;

  // We need filenames — quick workaround: fetch via a listing endpoint
  // Use the info endpoint and then build paths (we'll rely on a helper listing)
  // For now show placeholders and actual images via thumbnail grid
  await loadThumbs(prefix, split);
}}

async function loadThumbs(prefix, split) {{
  // Build thumbnail list by constructing paths (we list via a dedicated listing call)
  const r = await fetch(`/eng/api/datasets/${{encodeURIComponent(currentStation)}}/${{encodeURIComponent(currentPart)}}`).then(r=>r.json());
  // We'll add a listing endpoint call here
  const listing = await fetch(`/eng/api/datasets/${{encodeURIComponent(currentStation)}}/${{encodeURIComponent(currentPart)}}/list?split=${{encodeURIComponent(split)}}`).then(r=>r.json()).catch(()=>({{files:[]}}));
  const grid = document.getElementById('thumb-grid');
  if (!listing.files || listing.files.length === 0) {{
    grid.innerHTML = '<div style="color:#475569;padding:20px;">No images in this split.</div>';
    return;
  }}
  grid.innerHTML = listing.files.map(f => {{
    const imgPath = `datasets/${{currentStation}}/${{currentPart.replace(/ /g,'_')}}/${{split}}/${{f}}`;
    return `<div class="thumb-wrap">
      <img src="/eng/api/datasets/images/${{imgPath}}" title="${{f}}" loading="lazy">
      <button class="del-btn" onclick="deleteImage('${{imgPath}}')">✕</button>
    </div>`;
  }}).join('');
}}

async function deleteImage(path) {{
  if (!confirm('Delete this image?')) return;
  await fetch(`/eng/api/datasets/images/${{encodeURIComponent(path)}}`, {{method:'DELETE'}});
  loadDataset();
}}

async function handleDrop(e) {{
  e.preventDefault(); e.target.classList.remove('over');
  await uploadFiles(e.dataTransfer.files);
}}

async function uploadFiles(files) {{
  if (!currentStation || !currentPart) {{ alert('Select station and part first'); return; }}
  const prog = document.getElementById('upload-progress');
  let ok=0, fail=0;
  for (const f of files) {{
    const fd = new FormData();
    fd.append('split', currentSplit); fd.append('file', f);
    const r = await fetch(`/eng/api/datasets/${{encodeURIComponent(currentStation)}}/${{encodeURIComponent(currentPart)}}/upload`, {{method:'POST',body:fd}}).then(r=>r.json());
    if (r.status === 'uploaded') ok++; else fail++;
  }}
  prog.textContent = `Uploaded: ${{ok}} / Failed: ${{fail}}`;
  loadDataset();
}}
</script>
</body></html>""")


# Extra listing endpoint needed by the dataset page
@app.get("/eng/api/datasets/{station}/{part}/list")
async def api_dataset_list(station: str, part: str, split: str = "train/good"):
    if split not in SPLITS:
        return JSONResponse(status_code=400, content={"error": "invalid split"})
    d = os.path.join(_dataset_dir(station, part), split)
    return {"files": _list_images(d)}


# ── 4. Training Page ───────────────────────────────────────────────────────────

@app.get("/eng/training", response_class=HTMLResponse)
async def page_training():
    stations_json = json.dumps(STATIONS)
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>Engineering — Training</title>
{BASE_STYLE}</head><body>{NAV}
<div class="page">
  <h1>Training</h1>
  <div class="grid-2">
    <div class="card">
      <h2>Configure Training Job</h2>
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div>
          <label>Station</label>
          <select id="t-station" onchange="updateTrainParts()">
            <option value="">— select —</option>
          </select>
        </div>
        <div>
          <label>Part</label>
          <select id="t-part" onchange="checkReadiness()">
            <option value="">— select station first —</option>
          </select>
        </div>
        <div>
          <label>Framework</label>
          <select id="t-fw" onchange="updateHyperparams();checkReadiness()">
            <option value="yolo">YOLO (object detection)</option>
            <option value="patchcore" selected>PatchCore (anomaly detection)</option>
            <option value="efficientad">EfficientAD (anomaly detection)</option>
            <option value="dinov2_fewshot">DINOv2 Few-Shot (anomaly detection)</option>
          </select>
        </div>
        <div id="hyperparams-section"></div>
        <div id="readiness-div"></div>
        <button class="btn btn-primary" onclick="startTraining()">▶ Start Training</button>
        <div id="train-msg"></div>
      </div>
    </div>

    <div class="card">
      <h2>Recent Jobs</h2>
      <div id="recent-jobs"></div>
      <div style="margin-top:10px;">
        <a href="/eng/jobs" style="color:#38bdf8;font-size:0.85em;">View all jobs →</a>
      </div>
    </div>
  </div>
</div>

<script>
const STATIONS = {stations_json};

(function init() {{
  const sel = document.getElementById('t-station');
  sel.innerHTML = '<option value="">— select —</option>' +
    Object.keys(STATIONS).map(s=>`<option value="${{s}}">${{s}}</option>`).join('');
  updateHyperparams();
  loadRecentJobs();
}})();

function updateTrainParts() {{
  const s = document.getElementById('t-station').value;
  const p = document.getElementById('t-part');
  p.innerHTML = s ? STATIONS[s].map(x=>`<option value="${{x}}">${{x}}</option>`).join('')
                  : '<option>— select station first —</option>';
  checkReadiness();
}}

function updateHyperparams() {{
  const fw = document.getElementById('t-fw').value;
  const sec = document.getElementById('hyperparams-section');
  const defs = {{
    yolo: `
      <div class="grid-2">
        <div><label>Base Model</label><select id="hp-base_model"><option value="yolov8n.pt">YOLOv8 Nano</option><option value="yolov8s.pt">YOLOv8 Small</option><option value="yolov8m.pt">YOLOv8 Medium</option></select></div>
        <div><label>Epochs</label><input id="hp-epochs" type="number" value="50"></div>
        <div><label>Image Size</label><input id="hp-imgsz" type="number" value="640"></div>
        <div><label>Batch Size</label><input id="hp-batch" type="number" value="16"></div>
        <div><label>Learning Rate (lr0)</label><input id="hp-lr0" type="number" step="0.001" value="0.01"></div>
      </div>`,
    patchcore: `
      <div class="grid-2">
        <div><label>Backbone</label><select id="hp-backbone"><option value="wide_resnet50_2">WideResNet50</option><option value="resnet18">ResNet18</option></select></div>
        <div><label>Batch Size</label><input id="hp-batch" type="number" value="32"></div>
      </div>`,
    efficientad: `
      <div class="grid-2">
        <div><label>Model Size</label><select id="hp-model_size"><option value="small">Small</option><option value="medium">Medium</option></select></div>
        <div><label>Batch Size</label><input id="hp-batch" type="number" value="32"></div>
        <div><label>Max Epochs</label><input id="hp-max_epochs" type="number" value="200"></div>
      </div>`,
    dinov2_fewshot: `
      <div class="grid-2">
        <div><label>DINOv2 Variant</label><select id="hp-dinov2_variant"><option value="dinov2_vits14">ViT-S/14 (small)</option><option value="dinov2_vitb14">ViT-B/14 (base)</option><option value="dinov2_vitl14">ViT-L/14 (large)</option></select></div>
      </div>`,
  }};
  sec.innerHTML = `<div><label>Hyperparameters</label><div style="margin-top:8px;">${{defs[fw]||''}}</div></div>`;
}}

async function checkReadiness() {{
  const station = document.getElementById('t-station').value;
  const part    = document.getElementById('t-part').value;
  const fw      = document.getElementById('t-fw').value;
  if (!station || !part) return;
  const r = await fetch(`/eng/api/training/readiness?station=${{encodeURIComponent(station)}}&part=${{encodeURIComponent(part)}}&framework=${{fw}}`).then(r=>r.json());
  const div = document.getElementById('readiness-div');
  const countsHtml = Object.entries(r.counts).map(([k,v])=>`<b>${{k}}</b>: ${{v}}`).join(' &nbsp;|&nbsp; ');
  const warnsHtml  = r.warnings.map(w=>`<div class="warn">⚠ ${{w}}</div>`).join('');
  div.innerHTML = `<div style="color:#64748b;font-size:0.82em;margin-bottom:6px;">Dataset: ${{countsHtml}}</div>${{warnsHtml}}${{r.ready?'<div class="ok">✓ Dataset looks ready</div>':''}}`;
}}

function collectHyperparams() {{
  const fw = document.getElementById('t-fw').value;
  const hp = {{}};
  document.querySelectorAll('[id^="hp-"]').forEach(el => {{
    const key = el.id.replace('hp-','');
    hp[key] = el.value;
  }});
  return hp;
}}

async function startTraining() {{
  const station = document.getElementById('t-station').value;
  const part    = document.getElementById('t-part').value;
  const fw      = document.getElementById('t-fw').value;
  if (!station || !part) {{ alert('Select station and part'); return; }}
  const hp = collectHyperparams();
  const fd = new FormData();
  fd.append('station', station); fd.append('part', part);
  fd.append('framework', fw); fd.append('hyperparams', JSON.stringify(hp));
  const r = await fetch('/eng/api/training/start', {{method:'POST',body:fd}}).then(r=>r.json());
  const msg = document.getElementById('train-msg');
  if (r.job_id) {{
    msg.innerHTML = `<div class="ok">✓ Job #${{r.job_id}} queued. <a href="/eng/jobs" style="color:#38bdf8">View in Jobs →</a></div>`;
    loadRecentJobs();
  }} else {{
    msg.innerHTML = `<div class="warn">Error: ${{r.error}}</div>`;
  }}
}}

async function loadRecentJobs() {{
  const jobs = await fetch('/eng/api/jobs').then(r=>r.json());
  const div = document.getElementById('recent-jobs');
  div.innerHTML = jobs.slice(0,6).map(j=>{{
    const badgeCls = `badge-${{j.status}}`;
    return `<div style="padding:10px 0;border-bottom:1px solid #1e293b;">
      <div style="display:flex;justify-content:space-between;">
        <span><b>#${{j.id}}</b> ${{j.station}} / ${{j.part}}</span>
        <span class="badge ${{badgeCls}}">${{j.status}}</span>
      </div>
      <div style="font-size:0.8em;color:#64748b;margin-top:4px;">
        ${{j.framework}} &nbsp;·&nbsp; ${{j.created_at?.slice(0,16)}}
        ${{j.status==='running'?`&nbsp;<a href="/eng/jobs" style="color:#38bdf8">Live logs →</a>`:''}}
      </div>
    </div>`;
  }}).join('') || '<div style="color:#475569">No jobs yet</div>';
}}

setInterval(loadRecentJobs, 5000);
</script>
</body></html>""")


# ── 5. Jobs Page ───────────────────────────────────────────────────────────────

@app.get("/eng/jobs", response_class=HTMLResponse)
async def page_jobs():
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>Engineering — Jobs</title>
{BASE_STYLE}</head><body>{NAV}
<div class="page">
  <h1>Training Jobs</h1>
  <div id="jobs-list"></div>

  <div class="card" id="log-panel" style="display:none;margin-top:20px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <h2 id="log-title">Job Logs</h2>
      <button class="btn btn-ghost" onclick="closeLog()">✕ Close</button>
    </div>
    <div id="log-box"></div>
  </div>
</div>

<script>
let activeJobId = null;
let sseSource   = null;

async function loadJobs() {{
  const jobs = await fetch('/eng/api/jobs').then(r=>r.json());
  const div  = document.getElementById('jobs-list');
  if (!jobs.length) {{ div.innerHTML = '<div style="color:#475569;padding:20px;">No training jobs yet.</div>'; return; }}
  div.innerHTML = jobs.map(j => {{
    const metrics = j.status === 'done' ? '' : '';
    return `<div class="card" style="margin-bottom:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <div>
          <b style="font-size:1.05em">#${{j.id}} &nbsp; ${{j.station}} / ${{j.part}}</b>
          &nbsp; <span class="badge badge-${{j.framework}}">${{j.framework}}</span>
          &nbsp; <span class="badge badge-${{j.status}}">${{j.status}}</span>
        </div>
        <div style="display:flex;gap:8px;">
          <button class="btn btn-ghost" onclick="viewLog(${{j.id}}, '${{j.status}}')">
            ${{j.status==='running'?'▶ Live Logs':'View Logs'}}
          </button>
          <button class="btn btn-danger" onclick="deleteJob(${{j.id}})" title="Delete">✕</button>
        </div>
      </div>
      <div style="font-size:0.82em;color:#64748b;margin-top:8px;display:flex;gap:20px;flex-wrap:wrap;">
        <span>Created: ${{j.created_at?.slice(0,16)}}</span>
        ${{j.started_at   ? `<span>Started: ${{j.started_at?.slice(0,16)}}</span>`   : ''}}
        ${{j.completed_at ? `<span>Completed: ${{j.completed_at?.slice(0,16)}}</span>` : ''}}
        ${{j.mlflow_run_id ? `<span><a href="http://localhost:5000" target="_blank" style="color:#38bdf8">MLflow ↗</a></span>` : ''}}
      </div>
      ${{j.error_message ? `<div class="warn" style="margin-top:8px;">${{j.error_message.slice(0,200)}}</div>` : ''}}
    </div>`;
  }}).join('');
}}

function viewLog(jobId, status) {{
  activeJobId = jobId;
  const panel = document.getElementById('log-panel');
  const box   = document.getElementById('log-box');
  document.getElementById('log-title').textContent = `Job #${{jobId}} Logs`;
  panel.style.display = 'block';
  box.textContent = 'Loading...';
  panel.scrollIntoView({{behavior:'smooth'}});

  if (sseSource) sseSource.close();

  if (status === 'running') {{
    // Live SSE stream
    box.textContent = '';
    sseSource = new EventSource(`/eng/api/jobs/${{jobId}}/logs`);
    sseSource.onmessage = e => {{
      box.textContent += e.data + '\\n';
      box.scrollTop = box.scrollHeight;
    }};
    sseSource.onerror = () => {{ sseSource.close(); }};
  }} else {{
    // Fetch static log
    fetch(`/eng/api/jobs/${{jobId}}`).then(r=>r.json()).then(async j => {{
      if (!j.log_path) {{ box.textContent = 'No log file.'; return; }}
      // Stream via SSE (will detect done quickly)
      box.textContent = '';
      sseSource = new EventSource(`/eng/api/jobs/${{jobId}}/logs`);
      sseSource.onmessage = e => {{
        box.textContent += e.data + '\\n';
        box.scrollTop = box.scrollHeight;
        if (e.data.startsWith('[DONE]')) sseSource.close();
      }};
    }});
  }}
}}

function closeLog() {{
  if (sseSource) sseSource.close();
  document.getElementById('log-panel').style.display = 'none';
}}

async function deleteJob(id) {{
  if (!confirm('Delete job #' + id + '?')) return;
  await fetch(`/eng/api/jobs/${{id}}`, {{method:'DELETE'}});
  loadJobs();
}}

loadJobs();
setInterval(loadJobs, 6000);
</script>
</body></html>""")


# ── 6. Model Registry ──────────────────────────────────────────────────────────

@app.get("/eng/registry", response_class=HTMLResponse)
async def page_registry():
    stations_json = json.dumps(STATIONS)
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>Engineering — Registry</title>
{BASE_STYLE}</head><body>{NAV}
<div class="page">
  <h1>Model Registry</h1>
  <div class="card" style="margin-bottom:16px;">
    <div style="display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap;">
      <div style="min-width:150px;">
        <label>Station</label>
        <select id="f-station" onchange="loadRegistry()">
          <option value="">All Stations</option>
        </select>
      </div>
      <div style="min-width:150px;">
        <label>Framework</label>
        <select id="f-fw" onchange="loadRegistry()">
          <option value="">All Frameworks</option>
          <option value="yolo">YOLO</option>
          <option value="patchcore">PatchCore</option>
          <option value="efficientad">EfficientAD</option>
          <option value="dinov2_fewshot">DINOv2 Few-Shot</option>
        </select>
      </div>
      <div style="min-width:180px;">
        <label>Filter (active only)</label>
        <select id="f-active" onchange="loadRegistry()">
          <option value="">All</option>
          <option value="1">Active only</option>
        </select>
      </div>
    </div>
  </div>

  <div class="card">
    <table>
      <thead><tr>
        <th>ID</th><th>Station</th><th>Part</th><th>Framework</th><th>Ver</th>
        <th>Threshold</th><th>Metrics</th><th>Created</th><th>Active</th><th>Actions</th>
      </tr></thead>
      <tbody id="registry-tbl"></tbody>
    </table>
    <div id="registry-empty" style="display:none;color:#475569;padding:20px;text-align:center;">No entries found.</div>
  </div>

  <div id="notes-panel" style="display:none;" class="card">
    <h2>Edit Notes — Registry #<span id="notes-id"></span></h2>
    <textarea id="notes-txt" rows="4" style="width:100%;"></textarea>
    <div style="margin-top:10px;display:flex;gap:8px;">
      <button class="btn btn-primary" onclick="saveNotes()">Save</button>
      <button class="btn btn-ghost" onclick="document.getElementById('notes-panel').style.display='none'">Cancel</button>
    </div>
    <div id="notes-msg"></div>
  </div>
</div>

<script>
const STATIONS = {stations_json};

(function init() {{
  const sel = document.getElementById('f-station');
  sel.innerHTML = '<option value="">All Stations</option>' +
    Object.keys(STATIONS).map(s=>`<option value="${{s}}">${{s}}</option>`).join('');
  loadRegistry();
}})();

async function loadRegistry() {{
  const station = document.getElementById('f-station').value;
  const fw      = document.getElementById('f-fw').value;
  let url = '/eng/api/registry?';
  if (station) url += `station=${{encodeURIComponent(station)}}&`;
  if (fw)      url += `framework=${{encodeURIComponent(fw)}}&`;
  let rows = await fetch(url).then(r=>r.json());

  const activeOnly = document.getElementById('f-active').value;
  if (activeOnly === '1') rows = rows.filter(r=>r.is_active);

  const tbl = document.getElementById('registry-tbl');
  const empty = document.getElementById('registry-empty');
  if (!rows.length) {{ tbl.innerHTML = ''; empty.style.display='block'; return; }}
  empty.style.display = 'none';

  tbl.innerHTML = rows.map(r => {{
    let metricsStr = '';
    try {{
      const m = JSON.parse(r.metrics||'{{}}');
      metricsStr = Object.entries(m).slice(0,3).map(([k,v])=>`${{k}}=${{v}}`).join(', ');
    }} catch(e) {{}}

    return `<tr>
      <td>#${{r.id}}</td>
      <td>${{r.station}}</td>
      <td>${{r.part}}</td>
      <td><span class="badge badge-${{r.framework}}">${{r.framework}}</span></td>
      <td>v${{r.version}}</td>
      <td>${{r.threshold}}</td>
      <td style="font-size:0.8em;color:#64748b;max-width:180px;overflow:hidden;white-space:nowrap;" title="${{metricsStr}}">${{metricsStr||'—'}}</td>
      <td style="font-size:0.8em;color:#64748b;">${{r.created_at?.slice(0,16)}}</td>
      <td>${{r.is_active ? '<span class="badge badge-done">✓</span>' : ''}}</td>
      <td>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="btn btn-success" style="padding:4px 10px;font-size:0.8em;" onclick="activateReg(${{r.id}})">Activate</button>
          ${{r.mlflow_run_id ? `<a href="http://localhost:5000" target="_blank" class="btn btn-ghost" style="padding:4px 10px;font-size:0.8em;">MLflow ↗</a>` : ''}}
          <button class="btn btn-ghost" style="padding:4px 10px;font-size:0.8em;" onclick="editNotes(${{r.id}}, encodeURIComponent(r.notes||''))">Notes</button>
        </div>
      </td>
    </tr>`;
  }}).join('');
}}

async function activateReg(id) {{
  const fd = new FormData();
  fd.append('version_id', id);
  const r = await fetch(`/eng/api/registry/${{id}}/activate`, {{method:'POST',body:fd}}).then(r=>r.json());
  alert(r.status === 'activated' ? 'Model activated! Production app will switch to this model.' : r.error);
  loadRegistry();
}}

function editNotes(id, encodedNotes) {{
  const current = decodeURIComponent(encodedNotes);
  document.getElementById('notes-id').textContent = id;
  document.getElementById('notes-txt').value = current;
  document.getElementById('notes-panel').style.display = 'block';
  document.getElementById('notes-msg').textContent = '';
  document.getElementById('notes-panel').scrollIntoView({{behavior:'smooth'}});
}}

async function saveNotes() {{
  const id    = document.getElementById('notes-id').textContent;
  const notes = document.getElementById('notes-txt').value;
  const fd    = new FormData(); fd.append('notes', notes);
  await fetch(`/eng/api/registry/${{id}}/notes`, {{method:'PATCH',body:fd}});
  document.getElementById('notes-msg').innerHTML = '<div class="ok" style="margin-top:8px;">✓ Saved</div>';
  loadRegistry();
}}

setInterval(loadRegistry, 15000);
</script>
</body></html>""")


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "app": "eng_app", "port": 8001}
