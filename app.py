"""
Manufacturing Vision Inspection System
FastAPI + multi-framework inference — single-file app
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from PIL import Image
import io, os, json, logging, uuid
from datetime import datetime
from typing import Dict, Optional

# Adapter layer (lazy framework imports inside each adapter)
try:
    from inference import load_adapter, InspectionResult
    _ADAPTERS_OK = True
except ImportError:
    _ADAPTERS_OK = False
    logger_tmp = logging.getLogger(__name__)
    logger_tmp.warning("inference.py not found — YOLO fallback only")

# Shared DB
from db import init_db, db_insert_inspection, get_conn

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Manufacturing Vision Inspection")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INSP_DIR   = os.path.join(BASE_DIR, "inspection_results")
DB_PATH    = os.path.join(BASE_DIR, "inspections.db")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_PT = os.path.join(BASE_DIR, "best.pt")

os.makedirs(INSP_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Station / Part / Model Config ──────────────────────────────────────────────
CHAMBERS     = [str(500000 + i) for i in range(1, 11)]   # 500001–500010
VARIANTS     = ["CH-A", "CH-B", "CH-C"]
CHAMBER_LIST = [f"{c} {v}" for c in CHAMBERS for v in VARIANTS]

STATION_CONFIG = {
    "Feeder": {
        "parts":  ["TV", "Cathode", "Turbo"],
        "models": {
            "TV":      "feeder_tv.pt",
            "Cathode": "feeder_cathode.pt",
            "Turbo":   "feeder_turbo.pt",
        },
    },
    "Upper": {
        "parts":  ["Gas Ring", "Electrical Connection", "Dome"],
        "models": {
            "Gas Ring":              "upper_gas_ring.pt",
            "Electrical Connection": "upper_elec_conn.pt",
            "Dome":                  "upper_dome.pt",
        },
    },
    "Main Line": {
        "parts":  ["AC Box"],
        "models": {
            "AC Box": "mainline_ac_box.pt",
        },
    },
}

# ── Adapter Cache ──────────────────────────────────────────────────────────────
_adapters: Dict[str, object] = {}   # BaseInferenceAdapter or None

CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")

def _read_model_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        try:
            with open(CONFIG_PATH) as f:
                return json.load(f)
        except Exception:
            logger.warning("model_config.json unreadable — using YOLO fallback")
            return {}

def get_adapter(station: str, part: str):
    """Returns (adapter, model_label). Tries model_config.json first, then STATION_CONFIG fallback."""
    k = f"{station}::{part}"
    if k in _adapters:
        a = _adapters[k]
        return (a, a.model_label) if a else (None, "")

    # 1. Try model_config.json
    if _ADAPTERS_OK:
        cfg   = _read_model_config()
        entry = cfg.get("stations", {}).get(station, {}).get(part)
        if entry:
            try:
                path = entry["model_path"]
                if not os.path.isabs(path):
                    path = os.path.join(BASE_DIR, path)
                adapter = load_adapter({**entry, "model_path": path})
                _adapters[k] = adapter
                logger.info(f"Loaded {entry['framework']} adapter for {station}/{part}")
                return adapter, adapter.model_label
            except Exception as e:
                logger.error(f"Adapter load from config failed ({station}/{part}): {e}")

    # 2. STATION_CONFIG .pt fallback
    mfile = STATION_CONFIG.get(station, {}).get("models", {}).get(part)
    path  = None
    if mfile:
        p = os.path.join(MODELS_DIR, mfile)
        if os.path.exists(p):
            path = p
    if not path and os.path.exists(DEFAULT_PT):
        path = DEFAULT_PT
        logger.warning(f"No dedicated model for {station}/{part} — using best.pt")
    if not path:
        _adapters[k] = None
        return None, ""

    if _ADAPTERS_OK:
        try:
            adapter = load_adapter({"framework": "yolo", "model_path": path, "threshold": 0.25})
            _adapters[k] = adapter
            return adapter, adapter.model_label
        except Exception as e:
            logger.error(f"YOLO adapter load failed: {e}")

    # 3. Bare-minimum YOLO fallback (no inference.py)
    try:
        from ultralytics import YOLO
        m = YOLO(path)
        _adapters[k] = m
        return m, os.path.basename(path)
    except Exception as e:
        logger.error(f"Bare YOLO load failed: {e}")
        _adapters[k] = None
        return None, ""

# ── Database (delegated to db.py) ─────────────────────────────────────────────
# init_db() is called at module load by db.py import above.

# ── API ────────────────────────────────────────────────────────────────────────
@app.get("/api/config")
async def api_config():
    return {
        "chambers": CHAMBER_LIST,
        "stations": {k: v["parts"] for k, v in STATION_CONFIG.items()},
    }

@app.get("/api/history")
async def api_history(limit: int = 200, chamber: str = "", station: str = "", status: str = ""):
    with get_conn() as conn:
        q      = "SELECT * FROM inspections WHERE 1=1"
        params = []
        if chamber: q += " AND chamber_id=?"; params.append(chamber)
        if station: q += " AND station=?";    params.append(station)
        if status:  q += " AND overall_status=?"; params.append(status)
        q += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(q, params).fetchall()

    result = []
    for r in rows:
        row = dict(r)
        row["detections"] = json.loads(row.get("detections") or "[]")
        result.append(row)
    return result

@app.get("/api/stats")
async def api_stats():
    with get_conn() as conn:
        total  = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        passes = conn.execute("SELECT COUNT(*) FROM inspections WHERE overall_status='PASS'").fetchone()[0]
        fails  = conn.execute("SELECT COUNT(*) FROM inspections WHERE overall_status='FAIL'").fetchone()[0]
        today  = conn.execute(
            "SELECT COUNT(*) FROM inspections WHERE date(timestamp)=date('now')"
        ).fetchone()[0]
    return {"total": total, "pass": passes, "fail": fails, "today": today}

@app.get("/api/chamber_progress")
async def api_chamber_progress(chamber_id: str):
    """Per-station/part inspection progress for a chamber — today only."""
    with get_conn() as conn:
        # Counts + fail counts per station+part today
        rows = conn.execute(
            """SELECT station, part,
                      COUNT(*) as count,
                      SUM(CASE WHEN overall_status='FAIL' THEN 1 ELSE 0 END) as fail_count,
                      MAX(timestamp) as last_time
               FROM inspections
               WHERE chamber_id=? AND date(timestamp)=date('now','localtime')
               GROUP BY station, part""",
            (chamber_id,)
        ).fetchall()

        # Latest status per station+part today (correlated subquery)
        status_rows = conn.execute(
            """SELECT station, part, overall_status
               FROM inspections
               WHERE chamber_id=? AND date(timestamp)=date('now','localtime')
                 AND timestamp = (
                   SELECT MAX(i2.timestamp) FROM inspections i2
                   WHERE i2.chamber_id = inspections.chamber_id
                     AND i2.station    = inspections.station
                     AND i2.part       = inspections.part
                     AND date(i2.timestamp)=date('now','localtime')
                 )""",
            (chamber_id,)
        ).fetchall()

    done_today  = {(r["station"], r["part"]): dict(r) for r in rows}
    last_status = {(r["station"], r["part"]): r["overall_status"] for r in status_rows}

    stations_result = {}
    total_parts = 0
    total_done  = 0

    for station, config in STATION_CONFIG.items():
        parts        = config["parts"]
        station_done = 0
        parts_result = {}

        for part in parts:
            total_parts += 1
            d  = done_today.get((station, part))
            ls = last_status.get((station, part))

            if d:
                station_done += 1
                total_done   += 1
                t = d["last_time"]
                parts_result[part] = {
                    "count":       d["count"],
                    "done":        True,
                    "last_status": ls,
                    "last_time":   t[11:16] if t else None,   # HH:MM
                    "fail_count":  d["fail_count"],
                }
            else:
                parts_result[part] = {
                    "count": 0, "done": False,
                    "last_status": None, "last_time": None, "fail_count": 0,
                }

        stations_result[station] = {
            "total":  len(parts),
            "done":   station_done,
            "pct":    round(station_done / len(parts) * 100, 1) if parts else 0.0,
            "parts":  parts_result,
        }

    return {
        "chamber_id": chamber_id,
        "date":       datetime.now().date().isoformat(),
        "overall": {
            "total": total_parts,
            "done":  total_done,
            "pct":   round(total_done / total_parts * 100, 1) if total_parts else 0.0,
        },
        "stations": stations_result,
    }


@app.post("/inspect")
async def inspect(
    file:       UploadFile = File(...),
    chamber_id: str        = Form(...),
    station:    str        = Form(...),
    part:       str        = Form(...),
):
    if station not in STATION_CONFIG:
        raise HTTPException(400, f"Unknown station: {station}")
    if part not in STATION_CONFIG[station]["parts"]:
        raise HTTPException(400, f"Unknown part '{part}' for station '{station}'")

    adapter, mname = get_adapter(station, part)
    if not adapter:
        raise HTTPException(
            503,
            f"No model available for {station} / {part}. "
            f"Place a .pt file in models/ or copy best.pt to the app folder."
        )

    img_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Cannot open image: {e}")

    # Chamber directory
    safe_chamber = chamber_id.replace(" ", "_")
    ch_dir = os.path.join(INSP_DIR, safe_chamber)
    os.makedirs(ch_dir, exist_ok=True)

    # Filenames
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid       = uuid.uuid4().hex[:6]
    safe_part = part.replace(" ", "_")
    orig_name  = f"{ts}_{station}_{safe_part}_{uid}_orig.jpg"
    annot_name = f"{ts}_{station}_{safe_part}_{uid}_annot.jpg"
    orig_path  = os.path.join(ch_dir, orig_name)
    annot_path = os.path.join(ch_dir, annot_name)

    # Save original (resize if huge)
    if img.width > 1920 or img.height > 1920:
        img.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
    img.save(orig_path, quality=85, optimize=True)

    # ── Run inference via adapter ──────────────────────────────────────────────
    if _ADAPTERS_OK and hasattr(adapter, "predict"):
        # Multi-framework path (InspectionResult)
        try:
            result: InspectionResult = adapter.predict(img)
        except Exception as e:
            raise HTTPException(500, f"Inference failed: {e}")

        try:
            result.annotated_image.save(annot_path, quality=85, optimize=True)
        except Exception as e:
            logger.error(f"Annotated image save failed: {e}")
            annot_path = orig_path
            annot_name = orig_name

        detections = [
            {"class": d.class_name, "confidence": d.confidence, "bbox": d.bbox_xyxy}
            for d in result.detections
        ]
        total         = len(detections)
        avg_conf      = result.confidence_avg
        status        = result.status
        framework     = result.framework
        anomaly_score = result.anomaly_score
        raw_scores    = result.raw_scores

    else:
        # Bare YOLO fallback (no inference.py)
        try:
            results = adapter.predict(img, conf=0.25, verbose=False)
        except Exception as e:
            raise HTTPException(500, f"Inference failed: {e}")
        try:
            from PIL import Image as _PIL
            ann = _PIL.fromarray(results[0].plot())
            ann.save(annot_path, quality=85, optimize=True)
        except Exception:
            annot_path = orig_path; annot_name = orig_name

        detections, confs = [], []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            conf   = float(box.conf)
            detections.append({"class": adapter.names[cls_id], "confidence": round(conf, 3),
                                "bbox": [round(x, 1) for x in box.xyxy[0].tolist()]})
            confs.append(conf)
        total    = len(detections)
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
        status   = "FAIL" if total > 0 else "PASS"
        framework = "yolo"; anomaly_score = None; raw_scores = {}

    ts_iso = datetime.now().isoformat()

    insp_id = db_insert_inspection({
        "timestamp":            ts_iso,
        "chamber_id":           chamber_id,
        "station":              station,
        "part":                 part,
        "overall_status":       status,
        "detections":           detections,
        "confidence_avg":       avg_conf,
        "total_detections":     total,
        "image_path":           f"{safe_chamber}/{orig_name}",
        "annotated_image_path": f"{safe_chamber}/{annot_name}",
        "model_used":           mname,
        "framework":            framework,
        "anomaly_score":        anomaly_score,
        "raw_scores":           raw_scores,
    })

    logger.info(f"Inspection #{insp_id}: {chamber_id} | {station}/{part} → {status} [{framework}]")

    return JSONResponse({
        "inspection_id":    insp_id,
        "chamber_id":       chamber_id,
        "station":          station,
        "part":             part,
        "overall_status":   status,
        "total_detections": total,
        "confidence_avg":   avg_conf,
        "anomaly_score":    anomaly_score,
        "framework":        framework,
        "detections":       detections,
        "original_image":   f"{safe_chamber}/{orig_name}",
        "annotated_image":  f"{safe_chamber}/{annot_name}",
        "model_used":       mname,
        "timestamp":        ts_iso,
    })

@app.get("/images/{filepath:path}")
async def serve_image(filepath: str):
    p = os.path.join(INSP_DIR, filepath)
    if not os.path.exists(p):
        raise HTTPException(404, "Image not found")
    return FileResponse(p)

@app.post("/api/reload_model")
async def reload_model(station: str = Form(...), part: str = Form(...)):
    """Called by eng_app after activating a new model version — clears the adapter cache."""
    k = f"{station}::{part}"
    if k in _adapters:
        del _adapters[k]
        logger.info(f"Adapter cache cleared for {k}")
    return {"status": "cache_cleared", "key": k}

@app.get("/health")
async def health():
    adapters_loaded = [k for k, v in _adapters.items() if v is not None]
    return {
        "status":          "ok",
        "adapters_cached": len(adapters_loaded),
        "adapter_keys":    adapters_loaded,
        "config_exists":   os.path.exists(CONFIG_PATH),
    }

# ── HTML ───────────────────────────────────────────────────────────────────────
MAIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Manufacturing Inspection</title>
<style>
:root {
  --blue:#2563eb; --blue-d:#1d4ed8; --blue-l:#eff6ff;
  --green:#10b981; --green-l:#f0fdf4;
  --red:#ef4444;   --red-l:#fef2f2;
  --gray:#6b7280;  --border:#e2e8f0;
  --text:#1e293b;  --bg:#f1f5f9;
}
*{margin:0;padding:0;box-sizing:border-box}
body{
  font-family:'Segoe UI',Tahoma,sans-serif;
  background:linear-gradient(135deg,#1e3a8a 0%,#2563eb 100%);
  min-height:100vh; padding:20px;
}
.app{max-width:920px;margin:0 auto}

/* Header */
.header{text-align:center;color:white;padding:24px 0 28px}
.header h1{font-size:24px;font-weight:700;letter-spacing:-0.5px}
.header p{opacity:.8;font-size:13px;margin-top:5px}

/* Step indicators */
.steps{display:flex;justify-content:center;align-items:center;margin-bottom:24px;gap:0}
.step-item{display:flex;align-items:center;gap:8px;color:rgba(255,255,255,.45);font-size:13px;font-weight:600}
.step-item.active{color:#fff}
.step-item.done{color:rgba(255,255,255,.75)}
.step-num{
  width:30px;height:30px;border-radius:50%;
  border:2px solid rgba(255,255,255,.3);
  display:flex;align-items:center;justify-content:center;font-size:13px
}
.step-item.active .step-num{background:#fff;color:var(--blue);border-color:#fff}
.step-item.done  .step-num{background:rgba(255,255,255,.2);border-color:rgba(255,255,255,.6)}
.step-line{width:56px;height:2px;background:rgba(255,255,255,.2);margin:0 4px}
.step-line.done{background:rgba(255,255,255,.55)}

/* Card */
.card{background:#fff;border-radius:16px;padding:28px 30px;box-shadow:0 20px 60px rgba(0,0,0,.15);margin-bottom:12px}
.card-title{font-size:18px;font-weight:700;color:var(--text);margin-bottom:22px}

/* Form */
.form-row{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}
.form-row.single{grid-template-columns:1fr}
.form-group{display:flex;flex-direction:column;gap:7px}
label{font-size:11px;font-weight:700;color:var(--gray);text-transform:uppercase;letter-spacing:.05em}
select{
  padding:11px 38px 11px 14px;border:2px solid var(--border);border-radius:8px;
  font-size:14px;color:var(--text);background:#fff;cursor:pointer;outline:none;
  appearance:none;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='%236b7280'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' stroke-width='2' d='M19 9l-7 7-7-7'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 10px center;background-size:18px;
  transition:border-color .2s
}
select:focus,select:hover{border-color:var(--blue)}
select:disabled{background-color:var(--bg);color:#9ca3af;cursor:not-allowed}

/* Buttons */
.btn{padding:11px 24px;border-radius:8px;font-size:14px;font-weight:600;cursor:pointer;border:none;transition:all .2s;display:inline-flex;align-items:center;gap:6px}
.btn-primary{background:var(--blue);color:#fff}
.btn-primary:hover:not(:disabled){background:var(--blue-d);transform:translateY(-1px)}
.btn-primary:disabled{opacity:.45;cursor:not-allowed}
.btn-secondary{background:var(--bg);color:#475569}
.btn-secondary:hover{background:var(--border)}
.btn-success{background:var(--green);color:#fff}
.btn-success:hover:not(:disabled){background:#059669;transform:translateY(-1px)}
.btn-success:disabled{opacity:.45;cursor:not-allowed}
.btn-lg{padding:13px 32px;font-size:15px}

/* Info bar */
.info-bar{background:var(--blue-l);border:1px solid #bfdbfe;border-radius:8px;padding:11px 16px;margin-bottom:22px;display:flex;flex-wrap:wrap;gap:20px}
.info-item{font-size:13px;color:#1e40af}
.info-item strong{font-weight:700}

/* Tab toggle */
.tab-toggle{display:flex;background:var(--bg);border-radius:8px;padding:3px;margin-bottom:20px}
.tab-btn{flex:1;padding:9px;border:none;background:none;border-radius:6px;font-size:13px;font-weight:600;cursor:pointer;color:var(--gray);transition:all .2s}
.tab-btn.active{background:#fff;color:var(--blue);box-shadow:0 1px 4px rgba(0,0,0,.1)}

/* Camera */
.cam-wrap{position:relative;border-radius:10px;overflow:hidden;background:#0f172a;min-height:200px;display:flex;align-items:center;justify-content:center}
#videoEl{width:100%;max-height:380px;display:block;border-radius:10px}
.cam-overlay{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:rgba(255,255,255,.5);font-size:14px}
.cam-controls{display:flex;gap:10px;margin-top:12px;align-items:center;flex-wrap:wrap}
.cam-status{font-size:12px;color:var(--gray)}

/* Drop zone */
.drop-zone{border:2px dashed #cbd5e1;border-radius:12px;padding:40px 20px;text-align:center;cursor:pointer;transition:all .2s;background:var(--bg)}
.drop-zone:hover,.drop-zone.drag-over{border-color:var(--blue);background:var(--blue-l)}
.drop-zone-icon{font-size:36px;margin-bottom:10px}
.drop-zone h3{font-size:15px;color:var(--text);margin-bottom:6px}
.drop-zone p{color:var(--gray);font-size:13px}
#fileInput{display:none}

/* Preview */
.preview-wrap{display:none;margin-top:18px;text-align:center}
.preview-label{font-size:11px;font-weight:700;color:var(--gray);text-transform:uppercase;letter-spacing:.05em;margin-bottom:8px}
.preview-wrap img{max-width:100%;max-height:300px;border-radius:10px;box-shadow:0 4px 12px rgba(0,0,0,.15)}
.preview-retake{margin-top:10px;font-size:12px;color:var(--blue);cursor:pointer;text-decoration:underline}

/* Loading */
#loading{display:none;text-align:center;padding:36px}
.spinner{width:44px;height:44px;border:4px solid var(--border);border-top-color:var(--blue);border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 14px}
@keyframes spin{to{transform:rotate(360deg)}}

/* Results */
.result-header{display:flex;align-items:flex-start;gap:18px;margin-bottom:22px;padding-bottom:20px;border-bottom:2px solid var(--bg);flex-wrap:wrap}
.status-badge{padding:10px 26px;border-radius:30px;font-size:20px;font-weight:800;letter-spacing:1px}
.badge-pass{background:var(--green);color:#fff}
.badge-fail{background:var(--red);color:#fff}
.result-meta{font-size:13px;color:var(--gray);line-height:2}
.result-meta strong{color:var(--text);font-weight:600}
.insp-id{background:var(--blue-l);color:#1d4ed8;padding:5px 13px;border-radius:20px;font-size:12px;font-weight:700;display:inline-block;margin-top:8px}

.img-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:20px 0}
@media(max-width:600px){.img-grid{grid-template-columns:1fr}.form-row{grid-template-columns:1fr}}
.img-panel h4{font-size:11px;font-weight:700;color:var(--gray);text-transform:uppercase;letter-spacing:.05em;margin-bottom:8px}
.img-panel img{width:100%;border-radius:10px;box-shadow:0 3px 10px rgba(0,0,0,.12);cursor:zoom-in;transition:transform .2s}
.img-panel img:hover{transform:scale(1.02)}

.detect-section h3{font-size:15px;font-weight:700;color:var(--text);margin-bottom:12px}
.detect-table{width:100%;border-collapse:collapse;font-size:13px}
.detect-table th{background:var(--bg);padding:9px 12px;text-align:left;font-weight:700;color:var(--gray);font-size:11px;text-transform:uppercase}
.detect-table td{padding:10px 12px;border-bottom:1px solid var(--bg);color:var(--text)}
.detect-table tr:hover td{background:#fafafa}
.conf-bar{height:5px;background:var(--border);border-radius:3px;width:72px}
.conf-fill{height:100%;background:var(--blue);border-radius:3px}
.no-detect{text-align:center;padding:28px;background:var(--green-l);border-radius:10px;color:var(--green);font-weight:700;font-size:15px}

.result-actions{display:flex;gap:10px;margin-top:22px;padding-top:18px;border-top:2px solid var(--bg);flex-wrap:wrap}

/* ─── Chamber Progress Dashboard ──────────────────────── */
.prog-overall-bar{height:12px;background:#e2e8f0;border-radius:6px;overflow:hidden;margin-top:6px}
.prog-overall-fill{height:100%;border-radius:6px;transition:width .6s ease}
.station-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px}
@media(max-width:680px){.station-grid{grid-template-columns:1fr}}
.station-col{background:var(--bg);border-radius:12px;padding:16px;border:2px solid transparent;transition:border-color .3s}
.station-col.current{border-color:var(--blue);background:var(--blue-l)}
.station-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.station-head-name{font-size:13px;font-weight:700;color:var(--text)}
.station-head-count{font-size:12px;font-weight:700;color:var(--gray)}
.station-prog-bar{height:7px;background:#d1d5db;border-radius:4px;overflow:hidden;margin-bottom:12px}
.station-prog-fill{height:100%;border-radius:4px;transition:width .6s ease}
.fill-green{background:var(--green)}
.fill-blue{background:var(--blue)}
.fill-amber{background:#f59e0b}
.fill-gray{background:#9ca3af}
.part-row{display:flex;align-items:center;gap:7px;padding:6px 0;border-bottom:1px solid #e2e8f0}
.part-row:last-child{border-bottom:none}
.part-row.current-part{background:#dbeafe;border-radius:7px;padding:6px 7px;margin:0 -7px}
.part-dot{width:9px;height:9px;border-radius:50%;flex-shrink:0}
.dot-pass{background:var(--green)}
.dot-fail{background:var(--red)}
.dot-pending{background:#d1d5db}
.part-name-txt{font-size:12px;font-weight:600;color:var(--text);flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.part-status-badge{font-size:10px;font-weight:700;padding:2px 7px;border-radius:10px;flex-shrink:0}
.psb-pass{background:#d1fae5;color:#065f46}
.psb-fail{background:#fee2e2;color:#991b1b}
.psb-pending{background:#f3f4f6;color:#6b7280}
.part-time-txt{font-size:10px;color:#9ca3af;flex-shrink:0}
.part-count-txt{font-size:10px;color:#9ca3af;flex-shrink:0}
.live-indicator{display:inline-flex;align-items:center;gap:5px;font-size:11px;color:#64748b}
.live-dot{width:7px;height:7px;border-radius:50%;background:#22c55e;animation:livepulse 2s infinite}
@keyframes livepulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(.85)}}
</style>
</head>
<body>
<div class="app">
  <div class="header">
    <h1>🏭 Manufacturing Vision Inspection</h1>
    <p>AI-Powered Defect Detection System — User Station</p>
  </div>

  <!-- Step indicators -->
  <div class="steps">
    <div class="step-item active" id="si1"><div class="step-num">1</div><span>Select</span></div>
    <div class="step-line" id="sl1"></div>
    <div class="step-item" id="si2"><div class="step-num">2</div><span>Capture</span></div>
    <div class="step-line" id="sl2"></div>
    <div class="step-item" id="si3"><div class="step-num">3</div><span>Results</span></div>
  </div>

  <!-- STEP 1 -->
  <div class="card" id="s1">
    <div class="card-title">Select Chamber &amp; Inspection Point</div>
    <div class="form-row single">
      <div class="form-group">
        <label>Chamber Number</label>
        <select id="chamberSel"><option value="">— Select Chamber —</option></select>
      </div>
    </div>
    <div class="form-row">
      <div class="form-group">
        <label>Station</label>
        <select id="stationSel" disabled><option value="">— Select Station —</option></select>
      </div>
      <div class="form-group">
        <label>Part / Component</label>
        <select id="partSel" disabled><option value="">— Select Part —</option></select>
      </div>
    </div>
    <div style="text-align:right;margin-top:6px">
      <button class="btn btn-primary btn-lg" id="nextBtn" disabled onclick="goStep2()">Next → Capture</button>
    </div>
  </div>

  <!-- Chamber Progress Dashboard (shown when chamber is selected) -->
  <div class="card" id="progressCard" style="display:none;padding:22px 26px">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:8px">
      <div style="display:flex;align-items:center;gap:10px">
        <span class="live-indicator"><span class="live-dot"></span>Live</span>
        <span style="font-size:15px;font-weight:700;color:var(--text)">
          Today's Progress &nbsp;—&nbsp; <span id="pChamberLabel" style="color:var(--blue)"></span>
        </span>
      </div>
      <span style="font-size:11px;color:var(--gray)" id="pUpdated"></span>
    </div>

    <!-- Overall bar -->
    <div>
      <div style="display:flex;justify-content:space-between;margin-bottom:5px">
        <span style="font-size:11px;font-weight:700;color:var(--gray);text-transform:uppercase;letter-spacing:.05em">Overall</span>
        <span style="font-size:13px;font-weight:700;color:var(--text)" id="pOverallLabel">—</span>
      </div>
      <div class="prog-overall-bar">
        <div class="prog-overall-fill fill-blue" id="pOverallFill" style="width:0%"></div>
      </div>
    </div>

    <!-- Per-station columns -->
    <div class="station-grid" id="stationCols"></div>
  </div>

  <!-- STEP 2 -->
  <div class="card" id="s2" style="display:none">
    <div class="card-title">Capture or Upload Image</div>

    <div class="info-bar" id="infoBar"></div>

    <div class="tab-toggle">
      <button class="tab-btn active" id="tabCam" onclick="switchTab('camera')">📷 Camera</button>
      <button class="tab-btn" id="tabUp"  onclick="switchTab('upload')">📁 Upload</button>
    </div>

    <!-- Camera -->
    <div id="camSec">
      <div class="form-group" style="margin-bottom:14px">
        <label>Camera Device</label>
        <select id="camSel" onchange="startCam(this.value)"></select>
      </div>
      <div class="cam-wrap">
        <video id="videoEl" autoplay playsinline muted></video>
        <div class="cam-overlay" id="camOverlay">Initialising camera…</div>
      </div>
      <div class="cam-controls">
        <button class="btn btn-primary" onclick="capturePhoto()">📸 Capture Photo</button>
        <span class="cam-status" id="camStatus"></span>
      </div>
    </div>

    <!-- Upload -->
    <div id="upSec" style="display:none">
      <div class="drop-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
        <div class="drop-zone-icon">📁</div>
        <h3>Click to browse or drag &amp; drop</h3>
        <p>JPG, PNG supported &nbsp;•&nbsp; Max 10 MB</p>
      </div>
      <input type="file" id="fileInput" accept="image/*">
    </div>

    <!-- Shared preview -->
    <div class="preview-wrap" id="prevWrap">
      <div class="preview-label">Captured Image Preview</div>
      <img id="prevImg" alt="Preview">
      <div class="preview-retake" onclick="retake()">↩ Retake / Change</div>
    </div>

    <!-- Loading overlay -->
    <div id="loading">
      <div class="spinner"></div>
      <p style="color:var(--gray);font-size:14px">Running AI inspection…</p>
    </div>

    <div style="display:flex;justify-content:space-between;margin-top:20px;align-items:center">
      <button class="btn btn-secondary" onclick="goStep1()">← Back</button>
      <button class="btn btn-success btn-lg" id="runBtn" disabled onclick="runInspection()">🔍 Run Inspection</button>
    </div>
  </div>

  <!-- STEP 3 -->
  <div class="card" id="s3" style="display:none">
    <div class="result-header">
      <div>
        <div class="status-badge" id="statusBadge"></div>
        <div class="insp-id" id="inspId"></div>
      </div>
      <div class="result-meta" id="resultMeta"></div>
    </div>

    <div class="img-grid">
      <div class="img-panel">
        <h4>Original Image</h4>
        <img id="origImg" alt="Original" onclick="window.open(this.src,'_blank')" title="Click to zoom">
      </div>
      <div class="img-panel">
        <h4>AI Detection Output</h4>
        <img id="annotImg" alt="Annotated" onclick="window.open(this.src,'_blank')" title="Click to zoom">
      </div>
    </div>

    <div class="detect-section">
      <h3>Detection Report</h3>
      <div id="detectContent"></div>
    </div>

    <div class="result-actions">
      <button class="btn btn-primary" onclick="newInspection()">+ New Inspection</button>
      <a href="/history" class="btn btn-secondary" style="text-decoration:none">📊 View History</a>
    </div>
  </div>
</div>

<script>
// ─── State ────────────────────────────────────────────────────────────────────
let cfg = {}, sel = {chamber:'',station:'',part:''};
let capturedFile = null, activeStream = null, inputMode = 'camera';
let _progTimer = null;

// ─── Init ─────────────────────────────────────────────────────────────────────
async function init() {
  const res = await fetch('/api/config');
  cfg = await res.json();

  // Chambers
  const cs = document.getElementById('chamberSel');
  cfg.chambers.forEach(c => {
    const o = document.createElement('option'); o.value = o.textContent = c; cs.appendChild(o);
  });

  // Stations
  const ss = document.getElementById('stationSel');
  Object.keys(cfg.stations).forEach(s => {
    const o = document.createElement('option'); o.value = o.textContent = s; ss.appendChild(o);
  });

  cs.onchange = () => {
    sel.chamber = cs.value;
    ss.disabled = !cs.value;
    if (!cs.value) { ss.value=''; resetPart(); }
    checkNext();
    startProgressDash();
  };
  ss.onchange = () => {
    sel.station = ss.value; resetPart();
    if (ss.value && cfg.stations[ss.value]) {
      const ps = document.getElementById('partSel');
      ps.innerHTML = '<option value="">— Select Part —</option>';
      cfg.stations[ss.value].forEach(p => {
        const o = document.createElement('option'); o.value = o.textContent = p; ps.appendChild(o);
      });
      ps.disabled = false;
    }
    checkNext();
    if (sel.chamber) fetchProgress(sel.chamber);
  };
  document.getElementById('partSel').onchange = function() {
    sel.part = this.value; checkNext();
    if (sel.chamber) fetchProgress(sel.chamber);
  };
}

function resetPart() {
  const ps = document.getElementById('partSel');
  ps.innerHTML = '<option value="">— Select Part —</option>';
  ps.disabled = true; sel.part = '';
}
function checkNext() {
  document.getElementById('nextBtn').disabled = !(sel.chamber && sel.station && sel.part);
}

// ─── Step navigation ──────────────────────────────────────────────────────────
function setStep(n) {
  document.getElementById('s1').style.display = n===1?'block':'none';
  document.getElementById('s2').style.display = n===2?'block':'none';
  document.getElementById('s3').style.display = n===3?'block':'none';
  [1,2,3].forEach(i => {
    const el = document.getElementById('si'+i);
    el.className = 'step-item' + (i<n?' done':(i===n?' active':''));
  });
  [1,2].forEach(i => {
    document.getElementById('sl'+i).className = 'step-line'+(i<n?' done':'');
  });
}

function goStep2() {
  // Pause auto-refresh while on capture screen
  if (_progTimer) { clearInterval(_progTimer); _progTimer = null; }
  setStep(2);
  document.getElementById('infoBar').innerHTML =
    `<div class="info-item"><strong>Chamber:</strong> ${sel.chamber}</div>
     <div class="info-item"><strong>Station:</strong>  ${sel.station}</div>
     <div class="info-item"><strong>Part:</strong>     ${sel.part}</div>`;
  if (inputMode === 'camera') loadCameras();
}

function goStep1() {
  stopStream();
  capturedFile = null;
  document.getElementById('prevWrap').style.display = 'none';
  document.getElementById('runBtn').disabled = true;
  setStep(1);
  startProgressDash();
}

function newInspection() {
  capturedFile = null;
  document.getElementById('prevWrap').style.display = 'none';
  document.getElementById('runBtn').disabled = true;
  document.getElementById('prevImg').src = '';
  setStep(1);
  startProgressDash();
}

// ─── Camera ───────────────────────────────────────────────────────────────────
async function loadCameras() {
  const overlay = document.getElementById('camOverlay');
  overlay.style.display = 'flex';
  overlay.textContent = 'Requesting camera access…';
  try {
    await navigator.mediaDevices.getUserMedia({video:true});
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter(d => d.kind==='videoinput');
    const sel2 = document.getElementById('camSel');
    sel2.innerHTML = '';
    if (!cams.length) { overlay.textContent = 'No cameras found'; return; }
    cams.forEach((c,i) => {
      const o = document.createElement('option');
      o.value = c.deviceId;
      o.textContent = c.label || `Camera ${i+1}`;
      sel2.appendChild(o);
    });
    startCam(cams[0].deviceId);
  } catch(e) {
    overlay.textContent = 'Camera access denied — use Upload instead';
    document.getElementById('camStatus').textContent = e.message;
  }
}

async function startCam(deviceId) {
  stopStream();
  const overlay = document.getElementById('camOverlay');
  overlay.style.display = 'flex';
  overlay.textContent = 'Starting camera…';
  try {
    const constraints = {
      video: deviceId
        ? {deviceId:{exact:deviceId}, width:{ideal:1280}, height:{ideal:720}}
        : {width:{ideal:1280}, height:{ideal:720}}
    };
    activeStream = await navigator.mediaDevices.getUserMedia(constraints);
    const v = document.getElementById('videoEl');
    v.srcObject = activeStream;
    v.onloadedmetadata = () => { overlay.style.display='none'; };
    document.getElementById('camStatus').textContent = 'Camera ready';
  } catch(e) {
    overlay.textContent = 'Could not start camera';
    document.getElementById('camStatus').textContent = e.message;
  }
}

function stopStream() {
  if (activeStream) { activeStream.getTracks().forEach(t=>t.stop()); activeStream=null; }
  const v = document.getElementById('videoEl');
  if (v.srcObject) v.srcObject = null;
  document.getElementById('camOverlay').style.display = 'flex';
  document.getElementById('camOverlay').textContent = 'Camera stopped';
}

function capturePhoto() {
  const v = document.getElementById('videoEl');
  if (!v.srcObject) { alert('Camera not active'); return; }
  const c = document.createElement('canvas');
  c.width = v.videoWidth || 640; c.height = v.videoHeight || 480;
  c.getContext('2d').drawImage(v, 0, 0);
  c.toBlob(blob => {
    capturedFile = new File([blob], 'capture.jpg', {type:'image/jpeg'});
    showPreview(URL.createObjectURL(blob));
  }, 'image/jpeg', 0.92);
}

// ─── Upload ───────────────────────────────────────────────────────────────────
const dz = document.getElementById('dropZone');
const fi = document.getElementById('fileInput');
dz.addEventListener('dragover',  e => { e.preventDefault(); dz.classList.add('drag-over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) handleFile(f);
});
fi.addEventListener('change', e => { if(e.target.files[0]) handleFile(e.target.files[0]); });

function handleFile(f) {
  if (f.size > 10*1024*1024) { alert('File too large — max 10 MB'); return; }
  capturedFile = f;
  showPreview(URL.createObjectURL(f));
}

function showPreview(url) {
  document.getElementById('prevImg').src = url;
  document.getElementById('prevWrap').style.display = 'block';
  document.getElementById('runBtn').disabled = false;
}

function retake() {
  capturedFile = null;
  document.getElementById('prevWrap').style.display = 'none';
  document.getElementById('runBtn').disabled = true;
  if (inputMode === 'camera' && !activeStream) loadCameras();
}

// ─── Tab ─────────────────────────────────────────────────────────────────────
function switchTab(mode) {
  inputMode = mode;
  document.getElementById('tabCam').className = 'tab-btn'+(mode==='camera'?' active':'');
  document.getElementById('tabUp').className  = 'tab-btn'+(mode==='upload'?' active':'');
  document.getElementById('camSec').style.display = mode==='camera'?'block':'none';
  document.getElementById('upSec').style.display  = mode==='upload'?'block':'none';
  if (mode==='camera') loadCameras(); else stopStream();
}

// ─── Inspect ──────────────────────────────────────────────────────────────────
async function runInspection() {
  if (!capturedFile) return;
  document.getElementById('runBtn').disabled = true;
  document.getElementById('loading').style.display = 'block';

  const fd = new FormData();
  fd.append('file',       capturedFile);
  fd.append('chamber_id', sel.chamber);
  fd.append('station',    sel.station);
  fd.append('part',       sel.part);

  try {
    const res = await fetch('/inspect', {method:'POST', body:fd});
    if (!res.ok) { const e=await res.json(); throw new Error(e.detail||'Failed'); }
    const data = await res.json();
    stopStream();
    showResults(data);
  } catch(e) {
    alert('Inspection error: ' + e.message);
    document.getElementById('runBtn').disabled = false;
  } finally {
    document.getElementById('loading').style.display = 'none';
  }
}

function showResults(d) {
  setStep(3);
  // Immediately refresh progress so the completed inspection shows in the dashboard
  // when the user goes back to step 1
  if (sel.chamber) fetchProgress(sel.chamber);
  const isPass = d.overall_status === 'PASS';

  const badge = document.getElementById('statusBadge');
  badge.className = 'status-badge '+(isPass?'badge-pass':'badge-fail');
  badge.textContent = (isPass?'✓ PASS':'✗ FAIL');

  document.getElementById('inspId').textContent = `Inspection #${d.inspection_id}`;

  document.getElementById('resultMeta').innerHTML = `
    <div><strong>Chamber:</strong> ${d.chamber_id}</div>
    <div><strong>Station:</strong> ${d.station} &rsaquo; ${d.part}</div>
    <div><strong>Model:</strong> ${d.model_used}</div>
    <div><strong>Detections:</strong> ${d.total_detections}${d.total_detections>0?' &nbsp;Avg conf: '+(d.confidence_avg*100).toFixed(1)+'%':''}</div>
    <div><strong>Time:</strong> ${new Date(d.timestamp).toLocaleString()}</div>`;

  document.getElementById('origImg').src  = '/images/'+d.original_image;
  document.getElementById('annotImg').src = '/images/'+d.annotated_image;

  const dc = document.getElementById('detectContent');
  if (!d.detections.length) {
    dc.innerHTML = '<div class="no-detect">✅ No defects detected — Component looks GOOD</div>';
  } else {
    let html = `<table class="detect-table">
      <thead><tr><th>#</th><th>Class / Defect</th><th>Confidence</th><th></th></tr></thead><tbody>`;
    d.detections.forEach((det,i) => {
      const pct = Math.round(det.confidence*100);
      html += `<tr>
        <td>${i+1}</td>
        <td><strong>${det.class}</strong></td>
        <td>${pct}%</td>
        <td><div class="conf-bar"><div class="conf-fill" style="width:${pct}%"></div></div></td>
      </tr>`;
    });
    html += '</tbody></table>';
    dc.innerHTML = html;
  }
}

// ─── Chamber Progress Dashboard ───────────────────────────────────────────────
function startProgressDash() {
  const ch = sel.chamber;
  const card = document.getElementById('progressCard');
  if (!ch) {
    card.style.display = 'none';
    if (_progTimer) { clearInterval(_progTimer); _progTimer = null; }
    return;
  }
  card.style.display = 'block';
  document.getElementById('pChamberLabel').textContent = ch;
  fetchProgress(ch);
  if (_progTimer) clearInterval(_progTimer);
  _progTimer = setInterval(() => fetchProgress(ch), 5000);
}

async function fetchProgress(ch) {
  try {
    const data = await fetch('/api/chamber_progress?chamber_id=' + encodeURIComponent(ch)).then(r => r.json());
    renderProgress(data);
  } catch(e) { /* silent — network may not be up */ }
}

function renderProgress(data) {
  const o = data.overall;
  document.getElementById('pOverallLabel').textContent =
    `${o.done} / ${o.total} parts inspected today  (${o.pct}%)`;

  const fill = document.getElementById('pOverallFill');
  fill.style.width = o.pct + '%';
  fill.className = 'prog-overall-fill ' +
    (o.pct >= 100 ? 'fill-green' : o.pct > 0 ? 'fill-blue' : 'fill-gray');

  document.getElementById('pUpdated').textContent =
    'Updated ' + new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'});

  const cols = document.getElementById('stationCols');
  cols.innerHTML = Object.entries(data.stations).map(([stName, st]) => {
    const isCurStation = (stName === sel.station);
    const fillCls = st.pct >= 100 ? 'fill-green' : st.pct > 0 ? 'fill-blue' : 'fill-gray';

    const partsHtml = Object.entries(st.parts).map(([pName, p]) => {
      const isCurPart = isCurStation && (pName === sel.part);
      const dotCls = !p.done ? 'dot-pending'
                   : p.last_status === 'PASS' ? 'dot-pass' : 'dot-fail';
      const badgeCls  = !p.done ? 'psb-pending'
                      : p.last_status === 'PASS' ? 'psb-pass' : 'psb-fail';
      const badgeTxt  = p.done ? p.last_status : 'pending';
      const countHtml = (p.count > 1)
        ? `<span class="part-count-txt">×${p.count}</span>` : '';
      const timeHtml  = p.last_time
        ? `<span class="part-time-txt">${p.last_time}</span>` : '';
      return `<div class="part-row${isCurPart ? ' current-part' : ''}">
        <div class="part-dot ${dotCls}"></div>
        <span class="part-name-txt" title="${pName}">${pName}</span>
        <span class="part-status-badge ${badgeCls}">${badgeTxt}</span>
        ${countHtml}${timeHtml}
      </div>`;
    }).join('');

    return `<div class="station-col${isCurStation ? ' current' : ''}">
      <div class="station-head">
        <span class="station-head-name">${stName}</span>
        <span class="station-head-count">${st.done}/${st.total}</span>
      </div>
      <div class="station-prog-bar">
        <div class="station-prog-fill ${fillCls}" style="width:${st.pct}%"></div>
      </div>
      ${partsHtml}
    </div>`;
  }).join('');
}

init();
</script>
</body>
</html>"""

# ── History Page ───────────────────────────────────────────────────────────────
HISTORY_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Inspection History</title>
<style>
:root{--blue:#2563eb;--blue-l:#eff6ff;--green:#10b981;--red:#ef4444;--gray:#6b7280;--border:#e2e8f0;--text:#1e293b;--bg:#f1f5f9}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',Tahoma,sans-serif;background:linear-gradient(135deg,#1e3a8a,#2563eb);min-height:100vh;padding:20px}
.app{max-width:1300px;margin:0 auto}
.header{text-align:center;color:#fff;padding:20px 0 28px}
.header h1{font-size:22px;font-weight:700}
.back-btn{display:inline-flex;align-items:center;gap:6px;color:rgba(255,255,255,.85);text-decoration:none;font-size:13px;font-weight:600;margin-bottom:16px;padding:7px 14px;background:rgba(255,255,255,.15);border-radius:6px;transition:background .2s}
.back-btn:hover{background:rgba(255,255,255,.25)}
.card{background:#fff;border-radius:14px;padding:24px 28px;box-shadow:0 16px 50px rgba(0,0,0,.15);margin-bottom:16px}

/* Stats */
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:16px}
@media(max-width:700px){.stats{grid-template-columns:repeat(2,1fr)}}
.stat-card{background:#fff;border-radius:12px;padding:18px 20px;text-align:center;box-shadow:0 8px 24px rgba(0,0,0,.1)}
.stat-val{font-size:34px;font-weight:800;color:var(--blue)}
.stat-val.green{color:var(--green)}
.stat-val.red{color:var(--red)}
.stat-lbl{font-size:12px;color:var(--gray);margin-top:4px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}

/* Filters */
.filters{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:20px;align-items:flex-end}
.filter-group{display:flex;flex-direction:column;gap:5px}
.filter-group label{font-size:11px;font-weight:700;color:var(--gray);text-transform:uppercase;letter-spacing:.05em}
select.filter-sel{padding:8px 32px 8px 12px;border:2px solid var(--border);border-radius:7px;font-size:13px;cursor:pointer;outline:none;color:var(--text);background:#fff;appearance:none;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='%236b7280'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' stroke-width='2' d='M19 9l-7 7-7-7'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 8px center;background-size:16px;transition:border-color .2s}
select.filter-sel:focus,select.filter-sel:hover{border-color:var(--blue)}
.filter-count{font-size:12px;color:var(--gray);align-self:flex-end;padding-bottom:9px}

/* Table */
.tbl-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th{background:var(--bg);padding:10px 12px;text-align:left;font-weight:700;color:var(--gray);font-size:11px;text-transform:uppercase;letter-spacing:.04em;position:sticky;top:0}
td{padding:10px 12px;border-bottom:1px solid var(--bg);color:var(--text);vertical-align:middle}
tr:hover td{background:#fafbff}
.badge{padding:3px 10px;border-radius:20px;font-size:11px;font-weight:700}
.badge-pass{background:#d1fae5;color:#065f46}
.badge-fail{background:#fee2e2;color:#991b1b}
.thumb{width:60px;height:45px;object-fit:cover;border-radius:5px;cursor:zoom-in;transition:transform .2s}
.thumb:hover{transform:scale(1.15);z-index:10;position:relative}
.det-pill{display:inline-block;background:var(--blue-l);color:var(--blue);border-radius:12px;padding:2px 8px;font-size:11px;font-weight:700}
.empty{text-align:center;padding:48px;color:var(--gray)}
</style>
</head>
<body>
<div class="app">
  <a href="/" class="back-btn">← Back to Inspection</a>
  <div class="header">
    <h1>📊 Inspection History</h1>
  </div>

  <!-- Stats -->
  <div class="stats" id="statsRow">
    <div class="stat-card"><div class="stat-val" id="stTotal">—</div><div class="stat-lbl">Total</div></div>
    <div class="stat-card"><div class="stat-val green" id="stPass">—</div><div class="stat-lbl">Pass</div></div>
    <div class="stat-card"><div class="stat-val red" id="stFail">—</div><div class="stat-lbl">Fail</div></div>
    <div class="stat-card"><div class="stat-val" id="stToday">—</div><div class="stat-lbl">Today</div></div>
  </div>

  <!-- Filters + Table -->
  <div class="card">
    <div class="filters">
      <div class="filter-group">
        <label>Chamber</label>
        <select class="filter-sel" id="fChamber" onchange="applyFilters()">
          <option value="">All Chambers</option>
        </select>
      </div>
      <div class="filter-group">
        <label>Station</label>
        <select class="filter-sel" id="fStation" onchange="applyFilters()">
          <option value="">All Stations</option>
          <option>Feeder</option><option>Upper</option><option>Main Line</option>
        </select>
      </div>
      <div class="filter-group">
        <label>Status</label>
        <select class="filter-sel" id="fStatus" onchange="applyFilters()">
          <option value="">All</option>
          <option value="PASS">PASS</option>
          <option value="FAIL">FAIL</option>
        </select>
      </div>
      <div class="filter-count" id="filterCount"></div>
    </div>

    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Time</th>
            <th>Chamber</th>
            <th>Station</th>
            <th>Part</th>
            <th>Status</th>
            <th>Detections</th>
            <th>Original</th>
            <th>Annotated</th>
            <th>Model</th>
          </tr>
        </thead>
        <tbody id="tblBody"></tbody>
      </table>
      <div class="empty" id="emptyMsg" style="display:none">No records match the current filter.</div>
    </div>
  </div>
</div>

<script>
let allData = [], chambers = new Set();

async function load() {
  // Stats
  const st = await fetch('/api/stats').then(r=>r.json());
  document.getElementById('stTotal').textContent = st.total;
  document.getElementById('stPass').textContent  = st.pass;
  document.getElementById('stFail').textContent  = st.fail;
  document.getElementById('stToday').textContent = st.today;

  // Config for chamber filter
  const cfg = await fetch('/api/config').then(r=>r.json());
  const fCh = document.getElementById('fChamber');
  cfg.chambers.forEach(c => {
    const o = document.createElement('option'); o.value = o.textContent = c; fCh.appendChild(o);
  });

  // Data
  allData = await fetch('/api/history?limit=500').then(r=>r.json());
  render(allData);
}

function applyFilters() {
  const ch = document.getElementById('fChamber').value;
  const st = document.getElementById('fStation').value;
  const s  = document.getElementById('fStatus').value;
  const filtered = allData.filter(r =>
    (!ch || r.chamber_id===ch) &&
    (!st || r.station===st) &&
    (!s  || r.overall_status===s)
  );
  render(filtered);
}

function render(rows) {
  const tbody = document.getElementById('tblBody');
  const empty = document.getElementById('emptyMsg');
  document.getElementById('filterCount').textContent = `Showing ${rows.length} of ${allData.length}`;

  if (!rows.length) {
    tbody.innerHTML = ''; empty.style.display='block'; return;
  }
  empty.style.display = 'none';

  tbody.innerHTML = rows.map(r => {
    const isPass = r.overall_status==='PASS';
    const badge  = `<span class="badge badge-${isPass?'pass':'fail'}">${r.overall_status}</span>`;
    const det    = r.total_detections > 0
      ? `<span class="det-pill">${r.total_detections} found</span>`
      : `<span style="color:var(--green);font-size:12px">✓ clean</span>`;
    const ts = new Date(r.timestamp).toLocaleString();
    const origThumb = r.image_path
      ? `<img class="thumb" src="/images/${r.image_path}" onclick="window.open('/images/${r.image_path}','_blank')">`
      : '—';
    const annotThumb = r.annotated_image_path
      ? `<img class="thumb" src="/images/${r.annotated_image_path}" onclick="window.open('/images/${r.annotated_image_path}','_blank')">`
      : '—';
    return `<tr>
      <td>#${r.id}</td>
      <td style="white-space:nowrap;font-size:12px">${ts}</td>
      <td>${r.chamber_id}</td>
      <td>${r.station}</td>
      <td>${r.part}</td>
      <td>${badge}</td>
      <td>${det}</td>
      <td>${origThumb}</td>
      <td>${annotThumb}</td>
      <td style="font-size:11px;color:var(--gray)">${r.model_used||'—'}</td>
    </tr>`;
  }).join('');
}

load();
</script>
</body>
</html>"""

# ── Serve pages ────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(content=MAIN_HTML)

@app.get("/history", response_class=HTMLResponse)
async def history_page():
    return HTMLResponse(content=HISTORY_HTML)

# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
