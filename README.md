# Manufacturing Vision Inspection System

## Setup

### 1. Install dependencies
```bash
pip install fastapi uvicorn ultralytics pillow python-multipart
```

### 2. Place your model(s)

**Default fallback** — copy your existing model here:
```
vision_mfg/best.pt          ← used if no part-specific model is found
```

**Part-specific models** — place in `models/` folder:
```
models/
  feeder_tv.pt
  feeder_cathode.pt
  feeder_turbo.pt
  upper_gas_ring.pt
  upper_elec_conn.pt
  upper_dome.pt
  mainline_ac_box.pt
```
If a part-specific model doesn't exist, the app automatically falls back to `best.pt`.

### 3. Run
```bash
cd vision_mfg
python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open: http://localhost:8000

---

## User Flow

1. **Select** → Chamber (500001 CH-A … 500010 CH-C), Station, Part
2. **Capture** → Use camera (select device from dropdown) or upload a photo
3. **Results** → Pass/Fail badge, side-by-side original + annotated image, detection table

---

## Storage

| What | Where |
|------|-------|
| Database (IDs, counts, metadata) | `inspections.db` |
| Inspection photos | `inspection_results/{chamber_id}/` |
| Original image | `…/{timestamp}_{station}_{part}_{uid}_orig.jpg` |
| Annotated image | `…/{timestamp}_{station}_{part}_{uid}_annot.jpg` |

---

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Main inspection UI |
| `GET /history` | History page |
| `GET /api/config` | Chamber/station/part config |
| `GET /api/history` | History JSON (supports `?chamber=`, `?station=`, `?status=`) |
| `GET /api/stats` | Total/pass/fail/today counts |
| `POST /inspect` | Run inspection (multipart: file, chamber_id, station, part) |
| `GET /images/{path}` | Serve saved images |
| `GET /health` | Health check |

---

## PASS / FAIL Logic

- **FAIL** = any detection above 0.25 confidence (defect found)
- **PASS** = zero detections (part is clean)

_Engineering side will add per-class pass/fail rules and configurable thresholds._
