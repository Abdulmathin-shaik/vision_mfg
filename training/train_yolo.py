"""
training/train_yolo.py
YOLO training via Ultralytics + MLflow.

Expected dataset layout:
  datasets/{Station}/{Part}/
    images/train/    ← .jpg training images
    images/val/      ← .jpg validation images
    labels/train/    ← .txt YOLO annotation files
    labels/val/
  (data.yaml is auto-generated)

Output artifact: trained_models/{Station}/{Part}/yolo/{run_id}/train/weights/best.pt
"""

import os
import uuid
import yaml
import logging
import traceback
from datetime import datetime

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(job_id: int, station: str, part: str, hyperparams: dict, log_path: str) -> tuple:
    """
    Entry point called from eng_app background thread.
    Returns (model_path: str, mlflow_run_id: str, metrics: dict).
    Writes progress to log_path continuously.
    """
    from db import job_update

    run_id  = uuid.uuid4().hex[:8]
    out_dir = os.path.join(BASE_DIR, "trained_models", station, part.replace(" ", "_"), "yolo", run_id)
    os.makedirs(out_dir, exist_ok=True)

    log_fh = open(log_path, "w", buffering=1)

    def log(msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        log_fh.write(line + "\n")
        logger.info(line)

    try:
        import mlflow
        from ultralytics import YOLO

        job_update(job_id, status="running", started_at=datetime.now().isoformat())
        log(f"Starting YOLO training — {station}/{part}  run_id={run_id}")
        log(f"Hyperparams: {hyperparams}")

        data_yaml = _ensure_data_yaml(station, part, log)
        base_model = hyperparams.get("base_model", "yolov8n.pt")
        epochs     = int(hyperparams.get("epochs", 50))
        imgsz      = int(hyperparams.get("imgsz", 640))
        batch      = int(hyperparams.get("batch", 16))
        lr0        = float(hyperparams.get("lr0", 0.01))

        mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")

        with mlflow.start_run(run_name=f"yolo_{station}_{part}_{run_id}") as run:
            mlflow.log_params({
                "station": station, "part": part, "framework": "yolo",
                "base_model": base_model, "epochs": epochs,
                "imgsz": imgsz, "batch": batch, "lr0": lr0,
            })

            log(f"Using base model: {base_model}")
            model   = YOLO(base_model)
            results = model.train(
                data     = data_yaml,
                epochs   = epochs,
                imgsz    = imgsz,
                batch    = batch,
                lr0      = lr0,
                project  = out_dir,
                name     = "train",
                exist_ok = True,
                verbose  = True,
            )

            best_pt = os.path.join(out_dir, "train", "weights", "best.pt")
            log(f"Training done. Best weights: {best_pt}")

            metrics = {}
            try:
                rd = results.results_dict
                metrics = {
                    "mAP50":    round(float(rd.get("metrics/mAP50(B)",    0)), 4),
                    "mAP50_95": round(float(rd.get("metrics/mAP50-95(B)", 0)), 4),
                    "precision":round(float(rd.get("metrics/precision(B)", 0)), 4),
                    "recall":   round(float(rd.get("metrics/recall(B)",   0)), 4),
                }
            except Exception:
                pass

            mlflow.log_metrics(metrics)
            if os.path.exists(best_pt):
                mlflow.log_artifact(best_pt)
            log(f"Metrics: {metrics}")

            mlflow_run_id = run.info.run_id

        job_update(job_id, status="done", output_path=best_pt,
                   mlflow_run_id=mlflow_run_id, completed_at=datetime.now().isoformat())
        log("Job completed successfully.")
        log_fh.close()
        return best_pt, mlflow_run_id, metrics, 0.25   # threshold=conf_threshold

    except Exception as e:
        tb = traceback.format_exc()
        log(f"ERROR: {e}\n{tb}")
        job_update(job_id, status="failed", error_message=str(e),
                   completed_at=datetime.now().isoformat())
        log_fh.close()
        raise


def _ensure_data_yaml(station: str, part: str, log) -> str:
    """Generate data.yaml for Ultralytics training if it doesn't exist."""
    part_safe  = part.replace(" ", "_")
    dataset_dir = os.path.join(BASE_DIR, "datasets", station, part_safe)
    yaml_path   = os.path.join(dataset_dir, "data.yaml")

    if os.path.exists(yaml_path):
        log(f"Using existing data.yaml: {yaml_path}")
        return yaml_path

    # Auto-generate: treat any subdirectory under train/ as a class
    train_img_dir = os.path.join(dataset_dir, "images", "train")
    val_img_dir   = os.path.join(dataset_dir, "images", "val")
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir,   exist_ok=True)

    # Classes: read from labels or default to ["defect"]
    classes = ["defect"]
    classes_file = os.path.join(dataset_dir, "classes.txt")
    if os.path.exists(classes_file):
        with open(classes_file) as f:
            classes = [l.strip() for l in f if l.strip()]

    data = {
        "path":  dataset_dir,
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(classes),
        "names": classes,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(data, f)

    log(f"Generated data.yaml: {yaml_path}  classes={classes}")
    return yaml_path
