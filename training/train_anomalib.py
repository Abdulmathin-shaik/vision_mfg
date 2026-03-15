"""
training/train_anomalib.py
Anomalib training for PatchCore and EfficientAD.

Expected dataset layout:
  datasets/{Station}/{Part}/
    train/good/   ← normal reference images (required)
    test/good/    ← optional, for threshold calibration
    test/bad/     ← optional, for threshold calibration & metrics

Output artifact: trained_models/{Station}/{Part}/{algorithm}/{run_id}/
  Contains: weights/lightning/model.ckpt (+ metadata files)
"""

import os
import uuid
import logging
import traceback
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(job_id: int, station: str, part: str, hyperparams: dict, log_path: str) -> tuple:
    """
    Returns (model_dir: str, mlflow_run_id: str, metrics: dict, threshold: float).
    hyperparams must include 'algorithm': 'patchcore' or 'efficientad'.
    """
    from db import job_update

    algorithm = hyperparams.get("algorithm", "patchcore").lower()
    run_id    = uuid.uuid4().hex[:8]
    part_safe = part.replace(" ", "_")
    out_dir   = os.path.join(BASE_DIR, "trained_models", station, part_safe, algorithm, run_id)
    os.makedirs(out_dir, exist_ok=True)

    log_fh = open(log_path, "w", buffering=1)

    def log(msg: str):
        ts   = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        log_fh.write(line + "\n")
        logger.info(line)

    try:
        import torch
        import mlflow

        job_update(job_id, status="running", started_at=datetime.now().isoformat())
        log(f"Starting Anomalib {algorithm} training — {station}/{part}  run_id={run_id}")
        log(f"Hyperparams: {hyperparams}")

        dataset_dir = os.path.join(BASE_DIR, "datasets", station, part_safe)
        train_good  = os.path.join(dataset_dir, "train", "good")
        test_good   = os.path.join(dataset_dir, "test",  "good")
        test_bad    = os.path.join(dataset_dir, "test",  "bad")

        if not os.path.isdir(train_good) or not _has_images(train_good):
            raise ValueError(f"No training images found in {train_good}")

        n_train = _count_images(train_good)
        n_good  = _count_images(test_good) if os.path.isdir(test_good) else 0
        n_bad   = _count_images(test_bad)  if os.path.isdir(test_bad)  else 0
        log(f"Dataset: {n_train} train/good  {n_good} test/good  {n_bad} test/bad")

        # ── Build Anomalib datamodule ─────────────────────────────────────────
        log("Building Anomalib Folder datamodule...")
        from anomalib.data import Folder

        datamodule = Folder(
            name=f"{station}_{part_safe}",
            root=dataset_dir,
            normal_dir="train/good",
            abnormal_dir="test/bad"  if os.path.isdir(test_bad)  else None,
            normal_test_dir="test/good" if os.path.isdir(test_good) else None,
            image_size=(256, 256),
            train_batch_size=int(hyperparams.get("batch", 32)),
            eval_batch_size=int(hyperparams.get("batch", 32)),
            num_workers=0,
        )
        log("Datamodule ready.")

        # ── Instantiate model ─────────────────────────────────────────────────
        log(f"Instantiating {algorithm} model...")
        model = _build_model(algorithm, hyperparams, log)
        log("Model instantiated.")

        # ── Train ─────────────────────────────────────────────────────────────
        from anomalib.engine import Engine

        device = "gpu" if torch.cuda.is_available() else "cpu"
        log(f"Training on device: {device}")

        engine = Engine(
            default_root_dir=out_dir,
            max_epochs=int(hyperparams.get("max_epochs", 1)),  # PatchCore=1 (memory-bank); EfficientAD needs more
            accelerator=device,
            devices=1,
            logger=False,  # disable lightning logger noise; we use our own
            enable_progress_bar=False,
        )

        log("Starting engine.fit()...")
        engine.fit(model=model, datamodule=datamodule)
        log("engine.fit() completed.")

        # ── Threshold from engine.test() ──────────────────────────────────────
        metrics: dict = {}
        threshold = 0.5  # default fallback

        if n_good > 0 or n_bad > 0:
            log("Running engine.test() for threshold calibration + metrics...")
            try:
                test_results = engine.test(model=model, datamodule=datamodule)
                log(f"  test_results: {test_results}")

                if test_results and isinstance(test_results, list) and len(test_results) > 0:
                    tr = test_results[0]
                    for key in ("pixel_AUROC", "image_AUROC", "image_F1Score",
                                "AUROC", "F1Score", "pixel_F1Score"):
                        if key in tr:
                            metrics[key] = round(float(tr[key]), 4)
            except Exception as e:
                log(f"  engine.test() failed (non-fatal): {e}")

        # Extract threshold from trained model
        try:
            t = model.image_threshold.value
            threshold = float(t)
            log(f"  Threshold from model.image_threshold.value: {threshold:.4f}")
        except Exception:
            try:
                t = model.threshold.value
                threshold = float(t)
                log(f"  Threshold from model.threshold.value: {threshold:.4f}")
            except Exception:
                log(f"  Could not read model threshold; using default {threshold}")

        metrics["threshold"] = round(threshold, 4)
        log(f"Metrics: {metrics}")

        # ── Locate checkpoint ──────────────────────────────────────────────────
        model_dir = _find_checkpoint_dir(out_dir, log)
        log(f"Model dir: {model_dir}")

        # ── MLflow ────────────────────────────────────────────────────────────
        mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
        with mlflow.start_run(run_name=f"{algorithm}_{station}_{part}_{run_id}") as mlrun:
            mlflow.log_params({
                "station":    station,
                "part":       part,
                "framework":  algorithm,
                "algorithm":  algorithm,
                "max_epochs": hyperparams.get("max_epochs", 1),
                "batch":      hyperparams.get("batch", 32),
                "image_size": 256,
            })
            mlflow.log_metrics({k: round(float(v), 4) for k, v in metrics.items()})
            # Log checkpoint directory as artifact
            ckpt = os.path.join(model_dir, "weights", "lightning", "model.ckpt")
            if os.path.exists(ckpt):
                mlflow.log_artifact(ckpt)
            mlflow_run_id = mlrun.info.run_id

        job_update(job_id, status="done", output_path=model_dir,
                   mlflow_run_id=mlflow_run_id, completed_at=datetime.now().isoformat())
        log("Job completed successfully.")
        log_fh.close()
        return model_dir, mlflow_run_id, metrics, threshold

    except Exception as e:
        tb = traceback.format_exc()
        log(f"ERROR: {e}\n{tb}")
        job_update(job_id, status="failed", error_message=str(e),
                   completed_at=datetime.now().isoformat())
        log_fh.close()
        raise


# ── Helpers ────────────────────────────────────────────────────────────────────

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _has_images(directory: str) -> bool:
    if not os.path.isdir(directory):
        return False
    return any(Path(f).suffix.lower() in SUPPORTED_EXTS for f in os.listdir(directory))


def _count_images(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    return sum(1 for f in os.listdir(directory) if Path(f).suffix.lower() in SUPPORTED_EXTS)


def _build_model(algorithm: str, hyperparams: dict, log):
    """Instantiate the correct Anomalib model."""
    if algorithm == "patchcore":
        from anomalib.models import Patchcore
        backbone = hyperparams.get("backbone", "wide_resnet50_2")
        layers   = hyperparams.get("layers_list", ["layer2", "layer3"])
        if isinstance(layers, str):
            layers = [l.strip() for l in layers.split(",")]
        log(f"  PatchCore backbone={backbone}  layers={layers}")
        return Patchcore(backbone=backbone, layers_list=layers)

    elif algorithm == "efficientad":
        from anomalib.models import EfficientAd
        model_size = hyperparams.get("model_size", "small").upper()  # SMALL or MEDIUM
        log(f"  EfficientAD model_size={model_size}")
        return EfficientAd(model_size=model_size)

    else:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Use 'patchcore' or 'efficientad'.")


def _find_checkpoint_dir(out_dir: str, log) -> str:
    """
    Walk out_dir to find the deepest directory containing a model.ckpt.
    Falls back to out_dir itself if none found.
    """
    for root, dirs, files in os.walk(out_dir):
        if "model.ckpt" in files:
            # Return parent of weights/lightning/model.ckpt — i.e., the run dir
            p = Path(root)
            # Go up until we exit the "weights" subtree
            while p.name in ("lightning", "weights") and p != Path(out_dir):
                p = p.parent
            log(f"  Checkpoint found, model_dir resolved to: {p}")
            return str(p)
    log(f"  No model.ckpt found under {out_dir}; returning out_dir as model_dir")
    return out_dir
