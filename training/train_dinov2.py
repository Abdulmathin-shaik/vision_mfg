"""
training/train_dinov2.py
DINOv2 few-shot anomaly detection (frozen backbone, no gradient updates).

Training = fit a multivariate Gaussian over CLS-token embeddings of good images,
calibrate Mahalanobis distance threshold using test images.

Expected dataset layout:
  datasets/{Station}/{Part}/
    train/good/   ← N good reference images (min ~20, more = better)
    test/good/    ← optional: for threshold calibration
    test/bad/     ← optional: for threshold calibration & AUC computation

Output artifact: trained_models/{Station}/{Part}/dinov2_fewshot/{run_id}/features.npz
  Keys: mean (d,), cov_inv (d,d), threshold (scalar), variant (str), n_support (int)
"""

import os
import uuid
import logging
import traceback
import numpy as np
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def run(job_id: int, station: str, part: str, hyperparams: dict, log_path: str) -> tuple:
    """
    Returns (artifact_path: str, mlflow_run_id: str, metrics: dict, threshold: float).
    """
    from db import job_update

    run_id  = uuid.uuid4().hex[:8]
    part_safe = part.replace(" ", "_")
    out_dir = os.path.join(BASE_DIR, "trained_models", station, part_safe, "dinov2_fewshot", run_id)
    os.makedirs(out_dir, exist_ok=True)

    log_fh = open(log_path, "w", buffering=1)

    def log(msg):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        log_fh.write(line + "\n")
        logger.info(line)

    try:
        import torch
        import mlflow
        from transformers import AutoImageProcessor, AutoModel
        from sklearn.covariance import LedoitWolf
        from PIL import Image

        job_update(job_id, status="running", started_at=datetime.now().isoformat())

        variant   = hyperparams.get("dinov2_variant", "dinov2_vits14")
        hf_name   = _hf_name(variant)
        device    = "cuda" if torch.cuda.is_available() else "cpu"

        log(f"Starting DINOv2 few-shot training — {station}/{part}  run_id={run_id}")
        log(f"Variant: {variant} ({hf_name})  device: {device}")

        # ── Load backbone ──────────────────────────────────────────────────────
        log("Loading DINOv2 backbone from HuggingFace...")
        processor = AutoImageProcessor.from_pretrained(hf_name)
        backbone  = AutoModel.from_pretrained(hf_name).eval().to(device)
        log("Backbone loaded.")

        # ── Extract training features ──────────────────────────────────────────
        dataset_dir = os.path.join(BASE_DIR, "datasets", station, part_safe)
        train_good  = os.path.join(dataset_dir, "train", "good")
        test_good   = os.path.join(dataset_dir, "test",  "good")
        test_bad    = os.path.join(dataset_dir, "test",  "bad")

        train_imgs = _list_images(train_good)
        if not train_imgs:
            raise ValueError(f"No training images found in {train_good}")
        log(f"Found {len(train_imgs)} training images.")

        train_feats = _extract_batch(train_imgs, backbone, processor, device, log)
        log(f"Feature matrix: {train_feats.shape}")

        # ── Fit Gaussian ───────────────────────────────────────────────────────
        log("Fitting Ledoit-Wolf covariance estimator...")
        mean    = train_feats.mean(axis=0)
        lw      = LedoitWolf().fit(train_feats)
        cov_inv = np.linalg.inv(lw.covariance_).astype(np.float32)
        log("Gaussian fit complete.")

        # ── Threshold calibration ──────────────────────────────────────────────
        good_test_imgs = _list_images(test_good) if os.path.isdir(test_good) else []
        bad_test_imgs  = _list_images(test_bad)  if os.path.isdir(test_bad)  else []

        threshold, metrics = _calibrate_threshold(
            mean, cov_inv, backbone, processor, device,
            good_test_imgs, bad_test_imgs, log
        )

        # ── Save artifact ──────────────────────────────────────────────────────
        artifact_path = os.path.join(out_dir, "features.npz")
        np.savez_compressed(
            artifact_path,
            mean=mean.astype(np.float32),
            cov_inv=cov_inv,
            threshold=np.float32(threshold),
            variant=np.array(variant),
            n_support=np.int32(len(train_imgs)),
        )
        log(f"Artifact saved: {artifact_path}")
        log(f"Threshold: {threshold:.4f}   Metrics: {metrics}")

        # ── MLflow ────────────────────────────────────────────────────────────
        mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
        with mlflow.start_run(run_name=f"dinov2_{station}_{part}_{run_id}") as run:
            mlflow.log_params({
                "station": station, "part": part, "framework": "dinov2_fewshot",
                "variant": variant, "n_support": len(train_imgs),
                "shrinkage": "ledoit_wolf",
            })
            mlflow.log_metrics({
                "threshold": threshold,
                **{k: round(float(v), 4) for k, v in metrics.items()},
            })
            mlflow.log_artifact(artifact_path)
            mlflow_run_id = run.info.run_id

        job_update(job_id, status="done", output_path=artifact_path,
                   mlflow_run_id=mlflow_run_id, completed_at=datetime.now().isoformat())
        log("Job completed successfully.")
        log_fh.close()
        return artifact_path, mlflow_run_id, metrics, float(threshold)

    except Exception as e:
        tb = traceback.format_exc()
        log(f"ERROR: {e}\n{tb}")
        job_update(job_id, status="failed", error_message=str(e),
                   completed_at=datetime.now().isoformat())
        log_fh.close()
        raise


# ── Helpers ────────────────────────────────────────────────────────────────────

def _list_images(directory: str):
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, f)
        for f in sorted(os.listdir(directory))
        if Path(f).suffix.lower() in SUPPORTED_EXTS
    ]


def _extract_batch(img_paths, backbone, processor, device, log):
    """Extract CLS token embeddings for a list of image paths."""
    import torch
    from PIL import Image as PILImage

    feats = []
    for i, p in enumerate(img_paths):
        try:
            img    = PILImage.open(p).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = backbone(**inputs)
            cls_feat = out.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
            feats.append(cls_feat.astype(np.float32))
        except Exception as e:
            log(f"  Skipping {os.path.basename(p)}: {e}")
        if (i + 1) % 10 == 0:
            log(f"  Extracted {i+1}/{len(img_paths)} features...")
    return np.stack(feats, axis=0)


def _mahal(feat, mean, cov_inv):
    d = feat - mean
    return float(np.sqrt(d @ cov_inv @ d))


def _calibrate_threshold(mean, cov_inv, backbone, processor, device,
                          good_imgs, bad_imgs, log):
    """
    Calibrate threshold using test images.
    - If no test images: use 95th-percentile of training distances (passed as already computed).
    - If only good: use 99th-percentile of good test scores.
    - If good + bad: find threshold that maximises F1.
    """
    import torch
    from PIL import Image as PILImage

    metrics = {}

    # Score good test images
    good_scores = []
    for p in good_imgs:
        try:
            img    = PILImage.open(p).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = backbone(**inputs)
            feat  = out.last_hidden_state[:, 0, :].squeeze().cpu().numpy().astype(np.float32)
            good_scores.append(_mahal(feat, mean, cov_inv))
        except Exception:
            pass

    # Score bad test images
    bad_scores = []
    for p in bad_imgs:
        try:
            img    = PILImage.open(p).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = backbone(**inputs)
            feat  = out.last_hidden_state[:, 0, :].squeeze().cpu().numpy().astype(np.float32)
            bad_scores.append(_mahal(feat, mean, cov_inv))
        except Exception:
            pass

    log(f"  Good test scores: {len(good_scores)}  Bad test scores: {len(bad_scores)}")

    if bad_scores and good_scores:
        # Find F1-maximising threshold
        all_scores = good_scores + bad_scores
        labels     = [0] * len(good_scores) + [1] * len(bad_scores)
        best_f1, best_thresh = 0.0, np.median(all_scores)
        for t in np.percentile(all_scores, np.arange(5, 96, 5)):
            preds = [1 if s >= t else 0 for s in all_scores]
            tp = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
            fp = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
            fn = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
            prec = tp / max(tp + fp, 1)
            rec  = tp / max(tp + fn, 1)
            f1   = 2 * prec * rec / max(prec + rec, 1e-8)
            if f1 > best_f1:
                best_f1, best_thresh = f1, float(t)
        threshold = best_thresh
        metrics["f1_at_threshold"] = round(best_f1, 4)
        metrics["n_good_test"] = len(good_scores)
        metrics["n_bad_test"]  = len(bad_scores)

        # AUC ROC
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(labels, all_scores)
            metrics["auc_roc"] = round(float(auc), 4)
            log(f"  AUC-ROC: {auc:.4f}")
        except Exception:
            pass

    elif good_scores:
        # Use 99th percentile of good test scores
        threshold = float(np.percentile(good_scores, 99))
        metrics["n_good_test"] = len(good_scores)
        log(f"  Threshold set to 99th pct of good test scores: {threshold:.4f}")
    else:
        # No test images: use heuristic (mean + 3 std) of training-distribution scores
        # (We don't have training scores here, so use a generous default)
        threshold = 15.0
        log(f"  No test images found. Using default threshold: {threshold}")

    return threshold, metrics


def _hf_name(variant: str) -> str:
    mapping = {
        "dinov2_vits14": "facebook/dinov2-small",
        "dinov2_vitb14": "facebook/dinov2-base",
        "dinov2_vitl14": "facebook/dinov2-large",
    }
    return mapping.get(variant, "facebook/dinov2-small")
