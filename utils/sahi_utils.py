"""
utils/sahi_utils.py
SAHI tiled inference helper utilities for Aerial Football Detector.
Wraps SAHI API so the rest of the codebase has a clean, consistent interface.
"""

import os
import yaml
import numpy as np
import cv2
from typing import Optional, List, Dict
from utils.common import setup_logger

log = setup_logger("sahi_utils")

SAHI_AVAILABLE = False
try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    SAHI_AVAILABLE = True
except ImportError:
    pass


def is_sahi_available() -> bool:
    return SAHI_AVAILABLE


def load_sahi_config(profile: str = "ball_mode",
                     config_path: str = "configs/sahi_config.yaml") -> Dict:
    """Load a named SAHI profile from sahi_config.yaml."""
    default = {
        "slice_height": 640,
        "slice_width": 640,
        "overlap_height_ratio": 0.3,
        "overlap_width_ratio": 0.3,
        "perform_standard_pred": True,
        "conf_threshold": 0.10,
        "postprocess_type": "NMSpostprocess",
        "postprocess_match_metric": "IOU",
        "postprocess_match_threshold": 0.50,
        "postprocess_class_agnostic": False,
        "verbose": 0,
    }
    if not os.path.exists(config_path):
        log.warning(f"sahi_config.yaml not found at {config_path}, using defaults")
        return default
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    profiles = {k: v for k, v in cfg.items() if isinstance(v, dict)}
    if profile not in profiles:
        log.warning(f"SAHI profile '{profile}' not found, using 'ball_mode'")
        profile = list(profiles.keys())[0]
    merged = {**default, **profiles[profile]}
    return merged


def load_sahi_model(weights: str, conf: float, imgsz: int,
                    device: str = "cpu") -> Optional["AutoDetectionModel"]:
    """
    Load a YOLO / RT-DETR model as a SAHI AutoDetectionModel.
    Returns None if SAHI is not installed.
    """
    if not SAHI_AVAILABLE:
        log.warning("SAHI not installed. pip install sahi")
        return None
    try:
        model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=weights,
            confidence_threshold=conf,
            image_size=imgsz,
            device=device,
        )
        log.info(f"SAHI model loaded: {weights}")
        return model
    except Exception as e:
        log.warning(f"Could not create SAHI model: {e}")
        return None


def sahi_infer(sahi_model, image: np.ndarray,
               sahi_cfg: Dict,
               conf_threshold: float) -> List[List[float]]:
    """
    Run SAHI sliced inference on a single BGR numpy image.

    Returns:
        List of [x1, y1, x2, y2, conf] detections.
    """
    if not SAHI_AVAILABLE or sahi_model is None:
        return []

    from PIL import Image as PILImage
    pil = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    result = get_sliced_prediction(
        pil,
        sahi_model,
        slice_height=sahi_cfg.get("slice_height", 640),
        slice_width=sahi_cfg.get("slice_width", 640),
        overlap_height_ratio=sahi_cfg.get("overlap_height_ratio", 0.3),
        overlap_width_ratio=sahi_cfg.get("overlap_width_ratio", 0.3),
        perform_standard_pred=sahi_cfg.get("perform_standard_pred", True),
        postprocess_type=sahi_cfg.get("postprocess_type", "NMSpostprocess"),
        postprocess_match_metric=sahi_cfg.get("postprocess_match_metric", "IOU"),
        postprocess_match_threshold=sahi_cfg.get("postprocess_match_threshold", 0.5),
        postprocess_class_agnostic=sahi_cfg.get("postprocess_class_agnostic", False),
        verbose=sahi_cfg.get("verbose", 0),
    )

    detections = []
    for obj in result.object_prediction_list:
        bbox = obj.bbox
        conf = obj.score.value
        if conf >= conf_threshold:
            detections.append([
                bbox.minx, bbox.miny,
                bbox.maxx, bbox.maxy,
                conf,
            ])
    return detections


def describe_sahi_setup(sahi_cfg: Dict) -> str:
    """Return a human-readable description of SAHI settings."""
    return (
        f"tiles={sahi_cfg.get('slice_height')}×{sahi_cfg.get('slice_width')}  "
        f"overlap={sahi_cfg.get('overlap_height_ratio'):.0%}  "
        f"conf={sahi_cfg.get('conf_threshold')}  "
        f"NMS_thresh={sahi_cfg.get('postprocess_match_threshold')}"
    )
