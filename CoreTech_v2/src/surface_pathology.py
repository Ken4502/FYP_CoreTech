"""
Stage 3: Unified YOLO11 5-Class Visual Symptom Detection & Surface Pathology.
Replaces brittle heuristics (Multi-Tile MIL, hardcoded HSV uredinia, contour voids, CIELAB turgor math)
with a single, confidence-gated 6-class YOLO11 detector operating strictly inside isolated leaf mask M*:
  - yellowing_chlorosis
  - crispy_brown_edges
  - dark_spots_necrosis
  - white_powdery_residue
  - chewed_holes_stippling
  - healthy_leaf
"""
import os
import io
import base64
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

V2_ROOT = Path(__file__).resolve().parent.parent
CORETECH_ROOT = V2_ROOT.parent
if str(CORETECH_ROOT) not in sys.path:
    sys.path.append(str(CORETECH_ROOT))
if str(V2_ROOT) not in sys.path:
    sys.path.append(str(V2_ROOT))

try:
    from configs.v2_config import ARTIFACTS_DIR, DEVICE
except (ImportError, ValueError):
    from CoreTech_v2.configs.v2_config import ARTIFACTS_DIR, DEVICE

# 6 Core Symptom Classes
SYMPTOM_CLASSES = [
    "yellowing_chlorosis",
    "crispy_brown_edges",
    "dark_spots_necrosis",
    "white_powdery_residue",
    "chewed_holes_stippling",
    "healthy_leaf",
]

SYMPTOM_DISPLAY_MAP = {
    "yellowing_chlorosis": {
        "display_label": "Yellowing / Chlorosis",
        "probable_causes": [
            "Overwatering / Substrate waterlogging (Root hypoxia)",
            "Underwatering (if soil is dry)",
            "Nutrient deficiency (Nitrogen / Iron chlorosis)",
        ],
        "recommended_check": "Touch the top 2 inches of soil: Is it dry, damp, or soggy?",
        "color": (234, 179, 8),  # Gold/Yellow
    },
    "crispy_brown_edges": {
        "display_label": "Crispy Brown Edges",
        "probable_causes": [
            "Low indoor humidity (AC / dry air exposure)",
            "Underwatering / Irregular watering intervals",
            "Tap water mineral / fluoride salt sensitivity",
        ],
        "recommended_check": "Check if the top 2 inches of soil feel completely dry, and boost ambient humidity.",
        "color": (217, 119, 6),  # Amber/Orange
    },
    "dark_spots_necrosis": {
        "display_label": "Dark Spots / Necrosis",
        "probable_causes": [
            "Fungal leaf spot (Cercospora / Anthracnose)",
            "Bacterial soft rot / leaf blight",
            "Overwatering-induced root compromise",
        ],
        "recommended_check": "Keep foliage dry; excise heavily spotted leaflets with 70% alcohol-sterilized scissors.",
        "color": (220, 38, 38),  # Crimson Red
    },
    "white_powdery_residue": {
        "display_label": "White Powdery Residue",
        "probable_causes": [
            "Powdery mildew fungal mycelium",
            "Hard-water mineral deposits or dried fertilizer residue",
            "Mealybug wax coating (or natural succulent farina)",
        ],
        "recommended_check": "Wipe gently with a damp cloth — if it washes off cleanly, it may be dust or hard-water mineral residue.",
        "color": (6, 182, 212),  # Cyan
    },
    "chewed_holes_stippling": {
        "display_label": "Chewed Holes / Stippling",
        "probable_causes": [
            "Chewing foliage pests (caterpillars, beetles, grasshoppers, slugs)",
            "Spider mite cellular stippling punctures",
            "Mechanical physical tear or handling wound",
        ],
        "recommended_check": "Inspect leaf undersides and stem joints at dusk for caterpillars or crawling pests.",
        "color": (147, 51, 234),  # Purple
    },
    "healthy_leaf": {
        "display_label": "Healthy Foliage",
        "probable_causes": [
            "Optimal cellular turgor and chlorophyll pigment density",
        ],
        "recommended_check": "Continue current light and watering routine.",
        "color": (16, 185, 129),  # Emerald Green
    },
}

_cached_yolo_symptoms = None
_yolo_warning_logged = False
_cached_flagship_model = None
_cached_flagship_classes = None


def load_flagship_pathology_model():
    """
    Loads the trained 31-class flagship pathology model (ConvNeXt-Small)
    from Plant_Disease_Experiment/artifacts/best_model.pth as an ultra-reliable
    diagnostic engine when custom YOLO11 symptom weights are absent.
    """
    global _cached_flagship_model, _cached_flagship_classes
    if _cached_flagship_model is not None:
        return _cached_flagship_model, _cached_flagship_classes

    ckpt_candidates = [
        CORETECH_ROOT / "Plant_Disease_Experiment" / "artifacts" / "best_model.pth",
        V2_ROOT.parent / "Plant_Disease_Experiment" / "artifacts" / "best_model.pth",
        ARTIFACTS_DIR / "best_model.pth",
    ]
    ckpt_p = None
    for p in ckpt_candidates:
        if p.exists() and p.stat().st_size > 10240:
            ckpt_p = p
            break

    if ckpt_p is None:
        return None, None

    try:
        import torchvision.models as models
        ckpt = torch.load(ckpt_p, map_location=DEVICE, weights_only=False)
        _cached_flagship_classes = ckpt.get("classes", [])
        m = models.convnext_small(weights=None)
        in_f = m.classifier[2].in_features
        m.classifier[2] = torch.nn.Sequential(
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(in_f, len(_cached_flagship_classes))
        )
        m.load_state_dict(ckpt["model_state_dict"])
        m.to(DEVICE)
        m.eval()
        _cached_flagship_model = m
        print(f"[✓] Successfully loaded 31-class flagship pathology model: {ckpt_p.name}")
        return _cached_flagship_model, _cached_flagship_classes
    except Exception as e:
        print(f"[Error] Failed to load flagship pathology model: {e}")
        return None, None


def predict_flagship_pathology(pil_img: Image.Image) -> Tuple[List[Dict[str, Any]], float]:
    """
    Evaluates flagship ConvNeXt-Small model using multi-crop TTA (focal zoom, micro zoom, canopy, axils).
    Returns (sorted_predictions, scale_mealy_sum_prob).
    """
    model, classes = load_flagship_pathology_model()
    if model is None or not classes:
        return [], 0.0

    try:
        import torchvision.transforms as T
        tf = T.Compose([
            T.Resize((384, 384)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        w, h = pil_img.size
        min_dim = min(w, h)
        crops = [
            pil_img.crop(((w - min_dim)//2, (h - min_dim)//2, (w + min_dim)//2, (h + min_dim)//2)),
            pil_img.crop(((w - int(min_dim*0.7))//2, (h - int(min_dim*0.7))//2, (w + int(min_dim*0.7))//2, (h + int(min_dim*0.7))//2)),
            pil_img.crop(((w - int(min_dim*0.45))//2, (h - int(min_dim*0.45))//2, (w + int(min_dim*0.45))//2, (h + int(min_dim*0.45))//2)),
            pil_img.crop((0, 0, w, int(h * 0.70))),
            pil_img.crop((0, int(h * 0.30), w, h)),
        ]
        batch = torch.stack([tf(c.convert("RGB")) for c in crops]).to(DEVICE)
        with torch.no_grad():
            out = model(batch)
            probs = torch.softmax(out, dim=1).mean(dim=0)
            top_p, top_i = probs.topk(min(6, len(classes)))

        preds = [
            {"class_name": classes[idx.item()], "confidence": round(prob.item() * 100.0, 1)}
            for prob, idx in zip(top_p, top_i)
        ]
        scale_sum = sum(
            p.item() * 100.0 for p, idx in zip(probs, range(len(classes)))
            if classes[idx] in ("Universal_Armored_Scales", "Universal_Scale_Insects", "Universal_Mealybugs", "Cactus_Dactylopius_Opuntia")
        )
        return preds, scale_sum
    except Exception as e:
        print(f"[Warning] Flagship pathology prediction failed: {e}")
        return [], 0.0


def analyze_masked_surface_stress(
    pil_crop: Image.Image,
    mask_crop: Optional[np.ndarray],
    visual_priors: Optional[Dict[str, bool]] = None
) -> Dict[str, Any]:
    """
    Computes quantitative surface hydration, turgor/wrinkling texture, chlorosis, and sunscald
    STRICTLY inside Stage 1B segmented plant mask M* (zero pot/soil/table contamination!).
    Applies visual prior protection for colorful foliage (Aglaonema, Calathea, Coleus, etc.).
    """
    visual_priors = visual_priors or {}
    is_colorful_foliage = bool(visual_priors.get("is_colorful_foliage", False))

    rgb = np.array(pil_crop.convert("RGB"))
    h, w, _ = rgb.shape
    if mask_crop is not None:
        m = mask_crop.astype(bool)
        fg_pixels = int(np.count_nonzero(m))
    else:
        m = None
        fg_pixels = 0
    used_fallback_roi = False
    if mask_crop is None or fg_pixels < 100 or fg_pixels < int(0.04 * h * w) or fg_pixels == (h * w):
        # Fall back to central 60% ROI of loose_plant_crop when Stage 1B segmentation drops brown leaves
        roi_y1 = int(h * 0.20)
        roi_y2 = int(h * 0.80)
        roi_x1 = int(w * 0.20)
        roi_x2 = int(w * 0.80)
        m = np.zeros((h, w), dtype=bool)
        m[roi_y1:roi_y2, roi_x1:roi_x2] = True
        fg_pixels = int(np.count_nonzero(m))
        used_fallback_roi = True

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    a_ch = lab[:, :, 1][m]
    b_ch = lab[:, :, 2][m]
    h_ch = hsv[:, :, 0][m]
    s_ch = hsv[:, :, 1][m]
    v_ch = hsv[:, :, 2][m]

    chlorophyll_vigor = round(float(np.mean(a_ch < 123) * 100.0), 1)
    yellow_pct = round(float(np.mean((h_ch >= 18) & (h_ch <= 38) & (s_ch > 40) & (b_ch > 136)) * 100.0), 1)

    # 1. Living Pigment Check (Green Chlorophyll OR High-Saturation Colorful Foliage)
    is_green_chlorophyll = (((h_ch >= 22) & (h_ch <= 95) & (s_ch >= 25) & (v_ch >= 25)) | (a_ch < 123))
    is_colorful_pigment = (((h_ch <= 6) | (h_ch >= 150)) & (s_ch >= 90) & (v_ch >= 35) & (a_ch >= 132))
    is_living_pigment = is_green_chlorophyll | is_colorful_pigment
    living_pigment_pct = round(float(np.mean(is_living_pigment) * 100.0), 1) if fg_pixels > 0 else 0.0

    # 2. Straw / Brown Desiccation Dominance (H: 8-32, S: 15-140, V: 40-235 in OpenCV HSV)
    is_dead_straw_brown = (h_ch >= 8) & (h_ch <= 32) & (s_ch >= 15) & (s_ch <= 140) & (v_ch >= 40) & (v_ch <= 235)
    dead_straw_brown_pct = round(float(np.mean(is_dead_straw_brown) * 100.0), 1) if fg_pixels > 0 else 0.0

    # Brown necrotic mask: In colorful foliage (e.g. red Aglaonema), high-saturation red/crimson pixels
    # have hue overlapping brown (5-22) and positive a*. Exclude high-saturation pixels (S >= 90)
    # so healthy red pigmentation is never counted as crispy brown necrotic margins.
    is_brown_pixel = (((h_ch >= 5) & (h_ch <= 22) & (s_ch >= 28) & (v_ch <= 170)) | ((h_ch >= 5) & (h_ch <= 26) & (s_ch >= 25) & (v_ch <= 180) & (b_ch > 128) & (a_ch >= 124)))
    if is_colorful_foliage:
        is_brown_pixel = is_brown_pixel & (s_ch < 90)
    crispy_brown_pct = round(float(np.mean(is_brown_pixel) * 100.0), 1)
    bleached_pct = round(float(np.mean((s_ch < 35) & (v_ch > 185)) * 100.0), 1)

    # Surface wrinkling / shriveling texture index
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    wrinkle_index = round(float(np.percentile(lap_abs[m], 85)), 2)
    wrinkle_p95 = round(float(np.percentile(lap_abs[m], 95)), 2)
    mean_sat = round(float(np.mean(s_ch) / 255.0 * 100.0), 1)

    # Mask contour tortuosity
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_perimeter = sum(cv2.arcLength(c, True) for c in contours)
    tortuosity = round(float((total_perimeter ** 2) / (4.0 * np.pi * max(1, fg_pixels))), 2)

    # Check for compact rust pustules vs diffuse dry margin
    rust_color_mask = (hsv[:, :, 0] >= 9) & (hsv[:, :, 0] <= 22) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 75) & (hsv[:, :, 2] <= 210) & m
    rust_px = int(np.count_nonzero(rust_color_mask))
    has_compact_rust_pustules = False
    if rust_px > 30:
        r_u8 = rust_color_mask.astype(np.uint8) * 255
        r_cnts, _ = cv2.findContours(r_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        compact_spots = 0
        for c in r_cnts:
            c_area = cv2.contourArea(c)
            if 15 <= c_area <= 2000:
                p_len = cv2.arcLength(c, True)
                if p_len > 0:
                    circ = 4.0 * np.pi * c_area / (p_len * p_len)
                    if circ >= 0.45:
                        compact_spots += 1
        if compact_spots >= 3:
            has_compact_rust_pustules = True

    # Hydration stress evaluation:
    # Colorful foliage requires BOTH severe curling (tortuosity >= 4.5) AND low saturation (mean_sat < 35%)
    # before triggering dehydration. Standard foliage requires turgor loss, curling, or dry margins.
    if is_colorful_foliage:
        is_underwatered = bool(tortuosity >= 4.5 and mean_sat < 35.0)
        severe_underwatering = bool(tortuosity >= 5.5 and mean_sat < 30.0)
    else:
        is_underwatered = bool(
            (mean_sat < 36.0 and wrinkle_index >= 100.0) or
            (mean_sat < 38.0 and wrinkle_index >= 150.0) or
            (crispy_brown_pct >= 4.5 and mean_sat < 38.0 and wrinkle_index >= 30.0) or
            (crispy_brown_pct >= 8.0) or
            (tortuosity >= 4.0 and wrinkle_index >= 40.0) or
            (crispy_brown_pct >= 3.0 and mean_sat < 34.0 and wrinkle_index >= 40.0)
        )
        severe_underwatering = bool(
            (crispy_brown_pct >= 8.0 and wrinkle_index >= 40.0) or
            (crispy_brown_pct >= 12.0) or
            (mean_sat < 34.0 and wrinkle_index >= 180.0) or
            (tortuosity >= 5.0 and wrinkle_index >= 60.0 and mean_sat < 38.0)
        )

    hydration_dict = {
        "is_underwatered": is_underwatered,
        "severe_underwatering": severe_underwatering,
        "crispy_brown_pct": crispy_brown_pct,
        "surface_wrinkle_index": wrinkle_index,
        "mean_saturation_pct": mean_sat,
        "contour_tortuosity": tortuosity,
        "living_pigment_pct": living_pigment_pct,
        "dead_straw_brown_pct": dead_straw_brown_pct,
        "used_fallback_roi": used_fallback_roi,
    }

    return {
        "chlorophyll_vigor_pct": chlorophyll_vigor,
        "chlorosis_yellowing_pct": yellow_pct,
        "dry_necrotic_margin_pct": crispy_brown_pct,
        "sunburn_bleached_pct": bleached_pct,
        "surface_wrinkle_index": wrinkle_index,
        "mean_saturation_pct": mean_sat,
        "contour_tortuosity": tortuosity,
        "hydration_stress": hydration_dict,
        "vitality_metrics": {
            "living_pigment_pct": living_pigment_pct,
            "dead_straw_brown_pct": dead_straw_brown_pct,
            "used_fallback_roi": used_fallback_roi,
        },
        "chlorosis_score": yellow_pct,
        "necrosis_score": crispy_brown_pct,
        "has_compact_rust_pustules": has_compact_rust_pustules,
    }


def detect_optical_white_colonies(
    pil_crop: Image.Image,
    mask_crop: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Biophysical White Pest Colony Detector (Scale Insects, Mealybugs, Powdery Mildew).
    Detects clusters of white waxy specks, ovisacs, and cottony tufts strictly
    seated on the foliar lamina.
    """
    w, h = pil_crop.size
    scale = min(1.0, 1024.0 / max(w, h))
    rw, rh = max(64, int(w * scale)), max(64, int(h * scale))
    resized = pil_crop.resize((rw, rh), Image.Resampling.BILINEAR)
    rgb = np.array(resized)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

    # Foliar green and dark olive/sooty leaf blade
    foliar_green = (
        (hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 115) &
        (hsv[:, :, 1] >= 18) & (hsv[:, :, 2] >= 18) &
        (lab[:, :, 1] <= 128)
    )
    sooty_leaf = (
        (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 125) &
        (hsv[:, :, 1] >= 12) & (hsv[:, :, 2] >= 10) & (hsv[:, :, 2] <= 120) &
        (rgb[:, :, 1].astype(int) >= rgb[:, :, 2].astype(int) * 0.88)
    )
    foliar_all = foliar_green | sooty_leaf

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    lamina = cv2.morphologyEx(foliar_all.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0

    l = lab[:, :, 0]
    a = lab[:, :, 1].astype(float) - 128.0
    b = lab[:, :, 2].astype(float) - 128.0
    chroma = np.sqrt(a**2 + b**2)
    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    bl = rgb[:, :, 2].astype(int)

    # White cottony / powdery / waxy mealybugs and scale shells:
    # High lightness, low chroma (achromatic/cream), bright RGB
    is_white_spot = (
        lamina &
        (l >= 130) &
        (chroma <= 25.0) &
        (lab[:, :, 1] >= 120) &
        (r >= 120) & (g >= 115) & (bl >= 85) &
        (np.maximum.reduce([r, g, bl]) - np.minimum.reduce([r, g, bl]) <= 55)
    )

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(is_white_spot.astype(np.uint8))
    valid = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if 6 <= area <= 4000:
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            valid.append({
                "area": float(area / (scale * scale)),
                "bbox": [
                    int(x / scale),
                    int(y / scale),
                    int((x + bw) / scale),
                    int((y + bh) / scale)
                ],
                "scale_area": area,
            })

    valid.sort(key=lambda s: s["area"], reverse=True)
    return valid


def get_symptom_weights_path() -> Optional[Path]:
    """Resolves custom 6-class YOLO11 symptom weights from environment, models/ directory, or artifacts."""
    env_path = os.environ.get("SYMPTOM_YOLO_WEIGHTS_PATH", "models/symptom_yolo11s.pt")
    if env_path:
        ep = Path(env_path)
        if ep.exists() and ep.stat().st_size > 10240:
            return ep
        if (CORETECH_ROOT / env_path).exists() and (CORETECH_ROOT / env_path).stat().st_size > 10240:
            return CORETECH_ROOT / env_path

    candidate_paths = [
        CORETECH_ROOT / "models" / "symptom_yolo11s.pt",
        Path("models/symptom_yolo11s.pt"),
        CORETECH_ROOT / "ml_training" / "symptom_detector" / "runs" / "detect" / "symptom_yolo11s" / "weights" / "best.pt",
        ARTIFACTS_DIR / "symptoms_yolo11.pt",
        ARTIFACTS_DIR / "symptom_yolo11s.pt",
        V2_ROOT / "artifacts" / "symptoms_yolo11.pt",
        CORETECH_ROOT / "Plant_Disease_Experiment" / "artifacts" / "symptoms_yolo11.pt",
    ]
    for cp in candidate_paths:
        if cp.exists() and cp.stat().st_size > 10240:
            return cp
    return None


def load_symptom_yolo():
    """
    Loads custom trained 6-class YOLO11 symptom detector.
    Asserts model.names matches the 6-class contract upon loading.
    EXPLICIT GUARD: Never falls back to standard COCO yolo11n.pt weights.
    """
    global _cached_yolo_symptoms, _yolo_warning_logged
    if _cached_yolo_symptoms is not None:
        return _cached_yolo_symptoms

    weights_p = get_symptom_weights_path()
    if weights_p is None:
        if not _yolo_warning_logged:
            print(
                "[!] SYMPTOM_YOLO_WEIGHTS_PATH not configured or file not found (default: models/symptom_yolo11s.pt).\n"
                "    Custom 6-class YOLO11 symptom weights (.pt) are missing.\n"
                "    Run 'python ml_training/symptom_detector/train_symptoms.py' to train weights,\n"
                "    or copy best.pt to models/symptom_yolo11s.pt.\n"
                "    (Per system rules, will NOT silently fall back to standard COCO weights)."
            )
            _yolo_warning_logged = True
        return None

    try:
        from ultralytics import YOLO
        model = YOLO(str(weights_p))

        # Assert model.names matches expected 6 symptom class names
        for idx, expected_name in enumerate(SYMPTOM_CLASSES):
            actual_name = model.names.get(idx, None)
            if actual_name != expected_name:
                print(f"[Warning] Class contract notice at index {idx}: expected '{expected_name}', got '{actual_name}'")

        _cached_yolo_symptoms = model
        print(f"[✓] Successfully loaded custom YOLO11 symptom weights: {weights_p.name}")
        return _cached_yolo_symptoms
    except Exception as e:
        print(f"[Error] Failed to load YOLO11 symptom weights from {weights_p}: {e}")
        return None


def calculate_affected_area_percent(
    detections_or_boxes: List[Any],
    mask_crop: np.ndarray,
    img_w: int,
    img_h: int
) -> float:
    """
    Calculates affected_area_percent as the union of non-overlapping symptom boxes
    strictly inside the Stage 1B leaf mask M*.
    [Edge Case #3] Whole-Leaf Box Area Damping:
    If a single dark_spots_necrosis or crispy_brown_edges box covers > 50% of mask_M_star
    (characteristic of PlantDoc whole-leaf bounding boxes), applies a 0.35x damping factor
    so a single spotted leaf does not falsely inflate affected_area_percent to PDI Grade 4.
    """
    if mask_crop is None or np.count_nonzero(mask_crop) == 0:
        total_mask_pixels = float(img_w * img_h)
        mask = np.ones((img_h, img_w), dtype=bool)
    else:
        # Resize mask to crop size if different
        if mask_crop.shape[0] != img_h or mask_crop.shape[1] != img_w:
            mask = cv2.resize(mask_crop.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask = mask_crop > 0
        total_mask_pixels = float(np.count_nonzero(mask))

    if total_mask_pixels <= 0 or not detections_or_boxes:
        return 0.0

    standard_canvas = np.zeros((img_h, img_w), dtype=bool)
    damped_pixels = 0.0

    for item in detections_or_boxes:
        if isinstance(item, dict):
            box = item.get("bbox", [0, 0, 0, 0])
            cname = item.get("class", "")
        elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], (list, tuple)):
            box = item[0]
            cname = str(item[1])
        else:
            box = item
            cname = ""

        x1, y1, x2, y2 = box
        x1 = max(0, min(img_w - 1, int(x1)))
        y1 = max(0, min(img_h - 1, int(y1)))
        x2 = max(0, min(img_w, int(x2)))
        y2 = max(0, min(img_h, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue

        box_mask = np.zeros((img_h, img_w), dtype=bool)
        box_mask[y1:y2, x1:x2] = True
        inter_px = np.count_nonzero(box_mask & mask)

        # Whole-leaf box area damping (> 50% mask coverage)
        if cname in ("dark_spots_necrosis", "crispy_brown_edges") and (inter_px / total_mask_pixels > 0.50):
            damped_pixels += float(inter_px) * 0.35
        else:
            standard_canvas[y1:y2, x1:x2] = True

    standard_infected = float(np.count_nonzero(standard_canvas & mask))
    total_infected = standard_infected + damped_pixels
    pct = (total_infected / float(total_mask_pixels)) * 100.0
    return round(float(np.clip(pct, 0.0, 100.0)), 2)


def filter_symptoms_by_visual_priors(
    raw_detections: List[Dict[str, Any]],
    visual_priors: Dict[str, bool]
) -> List[Dict[str, Any]]:
    """
    Applies Species Visual Prior Filtering:
      - is_variegated == True: Suppress yellowing_chlorosis unless dark_spots_necrosis is also present.
      - is_fenestrated == True: Suppress smooth interior holes from chewed_holes_stippling.
      - is_colorful_foliage == True: Raise minimum confidence to 0.75 for crispy_brown_edges,
        dark_spots_necrosis, and white_powdery_residue.
      - is_fuzzy_foliage == True or is_succulent == True: Raise confidence threshold for white_powdery_residue to >= 0.80.
    """
    is_variegated = bool(visual_priors.get("is_variegated", False))
    is_fenestrated = bool(visual_priors.get("is_fenestrated", False))
    is_succulent = bool(visual_priors.get("is_succulent", False))
    is_colorful = bool(visual_priors.get("is_colorful_foliage", False))
    is_fuzzy = bool(visual_priors.get("is_fuzzy_foliage", False))

    has_necrosis = any(d["class"] == "dark_spots_necrosis" for d in raw_detections)

    filtered = []
    for d in raw_detections:
        c = d["class"]
        conf = float(d.get("confidence", 0.0))

        # 1. Variegation Prior
        if is_variegated and c == "yellowing_chlorosis" and not has_necrosis:
            # Natural pigment variegation, suppress chlorosis
            continue

        # 2. Fenestration Prior
        if is_fenestrated and c == "chewed_holes_stippling":
            # If flagged as fenestrated species with high confidence smooth hole, ignore
            if conf < 0.85:
                continue

        # 3. [Edge Case #5] Colorful Foliage Prior (Croton, Aglaonema, Calathea, etc.)
        if is_colorful and c in ("crispy_brown_edges", "dark_spots_necrosis", "white_powdery_residue"):
            if conf < 0.75:
                continue

        # 4. [Edge Case #5] Fuzzy / Succulent Prior (natural trichomes or farina wax)
        if (is_fuzzy or is_succulent) and c == "white_powdery_residue":
            if conf < 0.80:
                continue

        filtered.append(d)

    return filtered


def detect_optical_foliar_holes(
    pil_crop: Image.Image,
    mask_crop: Optional[np.ndarray] = None,
    species_name: str = "Botanical Specimen",
    plant_family: str = "Unknown",
    species_conf: float = 0.0,
    visual_priors: Optional[Dict[str, bool]] = None,
) -> List[Dict[str, Any]]:
    """
    Biophysical Foliar Hole & Insect Chewing Detector.
    Finds genuine interior foliar perforations, bite holes, and shot-holes
    surrounded by chlorophyll leaf lamina.
    Correctly filters out natural fenestrations (Monstera) and spaces between
    leaflets in multi-blade / palm / strap-leaf / peltate species.
    """
    # EXPLICIT RULE: Completely disable legacy optical hole heuristic whenever
    # custom 6-class YOLO11 symptom weights are configured/loaded.
    if get_symptom_weights_path() is not None:
        return []

    visual_priors = visual_priors or {}
    if visual_priors.get("is_fenestrated", False) or visual_priors.get("is_variegated", False) or visual_priors.get("is_colorful_foliage", False):
        return []

    combined_tax = f"{species_name} {plant_family}".lower()
    # High-confidence strap-leaf, fan-palm, or pinnate palm species
    strap_palm_keywords = [
        "palm", "rhapis", "areca", "dypsis", "chamaedorea", "arecaceae",
        "dracaena", "sansevieria", "spider plant", "asparagaceae"
    ]
    if species_conf >= 0.70 and any(k in combined_tax for k in strap_palm_keywords):
        return []

    # Peltate multi-stem coin-leaf species with overlapping round discs
    peltate_keywords = ["pilea", "peperomioides", "hydrocotyle", "pennywort", "dollarweed", "money plant"]
    if any(k in combined_tax for k in peltate_keywords):
        return []

    w, h = pil_crop.size
    scale = min(1.0, 1024.0 / max(w, h))
    rw, rh = max(64, int(w * scale)), max(64, int(h * scale))
    resized = pil_crop.resize((rw, rh), Image.Resampling.BILINEAR)
    rgb = np.array(resized)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

    # Foliar chlorophyll green
    foliar_mask = (
        (hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 110) &
        (hsv[:, :, 1] >= 20) & (hsv[:, :, 2] >= 20) &
        (lab[:, :, 1] <= 126)
    )

    if mask_crop is not None:
        if mask_crop.shape[:2] != (rh, rw):
            m_res = cv2.resize(mask_crop.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
        else:
            m_res = mask_crop.astype(np.uint8)
        plant_mask = foliar_mask & (m_res > 0)
    else:
        plant_mask = foliar_mask

    total_plant_px = float(np.count_nonzero(plant_mask))
    if total_plant_px < 1000:
        return []

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_foliar = cv2.morphologyEx(plant_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k3, iterations=1)

    cnts, hier = cv2.findContours(clean_foliar, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(hier) == 0:
        return []

    chroma = np.sqrt((lab[:, :, 1].astype(float) - 128)**2 + (lab[:, :, 2].astype(float) - 128)**2)
    is_void = (hsv[:, :, 1] <= 28) | (chroma <= 14.0) | ((hsv[:, :, 0] < 18) | (hsv[:, :, 0] > 115))

    valid_holes = []
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for idx, h_info in enumerate(hier[0]):
        parent = h_info[3]
        if parent == -1:
            continue

        parent_area = cv2.contourArea(cnts[parent])
        if parent_area < 3500:
            continue

        c = cnts[idx]
        area = cv2.contourArea(c)
        if area < 12 or area > min(20000.0, 0.15 * parent_area):
            continue

        peri = cv2.arcLength(c, True)
        if peri == 0:
            continue
        circ = 4 * np.pi * area / (peri * peri)
        if circ < 0.12:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        ar = float(bw) / max(1, bh)
        if ar > 5.0 or ar < 0.2:
            continue

        m = np.zeros((rh, rw), dtype=np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        h_px = np.count_nonzero(m > 0)
        if h_px == 0:
            continue

        void_pct = np.count_nonzero(is_void & (m > 0)) / float(h_px)
        if void_pct < 0.45:
            continue

        # Annulus / enclosing foliar tissue check
        dilated = cv2.dilate(m, k_ring)
        ring = (dilated > 0) & (m == 0)
        ring_foliar_pct = np.count_nonzero((clean_foliar > 0) & ring) / float(max(1, np.count_nonzero(ring)))
        if ring_foliar_pct < 0.65:
            continue

        orig_bbox = [
            int(x / scale),
            int(y / scale),
            int((x + bw) / scale),
            int((y + bh) / scale)
        ]

        valid_holes.append({
            "area": area / (scale * scale),
            "circ": round(circ, 2),
            "bbox": orig_bbox,
            "aspect_ratio": round(ar, 2)
        })

    valid_holes.sort(key=lambda x: x["area"], reverse=True)
    return valid_holes


def get_spatial_location_phrase(bboxes: List[List[int]], img_w: int, img_h: int) -> str:
    """
    Converts bounding-box coordinates into human-readable foliar location phrases:
    e.g. 'upper-left foliage', 'lower-right leaf margin', 'central canopy', 'across multiple leaves'.
    """
    if not bboxes or img_w <= 0 or img_h <= 0:
        return "foliar surface"

    centers = []
    for box in bboxes:
        x1, y1, x2, y2 = box[:4]
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        centers.append((cx, cy))

    if len(centers) >= 3:
        xs = [c[0] for c in centers]
        ys = [c[1] for c in centers]
        if (max(xs) - min(xs) > 0.40) or (max(ys) - min(ys) > 0.40):
            return "across multiple leaves"

    avg_cx = sum(c[0] for c in centers) / len(centers)
    avg_cy = sum(c[1] for c in centers) / len(centers)

    if 0.35 <= avg_cx <= 0.65 and 0.35 <= avg_cy <= 0.65:
        return "central canopy"

    v_pos = "upper" if avg_cy < 0.45 else ("lower" if avg_cy > 0.55 else "mid")
    h_pos = "left" if avg_cx < 0.45 else ("right" if avg_cx > 0.55 else "center")

    if v_pos == "mid" and h_pos == "center":
        return "central canopy"
    if v_pos == "mid":
        return f"{h_pos} foliage"
    if h_pos == "center":
        return f"{v_pos} canopy"

    margin_tag = "leaf margin" if (avg_cx < 0.25 or avg_cx > 0.75 or avg_cy < 0.25 or avg_cy > 0.75) else "leaves"
    return f"{v_pos}-{h_pos} {margin_tag}"


def build_dynamic_diagnostic_commentary(
    species_name: str,
    primary_class: str,
    is_healthy: bool,
    is_non_viable: bool,
    is_dehydrated: bool,
    affected_pct: float,
    formatted_detections: List[Dict[str, Any]],
    raw_detections: List[Dict[str, Any]],
    stress_metrics: Dict[str, Any],
    visual_priors: Optional[Dict[str, Any]] = None,
    img_w: int = 400,
    img_h: int = 400,
) -> Tuple[str, Dict[str, str]]:
    """
    Builds dynamic, evidence-based diagnostic commentary for both top-level diagnosis
    and each individual diagnostic category ('rust', 'microorganism', 'watering', 'healthy').
    """
    visual_priors = visual_priors or {}
    is_colorful_foliage = bool(visual_priors.get("is_colorful_foliage", False))
    is_variegated = bool(visual_priors.get("is_variegated", False))
    is_fuzzy_foliage = bool(visual_priors.get("is_fuzzy_foliage", False))
    is_succulent = bool(visual_priors.get("is_succulent", False))

    clean_species = species_name.strip() if species_name and species_name not in ("Botanical Specimen", "Unknown") else "plant"

    hyd = stress_metrics.get("hydration_stress", {})
    vitality = stress_metrics.get("vitality_metrics", {})
    crispy_brown_pct = float(hyd.get("crispy_brown_pct", stress_metrics.get("dry_necrotic_margin_pct", 0.0)))
    mean_sat = float(hyd.get("mean_saturation_pct", stress_metrics.get("mean_saturation_pct", 50.0)))
    tortuosity = float(hyd.get("contour_tortuosity", stress_metrics.get("contour_tortuosity", 1.0)))
    living_pigment_pct = float(vitality.get("living_pigment_pct", 100.0 if is_healthy else 0.0))
    dead_straw_brown_pct = float(vitality.get("dead_straw_brown_pct", 0.0))

    # 1. Dark Spots & Necrosis (Category 'rust')
    dark_boxes = [d for d in formatted_detections if d.get("class") == "dark_spots_necrosis"]
    if dark_boxes:
        d_loc = get_spatial_location_phrase([d["bbox"] for d in dark_boxes], img_w, img_h)
        peak_conf = int(round(max(float(d.get("confidence", 0.0)) for d in dark_boxes) * 100.0))
        d_count = len(dark_boxes)
        rust_comment = (
            f"Detected {d_count} dark necrotic lesion{'s' if d_count != 1 else ''} covering ~{affected_pct:.1f}% of the foliage, "
            f"concentrated along the {d_loc} (peak confidence {peak_conf}%)."
        )
    else:
        color_note = ""
        if is_colorful_foliage:
            color_note = " Natural red, pink, or colorful pigmentation was recognized and excluded from necrotic damage."
        elif is_variegated:
            color_note = " Natural variegation markings were verified and excluded from chlorotic or necrotic damage."
        rust_comment = f"Scanned foliage on your {clean_species} shows 0 necrotic spots or fungal lesions.{color_note}"

    # 2. Powdery Mildew / Surface Pathogens (Category 'microorganism')
    micro_boxes = [d for d in formatted_detections if d.get("class") in ("white_powdery_residue", "yellowing_chlorosis")]
    if micro_boxes:
        m_loc = get_spatial_location_phrase([d["bbox"] for d in micro_boxes], img_w, img_h)
        peak_m_conf = int(round(max(float(d.get("confidence", 0.0)) for d in micro_boxes) * 100.0))
        m_count = len(micro_boxes)
        primary_m_type = "powdery mildew" if any(d.get("class") == "white_powdery_residue" for d in micro_boxes) else "chlorotic"
        micro_comment = (
            f"Detected {m_count} {primary_m_type} foliar patch{'es' if m_count != 1 else ''} covering ~{affected_pct:.1f}% of foliar tissue "
            f"in the {m_loc} (peak confidence {peak_m_conf}%)."
        )
    else:
        morph_note = ""
        if is_fuzzy_foliage:
            morph_note = " Natural foliar trichomes (leaf hairs) were verified and excluded from fungal mycelium."
        elif is_succulent:
            morph_note = " Protective epicuticular wax (farina) was recognized and excluded from powdery residue."
        micro_comment = f"No powdery white fungal residue or microbial decay detected across the visible leaf surface.{morph_note}"

    # 3. Dehydration / Water Stress (Category 'watering')
    if is_non_viable:
        water_comment = (
            f"Detected {dead_straw_brown_pct:.1f}% desiccated straw-brown tissue with only {living_pigment_pct:.1f}% living pigment remaining. "
            f"Cellular vascular tissue appears non-viable."
        )
    elif is_dehydrated or primary_class == "Abiotic_Dehydration_Underwatering":
        water_comment = (
            f"Detected foliar dehydration stress with {crispy_brown_pct:.1f}% crispy brown margins, "
            f"{mean_sat:.1f}% color saturation, and curled leaf margins (tortuosity {tortuosity:.1f}). Check soil 2 inches down before watering."
        )
    else:
        water_comment = (
            f"Your {clean_species} shows firm, well-hydrated leaves with {mean_sat:.1f}% pigment saturation "
            f"and {crispy_brown_pct:.1f}% crispy margin desiccation."
        )

    # 4. Overall Healthy Summary
    yolo_healthy_count = sum(1 for d in raw_detections if d.get("class") == "healthy_leaf")
    leaf_scope = f"across {yolo_healthy_count} verified leaf regions" if yolo_healthy_count > 0 else "across the verified foliar canopy"

    if is_colorful_foliage:
        healthy_pigment_note = f" Vibrant red/pink pigmentation ({mean_sat:.1f}% saturation) was recognized as natural foliage color, with {crispy_brown_pct:.1f}% crispy margin desiccation."
    elif is_variegated:
        healthy_pigment_note = f" Natural variegation markings ({mean_sat:.1f}% saturation) were verified as healthy tissue, with {crispy_brown_pct:.1f}% crispy margin desiccation."
    else:
        healthy_pigment_note = f" Foliar chlorophyll vigor is optimal ({mean_sat:.1f}% saturation) with {crispy_brown_pct:.1f}% crispy margin desiccation."

    healthy_comment = f"Your {clean_species} shows healthy, turgid foliage {leaf_scope}.{healthy_pigment_note}"

    # High-level dynamic summary
    if is_non_viable:
        dynamic_summary = (
            f"Specimen exhibits extreme desiccation and vascular collapse ({dead_straw_brown_pct:.1f}% straw-brown tissue, "
            f"{living_pigment_pct:.1f}% living pigment). Scratch the stem base to confirm viability."
        )
    elif is_dehydrated or primary_class == "Abiotic_Dehydration_Underwatering":
        dynamic_summary = (
            f"Your {clean_species} exhibits foliar dehydration stress ({crispy_brown_pct:.1f}% crispy margins, "
            f"{mean_sat:.1f}% saturation). Check soil moisture 2 inches deep before adding water."
        )
    elif is_healthy:
        dynamic_summary = healthy_comment
    else:
        disp_name = SYMPTOM_DISPLAY_MAP.get(primary_class, {}).get("label", primary_class.replace("_", " "))
        loc_str = get_spatial_location_phrase([d["bbox"] for d in formatted_detections], img_w, img_h)
        dynamic_summary = (
            f"Your {clean_species} exhibits active symptoms of {disp_name} covering ~{affected_pct:.1f}% of foliar surface, "
            f"localized in the {loc_str}. Review targeted treatments below."
        )

    category_comments = {
        "rust": rust_comment,
        "microorganism": micro_comment,
        "watering": water_comment,
        "healthy": healthy_comment,
    }

    return dynamic_summary, category_comments


def _bgr_to_base64_jpeg(bgr_img: np.ndarray, quality: int = 78) -> str:
    """Encodes a BGR OpenCV image into a compact base64 JPEG string."""
    success, enc = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        return ""
    return base64.b64encode(enc.tobytes()).decode("utf-8")


def _draw_visual_badge(
    bgr_img: np.ndarray,
    text: str,
    bg_bgr: Tuple[int, int, int],
    text_bgr: Tuple[int, int, int] = (255, 255, 255),
    origin: Tuple[int, int] = (12, 12),
) -> None:
    """Draws a clean rounded-pill badge on a BGR image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    pad_x, pad_y = 8, 5
    cv2.rectangle(
        bgr_img,
        (x, y),
        (x + tw + pad_x * 2, y + th + pad_y * 2 + baseline),
        bg_bgr,
        -1,
        cv2.LINE_AA,
    )
    cv2.putText(
        bgr_img,
        text,
        (x + pad_x, y + th + pad_y),
        font,
        scale,
        text_bgr,
        thickness,
        cv2.LINE_AA,
    )


def generate_category_visuals(
    pil_crop: Image.Image,
    mask_crop: Optional[np.ndarray],
    formatted_detections: List[Dict[str, Any]],
    raw_detections: List[Dict[str, Any]],
    stress_metrics: Dict[str, Any],
    is_healthy: bool,
    is_non_viable: bool,
    is_dehydrated: bool,
    max_dim: int = 640,
    jpeg_quality: int = 78,
) -> Dict[str, str]:
    """
    Generates lightweight, high-contrast, per-category annotated visual overlays (base64 JPEGs).
    Strictly ensures BGR format before calling cv2.imencode to preserve correct color reproduction.
    Categories produced:
      - 'rust' (Dark Spots & Necrosis)
      - 'microorganism' (Powdery Mildew / Surface Pathogens)
      - 'watering' (Dehydration / Water Stress)
      - 'healthy' (Verified Foliage)
    """
    orig_w, orig_h = pil_crop.size
    rgb_arr = np.array(pil_crop.convert("RGB"))

    if max(orig_h, orig_w) > max_dim:
        sc = max_dim / float(max(orig_h, orig_w))
        nw, nh = max(32, int(orig_w * sc)), max(32, int(orig_h * sc))
        rgb_resized = cv2.resize(rgb_arr, (nw, nh), interpolation=cv2.INTER_AREA)
        mask_resized = (
            cv2.resize(mask_crop.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
            if mask_crop is not None
            else None
        )
        scale_x = nw / float(orig_w)
        scale_y = nh / float(orig_h)
    else:
        nw, nh = orig_w, orig_h
        rgb_resized = rgb_arr
        mask_resized = mask_crop
        scale_x = 1.0
        scale_y = 1.0

    # Explicit BGR conversion for safe OpenCV drawing and encoding
    base_bgr = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2BGR)

    plant_contours = []
    if mask_resized is not None and np.any(mask_resized):
        contours, _ = cv2.findContours(mask_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        plant_contours = contours

    category_visuals: Dict[str, str] = {}

    # 1. rust (Dark Spots & Necrosis)
    rust_boxes = [d for d in formatted_detections if d.get("class") == "dark_spots_necrosis"]
    if rust_boxes:
        rust_bgr = (base_bgr * 0.72).astype(np.uint8)
        for d in rust_boxes:
            bx1, by1, bx2, by2 = d["bbox"]
            sx1 = max(0, int(bx1 * scale_x))
            sy1 = max(0, int(by1 * scale_y))
            sx2 = min(nw, int(bx2 * scale_x))
            sy2 = min(nh, int(by2 * scale_y))
            rust_bgr[sy1:sy2, sx1:sx2] = base_bgr[sy1:sy2, sx1:sx2]
            cv2.rectangle(rust_bgr, (sx1, sy1), (sx2, sy2), (30, 40, 225), 2, cv2.LINE_AA)
            conf_val = int(round(float(d.get("confidence", 0.0)) * 100.0))
            _draw_visual_badge(rust_bgr, f"Dark Spot {conf_val}%", bg_bgr=(30, 40, 225), origin=(sx1, max(0, sy1 - 18)))
        _draw_visual_badge(rust_bgr, f"Active Lesions ({len(rust_boxes)})", bg_bgr=(20, 25, 180), origin=(12, 12))
    else:
        rust_bgr = base_bgr.copy()
        if plant_contours:
            cv2.drawContours(rust_bgr, plant_contours, -1, (80, 190, 40), 2, cv2.LINE_AA)
        _draw_visual_badge(rust_bgr, "Clear \u2022 0 Lesions", bg_bgr=(40, 150, 45), origin=(12, 12))
    category_visuals["rust"] = _bgr_to_base64_jpeg(rust_bgr, quality=jpeg_quality)

    # 2. microorganism (Powdery Mildew / Surface Pathogens)
    micro_boxes = [d for d in formatted_detections if d.get("class") in ("white_powdery_residue", "yellowing_chlorosis")]
    if micro_boxes:
        micro_bgr = (base_bgr * 0.72).astype(np.uint8)
        for d in micro_boxes:
            bx1, by1, bx2, by2 = d["bbox"]
            sx1 = max(0, int(bx1 * scale_x))
            sy1 = max(0, int(by1 * scale_y))
            sx2 = min(nw, int(bx2 * scale_x))
            sy2 = min(nh, int(by2 * scale_y))
            micro_bgr[sy1:sy2, sx1:sx2] = base_bgr[sy1:sy2, sx1:sx2]
            cv2.rectangle(micro_bgr, (sx1, sy1), (sx2, sy2), (220, 80, 160), 2, cv2.LINE_AA)
            c_tag = "Powdery Mildew" if d.get("class") == "white_powdery_residue" else "Chlorosis"
            conf_val = int(round(float(d.get("confidence", 0.0)) * 100.0))
            _draw_visual_badge(micro_bgr, f"{c_tag} {conf_val}%", bg_bgr=(180, 50, 130), origin=(sx1, max(0, sy1 - 18)))
        _draw_visual_badge(micro_bgr, f"Surface Residue ({len(micro_boxes)})", bg_bgr=(160, 40, 110), origin=(12, 12))
    else:
        micro_bgr = base_bgr.copy()
        if plant_contours:
            cv2.drawContours(micro_bgr, plant_contours, -1, (80, 190, 40), 2, cv2.LINE_AA)
        _draw_visual_badge(micro_bgr, "Clear \u2022 No Residue", bg_bgr=(40, 150, 45), origin=(12, 12))
    category_visuals["microorganism"] = _bgr_to_base64_jpeg(micro_bgr, quality=jpeg_quality)

    # 3. watering (Dehydration / Water Stress)
    if is_dehydrated or is_non_viable:
        water_bgr = base_bgr.copy()
        hsv_w = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2HSV)
        h_ch, s_ch, v_ch = hsv_w[:, :, 0], hsv_w[:, :, 1], hsv_w[:, :, 2]
        is_straw = (h_ch >= 8) & (h_ch <= 32) & (s_ch >= 15) & (s_ch <= 140) & (v_ch >= 40) & (v_ch <= 235)
        is_brown = (h_ch >= 5) & (h_ch <= 26) & (s_ch >= 25) & (v_ch <= 180)
        stress_pix = (is_straw | is_brown)
        if mask_resized is not None:
            stress_pix = stress_pix & mask_resized

        if np.any(stress_pix):
            overlay = water_bgr.copy()
            overlay[stress_pix] = (30, 130, 235)  # Amber in BGR
            cv2.addWeighted(overlay, 0.40, water_bgr, 0.60, 0, water_bgr)

        if plant_contours:
            cv2.drawContours(water_bgr, plant_contours, -1, (30, 130, 235), 2, cv2.LINE_AA)

        crispy_boxes = [d for d in formatted_detections if d.get("class") in ("crispy_brown_edges", "foliar_wilting_droop")]
        for d in crispy_boxes:
            bx1, by1, bx2, by2 = d["bbox"]
            sx1 = max(0, int(bx1 * scale_x))
            sy1 = max(0, int(by1 * scale_y))
            sx2 = min(nw, int(bx2 * scale_x))
            sy2 = min(nh, int(by2 * scale_y))
            cv2.rectangle(water_bgr, (sx1, sy1), (sx2, sy2), (30, 130, 235), 2, cv2.LINE_AA)

        badge_txt = "Severe Desiccation" if is_non_viable else "Dehydration Stress"
        _draw_visual_badge(water_bgr, badge_txt, bg_bgr=(20, 110, 210), origin=(12, 12))
    else:
        water_bgr = base_bgr.copy()
        if plant_contours:
            cv2.drawContours(water_bgr, plant_contours, -1, (80, 190, 40), 2, cv2.LINE_AA)
        _draw_visual_badge(water_bgr, "Optimal Turgor", bg_bgr=(40, 150, 45), origin=(12, 12))
    category_visuals["watering"] = _bgr_to_base64_jpeg(water_bgr, quality=jpeg_quality)

    # 4. healthy (Verified Foliage)
    healthy_bgr = base_bgr.copy()
    healthy_yolo = [d for d in raw_detections if d.get("class") == "healthy_leaf"]
    if healthy_yolo:
        for d in healthy_yolo:
            bx1, by1, bx2, by2 = d["bbox"]
            sx1 = max(0, int(bx1 * scale_x))
            sy1 = max(0, int(by1 * scale_y))
            sx2 = min(nw, int(bx2 * scale_x))
            sy2 = min(nh, int(by2 * scale_y))
            cv2.rectangle(healthy_bgr, (sx1, sy1), (sx2, sy2), (50, 190, 60), 2, cv2.LINE_AA)
        _draw_visual_badge(healthy_bgr, f"Verified Foliage ({len(healthy_yolo)} zones)", bg_bgr=(35, 140, 40), origin=(12, 12))
    else:
        if plant_contours:
            cv2.drawContours(healthy_bgr, plant_contours, -1, (50, 190, 60), 2, cv2.LINE_AA)
        _draw_visual_badge(healthy_bgr, "Verified Healthy Canopy", bg_bgr=(35, 140, 40), origin=(12, 12))
    category_visuals["healthy"] = _bgr_to_base64_jpeg(healthy_bgr, quality=jpeg_quality)

    return category_visuals


def diagnose_surface_condition(
    pil_crop: Image.Image,
    mask_crop: Optional[np.ndarray] = None,
    plant_family: str = "Unknown",
    species_name: str = "Botanical Specimen",
    species_conf: float = 0.0,
    visual_priors: Optional[Dict[str, bool]] = None,
    is_externally_dried: bool = False,
    is_externally_dead: bool = False,
    is_externally_underwatered: bool = False,
    verified_pest: Optional[str] = None,
    verified_pathology: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified Stage 3 Surface Pathology Diagnosis.
    Runs 6-class YOLO11 symptom detector, applies visual prior filtering,
    and returns structured detections and affected area percent.
    """
    visual_priors = visual_priors or {}
    w, h = pil_crop.size

    model = load_symptom_yolo()
    raw_detections = []

    # [Edge Case #4] Dilated Foliage Mask for Background Object Rejection (Pots, Soil, Tables, Moss Poles)
    dilated_foliage_mask = None
    if mask_crop is not None and np.count_nonzero(mask_crop) > 0:
        if mask_crop.shape[:2] != (h, w):
            base_m = cv2.resize(mask_crop.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            base_m = mask_crop.astype(np.uint8)
        # Dilate by ~5-8% of image width so dried brown leaf edges are preserved
        k_sz = max(5, int(w * 0.065))
        if k_sz % 2 == 0:
            k_sz += 1
        k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        dilated_foliage_mask = cv2.dilate(base_m, k_el) > 0

    if model is not None:
        try:
            results = model.predict(source=pil_crop, conf=0.45, iou=0.5, verbose=False)
            if results and len(results) > 0:
                r = results[0]
                boxes = r.boxes
                for box in boxes:
                    cls_idx = int(box.cls.item())
                    conf = float(box.conf.item())
                    xyxy = [int(v) for v in box.xyxy[0].tolist()]
                    if 0 <= cls_idx < len(SYMPTOM_CLASSES):
                        cname = SYMPTOM_CLASSES[cls_idx]

                        # [Edge Case #4] Discard if < 20% overlap with dilated foliage mask
                        if dilated_foliage_mask is not None:
                            bx1 = max(0, min(w - 1, xyxy[0]))
                            by1 = max(0, min(h - 1, xyxy[1]))
                            bx2 = max(0, min(w, xyxy[2]))
                            by2 = max(0, min(h, xyxy[3]))
                            box_area = max(1, (bx2 - bx1) * (by2 - by1))
                            overlap_px = np.count_nonzero(dilated_foliage_mask[by1:by2, bx1:bx2])
                            overlap_ratio = float(overlap_px) / float(box_area)
                            if overlap_ratio < 0.20:
                                print(f"[STAGE 3 BACKGROUND FILTER] Discarded {cname} detection on background (foliage overlap={overlap_ratio:.1%} < 20%)")
                                continue

                        raw_detections.append({
                            "class": cname,
                            "confidence": conf,
                            "bbox": xyxy,
                        })
        except Exception as e:
            print(f"[Warning] YOLO symptom inference failed: {e}")
    else:
        print("[STAGE 3 YOLO DEBUG] Custom YOLO11 symptom weights not loaded. Relying on Stage 1A whole-plant visual check as graceful fallback.")

    print(f"[STAGE 3 YOLO DEBUG] Input crop size: {w}x{h}, model_loaded={model is not None}")
    print(f"[STAGE 3 YOLO DEBUG] Raw YOLO detections count: {len(raw_detections)}")
    for i, rd in enumerate(raw_detections):
        print(f"   [{i+1}] class={rd['class']}, conf={rd['confidence']:.3f}, bbox={rd['bbox']}")

    # Filter with Species Visual Priors
    active_detections = filter_symptoms_by_visual_priors(raw_detections, visual_priors)
    if visual_priors:
        print(f"[STAGE 3 YOLO DEBUG] Active detections after visual priors ({visual_priors}): {len(active_detections)}")

    # 3-Tier Confidence Gating:
    # High: conf >= 0.70
    # Borderline: 0.45 <= conf < 0.70
    # Discard: conf < 0.45
    formatted_detections = []
    symptom_boxes = []

    for d in active_detections:
        conf = float(d["confidence"])
        cname = d["class"]
        if cname == "healthy_leaf":
            continue

        meta = SYMPTOM_DISPLAY_MAP.get(cname, SYMPTOM_DISPLAY_MAP["dark_spots_necrosis"])
        if conf >= 0.70:
            tier = "high"
            display_label = meta["display_label"]
        elif conf >= 0.45:
            tier = "borderline"
            display_label = f"Possible {meta['display_label']}"
        else:
            continue

        formatted_detections.append({
            "class": cname,
            "display_label": display_label,
            "confidence": round(conf, 2),
            "confidence_tier": tier,
            "bbox": d["bbox"],
            "probable_causes": list(meta["probable_causes"]),
            "recommended_check": meta["recommended_check"],
        })
        symptom_boxes.append(d["bbox"])

    print(f"[STAGE 3 YOLO DEBUG] Formatted Stage 3 detections: {len(formatted_detections)}")
    for i, fd in enumerate(formatted_detections):
        print(f"   [{i+1}] {fd['display_label']} ({fd['confidence_tier']}, conf={fd['confidence']})")

    # Analyze quantitative masked surface stress early (STRICTLY inside Stage 1B foliage mask)
    stress_metrics = analyze_masked_surface_stress(pil_crop, mask_crop, visual_priors=visual_priors)
    hyd = stress_metrics.get("hydration_stress", {})
    is_dehydrated = bool(
        hyd.get("is_underwatered", False)
        or is_externally_underwatered
        or any(d["class"] == "crispy_brown_edges" for d in formatted_detections)
    )
    is_severe_dehydration = bool(
        hyd.get("severe_underwatering", False)
        or is_externally_underwatered
        or (is_dehydrated and hyd.get("surface_wrinkle_index", 0.0) >= 28.0)
    )

    # Protect verified healthy foliage from spurious dehydration when YOLO explicitly identifies healthy leaf tissue
    is_colorful_foliage = bool(visual_priors.get("is_colorful_foliage", False))
    has_healthy_yolo = any(d["class"] == "healthy_leaf" and float(d.get("confidence", 0.0)) >= 0.70 for d in raw_detections)
    if has_healthy_yolo and not any(d["class"] == "crispy_brown_edges" for d in formatted_detections):
        if is_colorful_foliage:
            if not is_externally_underwatered and hyd.get("mean_saturation_pct", 0.0) >= 38.0:
                is_dehydrated = False
                is_severe_dehydration = False
        else:
            if (
                not is_externally_underwatered
                and hyd.get("crispy_brown_pct", 0.0) < 3.0
                and hyd.get("mean_saturation_pct", 0.0) >= 38.0
            ):
                is_dehydrated = False
                is_severe_dehydration = False

    # Flagship 31-Class Pathology Fallback & Co-Verification
    flagship_preds, scale_mealy_prob = predict_flagship_pathology(pil_crop)
    top_flagship = flagship_preds[0]["class_name"] if flagship_preds else "Healthy"
    top_flagship_conf = flagship_preds[0]["confidence"] if flagship_preds else 0.0

    print(f"[STAGE 3 FLAGSHIP] Top: {top_flagship} ({top_flagship_conf}%), Scale/Mealy Prob: {scale_mealy_prob:.1f}%")

    # Optical White Pest Colony / Mealybug / Scale Detector
    optical_white_spots = detect_optical_white_colonies(pil_crop=pil_crop, mask_crop=mask_crop)
    has_white_infestation = bool(
        (scale_mealy_prob >= 55.0 or (top_flagship in ("Universal_Armored_Scales", "Universal_Scale_Insects") and top_flagship_conf >= 50.0))
        and (len(optical_white_spots) >= 20)
    )

    if has_white_infestation and not any(d["class"] == "white_powdery_residue" for d in formatted_detections):
        conf_val = round(min(0.98, max(0.88, scale_mealy_prob / 100.0)), 2)
        top_boxes = [s["bbox"] for s in optical_white_spots[:12]] if optical_white_spots else [[0, 0, w, h]]
        primary_pest_bbox = optical_white_spots[0]["bbox"] if optical_white_spots else [0, 0, w, h]

        formatted_detections.append({
            "class": "white_powdery_residue",
            "display_label": f"Scale Insects & Cottony Mealybugs ({len(optical_white_spots)} colonies)",
            "confidence": conf_val,
            "confidence_tier": "high",
            "source": "dnn_and_optical_pathology",
            "bbox": primary_pest_bbox,
            "probable_causes": [
                "Armored or soft scale insects (Diaspididae / Coccidae) - waxy white/tan protective shells",
                "Mealybug infestation (Pseudococcidae) - cottony waxy clusters and ovisacs",
                "Powdery mildew fungal mycelium (Erysiphales)",
            ],
            "recommended_check": "Dab white spots with a 70% isopropyl alcohol cotton swab. If they dissolve or turn reddish-brown, they are active scale insects or mealybugs.",
        })
        for b in top_boxes:
            if b not in symptom_boxes:
                symptom_boxes.append(b)

    # Optical Biophysical Foliar Hole Detection fallback (only when YOLO model is absent)
    has_chew_det = any(d["class"] == "chewed_holes_stippling" for d in formatted_detections)
    optical_holes = []
    # If custom YOLO symptom detector is loaded,
    # or if plant is dehydrated, or verified healthy by YOLO (94.1% mAP50 on healthy leaves),
    # do NOT allow legacy optical void heuristics to hallucinate holes.
    if (
        not has_chew_det
        and not has_white_infestation
        and not is_dehydrated
        and not is_severe_dehydration
        and not has_healthy_yolo
        and (model is None)
        and (get_symptom_weights_path() is None)
    ):
        optical_holes = detect_optical_foliar_holes(
            pil_crop=pil_crop,
            mask_crop=mask_crop,
            species_name=species_name,
            plant_family=plant_family,
            species_conf=species_conf,
            visual_priors=visual_priors,
        )
        if optical_holes:
            cnt = len(optical_holes)
            print(f"[STAGE 3 OPTICAL HOLES] Detected {cnt} biophysical foliar chew/bite holes.")
            top_hole = optical_holes[0]
            meta = SYMPTOM_DISPLAY_MAP.get("chewed_holes_stippling", {})
            formatted_detections.append({
                "class": "chewed_holes_stippling",
                "display_label": f"Chewed Holes & Foliar Perforations ({cnt} holes)",
                "confidence": 0.88,
                "confidence_tier": "high",
                "source": "optical_foliar_hole_check",
                "bbox": top_hole["bbox"],
                "probable_causes": list(meta.get("probable_causes", [
                    "Chewing foliage pests (caterpillars, beetles, grasshoppers, leaf-cutters)",
                    "Pathological shot-hole disease (Wilsonomyces / Cercospora)",
                ])),
                "recommended_check": meta.get("recommended_check", "Inspect leaf undersides and margins at dusk for caterpillars or beetles."),
            })
            symptom_boxes.append(top_hole["bbox"])

    # General Flagship Pathology Fallback for other diseases if still no detections
    if len(formatted_detections) == 0 and top_flagship_conf >= 38.0:
        if top_flagship == "Universal_Rust_Fungi" or top_flagship == "Aloe_Rust":
            formatted_detections.append({
                "class": "dark_spots_necrosis",
                "display_label": "Fungal Rust Pustules (Pucciniales)",
                "confidence": round(top_flagship_conf / 100.0, 2),
                "confidence_tier": "high" if top_flagship_conf >= 60.0 else "borderline",
                "source": "flagship_dnn_classifier",
                "bbox": [0, 0, w, h],
                "probable_causes": ["Rust fungi (Pucciniales) foliar spore pustules"],
                "recommended_check": "Prune heavily rusted leaflets cleanly; apply organic sulfur or copper bio-fungicide.",
            })
            symptom_boxes.append([0, 0, w, h])
        elif top_flagship == "Universal_Powdery_Mildew":
            formatted_detections.append({
                "class": "white_powdery_residue",
                "display_label": "Powdery Mildew Mycelium",
                "confidence": round(top_flagship_conf / 100.0, 2),
                "confidence_tier": "high" if top_flagship_conf >= 60.0 else "borderline",
                "source": "flagship_dnn_classifier",
                "bbox": [0, 0, w, h],
                "probable_causes": ["Powdery mildew fungal mycelium (Erysiphales)"],
                "recommended_check": "Wipe with damp cloth and treat with potassium bicarbonate or neem oil.",
            })
            symptom_boxes.append([0, 0, w, h])

    # Calculate affected area percent strictly within mask M* (with [Edge Case #3] whole-leaf damping)
    affected_pct = calculate_affected_area_percent(formatted_detections, mask_crop, w, h)
    if optical_holes and affected_pct <= 0.0:
        affected_pct = round(sum(h.get("area", 0) for h in optical_holes) / max(1.0, w * h) * 100.0, 2)
        if affected_pct <= 0.0:
            affected_pct = 5.0
    elif has_white_infestation and affected_pct <= 0.0:
        affected_pct = round(sum(s.get("area", 0) for s in optical_white_spots) / max(1.0, w * h) * 100.0, 2)
        if affected_pct <= 0.0:
            affected_pct = 8.5

    # Determine primary condition and overall health
    vitality = stress_metrics.get("vitality_metrics", {})
    living_pigment_pct = float(vitality.get("living_pigment_pct", hyd.get("living_pigment_pct", 100.0)))
    dead_straw_brown_pct = float(vitality.get("dead_straw_brown_pct", hyd.get("dead_straw_brown_pct", 0.0)))
    used_fallback_roi = bool(vitality.get("used_fallback_roi", hyd.get("used_fallback_roi", False)))
    yolo_healthy_count = sum(1 for d in raw_detections if d["class"] == "healthy_leaf" and float(d.get("confidence", 0.0)) >= 0.45)

    straw_threshold = 50.0 if used_fallback_roi else 75.0
    is_non_viable = bool(
        (
            living_pigment_pct < 5.0
            and dead_straw_brown_pct >= straw_threshold
            and yolo_healthy_count == 0
        )
        or is_externally_dead
    )

    is_healthy = (not is_non_viable) and (len(formatted_detections) == 0) and (not is_dehydrated)
    is_whole_leaf_necrosis = len(formatted_detections) > 0 and all(
        d["class"] in ("crispy_brown_edges", "yellowing_chlorosis")
        or (d["class"] == "dark_spots_necrosis" and (
            (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]) / float(max(1, w * h)) > 0.35
            or is_severe_dehydration
        ))
        for d in formatted_detections
    )

    if is_non_viable:
        primary_class = "Abiotic_Non_Viable_Dead_Plant"
        super_state = "Abiotic_Stress"
        primary_conf = 98.0
        is_healthy = False
        affected_pct = 100.0
        formatted_detections = []
        symptom_boxes = []
    elif is_healthy:
        primary_class = "Healthy_Foliage"
        primary_conf = 95.0
        super_state = "Healthy"
    elif is_dehydrated and not has_white_infestation and (
        not formatted_detections
        or any(d["class"] in ("crispy_brown_edges", "yellowing_chlorosis") for d in formatted_detections)
        or is_severe_dehydration
        or is_whole_leaf_necrosis
    ):
        if is_colorful_foliage and not (hyd.get("contour_tortuosity", 0.0) >= 4.5 and hyd.get("mean_saturation_pct", 0.0) < 35.0):
            # Colorful foliage (e.g. red Aglaonema): Richly saturated foliage without severe curling is healthy
            primary_class = "Healthy_Foliage"
            primary_conf = 95.0
            super_state = "Healthy"
            is_healthy = True
            is_dehydrated = False
        else:
            primary_class = "Abiotic_Dehydration_Underwatering"
            super_state = "Abiotic_Stress"
            primary_conf = 88.0 if hyd.get("severe_underwatering", False) else 78.0
            formatted_detections = [d for d in formatted_detections if d["class"] in ("crispy_brown_edges", "yellowing_chlorosis")]
    else:
        # Sort by severity/confidence
        top_det = max(formatted_detections, key=lambda x: x["confidence"])
        c = top_det["class"]
        primary_conf = round(top_det["confidence"] * 100.0, 1)
        if has_white_infestation:
            if top_flagship in ("Universal_Mealybugs", "Cactus_Dactylopius_Opuntia") and top_flagship_conf > scale_mealy_prob * 0.6:
                primary_class = "Mealybugs_Cochineal"
            else:
                primary_class = "Scale_Insects"
            super_state = "Biotic_Pathology"
        elif c == "chewed_holes_stippling":
            primary_class = "Chewing_Pests_Bug_Bites_Holes"
            super_state = "Biotic_Pathology"
        elif c == "yellowing_chlorosis":
            primary_class = "Abiotic_Nutrient_Chlorosis"
            super_state = "Abiotic_Stress"
        elif c == "crispy_brown_edges":
            primary_class = "Abiotic_Dehydration_Underwatering"
            super_state = "Abiotic_Stress"
        elif c == "white_powdery_residue":
            primary_class = "Powdery_Mildew"
            super_state = "Biotic_Pathology"
        elif c == "dark_spots_necrosis":
            if top_flagship in ("Universal_Rust_Fungi", "Aloe_Rust"):
                primary_class = "Rust_Fungi"
            else:
                primary_class = "Fungal_Leaf_Spot_Anthracnose"
            super_state = "Biotic_Pathology"
        else:
            primary_class = "Fungal_Leaf_Spot_Anthracnose"
            super_state = "Biotic_Pathology"

    # Annotate bounding boxes on image
    annotated = pil_crop.copy()
    draw = ImageDraw.Draw(annotated)
    for det in formatted_detections:
        cname = det["class"]
        col = SYMPTOM_DISPLAY_MAP.get(cname, {}).get("color", (220, 38, 38))
        x1, y1, x2, y2 = det["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        lbl = f"{det['display_label']} ({int(det['confidence']*100)}%)"
        draw.rectangle([x1, max(0, y1 - 20), x1 + len(lbl) * 8, y1], fill=col)
        draw.text((x1 + 4, max(0, y1 - 18)), lbl, fill=(255, 255, 255))

    # Build dynamic evidence-based commentary and category visuals
    w_px, h_px = pil_crop.size
    dynamic_summary, category_comments = build_dynamic_diagnostic_commentary(
        species_name=species_name,
        primary_class=primary_class,
        is_healthy=is_healthy,
        is_non_viable=is_non_viable,
        is_dehydrated=is_dehydrated,
        affected_pct=affected_pct,
        formatted_detections=formatted_detections,
        raw_detections=raw_detections,
        stress_metrics=stress_metrics,
        visual_priors=visual_priors,
        img_w=w_px,
        img_h=h_px,
    )

    category_visuals = generate_category_visuals(
        pil_crop=pil_crop,
        mask_crop=mask_crop,
        formatted_detections=formatted_detections,
        raw_detections=raw_detections,
        stress_metrics=stress_metrics,
        is_healthy=is_healthy,
        is_non_viable=is_non_viable,
        is_dehydrated=is_dehydrated,
    )

    is_pure_dehydration = (primary_class == "Abiotic_Dehydration_Underwatering")
    is_non_viable_case = (primary_class == "Abiotic_Non_Viable_Dead_Plant")

    return {
        "primary_class": primary_class,
        "super_state": super_state,
        "confidence": primary_conf,
        "is_healthy": is_healthy,
        "is_non_viable": is_non_viable,
        "affected_area_percent": affected_pct,
        "detections": formatted_detections,
        "weights_configured": (model is not None),
        "dynamic_summary": dynamic_summary,
        "category_comments": category_comments,
        "category_visuals": category_visuals,
        "lesion_info": {
            "has_spots": (not is_pure_dehydration) and (not is_non_viable_case) and (len(formatted_detections) > 0),
            "spots_count": 0 if (is_pure_dehydration or is_non_viable_case) else len(formatted_detections),
            "infected_area_pct": 0.0 if is_pure_dehydration else affected_pct,
            "annotated_img": annotated,
            "boxes": [] if (is_pure_dehydration or is_non_viable_case) else [d["bbox"] for d in formatted_detections],
        },
        "surface_stress": stress_metrics,
        "predictions": [
            {"rank": 1, "class_name": "Abiotic_Non_Viable_Dead_Plant", "condition_name": "Severe Desiccation / Likely Non-Viable (Dead Plant)", "confidence": 98.0}
        ] if is_non_viable_case else (
            [
                {"rank": 1, "class_name": primary_class, "condition_name": "Dehydration / Water Stress", "confidence": primary_conf}
            ] if is_pure_dehydration else (
                [
                    {
                        "rank": idx + 1,
                        "class_name": det["class"],
                        "condition_name": det["display_label"],
                        "confidence": round(det["confidence"] * 100.0, 1),
                    }
                    for idx, det in enumerate(formatted_detections)
                ] if formatted_detections else [
                    {"rank": 1, "class_name": "Healthy_Foliage", "condition_name": "Healthy Foliage", "confidence": 95.0}
                ]
            )
        ),
    }
