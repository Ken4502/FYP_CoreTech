"""
Test Suite: Dehydration / Abiotic Stress Arbitration vs False-Positive Rust & Insect Bites
Validates that:
1. Dehydrated leaves with high wrinkle index / curling wild margins / dry margins are correctly diagnosed
   as Abiotic_Dehydration_Underwatering / Surface Dehydration Stress.
2. Spurious Rust Fungi (Pucciniales) and Leaf Miners / Insect Bite chew detections are suppressed.
3. Abiotic payload fields expected by Flutter (chlorosis_score, necrosis_score, stress_level, stress_type, recommendation)
   are populated cleanly.
"""
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

CORETECH_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_ROOT = CORETECH_ROOT / "Plant_Disease_Experiment"

sys.path.insert(0, str(CORETECH_ROOT))
sys.path.insert(0, str(EXPERIMENT_ROOT))

def create_synthetic_dehydrated_leaf(width=400, height=400) -> Image.Image:
    """Creates a synthetic image of a dehydrated, curled/wrinkled leaf with crispy dry brown margins."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Background (light gray indoor wall)
    img[:] = (235, 238, 240)

    # Draw wavy/wild leaf blade
    center = (width // 2, height // 2)
    pts = []
    num_pts = 40
    for i in range(num_pts):
        angle = 2.0 * np.pi * i / num_pts
        # Base elliptical radius + wild wavy perturbation (curling/rippling)
        r_base = 130 + 35 * np.cos(2 * angle) + 20 * np.sin(5 * angle)
        x = int(center[0] + r_base * np.cos(angle))
        y = int(center[1] + r_base * np.sin(angle))
        pts.append([x, y])
    pts = np.array(pts, dtype=np.int32)

    # Fill base wilted green/olive color (desaturated green: H~40, S~70, V~130 -> BGR)
    cv2.fillPoly(img, [pts], (45, 115, 75))

    # Add pronounced wrinkle ridges / veins across the leaf blade (high Laplacian variance)
    for x in range(center[0] - 110, center[0] + 110, 14):
        cv2.line(img, (x, center[1] - 120), (x + np.random.randint(-15, 15), center[1] + 120), (35, 85, 55), 2)
    for y in range(center[1] - 100, center[1] + 100, 16):
        cv2.line(img, (center[0] - 120, y), (center[0] + 120, y + np.random.randint(-12, 12)), (40, 95, 60), 2)

    # Add papery dry brown crispy necrosis along perimeter edges
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    margin_mask = (mask > 0) & (eroded == 0)
    # Brown papery BGR: (30, 75, 140)
    img[margin_mask] = (35, 80, 145)

    # Convert BGR to RGB for PIL
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def test_abiotic_analyzer():
    print("[*] Testing abiotic_analyzer.py...")
    from src.abiotic_analyzer import analyze_abiotic_stress
    leaf_img = create_synthetic_dehydrated_leaf()
    res = analyze_abiotic_stress(leaf_img, spots_count=2)
    print("    Abiotic results:", res)
    assert res["is_underwatered"] is True, f"Expected is_underwatered=True, got {res['is_underwatered']}"
    assert "Dehydration" in res["water_status"] or "Underwatering" in res["water_status"]
    assert res["stress_level"] in ["Moderate", "High"]
    assert "stress_type" in res and "recommendation" in res
    assert res["chlorosis_score"] >= 0.0
    assert res["necrosis_score"] >= 0.0
    print("    [✓] abiotic_analyzer successfully detected foliar dehydration & turgor loss.")

def test_v2_surface_pathology():
    print("\n[*] Testing CoreTech_v2 surface_pathology.py dehydration arbitration...")
    from CoreTech_v2.src.surface_pathology import analyze_masked_surface_stress, diagnose_surface_condition
    leaf_img = create_synthetic_dehydrated_leaf()
    # Mask is non-background
    rgb = np.array(leaf_img)
    mask = (rgb[:, :, 0] < 220) | (rgb[:, :, 1] < 220) | (rgb[:, :, 2] < 220)
    stress = analyze_masked_surface_stress(leaf_img, mask)
    print("    Surface stress metrics:", stress)
    assert stress["hydration_stress"]["is_underwatered"] is True, "Failed to flag is_underwatered in V2"
    assert stress["has_compact_rust_pustules"] is False, "Incorrectly flagged compact rust pustules on dry margin"

    diag = diagnose_surface_condition(leaf_img, mask, plant_family="Solanaceae")
    print("    Diagnosed primary class:", diag["primary_class"])
    print("    Super state:", diag["super_state"])
    print("    Top predictions:", diag["predictions"][:3])
    assert diag["primary_class"] == "Abiotic_Dehydration_Underwatering", f"Expected Abiotic_Dehydration_Underwatering, got {diag['primary_class']}"
    assert diag["super_state"] == "Abiotic_Stress"
    assert diag["lesion_info"]["spots_count"] == 0, "Lesion spots should be suppressed for dehydration"
    print("    [✓] V2 surface pathology successfully arbitrated Dehydration over Rust/Miners.")

def test_api_predict():
    print("\n[*] Testing full FastAPI /api/predict endpoint with synthetic/real dehydrated specimen...")
    import io
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from web.app import app

    client = TestClient(app)
    real_img = CORETECH_ROOT / "CoreTech_v2/data/live_internet_stress_benchmark/underwatering_wilted/underwatering_wilted_407184271.jpg"
    if real_img.exists():
        leaf_img = Image.open(real_img)
    else:
        leaf_img = create_synthetic_dehydrated_leaf()
    buf = io.BytesIO()
    leaf_img.save(buf, format="JPEG")
    buf.seek(0)

    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "Quality check passed", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=(True, "Plant Verified", {"is_underwatered": True})), \
         patch("CoreTech_v2.src.pipeline_v2.identify_dominant_plant", return_value={"species": "Solanum lycopersicum", "raw_top_species": "Solanum lycopersicum", "family": "Solanaceae", "confidence": 92.0, "status": "IDENTIFIED", "candidates": [{"species": "Solanum lycopersicum", "family": "Solanaceae", "confidence": 92.0}]}):
        resp = client.post("/api/predict", files={"file": ("dehydrated_leaf.jpg", buf, "image/jpeg")}, data={"plant": "auto"})
    assert resp.status_code == 200, f"Expected status 200, got {resp.status_code}: {resp.text}"
    data = resp.json()
    print("    Diagnosis result:", data.get("diagnosis"))
    print("    Abiotic result:", data.get("abiotic"))
    print("    PDI Rating:", data.get("pdi_rating"))
    print("    Co-alerts:", data.get("co_alerts"))

    diag = data["diagnosis"]
    assert "Dehydration" in diag["condition_name"] or "Underwatering" in diag["condition_name"], f"Expected Dehydration in condition_name, got {diag['condition_name']}"
    assert diag["category"] == "Abiotic Water Stress" or "Abiotic" in diag["category"]
    assert diag["is_healthy"] is False
    assert data["pdi_rating"]["grade"] in (0, 2), "Expected clean/Grade 0 or Grade 2 (no pathogen quarantine) for dehydration"

    abiotic = data.get("abiotic", {})
    assert "chlorosis_score" in abiotic and "necrosis_score" in abiotic
    assert "stress_level" in abiotic and "recommendation" in abiotic
    print("    [✓] /api/predict successfully diagnosed Surface Dehydration & populated Flutter abiotic model.")

def create_synthetic_red_aglaonema_leaf(width=400, height=400) -> Image.Image:
    """Creates a synthetic image of a healthy, glossy red Aglaonema (crimson center, dark green borders, smooth lamina)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Background (light neutral gray indoor wall)
    img[:] = (235, 238, 240)

    center = (width // 2, height // 2)
    # Draw smooth elliptical leaf blade (low tortuosity, smooth margin)
    pts = []
    num_pts = 60
    for i in range(num_pts):
        angle = 2.0 * np.pi * i / num_pts
        r = 135 + 25 * np.cos(2 * angle)  # smooth ellipse
        x = int(center[0] + r * np.cos(angle))
        y = int(center[1] + (r * 1.3) * np.sin(angle))
        pts.append([x, y])
    pts = np.array(pts, dtype=np.int32)

    # Fill base dark green border: BGR (30, 95, 40)
    cv2.fillPoly(img, [pts], (30, 95, 40))

    # Fill inner vibrant crimson red foliage: BGR (60, 25, 205) -> RGB (205, 25, 60)
    inner_pts = []
    for i in range(num_pts):
        angle = 2.0 * np.pi * i / num_pts
        r = 105 + 20 * np.cos(2 * angle)
        x = int(center[0] + r * np.cos(angle))
        y = int(center[1] + (r * 1.25) * np.sin(angle))
        inner_pts.append([x, y])
    inner_pts = np.array(inner_pts, dtype=np.int32)
    cv2.fillPoly(img, [inner_pts], (60, 25, 205))

    # Add soft smooth central midrib
    cv2.line(img, (center[0], center[1] - 140), (center[0], center[1] + 140), (75, 40, 220), 4)

    # Convert BGR to RGB for PIL
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def test_red_aglaonema_protection():
    print("\n[*] Testing Red Aglaonema Colorful Foliage Protection against False Dehydration & Foliar Hole Leaks...")
    from src.abiotic_analyzer import analyze_abiotic_stress
    from CoreTech_v2.src.surface_pathology import (
        analyze_masked_surface_stress,
        diagnose_surface_condition,
        detect_optical_foliar_holes,
    )
    from web.app import build_foliar_hole_analysis

    leaf_img = create_synthetic_red_aglaonema_leaf()
    rgb = np.array(leaf_img)
    mask = (rgb[:, :, 0] < 220) | (rgb[:, :, 1] < 220) | (rgb[:, :, 2] < 220)
    visual_priors = {"is_colorful_foliage": True}

    # 1. Abiotic Analyzer Test
    abiotic_res = analyze_abiotic_stress(leaf_img, spots_count=0, visual_priors=visual_priors)
    print("    Abiotic results:", abiotic_res)
    assert abiotic_res["is_underwatered"] is False, f"Expected is_underwatered=False for healthy red foliage, got {abiotic_res['is_underwatered']}"
    assert abiotic_res["stress_level"] == "Low", f"Expected Low stress level, got {abiotic_res['stress_level']}"
    assert "Healthy" in abiotic_res["water_status"] or "Optimal" in abiotic_res["water_status"]

    # 2. V2 Surface Pathology Masked Stress Test
    stress = analyze_masked_surface_stress(leaf_img, mask, visual_priors=visual_priors)
    print("    Surface stress metrics:", stress["hydration_stress"])
    assert stress["hydration_stress"]["is_underwatered"] is False, "Colorful foliage falsely flagged is_underwatered"
    assert stress["hydration_stress"]["crispy_brown_pct"] < 3.0, f"Expected crispy_brown_pct < 3.0, got {stress['hydration_stress']['crispy_brown_pct']}"

    # 3. Stage 3 Pathology Diagnosis
    diag = diagnose_surface_condition(
        leaf_img,
        mask,
        plant_family="Araceae",
        species_name="Aglaonema commutatum",
        species_conf=0.92,
        visual_priors=visual_priors,
    )
    print("    Stage 3 Primary Class:", diag["primary_class"])
    print("    Stage 3 Super State:", diag["super_state"])
    print("    Stage 3 is_healthy:", diag["is_healthy"])
    assert diag["primary_class"] == "Healthy_Foliage", f"Expected Healthy_Foliage, got {diag['primary_class']}"
    assert diag["is_healthy"] is True, "Expected is_healthy=True"

    # 4. Foliar Hole Detection Verification (Zero Leaks)
    holes = detect_optical_foliar_holes(leaf_img, mask, visual_priors=visual_priors)
    assert len(holes) == 0, f"Expected 0 optical holes on red Aglaonema, got {len(holes)}"

    mock_app_data = {
        "diagnosis": {"condition_name": "Healthy Foliage", "is_healthy": True, "class_id": "Healthy_Foliage"},
        "species": {"name": "Aglaonema commutatum", "visual_priors": visual_priors},
        "co_alerts": [{"type": "warning", "message": "Foliage wrinkles are dehydration, not insect chew damage."}],
        "detections": [],
        "pdi_grade": 0,
    }
    hole_res = build_foliar_hole_analysis(mock_app_data)
    print("    Foliar Hole Analysis:", hole_res["hole_count_estimate"], "-", hole_res["cause_title"])
    assert hole_res["has_holes"] is False, f"Expected has_holes=False, got {hole_res['has_holes']}"
    assert hole_res["hole_cause_type"] == "none", f"Expected hole_cause_type='none', got {hole_res['hole_cause_type']}"
    assert "0 holes" in hole_res["hole_count_estimate"], f"Expected 0 holes, got {hole_res['hole_count_estimate']}"

    print("    [✓] Red Aglaonema successfully protected from false dehydration & chew hole leaks.")

def create_synthetic_dead_plant_specimen(width=400, height=400) -> Image.Image:
    """Creates a synthetic image of a completely desiccated, straw-brown non-viable dead plant husk."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Background (neutral light gray indoor wall)
    img[:] = (235, 238, 240)

    center = (width // 2, height // 2)
    # Desiccated crown/soil cluster at the base: BGR (70, 110, 145) -> RGB (145, 110, 70)
    cv2.circle(img, center, 65, (70, 110, 145), -1)

    # Radial desiccated leaves (filled polygons in straw-brown dry husk color: BGR (75, 115, 150) -> RGB (150, 115, 75))
    for angle_offset in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        blade_pts = []
        for t in np.linspace(0, 2 * np.pi, 30):
            rx = 70 * np.cos(t)
            ry = 24 * np.sin(t)
            cx = center[0] + 50 * np.cos(angle_offset)
            cy = center[1] + 50 * np.sin(angle_offset)
            x = int(cx + rx * np.cos(angle_offset) - ry * np.sin(angle_offset))
            y = int(cy + rx * np.sin(angle_offset) + ry * np.cos(angle_offset))
            blade_pts.append([x, y])
        blade_pts = np.array(blade_pts, dtype=np.int32)
        cv2.fillPoly(img, [blade_pts], (75, 115, 150))

    # Convert BGR to RGB for PIL
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def test_vitality_non_viable_dead_plant_gate():
    print("\n[*] Testing Vitality / Non-Viable (Dead Plant) Gate Safeguard...")
    from CoreTech_v2.src.surface_pathology import (
        analyze_masked_surface_stress,
        diagnose_surface_condition,
    )
    from CoreTech_v2.src.pipeline_v2 import run_v2_diagnosis
    from web.app import build_foliar_hole_analysis, app
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    import io

    dead_img = create_synthetic_dead_plant_specimen()
    rgb = np.array(dead_img)
    mask = (rgb[:, :, 0] < 220) | (rgb[:, :, 1] < 220) | (rgb[:, :, 2] < 220)

    # 1. Test analyze_masked_surface_stress metrics with normal mask
    metrics = analyze_masked_surface_stress(dead_img, mask)
    vitality = metrics.get("vitality_metrics", {})
    print("    Vitality metrics (with mask):", vitality)
    assert vitality["living_pigment_pct"] < 5.0, f"Expected living_pigment_pct < 5.0, got {vitality['living_pigment_pct']}"
    assert vitality["dead_straw_brown_pct"] >= 75.0, f"Expected dead_straw_brown_pct >= 75.0, got {vitality['dead_straw_brown_pct']}"
    assert vitality["used_fallback_roi"] is False

    # 2. Test analyze_masked_surface_stress with empty mask (fallback ROI path)
    metrics_fallback = analyze_masked_surface_stress(dead_img, None)
    vitality_fb = metrics_fallback.get("vitality_metrics", {})
    print("    Vitality metrics (fallback ROI):", vitality_fb)
    assert vitality_fb["living_pigment_pct"] < 5.0
    assert vitality_fb["dead_straw_brown_pct"] >= 50.0, f"Expected dead_straw_brown_pct >= 50.0 with fallback ROI, got {vitality_fb['dead_straw_brown_pct']}"
    assert vitality_fb["used_fallback_roi"] is True

    # 3. Test diagnose_surface_condition diagnosis
    diag = diagnose_surface_condition(dead_img, mask)
    print("    Stage 3 Primary Class:", diag["primary_class"])
    print("    Stage 3 is_non_viable:", diag.get("is_non_viable"))
    print("    Stage 3 is_healthy:", diag["is_healthy"])
    assert diag["primary_class"] == "Abiotic_Non_Viable_Dead_Plant", f"Expected Abiotic_Non_Viable_Dead_Plant, got {diag['primary_class']}"
    assert diag["is_non_viable"] is True
    assert diag["is_healthy"] is False
    assert diag["affected_area_percent"] == 100.0

    # 4. Test run_v2_diagnosis pipeline output contract
    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=(True, "Plant Verified", {"is_dried": True})):
        v2_res = run_v2_diagnosis(dead_img)

    print("    v2_res species name:", v2_res["species"]["name"])
    print("    v2_res diagnosis:", v2_res["diagnosis"]["condition_name"])
    print("    v2_res needs_user_soil_check:", v2_res["needs_user_soil_check"])
    print("    v2_res needs_user_confirmation:", v2_res["needs_user_confirmation"])
    print("    v2_res pdi_grade:", v2_res["pdi_grade"])

    assert v2_res["species"]["name"] == "Unidentifiable (Severe Desiccation)"
    assert v2_res["species"]["display_name"] == "Unidentifiable (Severe Desiccation)"
    assert v2_res["needs_user_confirmation"] is False
    assert v2_res["diagnosis"]["class_id"] == "Abiotic_Non_Viable_Dead_Plant"
    assert v2_res["needs_user_soil_check"] is False, "needs_user_soil_check must be False for non-viable plant"
    assert v2_res["pdi_grade"] == 4
    assert len(v2_res["detections"]) == 0

    # 5. Test Hole Analysis Protection (Zero Leaks)
    hole_res = build_foliar_hole_analysis(v2_res)
    print("    Foliar Hole Analysis on Dead Plant:", hole_res["hole_count_estimate"], "-", hole_res["cause_title"])
    assert hole_res["has_holes"] is False, f"Expected has_holes=False, got {hole_res['has_holes']}"
    assert "0 holes" in hole_res["hole_count_estimate"]

    # 6. Test /api/predict FastAPI endpoint
    client = TestClient(app)
    buf = io.BytesIO()
    dead_img.save(buf, format="JPEG")
    buf.seek(0)

    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=(True, "Plant Verified", {"is_dried": True})):
        resp = client.post("/api/predict", files={"file": ("dead_plant.jpg", buf, "image/jpeg")}, data={"plant": "auto"})

    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    api_data = resp.json()
    print("    API condition_name:", api_data["diagnosis"]["condition_name"])
    print("    API PDI grade:", api_data["pdi_rating"]["grade"], "-", api_data["pdi_rating"]["label"])
    print("    API needs_user_soil_check:", api_data["needs_user_soil_check"])

    assert api_data["diagnosis"]["class_id"] == "Abiotic_Non_Viable_Dead_Plant"
    assert "Severe Desiccation" in api_data["diagnosis"]["condition_name"]
    assert api_data["pdi_rating"]["grade"] == 4
    assert "Grade 4" in api_data["pdi_rating"]["label"]
    assert api_data["needs_user_soil_check"] is False
    assert "scratch" in api_data["pdi_rating"]["clinical_action"].lower()
    assert "scratch" in api_data["abiotic"]["recommendation"].lower()

    print("    [✓] Vitality Gate successfully classified non-viable dead plant and suppressed false watering & chew leaks.")

def create_synthetic_brown_desk(width=400, height=400) -> Image.Image:
    """Creates a synthetic image of a plain brown wooden desk / table (no plant or pot)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Neutral brown surface: BGR (50, 90, 140) -> RGB (140, 90, 50)
    img[:] = (50, 90, 140)
    for y in range(0, height, 15):
        cv2.line(img, (0, y), (width, y), (40, 80, 130), 2)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def test_potted_dead_plant_stage1a_bypass():
    print("\n[*] Testing Stage 1A Potted-Husk Desiccation Bypass...")
    from CoreTech_v2.src.pipeline_v2 import (
        run_v2_diagnosis,
        check_botanical_potted_context,
        evaluate_potted_husk_desiccation_roi,
    )
    from web.app import app
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    import io

    # 1. Test Botanical Context Keyword Extractor
    assert check_botanical_potted_context("Non-plant detected: flowerpot", {"raw_labels": ["flowerpot", "pot"]}) is True
    assert check_botanical_potted_context("Non-plant detected: dried twig", {"raw_labels": ["twig", "branch"]}) is True
    assert check_botanical_potted_context("Non-plant detected: potting soil", {"raw_labels": ["soil"]}) is True
    assert check_botanical_potted_context("Non-plant detected: unknown", {"botanical_score": 18.0}) is True
    assert check_botanical_potted_context("Non-plant detected: desk", {"top_detected_object": "desk", "botanical_score": 0.0, "raw_labels": ["desk", "table", "wood"]}) is False
    assert check_botanical_potted_context("No plant detected", {"top_detected_object": "box", "botanical_score": 0.0, "raw_labels": ["box", "cardboard"]}) is False

    # 2. Test Dead Potted Plant Specimen (Condition A + Condition B True -> Bypass Active)
    dead_img = create_synthetic_dead_plant_specimen()
    cond_b, roi_living, roi_straw = evaluate_potted_husk_desiccation_roi(dead_img)
    print("    Dead plant husk ROI desiccation:", f"living={roi_living}%, straw={roi_straw}%")
    assert cond_b is True, f"Expected Condition B to be True, got {cond_b}"
    assert roi_living < 5.0
    assert roi_straw >= 50.0

    mock_dead_stage1a = (
        False,
        "Non-plant detected: flowerpot",
        {
            "top_detected_object": "flowerpot",
            "botanical_score": 8.0,
            "raw_labels": ["flowerpot", "pot", "planter"],
        },
    )

    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=mock_dead_stage1a):
        res_dead = run_v2_diagnosis(dead_img)

    print("    Dead plant bypass is_plant:", res_dead["is_plant"])
    print("    Dead plant bypass is_desiccated_bypass:", res_dead.get("is_desiccated_bypass"))
    print("    Dead plant diagnosis:", res_dead["diagnosis"]["condition_name"])
    print("    Dead plant pdi_grade:", res_dead["pdi_grade"])
    print("    Dead plant needs_user_soil_check:", res_dead["needs_user_soil_check"])

    assert res_dead["is_plant"] is True, "Dead potted plant should have bypassed Stage 1A"
    assert res_dead.get("is_desiccated_bypass") is True
    assert res_dead.get("is_non_viable") is True
    assert res_dead["pdi_grade"] == 4
    assert res_dead["needs_user_soil_check"] is False
    assert res_dead["species"]["name"] == "Unidentifiable (Severe Desiccation)"
    assert res_dead["diagnosis"]["class_id"] == "Abiotic_Non_Viable_Dead_Plant"

    # 3. Test Plain Brown Non-Plant Object (Condition A False -> No Bypass, Clean Non-Plant Rejection)
    desk_img = create_synthetic_brown_desk()
    mock_desk_stage1a = (
        False,
        "Non-plant detected: desk",
        {
            "top_detected_object": "desk",
            "botanical_score": 0.0,
            "raw_labels": ["desk", "table", "wood"],
        },
    )

    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=mock_desk_stage1a):
        res_desk = run_v2_diagnosis(desk_img)

    print("    Desk is_plant:", res_desk["is_plant"])
    print("    Desk status:", res_desk["status"])
    print("    Desk grace_code:", res_desk.get("grace_code"))

    assert res_desk["is_plant"] is False, "Desk must NOT bypass Stage 1A"
    assert res_desk["status"] == "no_plant"
    assert res_desk.get("grace_code") == "NO_PLANT_DETECTED"
    assert res_desk["diagnosis"]["condition_name"] == "No Plant Detected"

    # 4. Test FastAPI /api/predict with both objects
    client = TestClient(app)

    # FastAPI: Dead Potted Plant
    dead_buf = io.BytesIO()
    dead_img.save(dead_buf, format="JPEG")
    dead_buf.seek(0)
    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=mock_dead_stage1a):
        resp_dead = client.post("/api/predict", files={"file": ("dead_potted.jpg", dead_buf, "image/jpeg")}, data={"plant": "auto"})

    assert resp_dead.status_code == 200
    data_dead = resp_dead.json()
    assert data_dead["is_plant"] is True
    assert data_dead["diagnosis"]["class_id"] == "Abiotic_Non_Viable_Dead_Plant"
    assert data_dead["pdi_rating"]["grade"] == 4
    assert data_dead["needs_user_soil_check"] is False

    # FastAPI: Desk
    desk_buf = io.BytesIO()
    desk_img.save(desk_buf, format="JPEG")
    desk_buf.seek(0)
    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=mock_desk_stage1a):
        resp_desk = client.post("/api/predict", files={"file": ("desk.jpg", desk_buf, "image/jpeg")}, data={"plant": "auto"})

    assert resp_desk.status_code == 200
    data_desk = resp_desk.json()
    assert data_desk["is_plant"] is False
    assert data_desk["pdi_rating"]["grade"] == 0
    assert data_desk["grace_code"] == "NO_PLANT_DETECTED"

    print("    [✓] Stage 1A Potted-Husk Bypass successfully salvaged dead plant while rejecting brown desk.")

def test_dynamic_commentary_and_category_visuals():
    print("\n[*] Testing Dynamic Evidence-Based Commentary & Per-Category Visuals...")
    import base64
    from CoreTech_v2.src.pipeline_v2 import run_v2_diagnosis
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from web.app import app
    import io

    # 1. Test Pipeline V2 Output with synthetic dehydrated leaf
    leaf_img = create_synthetic_dehydrated_leaf()
    mock_stage1a = (True, "Identified plant", {"botanical_score": 10.0, "raw_labels": ["leaf", "plant"]})
    mock_stage2 = {
        "species": "Solanum lycopersicum",
        "raw_top_species": "Solanum lycopersicum",
        "family": "Solanaceae",
        "confidence": 92.0,
        "status": "IDENTIFIED",
        "candidates": [{"species": "Solanum lycopersicum", "family": "Solanaceae", "confidence": 92.0}],
    }

    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=mock_stage1a), \
         patch("CoreTech_v2.src.pipeline_v2.identify_dominant_plant", return_value=mock_stage2):
        res = run_v2_diagnosis(leaf_img)

    print("    Dynamic summary:", res.get("dynamic_summary"))
    print("    Category comments keys:", list(res.get("category_comments", {}).keys()))
    print("    Category visuals keys:", list(res.get("category_visuals", {}).keys()))

    dyn_sum = res.get("dynamic_summary", "")
    assert isinstance(dyn_sum, str) and len(dyn_sum) > 0, "dynamic_summary must be a non-empty string"
    assert "%" in dyn_sum or "dehydration" in dyn_sum.lower() or "moisture" in dyn_sum.lower() or "foliage" in dyn_sum.lower()

    cat_comments = res.get("category_comments", {})
    assert "watering" in cat_comments, "category_comments must contain 'watering'"
    assert "rust" in cat_comments, "category_comments must contain 'rust'"
    assert "microorganism" in cat_comments, "category_comments must contain 'microorganism'"

    cat_visuals = res.get("category_visuals", {})
    assert "watering" in cat_visuals, "category_visuals must contain 'watering'"
    assert "rust" in cat_visuals, "category_visuals must contain 'rust'"
    assert "microorganism" in cat_visuals, "category_visuals must contain 'microorganism'"

    # Verify visuals are valid base64 JPEG
    for cat_name, b64_str in cat_visuals.items():
        assert isinstance(b64_str, str) and len(b64_str) > 100, f"Visual for {cat_name} must be substantial base64 string"
        decoded = base64.b64decode(b64_str)
        # Check JPEG magic bytes
        assert decoded[:3] == b"\xff\xd8\xff", f"Visual for {cat_name} must be valid JPEG"

    # 2. Test FastAPI /api/predict returns the commentary and visuals
    client = TestClient(app)
    buf = io.BytesIO()
    leaf_img.save(buf, format="JPEG")
    buf.seek(0)

    with patch("CoreTech_v2.src.pipeline_v2.evaluate_image_quality", return_value=(True, "SHARP", {"reason": "ok", "recommendations": []})), \
         patch("CoreTech_v2.src.pipeline_v2.verify_plant_online", return_value=mock_stage1a), \
         patch("CoreTech_v2.src.pipeline_v2.identify_dominant_plant", return_value=mock_stage2):
        resp = client.post("/api/predict", files={"file": ("leaf.jpg", buf, "image/jpeg")}, data={"plant": "auto"})

    assert resp.status_code == 200
    data = resp.json()
    assert "dynamic_summary" in data and len(data["dynamic_summary"]) > 0
    assert "category_comments" in data and "watering" in data["category_comments"]
    assert "category_visuals" in data and "watering" in data["category_visuals"]

    # Verify multi_category_diagnosis received the comments and visuals
    multi = data.get("multi_category_diagnosis", {})
    assert multi.get("watering", {}).get("visual_base64") is not None
    assert len(multi.get("watering", {}).get("visual_base64")) > 100

    print("    [✓] Dynamic Evidence-Based Commentary & Per-Category Visuals verified successfully.")

if __name__ == "__main__":
    test_abiotic_analyzer()
    test_v2_surface_pathology()
    test_api_predict()
    test_red_aglaonema_protection()
    test_vitality_non_viable_dead_plant_gate()
    test_potted_dead_plant_stage1a_bypass()
    test_dynamic_commentary_and_category_visuals()
    print("\n[✓] ALL ARBITRATION TESTS PASSED CLEANLY!")
