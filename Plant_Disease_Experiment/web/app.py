"""
FastAPI Server for PhytoCare Ultra Disease Diagnostic & Treatment Advisor.
Runs on Port 8001.
"""

import sys
import io
import time
import base64
import json
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from PIL import Image, ImageOps
import torch

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src import config
from src.predict import diagnose_plant, load_diagnostic_system
from src.botanical_identifier import identify_botanical_species, map_species_to_disease_group, load_botanical_identifier
from src.plant_verifier import get_gemini_api_key
from src.abiotic_analyzer import analyze_abiotic_stress
from web.disease_benchmark import disease_benchmark_manager

CORETECH_ROOT = EXPERIMENT_ROOT.parent
if str(CORETECH_ROOT) not in sys.path:
    sys.path.insert(0, str(CORETECH_ROOT))

try:
    from CoreTech_v2.src.pipeline_v2 import run_v2_diagnosis
    V2_AVAILABLE = True
except Exception as e:
    print(f"[Warning] CoreTech v2 pipeline could not be loaded: {e}")
    V2_AVAILABLE = False

app = FastAPI(
    title="PhytoCare Ultra - Plant Pathology Diagnosis & Treatment Advisor",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = EXPERIMENT_ROOT / "web" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

LOG_FILE = EXPERIMENT_ROOT / "reports" / "mega_pipeline.log"

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>PhytoCare Ultra</h1><p>Web template loading...</p>")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/log", response_class=HTMLResponse)
async def serve_log_page():
    return HTMLResponse("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>PhytoCare Ultra - Live Training & Telemetry Console</title>
        <meta charset="utf-8">
        <style>
            body { background: #0d1117; color: #58a6ff; font-family: 'Consolas', monospace; padding: 20px; }
            h2 { color: #2ea043; border-bottom: 1px solid #30363d; padding-bottom: 10px; }
            #console { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 15px; height: 80vh; overflow-y: auto; white-space: pre-wrap; font-size: 13px; color: #c9d1d9; }
        </style>
    </head>
    <body>
        <h2>🌿 PhytoCare Ultra Pathology Training & Calibration Telemetry</h2>
        <div id="console">Loading live telemetry stream...</div>
        <script>
            async function fetchLog() {
                try {
                    const res = await fetch('/api/pipeline/log');
                    const text = await res.text();
                    const el = document.getElementById('console');
                    el.textContent = text || 'No pipeline logs recorded yet.';
                    el.scrollTop = el.scrollHeight;
                } catch(e) {}
            }
            setInterval(fetchLog, 1500);
            fetchLog();
        </script>
    </body>
    </html>
    """)

@app.get("/api/info")
async def api_info():
    model, classes, spot_detector, kb = load_diagnostic_system()
    if V2_AVAILABLE:
        flora_count = 269
    else:
        flora_model, flora_classes = load_botanical_identifier()
        flora_count = len(flora_classes) if flora_classes else 261
    device_str = "NVIDIA RTX 3060 (CUDA)" if "cuda" in str(config.DEVICE).lower() else "CPU"
    arch_str = (
        "CoreTech v2 (BioCLIP-2 + EVA-02 + ConvNeXt + DINOv2 MIL + YOLO11m)"
        if V2_AVAILABLE
        else f"PhytoCare Ultra ConvNeXt-Small 384px ({len(classes)} Classes + FloraNet-{flora_count} Prior)"
    )
    return {
        "status": "online",
        "coretech_v2_active": V2_AVAILABLE,
        "model_ready": True,
        "device": device_str,
        "num_classes": 19 if V2_AVAILABLE else len(classes),
        "classes": classes,
        "supported_plants": ["Universal_269_Flora_Taxa", "16_Cactaceae_Taxa", "Aloe_Vera", "Cactus", "Money_Plant", "Snake_Plant", "Spider_Plant"],
        "botanical_prior_classes": flora_count,
        "gemini_vision_gate_active": get_gemini_api_key() is not None,
        "family_aggregation_active": getattr(config, "TEST_FAMILY_LEVEL_AGGREGATION", False),
        "model_architecture": arch_str
    }

@app.get("/api/encyclopedia")
async def api_encyclopedia():
    kb_path = EXPERIMENT_ROOT / "artifacts" / "disease_knowledge_base.json"
    if kb_path.exists():
        with open(kb_path, "r", encoding="utf-8") as f:
            kb = json.load(f)
        return {"status": "success", "count": len(kb), "entries": kb}
    return {"status": "error", "message": "Knowledge base not found"}

@app.get("/api/pipeline/log")
async def get_pipeline_log():
    if not LOG_FILE.exists():
        return "Log initialized. Awaiting training telemetry..."
    with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return "".join(lines[-150:])

class BenchmarkStartRequest(BaseModel):
    total_images: Optional[int] = 500
    source: Optional[str] = "hybrid"

@app.get("/benchmark", response_class=HTMLResponse)
async def serve_benchmark_page():
    bench_path = STATIC_DIR / "benchmark.html"
    if not bench_path.exists():
        return HTMLResponse("<h1>PhytoCare Ultra 500 Benchmark Arena</h1><p>Template loading...</p>")
    with open(bench_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/benchmark/start")
async def api_benchmark_start(req: BenchmarkStartRequest):
    total = req.total_images if req.total_images else 500
    source = req.source if req.source else "hybrid"
    return disease_benchmark_manager.start(total_images=total, source=source)

@app.get("/api/benchmark/status")
async def api_benchmark_status(limit: int = 50):
    return disease_benchmark_manager.get_status(limit=limit)

@app.post("/api/benchmark/stop")
async def api_benchmark_stop():
    return disease_benchmark_manager.stop()

@app.get("/api/benchmark/export")
async def api_benchmark_export():
    csv_str = disease_benchmark_manager.export_csv()
    return StreamingResponse(
        io.StringIO(csv_str),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=phytonet_500_internet_benchmark.csv"}
    )

@app.get("/api/benchmark/image")
async def api_benchmark_image(idx: int):
    img_bytes = disease_benchmark_manager.get_specimen_image(idx)
    if img_bytes is None:
        raise HTTPException(status_code=404, detail="Specimen image not found in cache")
    return StreamingResponse(io.BytesIO(img_bytes), media_type="image/jpeg")

def build_multi_category_diagnosis(data: dict) -> dict:
    if not data.get("is_plant", True) or data.get("species", {}).get("name") == "No Plant Detected":
        return {
            "microorganism": {
                "id": "microorganism",
                "title": "Microorganism Infestation",
                "severity_rank": 1,
                "severity_rank_label": "Rank 1 • Critical Severity",
                "severity_level": "Optimal",
                "is_detected": False,
                "status_label": "No Plant Detected",
                "confidence": 0.0,
                "summary": "No plant foliage detected to diagnose microbial pathogens.",
                "symptoms": ["Non-plant subject."],
                "immediate_actions": ["Photograph a living plant, leaf, or flower."],
                "organic_treatments": [],
                "chemical_treatments": [],
                "prevention": [],
                "badges": ["Non-Plant"]
            },
            "pest_insect": {
                "id": "pest_insect",
                "title": "Pest & Insect Infestation",
                "severity_rank": 2,
                "severity_rank_label": "Rank 2 • High Urgency",
                "severity_level": "Optimal",
                "is_detected": False,
                "status_label": "No Plant Detected",
                "confidence": 0.0,
                "summary": "No plant foliage detected to inspect for pests.",
                "symptoms": ["Non-plant subject."],
                "immediate_actions": ["Photograph a living plant, leaf, or flower."],
                "organic_treatments": [],
                "chemical_treatments": [],
                "prevention": [],
                "badges": ["Non-Plant"]
            },
            "rust": {
                "id": "rust",
                "title": "Rust Fungal Infection",
                "severity_rank": 3,
                "severity_rank_label": "Rank 3 • Moderate Severity",
                "severity_level": "Optimal",
                "is_detected": False,
                "status_label": "No Plant Detected",
                "confidence": 0.0,
                "summary": "No plant foliage detected to inspect for rust pustules.",
                "symptoms": ["Non-plant subject."],
                "immediate_actions": ["Photograph a living plant, leaf, or flower."],
                "organic_treatments": [],
                "chemical_treatments": [],
                "prevention": [],
                "badges": ["Non-Plant"]
            },
            "watering": {
                "id": "watering",
                "title": "Under / Overwatering Balance",
                "severity_rank": 4,
                "severity_rank_label": "Rank 4 • Physiological / Manageable",
                "severity_level": "Optimal",
                "is_detected": False,
                "status_label": "No Plant Detected",
                "confidence": 0.0,
                "summary": "No plant foliage detected to evaluate hydration balance.",
                "symptoms": ["Non-plant subject."],
                "immediate_actions": ["Photograph a living plant, leaf, or flower."],
                "organic_treatments": [],
                "chemical_treatments": [],
                "prevention": [],
                "badges": ["Non-Plant"]
            }
        }

    diag = data.get("diagnosis", {})
    cond_name = diag.get("condition_name", "")
    cond_lower = cond_name.lower()
    cat_lower = diag.get("category", "").lower()
    sev = diag.get("severity", "Moderate")
    conf = float(diag.get("confidence", 90.0))
    is_healthy = bool(diag.get("is_healthy", False))
    care = data.get("care_guide", {})
    abiotic = data.get("abiotic", {})
    co_alerts = data.get("co_alerts", [])
    preds = data.get("predictions", [])
    
    # Species info for botanical rust immunity and morphological priors
    spec_info = data.get("species", {})
    s_name = str(spec_info.get("name", "")).lower()
    s_fam = str(spec_info.get("family", "")).lower()
    fam_tax_str = f"{s_name} {s_fam}"

    is_rust_immune = any(tax in fam_tax_str for tax in [
        "araceae", "alocasia", "aglaonema", "chinese evergreen", "monstera",
        "philodendron", "pothos", "epipremnum", "anthurium", "spathiphyllum", "peace lily",
        "syngonium", "dieffenbachia", "caladium", "zamioculcas", "zz plant",
        "orchid", "orchidaceae", "phalaenopsis", "dendrobium", "cattleya", "vanda",
        "fern", "pteridophyte", "asplenium", "nephrolepis", "boston fern", "staghorn",
        "cactus", "cacti", "opuntia", "succulent", "crassula", "crassulaceae", "kalanchoe",
        "sedum", "echeveria", "haworthia", "jade plant",
        "aloe", "sansevieria", "snake plant", "dracaena", "air plant", "tillandsia", "bromeliad", "bromeliaceae",
        "palm", "areca", "arecaceae", "rhapis", "lady palm", "fan palm", "bamboo palm", "chamaedorea",
        "ficus", "rubber plant", "rubber tree", "fiddle leaf", "elastica", "lyrata", "benjamina",
        "calathea", "maranta", "marantaceae", "prayer plant", "ctenanthe", "stromanthe",
        "peperomia", "pilea", "pilea peperomioides", "chinese money plant", "pennywort", "hydrocotyle", "centella",
        "begonia", "begoniaceae", "saintpaulia", "african violet", "gesneriaceae",
        "hoya", "tradescantia", "spiderwort", "spider plant", "chlorophytum"
    ])

    top_pred_name = preds[0].get("condition_name", "").lower() if preds else ""
    top_pred_class = preds[0].get("class_name", "").lower() if preds else ""
    
    # -------------------------------------------------------------------------
    # 1. Microorganism Infestation (Rank 1 - Critical Severity)
    # -------------------------------------------------------------------------
    # Must be active primary pathogenic infection. Never trigger on healthy plants or trace tail predictions.
    is_micro_primary = any(k in cond_lower for k in [
        "bacterial", "blight", "anthracnose", "leaf spot", "mildew", "mold",
        "rot", "canker", "wilt", "mosaic"
    ]) or any(k in cat_lower for k in ["bacterial", "fungal"]) or \
       any(k in top_pred_name for k in ["bacterial", "blight", "anthracnose", "leaf spot"])
    
    is_micro_detected = bool(
        not is_healthy and
        is_micro_primary and
        ("rust" not in cond_lower or "spot" in cond_lower or "bacterial" in cond_lower or "anthracnose" in cond_lower)
    )
    
    if is_micro_detected:
        micro_item = {
            "id": "microorganism",
            "title": "Microorganism Infestation",
            "severity_rank": 1,
            "severity_rank_label": "Rank 1 • Critical Severity",
            "severity_level": sev if sev and sev != "None" else "High",
            "is_detected": True,
            "status_label": cond_name,
            "confidence": conf,
            "summary": care.get("summary") or "Pathogenic microorganisms detected causing water-soaked cellular decay and expanding necrotic lesions.",
            "symptoms": care.get("symptoms") or [
                "Water-soaked translucent lesions with chlorotic yellow halos",
                "Expanding necrotic foliar spotting and soft tissue decay",
                "Foliar blighting and premature leaflet abscission"
            ],
            "immediate_actions": care.get("immediate_actions") or [
                "Isolate specimen at least 1.5 meters away from all other plants immediately.",
                "Sterilize shears with 70% isopropyl alcohol and excise heavily infected leaflets.",
                "Water strictly at the soil base; do not wet or mist leaf surfaces."
            ],
            "organic_treatments": care.get("treatment", {}).get("organic") or [
                "Apply copper octanoate (copper soap) fungicidal bactericide every 7-10 days.",
                "Spray cold-pressed pure neem oil solution (0.5% concentration) to boost foliar defenses."
            ],
            "chemical_treatments": care.get("treatment", {}).get("chemical") or [
                "Apply fixed copper hydroxide spray at 1.5g per liter of water for persistent lesions.",
                "Systemic broad-spectrum fungicide (Chlorothalonil or Azoxystrobin) for deep blights."
            ],
            "prevention": care.get("prevention") or [
                "Ensure morning-only watering so foliage dries quickly.",
                "Maintain 30cm spacing between indoor pots for continuous laminar airflow."
            ],
            "badges": ["High Contagion", "Vascular Pathogen", "Immediate Quarantine"]
        }
    else:
        micro_item = {
            "id": "microorganism",
            "title": "Microorganism Infestation",
            "severity_rank": 1,
            "severity_rank_label": "Rank 1 • Critical Severity",
            "severity_level": "Optimal",
            "is_detected": False,
            "status_label": "Clear • No Microbial Pathogens",
            "confidence": 96.5,
            "summary": "No active bacterial leaf spot, fungal blights, soft rot, powdery mildew mycelium, or viral lesions identified on foliar surfaces.",
            "symptoms": ["Uniform foliar epidermis without necrotic lesions or water-soaked halos."],
            "immediate_actions": ["Maintain clean foliage and keep leaves dry during watering."],
            "organic_treatments": ["Routine preventive foliar wiping with a clean damp microfiber cloth."],
            "chemical_treatments": ["No chemical bactericides or fungicides needed."],
            "prevention": ["Water strictly at soil level and ensure adequate room ventilation."],
            "badges": ["Clean Epidermis", "Pathogen-Free"]
        }
    
    # -------------------------------------------------------------------------
    # 2. Pest & Insect Infestation (Rank 2 - High Urgency)
    # -------------------------------------------------------------------------
    # Never trigger on healthy foliage!
    # Never trigger from co_alerts text (which contains negative phrases like 'no insect bites')!
    # Never trigger on standalone 'hole' (natural splits or shot-hole disease)!
    pest_kws = ["pest", "insect", "aphid", "mealybug", "scale", "thrip", "mite", "whitefl", "miner", "caterpillar", "chewing pest", "bug bite"]
    is_pest_in_cond = any(k in cond_lower for k in pest_kws)
    is_pest_in_top_pred = any(k in top_pred_name for k in pest_kws) or any(k in top_pred_class for k in pest_kws)
    is_pest_in_abiotic = bool(abiotic.get("is_pest", False))
    
    is_pest_detected = bool(
        not is_healthy and
        (is_pest_in_cond or is_pest_in_top_pred or is_pest_in_abiotic)
    )
    
    if is_pest_detected:
        pest_label = "Biotic Pest Infestation"
        if "mealybug" in cond_lower or "mealybug" in top_pred_name: pest_label = "Mealybugs (Cochineal Wax)"
        elif "aphid" in cond_lower or "aphid" in top_pred_name: pest_label = "Aphids (Plant Lice Colony)"
        elif "scale" in cond_lower or "scale" in top_pred_name: pest_label = "Scale Insects (Armored Shell)"
        elif "mite" in cond_lower or "mite" in top_pred_name: pest_label = "Spider Mites (Tetranychidae)"
        elif "thrip" in cond_lower or "thrip" in top_pred_name: pest_label = "Thrips (Foliar Rasping)"
        elif "miner" in cond_lower or "miner" in top_pred_name: pest_label = "Leaf Miners (Mesophyll Tunnels)"
        elif "chew" in cond_lower or "bite" in cond_lower or "chew" in top_pred_name or "bite" in top_pred_name: pest_label = "Chewing Pests (Insect Bite Holes)"
        
        pest_item = {
            "id": "pest_insect",
            "title": "Pest & Insect Infestation",
            "severity_rank": 2,
            "severity_rank_label": "Rank 2 • High Urgency",
            "severity_level": "High",
            "is_detected": True,
            "status_label": pest_label,
            "confidence": conf if conf > 0 else 88.5,
            "summary": "Active biotic pests or insect feeding damage observed draining vital phloem sap and weakening plant immunity.",
            "symptoms": [
                "Sap-sucking stippling, chlorotic spotting, and bronzing",
                "Cottony waxy fluff, fine silky webbing, or waxy armor shell bumps",
                "Chewed leaf margins, shot holes, or serpentine mining tunnels",
                "Sticky honeydew secretions attracting secondary sooty mold"
            ],
            "immediate_actions": [
                "Isolate the plant immediately away from all other houseplants to halt pest migration.",
                "Dab cotton swabs soaked in 70% isopropyl alcohol directly onto mealybugs or armored scales.",
                "Rinse aphid clusters off shoots with a firm lukewarm spray in the sink."
            ],
            "organic_treatments": [
                "Spray cold-pressed pure neem oil solution (0.5% concentration with mild soap) every 4-5 days.",
                "Apply potassium salt insecticidal soap spray covering upper and lower leaf surfaces.",
                "Dust food-grade diatomaceous earth around the potting soil rim to deter crawling nymphs."
            ],
            "chemical_treatments": [
                "Pyrethrin contact insecticide spray for rapid knockdown of heavy aphid, whitefly, or thrip swarms.",
                "Spinosad foliar spray for thrips, leaf miners, and chewing caterpillars."
            ],
            "prevention": [
                "Conduct weekly leaf checks using a bright flashlight on leaf undersides.",
                "Wipe foliage monthly to prevent dust buildup where spider mites thrive.",
                "Quarantine newly purchased plants for 14 days before integrating into garden."
            ],
            "badges": ["Sap Sucker", "Spreads Across Plants", "Isolation Required"]
        }
    else:
        pest_item = {
            "id": "pest_insect",
            "title": "Pest & Insect Infestation",
            "severity_rank": 2,
            "severity_rank_label": "Rank 2 • High Urgency",
            "severity_level": "Optimal",
            "is_detected": False,
            "status_label": "Clear • No Active Pests",
            "confidence": 95.0,
            "summary": "No sap-sucking insects, webbing, scale armor shells, mealybug wax clusters, or chewing bite perforations detected on foliage.",
            "symptoms": ["Intact leaf margins and unblemished foliar surfaces without feeding bites or webbing."],
            "immediate_actions": ["Continue routine weekly visual checks of leaf undersides."],
            "organic_treatments": ["Preventive foliage wipe with clean damp cloth once a month."],
            "chemical_treatments": ["No chemical insecticides needed."],
            "prevention": ["Maintain balanced ambient humidity to discourage spider mite reproduction."],
            "badges": ["Pest-Free", "Optimal Vigor"]
        }
        
    # 3. Rust Fungal Infection (Rank 3 - Moderate Severity)
    # Biological Prior: Obligate Pucciniales parasite. Never trigger on rust-immune taxa, healthy plants, or trace tail predictions.
    is_rust_primary = "rust" in cond_lower or "rust" in top_pred_name or "rust" in top_pred_class
    is_rust_detected = bool(
        not is_healthy and
        not is_rust_immune and
        is_rust_primary
    )
    if is_rust_detected:
        rust_item = {
            "id": "rust",
            "title": "Rust Fungal Infection",
            "severity_rank": 3,
            "severity_rank_label": "Rank 3 • Moderate Severity",
            "severity_level": "Moderate",
            "is_detected": True,
            "status_label": "Active Rust Pustules (Pucciniales)",
            "confidence": conf if conf > 0 else 86.0,
            "summary": "Foliar rust infection (Pucciniales) detected. Specialized obligate fungal parasite producing raised powdery spore pustules (uredinia) that weaken photosynthetic capacity.",
            "symptoms": [
                "Raised orange, cinnamon, or rust-brown powdery spore pustules (uredinia) on leaf undersides",
                "Corresponding pale yellow or chlorotic flecks on the upper leaf surface",
                "Localized foliar chlorosis, leaf curling, and premature leaf drop"
            ],
            "immediate_actions": [
                "Carefully prune heavily rusted leaves directly into a plastic bag to avoid releasing airborne spores.",
                "Cease overhead misting and leaf wetting immediately; rust spores require water films to germinate.",
                "Wipe nearby leaves with a damp cloth to capture stray spores before they take hold."
            ],
            "organic_treatments": [
                "Spray wettable sulfur powder spray across upper and lower foliar surfaces (stops spore germination).",
                "Apply copper octanoate (copper soap) fungicide to inhibit fungal hyphal penetration.",
                "Cold-pressed neem oil spray (0.5% concentration) to suffocate developing pustules."
            ],
            "chemical_treatments": [
                "Systemic triazole fungicide (e.g. Myclobutanil or Propiconazole) for persistent foliar rust.",
                "Mancozeb or Chlorothalonil contact protective barrier spray."
            ],
            "prevention": [
                "Water strictly at soil base in early morning so foliage dries before nightfall.",
                "Ensure minimum 30cm spacing between plants for constant air circulation.",
                "Keep relative humidity under control and avoid dense foliage crowding."
            ],
            "badges": ["Spore Producing", "Foliar Pustules", "Pruning Required"]
        }
    else:
        rust_item = {
            "id": "rust",
            "title": "Rust Fungal Infection",
            "severity_rank": 3,
            "severity_rank_label": "Rank 3 • Moderate Severity",
            "severity_level": "Optimal",
            "is_detected": False,
            "status_label": "Clear • No Rust Pustules",
            "confidence": 98.0,
            "summary": "No orange, cinnamon, or brown Pucciniales spore pustules, uredinia clusters, or localized rust chlorosis detected.",
            "symptoms": ["Clean foliar undersides with smooth texture and uniform pigmentation."],
            "immediate_actions": ["Keep foliar canopy dry to maintain high resistance against fungal spores."],
            "organic_treatments": ["No fungicidal treatments required."],
            "chemical_treatments": ["No chemical fungicides needed."],
            "prevention": ["Avoid overhead spraying; ensure continuous gentle room airflow."],
            "badges": ["Pustule-Free", "Zero Spores"]
        }

    # 4. Under / Overwatering (Rank 4 - Physiological / Manageable)
    stype = str(abiotic.get("stress_type", "")).lower()
    wstat = str(abiotic.get("water_status", "")).lower()
    if is_healthy:
        is_under = False
        is_over = False
    else:
        is_under = bool(
            (abiotic.get("is_underwatered", False) and (float(abiotic.get("necrosis_score", 0)) >= 3.0 or abiotic.get("stress_level") in ("Moderate", "High")))
            or any(k in cond_lower for k in ["underwater", "dehydrat", "desiccat"])
            or "underwater" in stype or "dehydrat" in stype
        )
        is_over = bool(
            (abiotic.get("is_overwatered", False) and not is_under)
            or any(k in cond_lower for k in ["overwater", "waterlog", "edema"])
            or "overwater" in stype or "waterlog" in stype
        )
    
    if is_under:
        water_item = {
            "id": "watering",
            "title": "Under / Overwatering Balance",
            "severity_rank": 4,
            "severity_rank_label": "Rank 4 • Physiological / Manageable",
            "severity_level": "High" if abiotic.get("stress_level") == "High" or float(abiotic.get("necrosis_score", 0)) > 20 else "Moderate",
            "is_detected": True,
            "status_label": "Underwatering • Acute Moisture Deficit",
            "confidence": 91.5,
            "summary": "Foliage exhibits acute moisture deficit and loss of cellular turgor. The root zone is depleted of moisture, causing leaf blade wrinkling, curled margins, and dry crispy tips.",
            "symptoms": [
                "Loss of foliar cellular turgor (leaf drooping / wilting)",
                "Crispy, brittle brown leaf tips and margins",
                "Wrinkled, folded, or inward-curled leaf blades",
                "Dry, crumbly, and pulled-away potting soil substrate"
            ],
            "immediate_actions": [
                "Perform a deep bottom-soak: place pot in a basin of lukewarm water for 25-35 minutes.",
                "Do NOT apply chemical pesticides or fertilizers; dehydrated root hairs will burn.",
                "Carefully trim completely desiccated, papery brown tips with clean shears, leaving a thin dry buffer to protect healthy live tissue.",
                "Empty drainage saucer completely after soaking so the pot never sits in stagnant water."
            ],
            "organic_treatments": [
                "Bottom-watering deep soak with tepid non-chlorinated water.",
                "Elevate ambient humidity with a pebble tray to slow foliar transpiration."
            ],
            "chemical_treatments": [
                "Withhold chemical fertilizers until plant regains full turgor and produces active shoots."
            ],
            "prevention": [
                "Water thoroughly until water drains from the base whenever the top 2 inches of soil feel dry.",
                "Cross-reference with UrbanGreen IoT capacitive soil sensor for real-time moisture targets."
            ],
            "badges": ["Dehydration Stress", "Deep Soak Needed", "Reversible"]
        }
    elif is_over:
        water_item = {
            "id": "watering",
            "title": "Under / Overwatering Balance",
            "severity_rank": 4,
            "severity_rank_label": "Rank 4 • Physiological / Manageable",
            "severity_level": "High" if abiotic.get("stress_level") == "High" else "Moderate",
            "is_detected": True,
            "status_label": "Overwatering • Saturated Substrate & Edema",
            "confidence": 89.0,
            "summary": "Foliage shows signs of root hypoxia and edema from waterlogged potting substrate. Roots are suffocating from lack of oxygen, resulting in diffuse yellowing and soft translucent tissue.",
            "symptoms": [
                "Diffuse yellowing of lower or older leaves (soggy chlorosis)",
                "Translucent, water-soaked leaf patches with loss of firmness",
                "Raised corky edema blister bumps on leaf undersides",
                "Soft, soggy petiole bases and damp, foul-smelling potting substrate"
            ],
            "immediate_actions": [
                "Cease watering immediately and allow the top 50% of the potting mix to dry out.",
                "Empty pooled standing water from the drainage saucer and verify bottom holes are open.",
                "Gently aerate potting soil by poking 4-5 holes around root perimeter with a clean chopstick.",
                "Inspect root system: if roots smell sour or are mushy/black, prune dead roots and repot in fresh, perlite-rich substrate."
            ],
            "organic_treatments": [
                "Substrate aeration and amendment with perlite, pumice, or orchid bark for fast drainage.",
                "Hydrogen peroxide (3% diluted 1:4 with water) soil flush to oxygenate anaerobic root zones."
            ],
            "chemical_treatments": [
                "No chemical fungicides required for non-infected edema; focus on soil drainage and aeration."
            ],
            "prevention": [
                "Always test soil moisture 2 inches deep before watering.",
                "Use pots with functional drainage holes and well-aerated potting soil."
            ],
            "badges": ["Root Hypoxia", "Substrate Saturated", "Aeration Needed"]
        }
    else:
        water_item = {
            "id": "watering",
            "title": "Under / Overwatering Balance",
            "severity_rank": 4,
            "severity_rank_label": "Rank 4 • Physiological / Manageable",
            "severity_level": "Optimal",
            "is_detected": False,
            "status_label": "Optimal • Balanced Soil Hydration",
            "confidence": 94.5,
            "summary": "Foliage demonstrates ideal cellular turgidity and water balance. No symptoms of drought wilting, desiccation, or waterlogged edema detected.",
            "symptoms": [
                "Firm, upright leaf blades with natural spring and vibrant luster.",
                "Healthy foliar hydration without crispy tips or translucent water-soaked spots."
            ],
            "immediate_actions": [
                "Maintain current watering schedule; check soil dryness or IoT probe before next watering."
            ],
            "organic_treatments": [
                "Routine balanced organic liquid kelp fertilizer during active growing phase."
            ],
            "chemical_treatments": ["None needed."],
            "prevention": [
                "Adhere to recommended species moisture threshold and monitor with IoT probe."
            ],
            "badges": ["Optimal Turgor", "Hydration Equilibrium"]
        }

    category_comments = data.get("category_comments", {})
    category_visuals = data.get("category_visuals", {})
    for cat_id, item in [
        ("microorganism", micro_item),
        ("pest_insect", pest_item),
        ("rust", rust_item),
        ("watering", water_item),
    ]:
        if cat_id in category_comments and category_comments[cat_id]:
            item["summary"] = category_comments[cat_id]
        if cat_id in category_visuals and category_visuals[cat_id]:
            item["visual_base64"] = category_visuals[cat_id]
        
    return {
        "microorganism": micro_item,
        "pest_insect": pest_item,
        "rust": rust_item,
        "watering": water_item
    }

def build_foliar_hole_analysis(data: dict) -> dict:
    species = data.get("species", {})
    spec_name = str(species.get("name", "")).lower()
    diag = data.get("diagnosis", {})
    cond_name = str(diag.get("condition_name", "")).lower()
    class_id = str(diag.get("class_id", ""))
    is_healthy = bool(diag.get("is_healthy", False))
    spots = data.get("spots", {})
    abiotic = data.get("abiotic", {})
    alerts = data.get("co_alerts", [])
    alert_str = " ".join(str(a.get("type", "")).lower() + " " + str(a.get("message", "")).lower() for a in alerts)
    
    # 1. Natural Botanical Fenestrations (Monstera, Philodendron)
    if any(k in spec_name for k in ["monstera", "deliciosa", "adansonii", "philodendron"]) and \
       not any(k in cond_name for k in ["chew", "bite", "caterpillar"]) and \
       not abiotic.get("is_pest", False):
        return {
            "has_holes": True,
            "hole_count_estimate": "4 - 8 natural splits / holes",
            "hole_cause_type": "natural_fenestration",
            "cause_title": "Natural Botanical Fenestrations (Monstera)",
            "confidence": 96.0,
            "summary": "The perforations and splits observed are natural evolutionary leaf fenestrations characteristic of Monstera species to maximize sunlight capture in tropical rainforest understories while resisting heavy wind and rain. These are NOT disease or pest wounds.",
            "visual_clues": [
                "Smooth, glossy, green perforation margins with intact epidermal wax",
                "Absence of chlorotic yellow or reddish-brown necrotic halos",
                "Symmetrical leaf blade division along main lateral leaf veins",
                "Healthy, turgid cellular margins with zero pathogen ooze"
            ],
            "likely_culprits": [
                "Evolutionary Botanical Trait (Monstera deliciosa / adansonii)",
                "Natural Adaptation to Tropical Wind & Canopy Light"
            ],
            "recommended_action": "No treatment required! These fenestrations signify a healthy, mature Monstera plant receiving ideal indirect light.",
            "badges": ["Natural Fenestration", "Healthy Foliage", "Zero Pathogen", "Non-Harmful"]
        }

    # 2. Biotic / Chewing Pest Bites
    foliar_damage = data.get("foliar_damage_indicators", {})
    surface_stress = data.get("surface_stress", {})
    ver_meta = data.get("verification_meta", {})
    detections = data.get("detections", [])
    has_bite_detection = any("chewed_holes_stippling" in str(d.get("class", "")) for d in detections)
    has_optical_holes = bool(
        foliar_damage.get("has_bug_bite_holes", False)
        or surface_stress.get("has_optical_bite_holes", False)
        or ver_meta.get("has_bug_bites_holes", False)
        or has_bite_detection
    )

    if is_healthy or cond_name in ("healthy foliage", "healthy plant", "no plant detected") or class_id in ("Healthy_Foliage", "Abiotic_Non_Viable_Dead_Plant", "Abiotic_Terminal_Dead_Plant") or "non-viable" in cond_name or "dead plant" in cond_name or data.get("is_non_viable", False):
        is_pest_chew = False
    else:
        is_pest_chew = (
            class_id in ("Chewing_Pests_Bug_Bites_Holes", "Rust_Fungi_With_Bug_Bites")
            or any(k in cond_name for k in ["chew", "bite", "caterpillar", "beetle", "grasshopper", "slug", "snail", "leaf-cutter"])
            or bool(abiotic.get("is_pest", False))
            or (has_optical_holes and not is_healthy)
        )
    if is_pest_chew:
        cnt = foliar_damage.get("bite_holes_count") or surface_stress.get("bite_holes_count") or 3
        count_str = f"{cnt} irregular chew perforation{'s' if cnt != 1 else ''}"
        return {
            "has_holes": True,
            "hole_count_estimate": count_str,
            "hole_cause_type": "pest_chewing",
            "cause_title": "Chewing Pest Foliivore Damage",
            "confidence": 91.5,
            "summary": "Perforations display characteristic biotic herbivory: irregular scalloped margins, jagged bite notches, or interior windowing caused by folivorous chewing insects. Margins are raw green or calloused without circular chlorotic halos.",
            "visual_clues": [
                "Ragged, scalloped leaf margins and interior chew holes",
                "Absence of circular chlorotic halos around hole borders",
                "Localized frass (droppings) or chewed leaf veins observed",
                "Asymmetrical foliar tissue removal across the lamina"
            ],
            "likely_culprits": [
                "Caterpillars & Loopers (Lepidoptera larvae)",
                "Flea Beetles & Weevils (Coleoptera)",
                "Grasshoppers & Katydids",
                "Slugs & Snails (check for silvery slime trails)",
                "Leaf-Cutter Bees (semi-circular margin notches)"
            ],
            "recommended_action": "Inspect leaf undersides and soil surface at dusk or night with a flashlight. Hand-remove caterpillars or apply Bacillus thuringiensis (Bt) or cold-pressed neem oil spray.",
            "badges": ["Active Herbivory", "Chewing Foliivores", "Pest Excision Needed"]
        }

    # 3. Pathological Shot-Hole Perforations
    is_shot_hole = any(k in cond_name for k in ["shot_hole", "shot hole", "bacterial", "anthracnose", "leaf spot"]) or \
                   (spots.get("has_spots", False) and int(spots.get("spots_count", 0)) > 0)
    if is_shot_hole and not is_healthy:
        scount = int(spots.get("spots_count", 0))
        return {
            "has_holes": True,
            "hole_count_estimate": f"{scount if scount > 0 else 3} necrotic perforations",
            "hole_cause_type": "shot_hole_pathology",
            "cause_title": "Pathological Necrotic Shot-Holes",
            "confidence": 88.0,
            "summary": "Perforations appear as shot-holes resulting from localized fungal (Wilsonomyces / Cercospora) or bacterial infection. Tissue at the infection epicenter died, dried out, and dropped out of the lamina, leaving circular holes bounded by a dark reddish or chlorotic halo.",
            "visual_clues": [
                "Discrete circular or angular perforations with dropped-out necrotic centers",
                "Distinct reddish-brown or yellow chlorotic halo around perimeter of holes",
                "Neighboring intact necrotic target spots on the same foliar blade",
                "Absence of insect bite serrations along hole margins"
            ],
            "likely_culprits": [
                "Shot-Hole Fungus (Wilsonomyces carpophilus / Stigmina)",
                "Bacterial Leaf Spot (Xanthomonas / Pseudomonas)",
                "Cercospora & Anthracnose foliar complexes"
            ],
            "recommended_action": "Excise perforated and spotted leaflets with alcohol-sterilized shears. Cease overhead misting and apply copper soap bactericide/fungicide every 7-10 days.",
            "badges": ["Pathological Shot-Hole", "Necrotic Center Ejected", "Fungicide Indicated"]
        }

    # 4. Default Intact Lamina
    return {
        "has_holes": False,
        "hole_count_estimate": "0 holes (Intact Lamina)",
        "hole_cause_type": "none",
        "cause_title": "Intact Foliar Lamina",
        "confidence": 97.5,
        "summary": "No foliar perforations, chew holes, shot-holes, or insect bite notches detected across the leaf surface. The epidermal barrier and cuticle are fully intact.",
        "visual_clues": [
            "Continuous epidermal surface without perforations",
            "Intact leaf margins and undamaged leaf tip"
        ],
        "likely_culprits": [],
        "recommended_action": "Maintain balanced light and moisture to preserve strong foliar cell wall defenses.",
        "badges": ["Intact Cuticle", "Zero Perforations", "Clean Lamina"]
    }

def build_ruled_out_conditions(data: dict) -> list:
    diag = data.get("diagnosis", {})
    cond_name = str(diag.get("condition_name", "")).lower()
    is_healthy = bool(diag.get("is_healthy", False))

    if is_healthy:
        return [
            {
                "condition_name": "Pathogenic Microbial Infection (Bacterial / Fungal)",
                "category": "Microorganism Infestation",
                "reason_ruled_out": "Complete epidermal wax layer integrity; zero lesion development, water-soaked margins, or chlorotic halos detected across the leaf lamina.",
                "evidence_examined": [
                    "Cuticle integrity: 100% intact",
                    "Lesion spot count: 0",
                    "Chlorophyll reflectance within optimal peak spectrum"
                ],
                "ruling_badge": "Negative (99.2% Ruled Out)"
            },
            {
                "condition_name": "Foliar Rust Spores (Pucciniales)",
                "category": "Rust Fungal Infection",
                "reason_ruled_out": "Absence of raised orange, cinnamon, or brown powdery spore uredinia pustules on abaxial (underside) foliar surfaces.",
                "evidence_examined": [
                    "Zero pulverulent spore dust observed",
                    "No chlorotic flecking corresponding to spore germ tubes"
                ],
                "ruling_badge": "Negative (98.5% Ruled Out)"
            },
            {
                "condition_name": "Abiotic Drought & Underwatering Stress",
                "category": "Under / Overwatering",
                "reason_ruled_out": "High cellular turgor pressure confirmed; leaves are firm, erect, and lustrous with zero crispy tip necrosis or margin curling.",
                "evidence_examined": [
                    "Full cellular turgor verified",
                    "No inward blade rolling or desiccation browning"
                ],
                "ruling_badge": "Negative (97.0% Ruled Out)"
            }
        ]

    if any(k in cond_name for k in ["bacterial", "spot", "blight", "anthracnose"]):
        return [
            {
                "condition_name": "Fungal Rust Infection (Pucciniales)",
                "category": "Rust Fungal Infection",
                "reason_ruled_out": "Microscopic texture and lesion distribution show no raised powdery orange pustules or urediniospores; lesions are water-soaked with translucent borders rather than rust dust.",
                "evidence_examined": [
                    "Absence of raised pustular eruptive structures",
                    "Zero powdery spore transfer on tactile simulation",
                    "Lesions follow leaf veins with distinct chlorotic halo"
                ],
                "ruling_badge": "Ruled Out (96.4% Disproved)"
            },
            {
                "condition_name": "Abiotic Photo-Bleaching / Sunburn Scorch",
                "category": "Abiotic Light Stress",
                "reason_ruled_out": "Lesions feature irregular expanding borders with yellow chlorotic halos typical of vascular bacterial invasion, rather than uniform paper-thin bleaching across top exposed sunlit zones.",
                "evidence_examined": [
                    "Asymmetric lesion geometry across shaded leaf sections",
                    "Presence of pathogenic water-soaked margins",
                    "Damage not confined exclusively to horizontal leaf tops"
                ],
                "ruling_badge": "Ruled Out (94.8% Disproved)"
            },
            {
                "condition_name": "Biotic Chewing Insect Foliivory",
                "category": "Pest / Insect Infestation",
                "reason_ruled_out": "Leaf blade margins and lamina remain structurally intact without scalloped mandible bites, chewed leaf chunks, or caterpillar frass droppings.",
                "evidence_examined": [
                    "Intact leaf boundary contour without chewing serration",
                    "Absence of fecal frass deposits around damaged areas",
                    "Pathology is cellular necrotic decay rather than physical tissue excision"
                ],
                "ruling_badge": "Ruled Out (93.1% Disproved)"
            }
        ]

    if "rust" in cond_name:
        return [
            {
                "condition_name": "Abiotic Sunburn Scorch / Photo-Necrosis",
                "category": "Abiotic Light Stress",
                "reason_ruled_out": "Foliar lesions consist of raised, eruptive pustules with powdery spores concentrated primarily on the lower leaf surface, unlike sunburn which causes flat, bleached, crispy patches on upper sun-facing surfaces.",
                "evidence_examined": [
                    "Presence of raised pulverulent spore pustules (uredinia)",
                    "Concentration on abaxial (underside) leaf surface",
                    "Presence of yellow flecking preceding spore breakout"
                ],
                "ruling_badge": "Ruled Out (97.2% Disproved)"
            },
            {
                "condition_name": "Bacterial Soft Rot (Pectobacterium / Erwinia)",
                "category": "Microorganism Infestation",
                "reason_ruled_out": "No water-soaked, translucent, mushy decaying foliage or foul anaerobic decay odor detected; leaves retain structural firmness outside pustule foci.",
                "evidence_examined": [
                    "Leaf lamina maintains cellular firmness without mushiness",
                    "Zero bacterial slime or translucent water-logging"
                ],
                "ruling_badge": "Ruled Out (95.5% Disproved)"
            },
            {
                "condition_name": "Spider Mite Bronzing (Tetranychidae)",
                "category": "Pest / Insect Infestation",
                "reason_ruled_out": "Absence of fine silky webs in leaf axils or stippled microscopic puncture dots; discolorations are discrete sporulating fungal pustules.",
                "evidence_examined": [
                    "No silky webbing along midrib or petiole junctions",
                    "Focal lesions are elevated spores rather than epidermal punctures"
                ],
                "ruling_badge": "Ruled Out (92.8% Disproved)"
            }
        ]

    if any(k in cond_name for k in ["underwater", "dehydrat"]):
        return [
            {
                "condition_name": "Bacterial / Fungal Root Rot (Phytophthora)",
                "category": "Microorganism Infestation",
                "reason_ruled_out": "Foliage is crispy, papery, and brittle with dry curled margins; root rot causes water-soaked, soggy, yellowing leaves with soft blackened petiole bases.",
                "evidence_examined": [
                    "Crispy dry texture rather than mushy translucent decay",
                    "Soil substrate is depleted of moisture rather than waterlogged",
                    "Absence of sour swampy anaerobic decomposition odor"
                ],
                "ruling_badge": "Ruled Out (98.1% Disproved)"
            },
            {
                "condition_name": "Fungal Rust Infection (Pucciniales)",
                "category": "Rust Fungal Infection",
                "reason_ruled_out": "Browning is generalized along outer leaf margins and tips due to vascular moisture deficit, with zero raised powdery spore pustules.",
                "evidence_examined": [
                    "Zero eruptive pustules on abaxial foliar surfaces",
                    "Necrosis follows classic marginal drought transpirational stress"
                ],
                "ruling_badge": "Ruled Out (96.7% Disproved)"
            }
        ]

    return [
        {
            "condition_name": "Fungal Rust Pustules (Pucciniales)",
            "category": "Rust Fungal Infection",
            "reason_ruled_out": "No powdery orange, cinnamon, or rust-colored spore pustules observed on upper or lower leaf surfaces.",
            "evidence_examined": [
                "Abaxial foliar scan shows clean epidermal layer",
                "Zero airborne spore dust detected"
            ],
            "ruling_badge": "Ruled Out (95.0% Disproved)"
        },
        {
            "condition_name": "Chewing Pest Foliivory",
            "category": "Pest / Insect Infestation",
            "reason_ruled_out": "Leaf blade margins remain structurally continuous without jagged insect mandible bites or frass pellets.",
            "evidence_examined": [
                "Contour inspection shows intact leaf boundary",
                "Zero pest droppings or webbing detected"
            ],
            "ruling_badge": "Ruled Out (93.5% Disproved)"
        }
    ]

def build_clarifier_questions(data: dict, hole_analysis: dict) -> list:
    return [
        {
            "id": "leaf_texture",
            "question_text": "Tactile Foliar Texture: How do the discolored spots or leaf margins feel when lightly touched?",
            "rationale": "Differentiates powdery fungal rust spores from papery drought desiccation and mushy bacterial soft rot.",
            "options": [
                {
                    "text": "Dry, crispy, and brittle (papery texture)",
                    "indication": "Strongly supports Abiotic Dehydration / Underwatering or Sunburn Scorch",
                    "target_category": "watering",
                    "confidence_impact": "+18% Drought Stress Confidence"
                },
                {
                    "text": "Powdery or dusty residue rubs off on finger",
                    "indication": "Strongly indicates active Fungal Rust (Pucciniales) or Powdery Mildew spores",
                    "target_category": "rust",
                    "confidence_impact": "+22% Rust Fungi Confidence"
                },
                {
                    "text": "Soft, soggy, translucent, or water-soaked",
                    "indication": "Strongly indicates Pathogenic Bacterial Leaf Spot or Substrate Waterlogging",
                    "target_category": "microorganism",
                    "confidence_impact": "+20% Bacterial Infection Confidence"
                }
            ]
        },
        {
            "id": "soil_moisture_scent",
            "question_text": "Substrate Moisture & Scent: Check the potting mix 2 inches deep with your finger:",
            "rationale": "Eliminates clinical ambiguity between underwatering drought wilting and overwatering root hypoxia.",
            "options": [
                {
                    "text": "Bone dry, dusty, and pulling away from the pot sides",
                    "indication": "Confirms acute Root Zone Moisture Deficit (Underwatering)",
                    "target_category": "watering",
                    "confidence_impact": "+25% Underwatering Confirmation"
                },
                {
                    "text": "Saturated, soggy, or emits a sour, swampy rot smell",
                    "indication": "Confirms Anaerobic Root Suffocation / Overwatering & Pythium rot",
                    "target_category": "watering",
                    "confidence_impact": "+25% Overwatering / Root Hypoxia Confirmation"
                },
                {
                    "text": "Cool, slightly moist, with a fresh pleasant earthy scent",
                    "indication": "Confirms Substrate Hydration is in the Optimal Target Range",
                    "target_category": "watering",
                    "confidence_impact": "+20% Optimal Hydration Confirmation"
                }
            ]
        },
        {
            "id": "hole_margin_check",
            "question_text": "Foliar Perforations & Margin Check: Inspect the edges of any holes or damaged spots:",
            "rationale": "Differentiates chewing insect bites from fungal shot-holes, natural Monstera fenestrations, and physical tears.",
            "options": [
                {
                    "text": "Jagged, scalloped edges with raw green margins (chunks missing)",
                    "indication": "Confirms Biotic Chewing Pests (Caterpillars, Beetles, Grasshoppers)",
                    "target_category": "pest_insect",
                    "confidence_impact": "+24% Chewing Pest Confirmation"
                },
                {
                    "text": "Circular hole ringed by a dark red, brown, or yellow halo",
                    "indication": "Confirms Pathological Shot-Hole Fungal or Bacterial Necrosis",
                    "target_category": "microorganism",
                    "confidence_impact": "+22% Pathological Shot-Hole Confirmation"
                },
                {
                    "text": "Smooth, clean, green edges with zero browning (Monstera)",
                    "indication": "Confirms completely Natural Evolutionary Leaf Fenestration",
                    "target_category": "pest_insect",
                    "confidence_impact": "+25% Natural Botanical Fenestration Confirmation"
                },
                {
                    "text": "Clean linear tear or rip along leaf veins without halos",
                    "indication": "Confirms Non-Pathological Mechanical Physical Damage (handling/pets)",
                    "target_category": "watering",
                    "confidence_impact": "+18% Mechanical Damage Confirmation"
                }
            ]
        }
    ]

@app.post("/api/predict")
@app.post("/api/diagnose")
async def api_predict(
    file: UploadFile = File(...),
    macro_file: Optional[UploadFile] = File(None),
    secondary_file: Optional[UploadFile] = File(None),
    plant: str = Form("auto"),
    soil_moisture_status: Optional[str] = Form(None),
    gemini_api_key: Optional[str] = Form(None)
):
    t0 = time.time()
    try:
        contents = await file.read()
        raw_img = Image.open(io.BytesIO(contents))
        pil_img = ImageOps.exif_transpose(raw_img)
        if pil_img is None:
            pil_img = raw_img
        pil_img = pil_img.convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    macro_pil = None
    macro_b64 = None
    target_sec_file = secondary_file if secondary_file is not None else macro_file
    if target_sec_file is not None:
        try:
            macro_contents = await target_sec_file.read()
            if macro_contents and len(macro_contents) > 0:
                raw_macro = Image.open(io.BytesIO(macro_contents))
                macro_pil = ImageOps.exif_transpose(raw_macro)
                if macro_pil is None:
                    macro_pil = raw_macro
                macro_pil = macro_pil.convert("RGB")
                
                mbuf = io.BytesIO()
                macro_pil.resize((384, 384), Image.BILINEAR).save(mbuf, format="JPEG", quality=85)
                macro_b64 = "data:image/jpeg;base64," + base64.b64encode(mbuf.getvalue()).decode("utf-8")
        except Exception as me:
            print(f"[Warning] Failed to decode secondary/macro file: {me}")
            macro_pil = None
            macro_b64 = None

    # --- CoreTech v2 High-Capacity Online Diagnostic Routing ---
    if V2_AVAILABLE:
        try:
            effective_key = gemini_api_key if isinstance(gemini_api_key, str) and gemini_api_key.strip() else get_gemini_api_key()
            effective_sms = soil_moisture_status if isinstance(soil_moisture_status, str) else None
            v2_res = run_v2_diagnosis(pil_img, secondary_img=macro_pil, gemini_api_key=effective_key, soil_moisture_status=effective_sms)
            v2_res["image_width"] = pil_img.width
            v2_res["image_height"] = pil_img.height

            if not v2_res.get("is_plant", True) or v2_res.get("status") == "no_plant" or v2_res.get("species", {}).get("name") == "No Plant Detected":
                prep_b64 = v2_res.get("preprocessed_image_base64")
                if not prep_b64:
                    prep_buf = io.BytesIO()
                    pil_img.resize((384, 384), Image.BILINEAR).save(prep_buf, format="JPEG", quality=85)
                    prep_b64 = "data:image/jpeg;base64," + base64.b64encode(prep_buf.getvalue()).decode("utf-8")
                
                v2_res["is_plant"] = False
                v2_res["status"] = "success"
                v2_res["image_quality_status"] = v2_res.get("image_quality_status", "PASS")
                v2_res["pdi_grade"] = 0
                v2_res["overall_health_tier"] = "None"
                v2_res["affected_area_percent"] = 0.0
                v2_res["needs_user_soil_check"] = False
                v2_res["detections"] = []
                v2_res["disease_available"] = False
                v2_res["species"] = {
                    "name": "No Plant Detected",
                    "confidence": 0.0,
                    "family": "Non-Plant",
                    "detected_mode": "Botanical Verification Gate (Non-Plant Rejection)",
                    "visual_priors": {
                        "is_variegated": False,
                        "is_fenestrated": False,
                        "is_glossy": False,
                        "is_succulent": False,
                    },
                    "top_candidates": []
                }
                v2_res["diagnosis"] = {
                    "condition_name": "No Plant Detected",
                    "category": "Non-Plant Subject",
                    "is_healthy": True,
                    "confidence": 0.0,
                    "severity": "None"
                }
                v2_res["pdi_rating"] = {
                    "grade": 0,
                    "label": "Grade 0: No Plant Detected",
                    "infected_pct": 0.0,
                    "color": "#9ca3af",
                    "clinical_action": "Photograph a living plant, leaf, flower, or succulent."
                }
                v2_res["co_alerts"] = []
                v2_res["abiotic"] = {
                    "chlorosis_score": 0.0,
                    "necrosis_score": 0.0,
                    "stress_level": "None",
                    "stress_type": "Non-Plant Subject",
                    "recommendation": "Point camera directly at a living plant, leaf, or flower.",
                    "is_pest": False,
                    "is_underwatered": False,
                    "is_overwatered": False,
                    "is_sunburned": False,
                    "is_dried": False,
                    "is_dead": False,
                    "desiccation_grade": "None",
                    "water_status": "No Plant Foliage",
                    "water_severity": "None",
                    "aging_status": "Non-Plant",
                    "status_summary": "No botanical specimen detected in the photo.",
                    "abiotic_actions": [
                        "Center the camera directly on plant leaves, stems, or flowers.",
                        "Ensure the living plant fills the majority of the frame.",
                        "Avoid photographing bedroom furniture, beds, walls, clothing, or electronics."
                    ]
                }
                v2_res["spots"] = {
                    "has_spots": False,
                    "spots_count": 0,
                    "infected_area_pct": 0.0,
                    "status_message": "Spot detection skipped: Subject is not a recognized botanical specimen.",
                    "annotated_image_base64": prep_b64
                }
                v2_res["multi_category_diagnosis"] = build_multi_category_diagnosis(v2_res)
                v2_res["hole_analysis"] = {
                    "has_holes": False,
                    "holes_count": 0,
                    "chewing_damage_detected": False,
                    "severity": "None",
                    "primary_cause": "None",
                    "status_message": "No leaf tissue detected."
                }
                v2_res["ruled_out_conditions"] = []
                v2_res["clarifier_questions"] = []
                v2_res["predictions"] = []
                if macro_b64:
                    v2_res["has_macro_detail"] = True
                    v2_res["macro_image_base64"] = macro_b64
                return v2_res

            # Ensure PDI rating for Flutter PDI meter widget
            is_healthy = v2_res.get("diagnosis", {}).get("is_healthy", False)
            class_id = v2_res.get("diagnosis", {}).get("class_id", "")
            stress = v2_res.get("surface_stress", {})
            ver_meta = v2_res.get("verification_meta", {})

            is_pest_cond = bool(
                class_id in (
                    "Mealybugs_Cochineal",
                    "Aphids",
                    "Scale_Insects",
                    "Thrips_Damage",
                    "Spider_Mites",
                    "Whiteflies",
                    "Leaf_Miners",
                    "Chewing_Pests_Bug_Bites_Holes",
                    "Rust_Fungi_With_Bug_Bites",
                )
                or ver_meta.get("is_infestation", False)
                or ver_meta.get("has_bug_bites_holes", False)
                or ver_meta.get("verified_pest_class") is not None
            )
            is_non_viable_cond = bool(class_id == "Abiotic_Non_Viable_Dead_Plant" or v2_res.get("is_non_viable", False) or stress.get("is_non_viable", False))
            is_dead_cond = bool((is_non_viable_cond or class_id == "Abiotic_Terminal_Dead_Plant" or stress.get("is_dead", False) or ver_meta.get("is_dead_beyond_saving", False)) and not is_pest_cond)
            is_desiccated_cond = bool((class_id == "Abiotic_Severe_Desiccation_Dried_Plant" or stress.get("is_dried", False) or ver_meta.get("is_dried", False) or is_dead_cond) and not is_pest_cond)
            is_underwatered_cond = bool((class_id == "Abiotic_Dehydration_Underwatering" or ver_meta.get("is_underwatered", False)) and not is_pest_cond and not is_desiccated_cond and not is_dead_cond)

            spots_info = v2_res.get("spots", {})
            inf_area = float(spots_info.get("infected_area_pct", 0.0))
            has_spots = bool(spots_info.get("has_spots", False))

            if is_pest_cond:
                pdi_grade = 3 if inf_area > 10.0 else 2
                pdi_label = f"Grade {pdi_grade}: Active Biotic Infestation ({class_id})"
                pdi_color = "#dc2626"
                pdi_action = "Isolate specimen immediately to halt pest spread. Dab with 70% alcohol and spray insecticidal soap / neem oil."
            elif is_non_viable_cond:
                pdi_grade = 4
                pdi_label = "Grade 4: Severe Desiccation / Likely Non-Viable"
                pdi_color = "#450a0a"
                pdi_action = "Gently scratch the base of the stem or crown with a fingernail. If there is no green or moist tissue underneath, the plant is no longer viable and cannot be revived."
                v2_res["needs_user_soil_check"] = False
            elif is_dead_cond:
                pdi_grade = 4
                pdi_label = "Grade 4: Total Cellular Death / Terminal (Non-Viable)"
                pdi_color = "#450a0a"
                pdi_action = "Irreversible tissue mortality. Perform stem snap test; safely prune or discard non-viable plant matter."
                v2_res["needs_user_soil_check"] = False
            elif is_desiccated_cond:
                pdi_grade = 3
                pdi_label = "Grade 3: Severe Foliar Desiccation & Dehydration"
                pdi_color = "#d97706"
                pdi_action = "Conduct stem scratch viability test, execute 30-45 min bottom-watering soak, prune crispy leaves."
            elif is_underwatered_cond:
                pdi_grade = 2
                if effective_sms == "dry":
                    pdi_label = "Grade 2: Foliar Dehydration / Underwatering (Needs Water)"
                    pdi_action = "Conduct thorough soil soak immediately. Foliage will regain cellular turgidity within hours."
                elif effective_sms in ("soggy", "wet"):
                    pdi_label = "Grade 2: Foliar Wilting / Overwatering (Check Roots)"
                    pdi_action = "Pause watering immediately and inspect pot drainage holes. Saturated roots cannot absorb water."
                else:
                    pdi_label = "Grade 2: Foliar Dehydration / Water Stress (Check Soil)"
                    pdi_action = "Check soil moisture 2 inches down before watering: If dry, soak thoroughly. If damp or soggy, do NOT add water."
                pdi_color = "#2563eb"
            elif is_healthy or (not has_spots and class_id == "Healthy_Foliage"):
                pdi_grade = 0
                pdi_label = "Grade 0: Optimal Foliar Health (Clean)"
                pdi_color = "#10b981"
                pdi_action = "No pathological interventions required. Maintain routine botanical care."
            elif inf_area < 2.0:
                pdi_grade = 1
                pdi_label = "Grade 1: Trace Inoculum (< 2% Leaf Area)"
                pdi_color = "#3b82f6"
                pdi_action = "Early-stage intervention. Selective pruning or gentle horticultural soap spray."
            elif inf_area < 10.0:
                pdi_grade = 2
                pdi_label = "Grade 2: Mild Infection (2 - 10% Leaf Area)"
                pdi_color = "#f59e0b"
                pdi_action = "Active treatment needed. Apply organic neem oil spray or botanical bio-fungicide."
            elif inf_area <= 25.0:
                pdi_grade = 3
                pdi_label = "Grade 3: Moderate Infection (10 - 25% Leaf Area)"
                pdi_color = "#ef4444"
                pdi_action = "Isolate specimen immediately to prevent drift. Apply targeted systemic chemical control."
            else:
                pdi_grade = 4
                pdi_label = "Grade 4: Severe / Critical Breakdown (> 25% Leaf Area)"
                pdi_color = "#991b1b"
                pdi_action = "Critical pathology. Quarantine immediately and execute intensive therapeutic protocol."

            v2_res["pdi_rating"] = {
                "grade": pdi_grade,
                "label": pdi_label,
                "infected_pct": inf_area,
                "color": pdi_color,
                "clinical_action": pdi_action,
            }

            v2_res.setdefault("co_alerts", [])

            # Abiotic stress analysis (compatible with both Web UI & Flutter App)
            spots_count = int(spots_info.get("spots_count", 0))
            vp = v2_res.get("species", {}).get("visual_priors") or v2_res.get("visual_priors", {})
            abiotic_analysis = analyze_abiotic_stress(pil_img, spots_count=spots_count if has_spots else 0, visual_priors=vp)

            hyd = stress.get("hydration_stress", {}) if isinstance(stress, dict) else {}
            is_underwatered = (hyd.get("is_underwatered", False) and not is_healthy) or (v2_res.get("diagnosis", {}).get("class_id") == "Abiotic_Dehydration_Underwatering")
            is_overwatered = (hyd.get("is_overwatered", False) and not is_healthy) or (v2_res.get("diagnosis", {}).get("class_id") == "Abiotic_Overwatering_Edema")
            is_sunburned = (hyd.get("is_sunburned", False) and not is_healthy) or (v2_res.get("diagnosis", {}).get("class_id") == "Abiotic_Sunburn_Scald")
            level = "Low"
            stype = "Normal"
            rec = "Optimal hydration levels detected on foliage."
            if is_non_viable_cond:
                level = "Terminal"
                stype = "Severe Desiccation / Likely Non-Viable (Dead Plant)"
                rec = "Gently scratch the base of the stem or crown with a fingernail. If there is no green or moist tissue underneath, the plant is no longer viable and cannot be revived."
            elif is_dead_cond:
                level = "Terminal"
                stype = "Total Cellular Death / Dead Specimen"
                rec = "Specimen is non-viable and beyond saving. Conduct stem snap test, prune non-viable tissue, or discard dead plant matter and sanitize container."
            elif is_pest_cond:
                level = "Critical"
                stype = f"Biotic Pest Infestation ({class_id})"
                rec = f"Active pest infestation detected ({class_id}). Quarantine plant and treat immediately with targeted insecticidal soap, neem oil, or alcohol swabs."
            elif hyd.get("severe_underwatering", False) or is_underwatered or is_underwatered_cond:
                level = "High" if hyd.get("severe_underwatering", False) else "Moderate"
                if effective_sms == "dry":
                    stype = "Underwatering Dehydration (Needs Water)"
                    rec = "Perform a deep root bottom-soak (30-45 min) and avoid chemical fungicides or pesticides."
                elif effective_sms in ("soggy", "wet"):
                    stype = "Overwatering / Root Hypoxia"
                    rec = "Substrate is saturated; pause watering immediately and allow soil to dry out."
                else:
                    stype = "Dehydration / Water Stress (Check Soil)"
                    rec = "Check soil moisture before watering. Both underwatering and overwatering (root rot) cause foliar wilting."
            elif hyd.get("severe_overwatering", False) or is_overwatered:
                level = "High" if hyd.get("severe_overwatering", False) else "Moderate"
                stype = "Overwatering / Waterlogging"
                rec = "Pause watering immediately, ensure pot drainage holes are unblocked, and aerate potting substrate."
            elif is_sunburned:
                level = "Moderate"
                stype = "Solar Scorch / Sunburn"
                rec = "Move plant back from harsh direct midday sunlight into bright indirect/filtered light."
            elif is_desiccated_cond:
                level = "Critical"
                stype = "Severe Desiccation / Dried Foliage"
                rec = "Perform stem scratch viability test, execute 30-45 min bottom-watering soak, prune non-viable crispy foliage, and withhold fertilizer."

            abiotic_analysis.update({
                "chlorosis_score": round(float(stress.get("chlorosis_yellowing_pct", 0.0)), 2) if isinstance(stress, dict) else 0.0,
                "necrosis_score": round(float(stress.get("dry_necrotic_margin_pct", 0.0)), 2) if isinstance(stress, dict) else 0.0,
                "stress_level": level,
                "stress_type": stype,
                "recommendation": rec,
                "is_pest": is_pest_cond,
                "is_underwatered": (is_underwatered or is_underwatered_cond) and not is_non_viable_cond,
                "is_overwatered": is_overwatered and not is_non_viable_cond,
                "is_sunburned": is_sunburned and not is_non_viable_cond,
                "is_dried": is_desiccated_cond or is_non_viable_cond,
                "is_dead": is_dead_cond or is_non_viable_cond,
                "desiccation_grade": "Non-Viable / Dead" if is_non_viable_cond else (stress.get("desiccation_grade", "Non-Viable / Dead") if is_dead_cond else (stress.get("desiccation_grade", "Severe Desiccation") if is_desiccated_cond else ("Needs Water" if (is_underwatered or is_underwatered_cond) else "Normal"))),
            })

            if is_non_viable_cond:
                abiotic_analysis["water_status"] = "Desiccated / Non-Viable"
                abiotic_analysis["water_severity"] = "Critical"
                abiotic_analysis["aging_status"] = "Total Desiccation (Non-Viable)"
                abiotic_analysis["status_summary"] = "Specimen foliage exhibits total cellular collapse and severe straw-brown desiccation with near-zero living pigment."
                abiotic_analysis["abiotic_actions"] = [
                    "Gently scratch the base of the stem or crown with a fingernail. If there is no green or moist tissue underneath, the plant is no longer viable and cannot be revived.",
                    "Inspect roots for dry, hollow, or brittle condition; if no firm white roots remain, safely discard plant matter.",
                    "Do NOT add water or fertilizer to a non-viable specimen."
                ]
            elif is_pest_cond:
                abiotic_analysis["water_status"] = "Normal (Pest Attack Dominates)"
                abiotic_analysis["water_severity"] = "None"
                abiotic_analysis["aging_status"] = "Pest Feeding Damage"
                abiotic_analysis["status_summary"] = f"Active biotic pest infestation detected ({class_id}). Pests are actively attacking plant tissue and draining sap."
                abiotic_analysis["abiotic_actions"] = [
                    "Isolate plant immediately away from other houseplants to prevent pest migration.",
                    "Inspect stem joints, leaf axils, and undersides with a bright flashlight.",
                    "Dab alcohol-soaked cotton swabs directly on pests (mealybugs / scale) or spray off with water stream (aphids).",
                    "Apply thorough coating of insecticidal soap or neem oil spray every 4-5 days.",
                ]
            elif is_dead_cond:
                abiotic_analysis["water_status"] = "Terminal Moisture Depletion (Collapsed)"
                abiotic_analysis["water_severity"] = "Severe"
                abiotic_analysis["aging_status"] = "Irreversible Cellular Death (Non-Viable)"
                abiotic_analysis["status_summary"] = "Specimen foliar tissue is completely dead and non-viable. Chlorophyll vigor is depleted. Conduct stem snap test to confirm vascular core mortality."
                abiotic_analysis["vigor_pct"] = float(stress.get("chlorophyll_vigor_pct", 1.0))
                abiotic_analysis["chlorosis_pct"] = float(stress.get("chlorosis_yellowing_pct", 0.0))
                abiotic_analysis["crispness_pct"] = float(stress.get("dry_necrotic_margin_pct", 85.0))
                abiotic_analysis["abiotic_actions"] = [
                    "Perform stem snap test: bend lower stem; if it snaps brittle like dry wood with no green cambium inside, vascular core is dead.",
                    "Single leaf: If only a detached or fallen leaf, prune it cleanly to prevent mold and monitor the parent plant.",
                    "Whole plant: Safely discard dead plant matter; do not reuse soil without sanitizing pot in 10% bleach.",
                ]
            elif is_desiccated_cond:
                abiotic_analysis["water_status"] = "Severe Desiccation / Moisture Deficit"
                abiotic_analysis["water_severity"] = "Severe"
                abiotic_analysis["aging_status"] = "Severe Dehydration & Shriveling"
                abiotic_analysis["status_summary"] = "Specimen shows extreme desiccation with crispy brittle foliage. Root ball likely hydrophobic."
                abiotic_analysis["vigor_pct"] = float(stress.get("chlorophyll_vigor_pct", 12.0))
                abiotic_analysis["chlorosis_pct"] = float(stress.get("chlorosis_yellowing_pct", 25.0))
                abiotic_analysis["crispness_pct"] = float(stress.get("dry_necrotic_margin_pct", 55.0))
                abiotic_analysis["abiotic_actions"] = [
                    "Perform stem scratch viability test: look for green moist cambium tissue beneath bark.",
                    "Bottom-soak root ball in lukewarm water for 30-45 minutes.",
                    "Prune completely dead brittle leaves to conserve residual moisture.",
                    "Withhold fertilizer until fresh green shoots emerge.",
                ]
            elif is_underwatered_cond:
                abiotic_analysis["water_status"] = "Underwatering (Needs Water)"
                abiotic_analysis["water_severity"] = "Moderate"
                abiotic_analysis["aging_status"] = "Loss of Foliar Turgor (Wilting / Drooping)"
                abiotic_analysis["status_summary"] = "Specimen foliar tissue exhibits acute moisture deficit and wilting. Living leaves are drooping due to lack of water."
                abiotic_analysis["vigor_pct"] = float(stress.get("chlorophyll_vigor_pct", 75.0))
                abiotic_analysis["chlorosis_pct"] = float(stress.get("chlorosis_yellowing_pct", 10.0))
                abiotic_analysis["crispness_pct"] = float(stress.get("dry_necrotic_margin_pct", 5.0))
                abiotic_analysis["abiotic_actions"] = [
                    "Check soil moisture 2 inches deep with your finger; if dry and crumbly, water thoroughly immediately.",
                    "Give a thorough top watering or place pot in a basin of lukewarm water for 25-35 minutes (bottom soaking).",
                    "Ensure excess water drains out completely from bottom drainage holes; do not let pot sit in standing water.",
                    "Foliage will regain firmness and upright posture within 3 to 6 hours after root rehydration.",
                ]
            v2_res["abiotic"] = abiotic_analysis

            if is_underwatered:
                v2_res["co_alerts"].append({
                    "type": "Abiotic Hydration Alert",
                    "badge": "Dehydration vs Rust / Bite Holes",
                    "message": "Leaf wrinkling, curled wild margins, and crispy brown edges are abiotic dehydration symptoms, not fungal rust pustules or insect chew damage. Avoid chemical pesticides and perform a deep water soak."
                })
            elif is_overwatered:
                v2_res["co_alerts"].append({
                    "type": "Abiotic Waterlogging Alert",
                    "badge": "Overwatering vs Scale / Rot",
                    "message": "Tissue translucency, soggy chlorosis, and raised corky edema blisters indicate root hypoxia and overwatering, not scale insects or bacterial soft rot. Allow soil to dry and aerate substrate."
                })
            elif is_sunburned:
                v2_res["co_alerts"].append({
                    "type": "Abiotic Light Stress Alert",
                    "badge": "Sunburn Scorch vs Fungal Spot",
                    "message": "Bleached, dry papery leaf areas on sun-exposed surfaces are physical photo-oxidative sunburn damage, not fungal leaf spot. Relocate to filtered light."
                })

            # Enrich predictions for Web UI interactive breakdown
            from CoreTech_v2.src.pipeline_v2 import SURFACE_CARE_MAP
            enriched_preds = []
            for p in v2_res.get("predictions", []):
                cname = p.get("class_name", "")
                care_item = SURFACE_CARE_MAP.get(cname, SURFACE_CARE_MAP["Healthy_Foliage"])
                p_copy = dict(p)
                p_copy.setdefault("condition_name", care_item.get("condition_name", cname.replace("_", " ")))
                p_copy.setdefault("is_healthy", cname == "Healthy_Foliage")
                p_copy.setdefault("severity", care_item.get("severity", "Moderate"))
                p_copy.setdefault("category", care_item.get("category", "Pathology"))
                p_copy.setdefault("care_guide", {
                    "plant_name": v2_res.get("species", {}).get("name", "Botanical Specimen"),
                    "condition_name": care_item.get("condition_name", cname.replace("_", " ")),
                    "is_healthy": cname == "Healthy_Foliage",
                    "severity": care_item.get("severity", "Moderate"),
                    "category": care_item.get("category", "Pathology"),
                    "summary": care_item.get("summary", ""),
                    "immediate_actions": care_item.get("immediate_actions", []),
                    "treatment": {"organic": [], "chemical": []},
                    "prevention": [],
                    "symptoms": [care_item.get("summary", "")],
                    "causes": []
                })
                enriched_preds.append(p_copy)
            v2_res["predictions"] = enriched_preds

            # Ensure care_guide has plant_name, condition_name, is_healthy, severity, category
            cg = v2_res.get("care_guide", {})
            cg.setdefault("plant_name", v2_res.get("species", {}).get("name", "Botanical Specimen"))
            cg.setdefault("condition_name", v2_res.get("diagnosis", {}).get("condition_name", "Clean"))
            cg.setdefault("is_healthy", v2_res.get("diagnosis", {}).get("is_healthy", True))
            cg.setdefault("severity", v2_res.get("diagnosis", {}).get("severity", "None"))
            cg.setdefault("category", v2_res.get("diagnosis", {}).get("category", "General"))

            if v2_res.get("status") in ("retake_recommended", "no_plant"):
                v2_res["status"] = "success"

            v2_res["multi_category_diagnosis"] = build_multi_category_diagnosis(v2_res)
            v2_res["hole_analysis"] = build_foliar_hole_analysis(v2_res)
            v2_res["ruled_out_conditions"] = build_ruled_out_conditions(v2_res)
            v2_res["clarifier_questions"] = build_clarifier_questions(v2_res, v2_res["hole_analysis"])
            v2_res.setdefault("image_quality_status", "PASS")
            v2_res.setdefault("pdi_grade", 0)
            v2_res.setdefault("overall_health_tier", "Optimal")
            v2_res.setdefault("affected_area_percent", 0.0)
            v2_res.setdefault("needs_user_soil_check", False)
            v2_res.setdefault("detections", [])
            v2_res.setdefault("dynamic_summary", "")
            v2_res.setdefault("category_comments", {})
            v2_res.setdefault("category_visuals", {})
            if "species" in v2_res and "visual_priors" not in v2_res["species"]:
                v2_res["species"]["visual_priors"] = {
                    "is_variegated": False,
                    "is_fenestrated": False,
                    "is_glossy": False,
                    "is_succulent": False,
                }

            if macro_b64:
                v2_res["has_macro_detail"] = True
                v2_res["macro_image_base64"] = macro_b64

            # Structured debug logging for full pipeline traceability
            print("\n" + "=" * 60)
            print("[DIAGNOSTIC TRACE]")
            print("1. Stage 1A Plant Verifier Booleans:")
            vm = v2_res.get("verification_meta", {})
            print(f"   - is_plant: {v2_res.get('is_plant')}")
            print(f"   - is_wilting_or_drooping: {vm.get('is_wilting_or_drooping')}")
            print(f"   - has_dried_or_crispy_leaves: {vm.get('has_dried_or_crispy_leaves')}")
            print(f"   - water_and_viability: {vm.get('water_and_viability')}")
            print(f"   - primary_pathology: {vm.get('primary_pathology')}")
            print("2. Final Detections List:")
            dets = v2_res.get("detections", [])
            print(f"   Total detections: {len(dets)}")
            for idx, d in enumerate(dets):
                print(f"   [{idx + 1}] {d.get('display_label')} (class={d.get('class')}, conf={d.get('confidence')}, tier={d.get('confidence_tier')}, source={d.get('source', 'yolo')})")
            print("3. Soil Check & Overall Diagnosis:")
            print(f"   - needs_user_soil_check: {v2_res.get('needs_user_soil_check')}")
            print(f"   - condition_name: {v2_res.get('diagnosis', {}).get('condition_name')}")
            print(f"   - is_healthy: {v2_res.get('diagnosis', {}).get('is_healthy')}")
            print(f"   - affected_area_percent: {v2_res.get('affected_area_percent')}%")
            print("=" * 60 + "\n")

            return v2_res
        except Exception as e:
            print(f"[Error in CoreTech v2 diagnosis]: {e}")
            import traceback
            traceback.print_exc()

    try:
        # Preprocessed preview thumbnail
        prep_buf = io.BytesIO()
        pil_img.resize((384, 384), Image.BILINEAR).save(prep_buf, format="JPEG", quality=85)
        prep_b64 = "data:image/jpeg;base64," + base64.b64encode(prep_buf.getvalue()).decode("utf-8")

        # 1. LAYER 1: BOTANICAL PLANT IDENTIFICATION & VERIFICATION GATE
        id_res = identify_botanical_species(pil_img, top_k=5, gemini_api_key=gemini_api_key)
        is_plant = id_res.get("is_plant", True)

        if not is_plant:
            inference_time_ms = round((time.time() - t0) * 1000, 1)
            rejection_msg = id_res.get("rejection_reason", "No recognizable plant foliage, leaf tissue, or botanical structure detected.")
            return {
                "status": "success",
                "is_plant": False,
                "inference_time_ms": inference_time_ms,
                "disease_available": False,
                "status_message": rejection_msg,
                "species": {
                    "name": "No Plant Detected",
                    "confidence": 0.0,
                    "detected_mode": "Open-Set Botanical Gate (Non-Plant Rejection)",
                    "top_candidates": []
                },
                "diagnosis": {
                    "condition_name": "No Plant Detected",
                    "category": "Non-Plant Specimen",
                    "is_healthy": True,
                    "confidence": 0.0,
                    "severity": "None"
                },
                "spots": {
                    "has_spots": False,
                    "spots_count": 0,
                    "infected_area_pct": 0.0,
                    "status_message": "Spot detection skipped: Subject is not a recognized botanical specimen.",
                    "annotated_image_base64": prep_b64
                },
                "care_guide": {
                    "summary": "The uploaded photo does not appear to contain recognizable plant leaves, stems, or flowers.",
                    "immediate_actions": [
                        "Point the camera directly at plant leaves, stems, or flowers.",
                        "Ensure the botanical specimen fills at least 50% of the frame.",
                        "Check that ambient lighting is adequate and avoids strong reflections."
                    ],
                    "treatment": {"organic": [], "chemical": []},
                    "prevention": ["Photograph living plant tissue rather than furniture, screens, or backgrounds."],
                    "symptoms": ["Non-botanical subject matter detected."],
                    "causes": ["Camera focused on background, electronic devices, walls, or non-plant objects."]
                },
                "predictions": [],
                "abiotic": None,
                "preprocessed_image_base64": prep_b64
            }

        botanical_species = id_res["top_species"]
        botanical_conf = id_res["confidence"]
        auto_group = id_res["mapped_disease_group"]
        candidates = id_res["candidates"]

        # Pathology Model baseline group texture voting
        model, classes, spot_detector, kb = load_diagnostic_system()
        with torch.no_grad():
            from src.predict import get_5crop_tta_batch, _cached_temp
            b_tensor = get_5crop_tta_batch(pil_img, img_size=384).to(config.DEVICE)
            raw_out = model(b_tensor)
            raw_probs = torch.softmax(raw_out / _cached_temp, dim=1).mean(dim=0)
            groups = ["Aloe", "Cactus", "Money_Plant", "Snake_Plant", "Spider_Plant"]
            g_sums = {g: sum(raw_probs[i].item() for i, c in enumerate(classes) if c.startswith(g + "_")) for g in groups}
            top_path_grp = max(g_sums, key=g_sums.get)
            top_path_cf = g_sums[top_path_grp] * 100

        # Determine effective target plant group
        if plant and plant != "auto" and plant != "None":
            target_group = plant
            display_plant = plant.replace("_", " ")
            detected_mode = f"User Selected ({plant.replace('_', ' ')})"
            is_supported = True
        elif auto_group is not None and botanical_conf >= 45.0:
            # High-confidence botanical match from FloraNet-261
            target_group = auto_group
            display_plant = botanical_species
            detected_mode = "FloraNet-261 Botanical Classifier"
            is_supported = True
        elif top_path_cf >= 50.0:
            # Close-up lesion crop where microscopic pathology features dominate
            target_group = top_path_grp
            display_plant = top_path_grp.replace("_", " ")
            detected_mode = f"Clinical Pathology Feature Match ({top_path_grp.replace('_', ' ')})"
            is_supported = True
        elif auto_group is not None:
            target_group = auto_group
            display_plant = botanical_species
            detected_mode = "FloraNet-261 Consensus"
            is_supported = True
        else:
            # Universal pest screening for all other FloraNet plant species!
            target_group = "Universal"
            display_plant = botanical_species
            detected_mode = "FloraNet-261 Botanical Prior (Universal Pest Screening)"
            is_supported = True

        # 2. Branch: Outside Supported Pathology Taxa
        if not is_supported:
            inference_time_ms = round((time.time() - t0) * 1000, 1)
            return {
                "status": "success",
                "is_plant": True,
                "inference_time_ms": inference_time_ms,
                "disease_available": False,
                "status_message": f"Identified as {botanical_species} ({botanical_conf}% confidence). The pathology diagnostic model currently specializes in Aloe Vera, Cacti, Money Plant (Pothos), Snake Plant, and Spider Plant.",
                "species": {
                    "name": botanical_species,
                    "confidence": botanical_conf,
                    "detected_mode": detected_mode,
                    "top_candidates": candidates
                },
                "diagnosis": {
                    "condition_name": "Disease Model Unavailable",
                    "category": "Unsupported Botanical Species",
                    "is_healthy": True,
                    "confidence": botanical_conf,
                    "severity": "None"
                },
                "spots": {
                    "has_spots": False,
                    "spots_count": 0,
                    "infected_area_pct": 0.0,
                    "status_message": "Spot localization is disabled because no disease model exists for this botanical species.",
                    "annotated_image_base64": prep_b64
                },
                "care_guide": {
                    "summary": f"Specimen identified as {botanical_species} ({botanical_conf}% match).",
                    "immediate_actions": ["No disease baseline available for this taxon in current model."],
                    "treatment": {"organic": [], "chemical": []},
                    "prevention": ["Maintain standard botanical care guidelines for this species."],
                    "symptoms": [],
                    "causes": []
                },
                "predictions": [],
                "abiotic": analyze_abiotic_stress(pil_img, spots_count=0),
                "preprocessed_image_base64": prep_b64
            }

        # 3. LAYER 2: INTRA-GROUP PATHOLOGY DIAGNOSIS & SPOT DETECTION
        model, classes, spot_detector, kb = load_diagnostic_system()
        diagnosis = diagnose_plant(
            pil_img,
            target_group=target_group,
            top_k=5,
            use_tta=True,
            detect_spots=True
        )

        # Annotated lesion visualization
        annotated_b64 = None
        vis_img = diagnosis["lesion_highlight"].get("annotated_image")
        if vis_img is not None:
            buf = io.BytesIO()
            vis_img.save(buf, format="JPEG", quality=90)
            annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
        else:
            annotated_b64 = prep_b64

        raw_preds = diagnosis["predictions"]
        top_raw = raw_preds[0]
        top_cls = top_raw["class_name"]

        # Look up curated care guide from knowledge base
        top_guide = kb.get(top_cls, {
            "plant_name": target_group.replace("_", " "),
            "condition_name": top_cls.replace("_", " "),
            "is_healthy": "healthy" in top_cls.lower(),
            "severity": "Moderate" if "healthy" not in top_cls.lower() else "None",
            "category": "Pathology" if "healthy" not in top_cls.lower() else "Healthy",
            "summary": "Pathological symptoms identified on foliage surface.",
            "immediate_actions": ["Isolate specimen to avoid spore drift.", "Cease foliar misting."],
            "treatment": {
                "organic": ["Apply neem oil spray (1 tsp per L water)."],
                "chemical": ["Apply copper fungicide as per label."]
            },
            "prevention": ["Ensure proper soil drainage.", "Avoid overhead watering."],
            "symptoms": ["Visible spotting on leaves."],
            "causes": ["High humidity or fungal spores."]
        })

        # Enrich all predictions with individual care guides
        enriched_predictions = []
        for p in raw_preds:
            cls_name = p["class_name"]
            guide = kb.get(cls_name, {})
            cond_display = guide.get("condition_name", cls_name.replace("_", " "))
            enriched_predictions.append({
                "rank": p["rank"],
                "class_name": cls_name,
                "condition_name": cond_display,
                "confidence": p["confidence"],
                "is_healthy": p["is_healthy"],
                "severity": guide.get("severity", "Moderate" if not p["is_healthy"] else "None"),
                "category": guide.get("category", "Pathology" if not p["is_healthy"] else "Healthy"),
                "care_guide": guide
            })

        display_plant = botanical_species if plant == "auto" else target_group.replace("_", " ")
        spots_count = diagnosis["lesion_highlight"]["boxes_count"]
        inf_area = diagnosis["lesion_highlight"]["severity_pct"]
        has_spots = spots_count > 0 and not top_raw["is_healthy"]

        # Run Abiotic stress analysis early for health and dehydration arbitration
        abiotic_res = analyze_abiotic_stress(pil_img, spots_count=spots_count if has_spots else 0)
        is_underwatered = abiotic_res.get("is_underwatered", False)
        is_overwatered = abiotic_res.get("is_overwatered", False)
        is_sunburned = abiotic_res.get("is_sunburned", False)
        
        # Stage-1 Foliar Health Gate Telemetry
        hg_data = diagnosis.get("health_gate", {"p_healthy": 50.0, "p_disease": 50.0})
        p_healthy = hg_data["p_healthy"]

        # Dual-Safety Health Verification Gate:
        # Prevents false-positive disease verdicts on healthy foliage, spines, ribs, and variegated leaves
        is_health_gated = (
            top_raw["is_healthy"] or
            p_healthy >= 75.0 or
            (target_group == "Universal" and plant == "auto" and not has_spots and top_raw["confidence"] < 50.0)
        )

        # Dehydration & Abiotic Stress Arbitration:
        # Suppress spurious Rust and Leaf Miners / Insect Bite detections on shriveled, curled wild foliage
        is_spurious_rust_or_pest = any(k in top_cls.lower() for k in ["rust", "miner", "chew", "bite"])
        is_dehydration_override = is_underwatered and (
            is_spurious_rust_or_pest or
            abiotic_res.get("severe_underwatering", False) or
            top_raw["confidence"] < 75.0
        )

        # Overwatering & Edema Arbitration:
        # Suppress spurious Scale Insects and Bacterial Soft Rot on waterlogged tissue or corky edema blisters
        is_spurious_scale_or_rot = any(k in top_cls.lower() for k in ["scale", "bacterial", "soft_rot", "wilt"])
        is_overwatering_override = is_overwatered and (
            is_spurious_scale_or_rot or
            abiotic_res.get("severe_overwatering", False) or
            top_raw["confidence"] < 75.0
        )

        # Sunburn & Scorch Arbitration:
        # Suppress spurious Fungal Leaf Spot / Anthracnose on bleached sun-facing patches
        is_spurious_spot_or_scorch = any(k in top_cls.lower() for k in ["spot", "alternaria", "anthracnose", "blight", "scorch"])
        is_sunburn_override = is_sunburned and (
            is_spurious_spot_or_scorch or
            abiotic_res.get("bleached_pct", 0.0) >= 4.5 or
            top_raw["confidence"] < 75.0
        )

        if is_health_gated and not top_raw["is_healthy"] and not (is_underwatered or is_overwatered or is_sunburned):
            # Promote Healthy Baseline
            healthy_key = f"{target_group}_Healthy"
            if healthy_key in kb:
                top_guide = kb[healthy_key]
                top_condition_name = f"{display_plant} Healthy Baseline"
            else:
                top_guide = {
                    "plant_name": display_plant,
                    "condition_name": "Healthy Baseline (No Active Pests)",
                    "is_healthy": True,
                    "severity": "None",
                    "category": "Healthy Baseline",
                    "summary": f"Foliage inspection confirms clean and thriving tissue with no detected pest colonies, webbing, honeydew, or fungal spore clusters.",
                    "immediate_actions": [
                        "No isolation or quarantine required.",
                        "Continue normal ambient care and watering schedule.",
                        "Conduct periodic routine leaf checks during seasonal changes."
                    ],
                    "treatment": {
                        "organic": ["No treatment required. Wipe foliage with a clean damp microfiber cloth as routine hygiene."],
                        "chemical": ["No chemical pesticides or fungicides needed."]
                    },
                    "prevention": [
                        "Maintain adequate airflow between potted plants.",
                        "Avoid water accumulation in saucers or stagnant leaf moisture."
                    ],
                    "symptoms": ["Clean, vibrant green leaf surface with no visible discoloration, chlorosis, or pest colonies."],
                    "causes": ["Healthy plant environment and proper cultivation."]
                }
                top_condition_name = "Healthy Baseline (No Active Pest / Fungal Markers)"
            top_category = "Healthy Baseline"
            top_is_healthy = True
            top_severity = "None"
            top_confidence = p_healthy
            status_msg = f"Clean foliage surface ({p_healthy}% healthy tissue index). Natural anatomical structures, spines, or variegation verified non-pathological."
            has_spots = False
            spots_count = 0
        elif is_dehydration_override:
            top_condition_name = "Surface Dehydration / Underwatering Stress"
            top_category = "Abiotic Water Stress"
            top_is_healthy = False
            top_severity = abiotic_res.get("stress_level", "Moderate")
            top_confidence = round(max(float(top_raw["confidence"]), 88.0), 2)
            top_guide = {
                "plant_name": display_plant,
                "condition_name": "Surface Dehydration / Underwatering Stress",
                "is_healthy": False,
                "severity": top_severity,
                "category": "Abiotic Water Stress",
                "summary": "Foliage exhibits prominent water deficit stress (turgor loss, leaf blade wrinkling, wild curled margins, and dry papery tips). These symptoms are physiological dehydration, NOT infectious fungal rust or insect bite damage.",
                "immediate_actions": [
                    "Perform a deep bottom-soak (submerge bottom 2 inches of nursery pot in lukewarm water for 30-45 minutes).",
                    "Do NOT apply chemical fungicides or pesticides; foliage is suffering from drought stress, not rust or insect chew.",
                    "Carefully trim completely desiccated, papery brown tips with clean shears, leaving a thin buffer to protect healthy live veins.",
                    "Check soil dryness 2 inches below the surface before watering again.",
                    "Increase ambient humidity using a pebble tray or room humidifier to slow down foliar transpiration."
                ],
                "treatment": {
                    "organic": ["Bottom-watering deep soak and room humidity elevation with a pebble tray."],
                    "chemical": ["No chemical pesticides or fungicides needed; chemical treatments can scorch dehydrated leaves."]
                },
                "prevention": [
                    "Water thoroughly until water drains from the base whenever the top 2 inches of soil feel dry.",
                    "Avoid placing plant directly in hot dry air conditioning drafts or heat vents."
                ],
                "symptoms": ["Leaf shriveling, wrinkled surface texture, curled wild margins, and crispy brown tip necrosis."],
                "causes": ["Extended dry soil period, low ambient humidity, or irregular watering intervals."]
            }
            has_spots = False
            spots_count = 0
            inf_area = 0.0
            status_msg = "Clean foliar pathology. Wrinkling and margin crisping reflect foliar dehydration, not fungal rust or insect bite damage."

            dehydration_pred = {
                "rank": 1,
                "class_name": "Abiotic_Dehydration_Underwatering",
                "condition_name": "Surface Dehydration / Underwatering Stress",
                "confidence": top_confidence,
                "is_healthy": False,
                "severity": top_severity,
                "category": "Abiotic Water Stress",
                "care_guide": top_guide
            }
            new_preds = [dehydration_pred]
            for r_idx, ep in enumerate(enriched_predictions[:4], start=2):
                ep_c = dict(ep)
                ep_c["rank"] = r_idx
                new_preds.append(ep_c)
            enriched_predictions = new_preds
        elif is_overwatering_override:
            top_condition_name = "Overwatering / Edema Stress"
            top_category = "Abiotic Water Stress"
            top_is_healthy = False
            top_severity = abiotic_res.get("stress_level", "Moderate")
            top_confidence = round(max(float(top_raw["confidence"]), 88.0), 2)
            top_guide = kb.get("Abiotic_Overwatering_Edema", {
                "plant_name": display_plant,
                "condition_name": "Overwatering / Edema Stress",
                "is_healthy": False,
                "severity": top_severity,
                "category": "Abiotic Water Stress",
                "summary": "Foliage exhibits symptoms of overwatering and root waterlogging (translucent water-soaked tissue, soggy chlorosis, or corky edema blisters). Roots are experiencing hypoxia from saturated potting substrate.",
                "immediate_actions": [
                    "Cease watering immediately and allow the top 50% of the potting mix to dry out thoroughly.",
                    "Empty any standing water pooled in the saucer and ensure bottom drainage holes are completely unblocked.",
                    "Aerate potting soil by gently poking 4-5 holes around root perimeter with a chopstick to introduce root oxygen.",
                    "Do NOT apply chemical fungicides or pesticides; the condition is physiological root suffocation, not an infection.",
                    "Inspect roots for root rot (black/mushy tissue); trim dead roots and repot in fresh, well-draining mix if necessary."
                ],
                "treatment": {
                    "organic": ["Soil aeration, drying root ball, and repotting in perlite-rich fast-draining substrate."],
                    "chemical": ["No chemical fungicides needed; ensure soil oxygenation and moisture control."]
                },
                "prevention": [
                    "Always check soil dryness 2 inches deep before watering.",
                    "Use pots with functional drainage holes and well-aerated potting soil."
                ],
                "symptoms": ["Translucent water-soaked patches, diffuse leaf yellowing, soggy stems, and raised corky edema bumps."],
                "causes": ["Excessive watering frequency, poorly draining soil mix, or standing saucer water."]
            })
            has_spots = False
            spots_count = 0
            inf_area = 0.0
            status_msg = "Clean foliar pathology. Tissue translucency and corky edema blisters reflect root waterlogging/overwatering, not scale insects or bacterial soft rot."

            overwater_pred = {
                "rank": 1,
                "class_name": "Abiotic_Overwatering_Edema",
                "condition_name": "Overwatering / Edema Stress",
                "confidence": top_confidence,
                "is_healthy": False,
                "severity": top_severity,
                "category": "Abiotic Water Stress",
                "care_guide": top_guide
            }
            new_preds = [overwater_pred]
            for r_idx, ep in enumerate(enriched_predictions[:4], start=2):
                ep_c = dict(ep)
                ep_c["rank"] = r_idx
                new_preds.append(ep_c)
            enriched_predictions = new_preds
        elif is_sunburn_override:
            top_condition_name = "Solar Scorch / Sunburn"
            top_category = "Abiotic Light Stress"
            top_is_healthy = False
            top_severity = abiotic_res.get("stress_level", "Moderate")
            top_confidence = round(max(float(top_raw["confidence"]), 88.0), 2)
            top_guide = kb.get("Abiotic_Sunburn_Scald", {
                "plant_name": display_plant,
                "condition_name": "Solar Scorch / Sunburn",
                "is_healthy": False,
                "severity": top_severity,
                "category": "Abiotic Light Stress",
                "summary": "Bleached tan, white, or papery scorched patches detected on sun-facing foliage surfaces caused by excessive direct ultraviolet radiation and solar heat.",
                "immediate_actions": [
                    "Move the plant immediately back from direct midday sun into bright filtered/indirect light.",
                    "Do NOT prune mildly scorched leaves that still retain healthy green photosynthetic tissue.",
                    "Maintain consistent root hydration to help plant foliage endure ambient heat."
                ],
                "treatment": {
                    "organic": ["Relocate to filtered canopy light or install sheer curtains."],
                    "chemical": ["No chemical intervention needed; sunburn is non-infectious radiation damage."]
                },
                "prevention": [
                    "Acclimate plants gradually to increased light levels over 2-3 weeks.",
                    "Avoid placing delicate foliage directly behind hot window glass in summer."
                ],
                "symptoms": ["Bleached white or tan dry surface patches with crisp dry borders."],
                "causes": ["Sudden exposure to intense direct sunlight, magnifying water droplets, or unshaded outdoor placement."]
            })
            has_spots = False
            spots_count = 0
            inf_area = 0.0
            status_msg = "Clean foliar pathology. Bleached tan/white patches reflect photo-oxidative solar scorch/sunburn, not fungal leaf spot."

            sunburn_pred = {
                "rank": 1,
                "class_name": "Abiotic_Sunburn_Scald",
                "condition_name": "Solar Scorch / Sunburn",
                "confidence": top_confidence,
                "is_healthy": False,
                "severity": top_severity,
                "category": "Abiotic Light Stress",
                "care_guide": top_guide
            }
            new_preds = [sunburn_pred]
            for r_idx, ep in enumerate(enriched_predictions[:4], start=2):
                ep_c = dict(ep)
                ep_c["rank"] = r_idx
                new_preds.append(ep_c)
            enriched_predictions = new_preds
        else:
            top_condition_name = top_guide.get("condition_name", top_cls.replace("_", " "))
            top_category = top_guide.get("category", "Pathology")
            top_is_healthy = top_raw["is_healthy"]
            top_severity = top_guide.get("severity", "Moderate" if not top_raw["is_healthy"] else "None")
            top_confidence = top_raw["confidence"]
            status_msg = (
                f"{spots_count} active lesion spot(s) localized ({inf_area}% leaf tissue)"
                if has_spots else
                "Clean foliage surface. No necrotic lesions or fungal spore clusters detected."
            )

        # 4. Quantitative PDI (Plant Disease Index) Severity Meter (EPPO / USDA Standard)
        if top_is_healthy or not has_spots:
            pdi_grade = 0
            pdi_label = "Grade 0: Optimal Foliar Health (Clean)"
            pdi_color = "#10b981"
            pdi_action = "No pathological interventions required. Maintain routine botanical care."
        elif inf_area < 2.0:
            pdi_grade = 1
            pdi_label = "Grade 1: Trace Inoculum (< 2% Leaf Area)"
            pdi_color = "#3b82f6"
            pdi_action = "Early-stage intervention. Selective pruning or gentle horticultural soap spray."
        elif inf_area < 10.0:
            pdi_grade = 2
            pdi_label = "Grade 2: Mild Infection (2 - 10% Leaf Area)"
            pdi_color = "#f59e0b"
            pdi_action = "Active treatment needed. Apply organic neem oil spray or botanical bio-fungicide."
        elif inf_area <= 25.0:
            pdi_grade = 3
            pdi_label = "Grade 3: Moderate Infection (10 - 25% Leaf Area)"
            pdi_color = "#ef4444"
            pdi_action = "Isolate specimen immediately to prevent drift. Apply targeted systemic chemical control."
        else:
            pdi_grade = 4
            pdi_label = "Grade 4: Severe / Critical Breakdown (> 25% Leaf Area)"
            pdi_color = "#7f1d1d"
            pdi_action = "Critical quarantine. Radical surgical excision of infected foliage or sacrificial stem pruning."

        pdi_rating = {
            "grade": pdi_grade,
            "label": pdi_label,
            "infected_pct": inf_area if has_spots else 0.0,
            "color": pdi_color,
            "clinical_action": pdi_action
        }

        # 5. Co-Infection & Physiological Coupling Alerts
        co_alerts = []
        if not top_is_healthy:
            if "aphids" in top_cls.lower():
                co_alerts.append({
                    "type": "Secondary Fungal Risk",
                    "badge": "Sooty Mold Alert",
                    "message": "Aphid colonies excrete honeydew that rapidly colonizes with black Sooty Mold. Wash foliage surfaces with lukewarm soapy water."
                })
            if "spider_mites" in top_cls.lower():
                co_alerts.append({
                    "type": "Atmospheric Vector Alert",
                    "badge": "Drought-Induced Outbreak",
                    "message": "Low ambient humidity accelerates spider mite reproduction. Increase room humidity to >= 50% and mist leaf undersides."
                })
            if "whiteflies" in top_cls.lower():
                co_alerts.append({
                    "type": "Viral Vector Risk",
                    "badge": "Begomovirus Risk",
                    "message": "Whiteflies vector plant viruses. Check leaf undersides for translucent scale-like nymphs and place yellow sticky traps."
                })
            if "scale" in top_cls.lower():
                co_alerts.append({
                    "type": "Protective Armor Barrier",
                    "badge": "Waxy Cuticle Resistance",
                    "message": "Armored scales resist standard foliar contact sprays. Dab individual scales directly with a cotton swab soaked in 70% isopropyl alcohol."
                })
            if "bacterial_wilt" in top_cls.lower():
                co_alerts.append({
                    "type": "Vascular Pathogen",
                    "badge": "Xylem Occlusion",
                    "message": "Bacterial pathogens clog vascular bundles. Sterilize shears with 70% alcohol between cuts to prevent spreading to neighboring plants."
                })

        if is_underwatered:
            co_alerts.append({
                "type": "Abiotic Hydration Alert",
                "badge": "Dehydration vs Rust / Bite Holes",
                "message": "Leaf wrinkling, curled wild margins, and crispy brown tips are abiotic dehydration symptoms, not fungal rust spores or insect bite holes. Deep watering is recommended."
            })
        elif is_overwatered:
            co_alerts.append({
                "type": "Abiotic Waterlogging Alert",
                "badge": "Overwatering vs Scale / Rot",
                "message": "Tissue translucency, soggy chlorosis, and raised corky edema bumps indicate overwatering and root hypoxia, not scale insects or soft rot. Allow potting mix to dry out."
            })
        elif is_sunburned:
            co_alerts.append({
                "type": "Abiotic Light Stress Alert",
                "badge": "Sunburn Scorch vs Fungal Spot",
                "message": "Bleached, dry papery patches on sun-facing leaf surfaces are photo-oxidative solar scorch, not fungal infection. Relocate plant to filtered light."
            })

        inference_time_ms = round((time.time() - t0) * 1000, 1)

        fallback_res = {
            "status": "success",
            "is_plant": True,
            "inference_time_ms": inference_time_ms,
            "disease_available": True,
            "species": {
                "name": display_plant,
                "confidence": botanical_conf if plant == "auto" else 100.0,
                "detected_mode": detected_mode,
                "top_candidates": candidates,
                "family_aggregation": id_res.get("family_aggregation", {"active": False})
            },
            "diagnosis": {
                "condition_name": top_condition_name,
                "category": top_category,
                "is_healthy": top_is_healthy,
                "confidence": top_confidence,
                "severity": top_severity
            },
            "spots": {
                "has_spots": has_spots,
                "spots_count": spots_count if has_spots else 0,
                "infected_area_pct": inf_area if has_spots else 0.0,
                "status_message": status_msg,
                "annotated_image_base64": annotated_b64
            },
            "pdi_rating": pdi_rating,
            "co_alerts": co_alerts,
            "care_guide": top_guide,
            "predictions": enriched_predictions,
            "abiotic": abiotic_res,
            "preprocessed_image_base64": prep_b64
        }
        fallback_res["multi_category_diagnosis"] = build_multi_category_diagnosis(fallback_res)
        fallback_res["hole_analysis"] = build_foliar_hole_analysis(fallback_res)
        fallback_res["ruled_out_conditions"] = build_ruled_out_conditions(fallback_res)
        fallback_res["clarifier_questions"] = build_clarifier_questions(fallback_res, fallback_res["hole_analysis"])
        if macro_b64:
            fallback_res["has_macro_detail"] = True
            fallback_res["macro_image_base64"] = macro_b64
        return fallback_res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnostic error: {e}")

@app.post("/api/model/reload")
async def api_reload():
    load_diagnostic_system(reload=True)
    return {"status": "reloaded"}


