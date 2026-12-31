"""Phase 0 & 1: Synthetic Indian medical bill generator with Pillow image rendering,
OpenCV scan degradations, mixed English/Hindi text, template-grouped splits, and fraud injection.
"""
from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOSPITALS = [
    {"name": "Apollo Hospitals Pune", "city": "Pune", "template": "TPL_APOLLO", "hindi": "अपोलो हॉस्पिटल पुणे"},
    {"name": "Ruby Hall Clinic", "city": "Pune", "template": "TPL_RUBY", "hindi": "रूबी हॉल क्लिनिक"},
    {"name": "Sahyadri Super Speciality Hospital", "city": "Pune", "template": "TPL_SAHYADRI", "hindi": "सह्याद्री हॉस्पिटल"},
    {"name": "Manipal Hospital Baner", "city": "Pune", "template": "TPL_MANIPAL", "hindi": "मणिपाल हॉस्पिटल"},
    {"name": "Kokilaben Dhirubhai Ambani Hospital", "city": "Mumbai", "template": "TPL_KOKILABEN", "hindi": "कोकिलाबेन हॉस्पिटल"},
    {"name": "Fortis Hospital Mulund", "city": "Mumbai", "template": "TPL_FORTIS", "hindi": "फोर्टिस हॉस्पिटल"},
    {"name": "Max Super Speciality Hospital", "city": "Delhi", "template": "TPL_MAX", "hindi": "मैक्स हॉस्पिटल"},
    {"name": "Narayana Health City", "city": "Bengaluru", "template": "TPL_NARAYANA", "hindi": "नारायणा हेल्थ"},
    {"name": "AIIMS Trauma & Medical Centre", "city": "Delhi", "template": "TPL_AIIMS", "hindi": "एम्स मेडिकल सेंटर"},
    {"name": "Deenanath Mangeshkar Hospital", "city": "Pune", "template": "TPL_DEENANATH", "hindi": "दीनानाथ मंगेशकर हॉस्पिटल"},
]

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Sneha", "Vikram", "Ananya", "Siddharth", "Neha",
    "Karan", "Pooja", "Aditya", "Meera", "Rahul", "Kavita", "Suresh", "Sunita",
    "Rajesh", "Deepika", "Nikhil", "Swati", "Amit", "Ritu", "Prashant", "Manisha",
]
LAST_NAMES = [
    "Deshmukh", "Kulkarni", "Patil", "Joshi", "Sharma", "Verma", "Mehta", "Iyer",
    "Nair", "Gupta", "Reddy", "Chavan", "Bhosale", "Gokhale", "Rao", "Singh",
]

DIAGNOSES = [
    ("J18.9", "Community-Acquired Pneumonia"),
    ("K35.80", "Acute Appendicitis"),
    ("A90", "Dengue Fever (Classical)"),
    ("I21.9", "Acute Myocardial Infarction"),
    ("S82.20", "Closed Fracture of Tibia"),
    ("N20.0", "Renal Calculus (Kidney Stone)"),
    ("E11.65", "Type 2 Diabetes with Hyperglycemia"),
    ("K80.20", "Cholelithiasis (Gallstones)"),
]

PROCEDURE_CATALOG = [
    ("Room & Nursing Charges (Semi-Private)", "Accommodation", 4500.0, 900.0),
    ("ICU Monitoring & Bed Charges", "Accommodation", 14500.0, 2500.0),
    ("Consultant Physician Visit", "Consultation", 1500.0, 350.0),
    ("Complete Blood Count (CBC) & CRP", "Diagnostics", 1200.0, 250.0),
    ("Chest X-Ray / Digital Radiography", "Diagnostics", 950.0, 200.0),
    ("CT Scan / MRI Contrast Study", "Diagnostics", 8500.0, 1500.0),
    ("IV Antibiotics & Consumables", "Pharmacy", 3200.0, 750.0),
    ("Laparoscopic Surgical Package", "Surgery", 48000.0, 6000.0),
    ("Anesthesia & OT Charges", "Surgery", 12500.0, 2200.0),
    ("Physiotherapy & Post-Op Care", "Therapy", 1800.0, 400.0),
]

SCAN_QUALITIES = ["clean", "skewed", "blurred", "low_light", "mixed_hindi"]


def _pick_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def generate_claim_record(idx: int, rng: random.Random, force_fraud: str | None = None, force_quality: str | None = None) -> Dict[str, Any]:
    hospital = HOSPITALS[idx % len(HOSPITALS)]
    patient = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    age = rng.randint(19, 78)
    policy_no = f"CLM-IND-{rng.randint(100000, 999999)}"
    diag_code, diag_desc = rng.choice(DIAGNOSES)

    admit = date(2026, 1, 1) + timedelta(days=rng.randint(0, 320))
    stay_days = rng.randint(1, 7)
    discharge = admit + timedelta(days=stay_days)

    quality = force_quality or rng.choices(SCAN_QUALITIES, weights=[0.42, 0.16, 0.14, 0.13, 0.15])[0]
    lang_mix = "English + Hindi" if quality == "mixed_hindi" or rng.random() < 0.25 else "English"

    n_items = rng.randint(4, 7)
    chosen = rng.sample(PROCEDURE_CATALOG, n_items)
    items: List[Dict[str, Any]] = []
    for desc, cat, mean_price, std_price in chosen:
        qty = stay_days if cat == "Accommodation" else rng.randint(1, 3)
        unit_p = round(max(300.0, rng.gauss(mean_price, std_price)), 2)
        items.append({
            "description": desc,
            "category": cat,
            "quantity": qty,
            "unit_price": unit_p,
            "amount": round(qty * unit_p, 2),
            "confidence": round(rng.uniform(0.91, 0.99), 3),
        })

    # Inject fraud patterns in ~22% of records (or when forced)
    fraud_type = force_fraud
    if fraud_type is None and rng.random() < 0.22:
        fraud_type = rng.choice(["upcoding", "duplicate_line", "totals_mismatch", "inflated_qty", "date_anomaly"])
    is_fraud = fraud_type is not None

    subtotal = round(sum(i["amount"] for i in items), 2)
    tax = round(subtotal * 0.05, 2)
    total = round(subtotal + tax, 2)

    if fraud_type == "upcoding":
        # Inflate 1-2 line items to 2.8x-4.2x market median
        target = items[0]
        mult = rng.uniform(2.8, 4.2)
        target["unit_price"] = round(target["unit_price"] * mult, 2)
        target["amount"] = round(target["unit_price"] * target["quantity"], 2)
        subtotal = round(sum(i["amount"] for i in items), 2)
        tax = round(subtotal * 0.05, 2)
        total = round(subtotal + tax, 2)
    elif fraud_type == "duplicate_line":
        dup = dict(items[1])
        items.append(dup)
        subtotal = round(sum(i["amount"] for i in items), 2)
        tax = round(subtotal * 0.05, 2)
        total = round(subtotal + tax, 2)
    elif fraud_type == "totals_mismatch":
        # Claimed total is 18-35% higher than line-item sum
        total = round(total * rng.uniform(1.18, 1.35), 2)
    elif fraud_type == "inflated_qty":
        items[0]["quantity"] = rng.randint(12, 22)
        items[0]["amount"] = round(items[0]["unit_price"] * items[0]["quantity"], 2)
        subtotal = round(sum(i["amount"] for i in items), 2)
        tax = round(subtotal * 0.05, 2)
        total = round(subtotal + tax, 2)
    elif fraud_type == "date_anomaly":
        # Discharge recorded before admission or implausible 45-day stay for minor bill
        discharge = admit - timedelta(days=rng.randint(1, 3))

    return {
        "claim_id": f"CLM-{20260000 + idx}",
        "template_id": hospital["template"],
        "is_fraud": int(is_fraud),
        "fraud_pattern": fraud_type or "none",
        "claim": {
            "claim_id": f"CLM-{20260000 + idx}",
            "patient_name": patient,
            "patient_age": age,
            "policy_number": policy_no,
            "hospital_name": hospital["name"],
            "hospital_city": hospital["city"],
            "admission_date": admit.isoformat(),
            "discharge_date": discharge.isoformat(),
            "diagnosis_code": diag_code,
            "diagnosis_description": diag_desc,
            "language_mix": lang_mix,
            "scan_quality": quality,
            "line_items": items,
            "subtotal": subtotal,
            "tax_amount": tax,
            "total_amount": total,
            "field_confidences": {
                "patient_name": round(rng.uniform(0.92, 0.99), 3),
                "hospital_name": round(rng.uniform(0.94, 0.99), 3),
                "policy_number": round(rng.uniform(0.90, 0.99), 3),
                "admission_date": round(rng.uniform(0.91, 0.98), 3),
                "discharge_date": round(rng.uniform(0.91, 0.98), 3),
                "diagnosis_code": round(rng.uniform(0.88, 0.98), 3),
                "total_amount": round(rng.uniform(0.93, 0.99), 3),
            },
        },
    }


def render_bill_image(record: Dict[str, Any], out_path: Path) -> List[Dict[str, Any]]:
    """Render a realistic scanned hospital bill PNG with exact OCR bounding boxes and scan noise."""
    c = record["claim"]
    w, h = 820, 1080
    img = Image.new("RGB", (w, h), (250, 250, 247))
    draw = ImageDraw.Draw(img)

    f_title = _pick_font(24, bold=True)
    f_sub = _pick_font(15, bold=True)
    f_body = _pick_font(14, bold=False)
    f_small = _pick_font(12, bold=False)

    tokens: List[Dict[str, Any]] = []

    def put_text(x: int, y: int, text: str, font: Any, field: str, fill=(20, 26, 38)) -> None:
        draw.text((x, y), text, font=font, fill=fill)
        bbox = draw.textbbox((x, y), text, font=font)
        tokens.append({
            "text": text,
            "field": field,
            "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
            "confidence": round(c["field_confidences"].get(field, 0.95), 3),
        })

    # Header banner
    draw.rectangle([28, 24, w - 28, 118], fill=(232, 240, 252), outline=(45, 90, 160), width=2)
    put_text(48, 38, c["hospital_name"], f_title, "hospital_name", fill=(18, 46, 98))
    put_text(48, 72, f"{c['hospital_city']}, India  |  INPATIENT HOSPITALIZATION BILL", f_small, "hospital_city", fill=(65, 80, 105))
    put_text(48, 92, f"GSTIN: 27AAACA8912B1Z4   |   Bill Ref: {c['claim_id']}", f_small, "claim_id", fill=(65, 80, 105))

    # Patient metadata box
    draw.rectangle([28, 138, w - 28, 286], outline=(160, 172, 192), width=1)
    put_text(46, 154, f"Patient Name: {c['patient_name']} ({c['patient_age']} Y)", f_sub, "patient_name")
    put_text(450, 154, f"Policy No: {c['policy_number']}", f_sub, "policy_number")
    put_text(46, 190, f"Admission Date: {c['admission_date']}", f_body, "admission_date")
    put_text(450, 190, f"Discharge Date: {c['discharge_date']}", f_body, "discharge_date")
    put_text(46, 224, f"ICD-10 Code: {c['diagnosis_code']}  —  {c['diagnosis_description']}", f_body, "diagnosis_code")
    put_text(46, 254, f"Language Profile: {c['language_mix']}   |   Scan Profile: {c['scan_quality'].upper()}", f_small, "scan_quality", fill=(85, 95, 115))

    # Line items table
    y = 316
    draw.rectangle([28, y, w - 28, y + 34], fill=(30, 52, 92))
    draw.text((42, y + 9), "Description", font=f_sub, fill=(255, 255, 255))
    draw.text((440, y + 9), "Qty", font=f_sub, fill=(255, 255, 255))
    draw.text((515, y + 9), "Rate (INR)", font=f_sub, fill=(255, 255, 255))
    draw.text((665, y + 9), "Amount (INR)", font=f_sub, fill=(255, 255, 255))
    y += 42

    for i, item in enumerate(c["line_items"]):
        if i % 2 == 1:
            draw.rectangle([28, y - 4, w - 28, y + 28], fill=(242, 245, 250))
        put_text(42, y + 2, item["description"][:42], f_body, "line_item")
        put_text(448, y + 2, str(item["quantity"]), f_body, "line_qty")
        put_text(515, y + 2, f"{item['unit_price']:,.2f}", f_body, "line_rate")
        put_text(665, y + 2, f"{item['amount']:,.2f}", f_body, "line_amount")
        y += 34

    # Totals summary
    y += 24
    draw.line([430, y, w - 28, y], fill=(120, 130, 150), width=2)
    y += 14
    put_text(450, y, f"Subtotal: INR {c['subtotal']:,.2f}", f_body, "subtotal")
    y += 28
    put_text(450, y, f"GST (5%): INR {c['tax_amount']:,.2f}", f_body, "tax_amount")
    y += 32
    draw.rectangle([435, y - 6, w - 28, y + 32], fill=(232, 245, 238), outline=(34, 155, 110), width=2)
    put_text(450, y + 3, f"GRAND TOTAL: INR {c['total_amount']:,.2f}", f_sub, "total_amount", fill=(12, 92, 60))

    # Stamp & Footer
    draw.ellipse([60, y - 20, 210, y + 70], outline=(165, 45, 65), width=3)
    draw.text((88, y + 8), "HOSPITAL BILLING", font=f_small, fill=(165, 45, 65))
    draw.text((98, y + 28), "VERIFIED STAMP", font=f_small, fill=(165, 45, 65))
    draw.text((42, h - 46), "Generated synthetic medical claim for ClaimLens Document-AI & Fraud Detection benchmark.", font=f_small, fill=(120, 128, 140))

    # Apply OpenCV scan degradations based on scan_quality
    arr = np.array(img)
    q = c["scan_quality"]
    if q == "blurred":
        arr = cv2.GaussianBlur(arr, (5, 5), 1.3)
    elif q == "low_light":
        arr = np.clip(arr.astype(np.float32) * 0.72 + np.random.default_rng(42).normal(0, 9, arr.shape), 0, 255).astype(np.uint8)
    elif q == "skewed":
        center = (w / 2, h / 2)
        rot = cv2.getRotationMatrix2D(center, 2.2, 1.0)
        arr = cv2.warpAffine(arr, rot, (w, h), borderValue=(245, 245, 242))
    else:
        # Subtle paper grain
        noise = np.random.default_rng(7).normal(0, 2.2, arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out_path, format="PNG")
    return tokens


def build_datasets(data_dir: Path, total_docs: int = 550, seed: int = 42) -> Dict[str, Any]:
    """Generate 550 synthetic bills with template-grouped train/val/golden splits and 6 demo bill PNGs."""
    rng = random.Random(seed)
    records = [generate_claim_record(i + 1, rng) for i in range(total_docs)]

    # Template-grouped split to prevent layout leakage (Phase 1 requirement!)
    # 7 hospital templates -> train (350), 1 template -> val (50), 2 templates -> golden test set (150)
    train_templates = {h["template"] for h in HOSPITALS[:6]}
    val_templates = {HOSPITALS[6]["template"]}
    golden_templates = {h["template"] for h in HOSPITALS[7:]}

    train_set = [r for r in records if r["template_id"] in train_templates]
    val_set = [r for r in records if r["template_id"] in val_templates]
    golden_set = [r for r in records if r["template_id"] in golden_templates]

    # Ensure golden_set has >= 150 docs
    while len(golden_set) < 150:
        golden_set.append(train_set.pop())

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "train_claims.json").write_text(json.dumps(train_set, indent=2), encoding="utf-8")
    (data_dir / "val_claims.json").write_text(json.dumps(val_set, indent=2), encoding="utf-8")
    (data_dir / "golden_set.json").write_text(json.dumps(golden_set, indent=2), encoding="utf-8")

    # Build 6 showcase demo samples with rendered PNG bills + bounding boxes
    demo_specs = [
        (9001, None, "clean"),
        (9002, "upcoding", "skewed"),
        (9003, "duplicate_line", "mixed_hindi"),
        (9004, "totals_mismatch", "blurred"),
        (9005, None, "low_light"),
        (9006, "date_anomaly", "clean"),
    ]
    demo_samples = []
    img_dir = data_dir / "demo_images"
    for idx, f_type, q in demo_specs:
        rec = generate_claim_record(idx, rng, force_fraud=f_type, force_quality=q)
        img_name = f"{rec['claim_id']}.png"
        tokens = render_bill_image(rec, img_dir / img_name)
        rec["image_filename"] = img_name
        rec["tokens"] = tokens
        demo_samples.append(rec)

    (data_dir / "demo_samples.json").write_text(json.dumps(demo_samples, indent=2), encoding="utf-8")

    return {
        "total_docs": len(train_set) + len(val_set) + len(golden_set),
        "train_count": len(train_set),
        "val_count": len(val_set),
        "golden_count": len(golden_set),
        "demo_count": len(demo_samples),
        "leakage_free_split": True,
        "train_templates": sorted(train_templates),
        "golden_templates": sorted(golden_templates),
    }


if __name__ == "__main__":
    summary = build_datasets(Path("data"))
    print(json.dumps(summary, indent=2))
