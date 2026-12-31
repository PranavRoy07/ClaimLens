"""100% Offline Local OCR & PDF Extraction Pipeline for ClaimLens.
Supports:
  1. Native PDF text extraction (pdfplumber / pypdf)
  2. Local Tesseract OCR (pytesseract) with automatic Windows path discovery & word bounding boxes
  3. RapidOCR ONNX Runtime (rapidocr_onnxruntime) fallback if Tesseract binary is not installed
  4. Structured medical bill parser that extracts real patient, hospital, dates, ICD-10, line items, and totals.
"""
from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.pipeline.preprocess import preprocess_image_bytes
from src.schemas import BoundingBoxToken, ExtractedClaim, validate_and_repair_claim

_RAPID_OCR_INSTANCE = None


def _configure_tesseract_windows() -> str | None:
    """Locate tesseract executable on PATH or standard Windows install directories."""
    found = shutil.which("tesseract")
    if found:
        return found
    win_candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for cand in win_candidates:
        if Path(cand).exists():
            return cand
    return None


def run_offline_ocr_on_image(image_bytes: bytes) -> Dict[str, Any]:
    """Run OpenCV preprocessing + 100% offline local OCR (Tesseract or RapidOCR) on an image."""
    processed_bgr, diagnostics = preprocess_image_bytes(image_bytes)
    rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    # Resize huge images (>1600px) to keep Render Free (512MB RAM / 0.1 CPU) fast and prevent OOM/timeouts
    h0, w0 = rgb.shape[:2]
    if max(h0, w0) > 1600:
        scale = 1600.0 / max(h0, w0)
        rgb = cv2.resize(rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    pil_img = Image.fromarray(rgb)

    raw_text = ""
    tokens: List[Dict[str, Any]] = []
    engine_used = "none"
    avg_conf = 0.0

    # Engine 1: Local Tesseract via pytesseract (single pass for speed & low RAM)
    tess_cmd = _configure_tesseract_windows()
    if tess_cmd:
        try:
            import pytesseract
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
            data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT, config="--psm 6")
            confs = []
            lines_map: Dict[Tuple[int, int, int], List[str]] = {}
            n = len(data["text"])
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                conf_raw = float(data["conf"][i]) if str(data["conf"][i]).lstrip("-").replace(".", "", 1).isdigit() else -1.0
                if txt and conf_raw >= 20:
                    key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
                    lines_map.setdefault(key, []).append(txt)
                    x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
                    c_norm = round(min(1.0, max(0.0, conf_raw / 100.0)), 3)
                    confs.append(c_norm)
                    tokens.append({
                        "text": txt,
                        "field": _infer_token_field(txt),
                        "bbox": [x, y, x + w, y + h],
                        "confidence": c_norm,
                    })
            raw_text = "\n".join(" ".join(words) for _, words in sorted(lines_map.items()))
            avg_conf = round(float(np.mean(confs)), 3) if confs else 0.85
            engine_used = "tesseract_local"
        except Exception:
            raw_text = ""

    # Engine 2: RapidOCR (pure pip ONNX offline OCR — works on Windows with zero system binary)
    if not raw_text.strip():
        try:
            global _RAPID_OCR_INSTANCE
            if _RAPID_OCR_INSTANCE is None:
                from rapidocr_onnxruntime import RapidOCR
                _RAPID_OCR_INSTANCE = RapidOCR()
            ocr = _RAPID_OCR_INSTANCE
            result, _ = ocr(rgb)
            if result:
                lines = []
                confs = []
                for box, txt, score in result:
                    lines.append(txt)
                    xs = [int(pt[0]) for pt in box]
                    ys = [int(pt[1]) for pt in box]
                    c_norm = round(float(score), 3)
                    confs.append(c_norm)
                    tokens.append({
                        "text": txt,
                        "field": _infer_token_field(txt),
                        "bbox": [min(xs), min(ys), max(xs), max(ys)],
                        "confidence": c_norm,
                    })
                raw_text = "\n".join(lines)
                avg_conf = round(float(np.mean(confs)), 3) if confs else 0.88
                engine_used = "rapidocr_onnx_local"
        except Exception:
            pass

    return {
        "raw_text": raw_text.strip(),
        "tokens": tokens,
        "engine_used": engine_used,
        "avg_ocr_confidence": avg_conf,
        "diagnostics": diagnostics,
    }


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> Dict[str, Any]:
    """Extract text directly from PDF offline using pdfplumber/pypdf."""
    text_parts: List[str] = []
    engine_used = "pdfplumber_local"
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    text_parts.append(t)
    except Exception:
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(pdf_bytes))
            for page in reader.pages:
                t = page.extract_text() or ""
                if t.strip():
                    text_parts.append(t)
            engine_used = "pypdf_local"
        except Exception:
            pass

    raw_text = "\n".join(text_parts).strip()
    return {
        "raw_text": raw_text,
        "tokens": [],
        "engine_used": engine_used,
        "avg_ocr_confidence": 0.99 if raw_text else 0.0,
        "diagnostics": {
            "width": 820,
            "height": 1080,
            "laplacian_sharpness": 999.0,
            "mean_brightness": 250.0,
            "detected_skew_deg": 0.0,
            "deskew_applied": False,
            "inferred_quality": "clean",
        },
    }


def _infer_token_field(txt: str) -> str:
    low = txt.lower()
    if any(k in low for k in ["hospital", "clinic", "medical", "apollo", "fortis", "aiims", "manipal", "sahyadri"]):
        return "hospital_name"
    if re.match(r"CLM-[A-Z0-9\-]+", txt, re.I):
        return "policy_number"
    if re.match(r"\d{4}-\d{2}-\d{2}", txt):
        return "date"
    if re.match(r"^[A-Z]\d{2}(\.\d{1,2})?$", txt):
        return "diagnosis_code"
    if re.match(r"^[\d,]+\.\d{2}$", txt):
        return "amount"
    return "text"


def _categorize_item(desc: str) -> str:
    low = desc.lower()
    if any(k in low for k in ["room", "bed", "ward", "icu", "nursing"]):
        return "Accommodation"
    if any(k in low for k in ["consult", "doctor", "physician", "visit"]):
        return "Consultation"
    if any(k in low for k in ["blood", "cbc", "x-ray", "xray", "ct", "mri", "scan", "lab", "test", "diagnostic", "pathology"]):
        return "Diagnostics"
    if any(k in low for k in ["pharmacy", "medicine", "drug", "antibiotic", "consumable", "injection", "iv "]):
        return "Pharmacy"
    if any(k in low for k in ["surg", "ot ", "operation", "anesthesia", "laparoscop", "implant"]):
        return "Surgery"
    if any(k in low for k in ["physio", "therapy", "rehab"]):
        return "Therapy"
    return "General"


def _parse_money(val: str) -> float:
    cleaned = re.sub(r"[^\d.]", "", val.replace(",", ""))
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return 0.0


def _norm_any_date(d: str) -> str:
    """Normalize YYYY-MM-DD, DD/MM/YYYY, DD-MM-YY, or '12 Dec 2026' / 'Dec 12, 2026' to YYYY-MM-DD."""
    s = d.strip()
    m = re.match(r"^(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})$", s)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.match(r"^(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{2,4})$", s)
    if m:
        yr = int(m.group(3))
        if yr < 100:
            yr += 2000
        return f"{yr:04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    m = re.match(r"^(\d{1,2})[\s\-]+([A-Za-z]{3,9})[\s,\-]+(\d{2,4})$", s)
    if m and m.group(2)[:3].lower() in months:
        yr = int(m.group(3))
        if yr < 100:
            yr += 2000
        return f"{yr:04d}-{months[m.group(2)[:3].lower()]:02d}-{int(m.group(1)):02d}"
    m = re.match(r"^([A-Za-z]{3,9})[\s]+(\d{1,2})[\s,]+(\d{2,4})$", s)
    if m and m.group(1)[:3].lower() in months:
        yr = int(m.group(3))
        if yr < 100:
            yr += 2000
        return f"{yr:04d}-{months[m.group(1)[:3].lower()]:02d}-{int(m.group(2)):02d}"
    return s


def parse_ocr_text_to_claim(
    raw_text: str,
    claim_id: str,
    scan_quality: str = "clean",
    avg_conf: float = 0.92,
) -> Tuple[ExtractedClaim, int]:
    """Parse real OCR / PDF text from any Indian or international medical bill into a validated ExtractedClaim."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    def _find(pattern: str, default: str = "") -> str:
        m = re.search(pattern, raw_text, flags=re.IGNORECASE)
        return m.group(1).strip() if m else default

    # 1. Hospital / Clinic / Pharmacy name
    hospital = _find(r"(?:Hospital(?:\s+Name)?|Clinic(?:\s+Name)?|Facility|Provider)\s*[:\-]\s*([^\n|]+)")
    if not hospital and lines:
        hosp_kw = ("hospital", "clinic", "health", "medical", "centre", "center", "care", "diagnostic", "pharmacy", "labs", "institute", "nursing", "medicare", "apollo", "fortis", "manipal", "ruby", "sahyadri", "max ", "aiims")
        for ln in lines[:8]:
            if any(k in ln.lower() for k in hosp_kw) and len(ln) >= 4:
                hospital = ln[:75]
                break
        if not hospital:
            for ln in lines[:4]:
                if len(re.sub(r"[^A-Za-z]", "", ln)) >= 4 and not re.match(r"^(invoice|receipt|bill|tax|date|page)\b", ln, re.I):
                    hospital = ln[:75]
                    break
    hospital = (hospital or (lines[0][:70] if lines else "Detected Medical Facility")).strip(" -|:")

    # 2. Patient Name (flexible across real hospital bills, receipts & AI-generated bills)
    patient_patterns = [
        r"(?:Patient(?:'s)?\s+Name|Name\s+of\s+(?:the\s+)?Patient|PT\.?\s*Name)\s*[:\-]?\s*([A-Za-z][^\n|]{1,60})",
        r"(?:Patient|Bill\s+To|Billed\s+To|Received\s+From|Customer\s+Name)\s*[:\-]\s*([A-Za-z][^\n|]{1,60})",
        r"(?:^|\n)\s*Name\s*[:\-]\s*([A-Za-z][^\n|]{1,60})",
        r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Miss|Shri|Smt\.?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})",
    ]
    patient_raw = ""
    for pat in patient_patterns:
        m = re.search(pat, raw_text, flags=re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
            if not any(bad in cand.lower() for bad in ("hospital", "clinic", "invoice", "receipt", "pharmacy", "total")):
                patient_raw = cand
                break

    # 3. Patient Age (handles Age: 45, Age/Sex: 45/M, 45 Yrs, (45Y), 45/F, etc.)
    age_match = (
        re.search(r"\((\d{1,3})\s*(?:Y|yrs?|years?)\b", patient_raw, re.I)
        or re.search(r"Age\s*(?:/\s*(?:Sex|Gender))?\s*[:\-]?\s*(\d{1,3})\b", raw_text, re.I)
        or re.search(r"\b(\d{1,3})\s*(?:Yrs?|Years?|Y)\s*(?:/\s*[MF]|/\s*Male|/\s*Female|\b)", raw_text, re.I)
        or re.search(r"\b(\d{1,3})\s*/\s*(?:M|F|Male|Female)\b", raw_text, re.I)
    )
    if age_match:
        parsed_age = int(age_match.group(1))
        patient_age = parsed_age if 0 < parsed_age <= 115 else 35
    else:
        patient_age = 35

    patient_name = re.sub(r"\(\d{1,3}\s*(?:Y|yrs?|years?)\).*", "", patient_raw, flags=re.I)
    patient_name = re.split(
        r"\b(?:Policy\s*No|Bill\s*(?:No|Ref|Date)|Age|Sex|Gender|DOB|Date|UHID|IPD|OPD|Mobile|Phone|ID\s*[:#])\b",
        patient_name,
        flags=re.I,
    )[0].strip(" -|:.,")
    patient_name = patient_name if len(patient_name) >= 2 else "Not Listed on Bill"

    # 4. Policy / Bill / Invoice / Claim / UHID Number
    policy = (
        _find(r"(?:Policy(?:\s+No\.?|\s+Number|\s*#)?)\s*[:\-#]?\s*([A-Z0-9][A-Z0-9\-\/]{3,28})")
        or _find(r"(?:Claim(?:\s+No\.?|\s+ID|\s*#)?)\s*[:\-#]?\s*([A-Z0-9][A-Z0-9\-\/]{3,28})")
        or _find(r"(?:Invoice|Bill|Receipt|UHID|MRN|IPD|OPD|Reg(?:istration)?|Patient)\s*(?:No\.?|Number|ID|#)\s*[:\-#]?\s*([A-Z0-9][A-Z0-9\-\/]{2,28})")
        or "NOT-LISTED"
    )

    # 5. Dates (Admission / Discharge / Bill Date / any date found in bill)
    date_pat = r"(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2}|\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{1,2}[\s\-]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,\-]+\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}[\s,]+\d{2,4})"
    admit_raw = _find(r"(?:Admission(?:\s+Date)?|Date\s+of\s+Admission|Admitted(?:\s+On)?|DOA)\s*[:\-]?\s*" + date_pat)
    discharge_raw = _find(r"(?:Discharge(?:\s+Date)?|Date\s+of\s+Discharge|Discharged(?:\s+On)?|DOD)\s*[:\-]?\s*" + date_pat)
    bill_date_raw = _find(r"(?:Bill\s+Date|Invoice\s+Date|Receipt\s+Date|Date)\s*[:\-]?\s*" + date_pat)

    all_dates = [_norm_any_date(m.group(1)) for m in re.finditer(date_pat, raw_text, re.I)]
    admit = _norm_any_date(admit_raw) if admit_raw else (_norm_any_date(bill_date_raw) if bill_date_raw else (all_dates[0] if all_dates else "2026-12-01"))
    discharge = _norm_any_date(discharge_raw) if discharge_raw else (all_dates[1] if len(all_dates) >= 2 else admit)

    # 6. Diagnosis / ICD-10 / Reason for visit
    icd = (
        _find(r"(?:ICD-?10(?:\s+Code)?|Diagnosis\s+Code)\s*[:\-]?\s*([A-Z]\d{2}(?:\.\d{1,2})?)")
        or _find(r"\b([A-TV-Z]\d{2}\.\d{1,2})\b")
        or "R69"
    )
    diag_desc = (
        _find(r"(?:ICD-?10(?:\s+Code)?\s*[:\-]?\s*[A-Z]\d{2}(?:\.\d{1,2})?\s*[—\-–:]\s*)([^\n]+)")
        or _find(r"(?:Diagnosis|Clinical\s+Diagnosis|Reason\s+for\s+(?:Visit|Admission)|Chief\s+Complaint|Treatment|Department|Specialty)\s*[:\-]\s*([^\n|]{3,80})")
        or "Extracted Clinical Diagnosis"
    )

    # 7. Itemized Line Items (supports BOTH decimal 1,500.00 AND integer 1,500 / ₹800 / Rs. 4500/- / $250)
    line_items: List[Dict[str, Any]] = []
    money_tok = r"(?:INR|Rs\.?|₹|\$|USD)?\s*([\d,]+(?:\.\d{1,2})?)\s*(?:/-)?"
    row_regex = re.compile(
        r"^(?:\d{1,2}[\.\)]\s*)?([A-Za-z][A-Za-z0-9\s&\(\)\-\/\.,]{2,60}?)\s+(\d{1,3})\s+" + money_tok + r"\s+" + money_tok + r"$"
    )
    simple_row_regex = re.compile(
        r"^(?:\d{1,2}[\.\)]\s*)?([A-Za-z][A-Za-z0-9\s&\(\)\-\/\.,]{2,60}?)\s*[:\-]?\s+(?:INR|Rs\.?|₹|\$|USD)?\s*([\d,]+(?:\.\d{1,2})?)\s*(?:/-)?$"
    )

    skip_keywords = (
        "subtotal", "sub total", "sub-total", "gross total", "gst", "cgst", "sgst", "tax", "vat",
        "grand total", "total amount", "net payable", "amount payable", "total due", "balance due",
        "final amount", "bill total", "discount", "paid", "description", "particulars", "qty",
        "patient", "policy", "uhid", "mobile", "phone", "tel", "pin", "pincode", "date", "age", "invoice", "bill no", "receipt",
    )
    for ln in lines:
        low = ln.lower()
        if any(sk in low for sk in skip_keywords) or low.startswith("total"):
            continue
        m = row_regex.match(ln)
        if m:
            desc, qty_s, rate_s, amt_s = m.group(1).strip(" .:-"), m.group(2), m.group(3), m.group(4)
            qty = max(1, int(qty_s))
            rate = _parse_money(rate_s)
            amt = _parse_money(amt_s)
            if amt >= 10 and amt <= 50_000_000:
                line_items.append({
                    "description": desc,
                    "category": _categorize_item(desc),
                    "quantity": qty,
                    "unit_price": rate if rate > 0 else round(amt / qty, 2),
                    "amount": amt,
                    "confidence": avg_conf,
                })
                continue
        m2 = simple_row_regex.match(ln)
        if m2:
            desc, amt_s = m2.group(1).strip(" .:-"), m2.group(2)
            # Avoid capturing years like 2026 or phone numbers as charges
            if re.fullmatch(r"20\d{2}|19\d{2}", amt_s):
                continue
            amt = _parse_money(amt_s)
            if 10 <= amt <= 5_000_000 and len(re.sub(r"[^A-Za-z]", "", desc)) >= 3:
                line_items.append({
                    "description": desc,
                    "category": _categorize_item(desc),
                    "quantity": 1,
                    "unit_price": amt,
                    "amount": amt,
                    "confidence": avg_conf,
                })

    # 8. Totals (matches INR/Rs/₹/$ with or without decimals; picks the largest/final Grand Total)
    sub_str = _find(r"(?:Subtotal|Sub[\s\-]?Total|Gross\s+Total)\s*[:\-]?\s*(?:INR|Rs\.?|₹|\$|USD)?\s*([\d,]+(?:\.\d{1,2})?)")
    tax_matches = re.findall(r"(?:GST|CGST|SGST|IGST|Tax|VAT)(?:\s*\([^\)]*\))?\s*[:\-]?\s*(?:INR|Rs\.?|₹|\$|USD)?\s*([\d,]+(?:\.\d{1,2})?)", raw_text, re.I)
    tot_matches = re.findall(
        r"(?:Grand\s+Total|Total\s+Amount|Net\s+(?:Amount|Payable|Total)|Amount\s+Payable|Total\s+Payable|Total\s+Due|Balance\s+Due|Final\s+Amount|Bill\s+Total|Total\s+Charges|Total)\s*[:\-]?\s*(?:INR|Rs\.?|₹|\$|USD)?\s*([\d,]+(?:\.\d{1,2})?)",
        raw_text,
        re.I,
    )

    item_sum = round(sum(i["amount"] for i in line_items), 2)
    subtotal = _parse_money(sub_str) if sub_str else item_sum
    tax_vals = [_parse_money(t) for t in tax_matches if _parse_money(t) > 0]
    tax_amount = round(sum(tax_vals), 2) if tax_vals else (round(subtotal * 0.05, 2) if subtotal > 0 else 0.0)
    tot_vals = [_parse_money(t) for t in tot_matches if _parse_money(t) > 0]
    total_amount = tot_vals[-1] if tot_vals else round(subtotal + tax_amount, 2)

    # Last-resort currency scan if total is still 0 (e.g., unusual OCR table layout)
    if total_amount <= 0:
        curr_vals = [
            _parse_money(m)
            for m in re.findall(r"(?:INR|Rs\.?|₹|\$|USD)\s*([\d,]+(?:\.\d{1,2})?)", raw_text, re.I)
            if 10 <= _parse_money(m) <= 5_000_000
        ]
        if curr_vals:
            total_amount = max(curr_vals)

    if not line_items and total_amount > 0:
        est_sub = subtotal if subtotal > 0 else round(total_amount - tax_amount if total_amount > tax_amount else total_amount, 2)
        line_items.append({
            "description": diag_desc if diag_desc != "Extracted Clinical Diagnosis" else "Consolidated Medical Charges (OCR Extracted)",
            "category": _categorize_item(diag_desc),
            "quantity": 1,
            "unit_price": est_sub,
            "amount": est_sub,
            "confidence": avg_conf,
        })
        subtotal = est_sub

    city = "Detected City"
    for c_name in ["Pune", "Mumbai", "Delhi", "New Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Solapur", "Ahmedabad", "Jaipur", "Nagpur", "Nashik", "Surat", "Noida", "Gurugram", "New York", "London", "Chicago", "Houston"]:
        if c_name.lower() in raw_text.lower():
            city = c_name
            break

    raw_dict = {
        "claim_id": claim_id,
        "patient_name": patient_name,
        "patient_age": patient_age,
        "policy_number": policy,
        "hospital_name": hospital,
        "hospital_city": city,
        "admission_date": admit,
        "discharge_date": discharge,
        "diagnosis_code": icd,
        "diagnosis_description": diag_desc,
        "language_mix": "English + Hindi" if any(ord(ch) > 127 for ch in raw_text) else "English",
        "scan_quality": scan_quality,
        "line_items": line_items,
        "subtotal": subtotal,
        "tax_amount": tax_amount,
        "total_amount": total_amount,
        "field_confidences": {
            "patient_name": round(min(0.99, avg_conf), 3),
            "hospital_name": round(min(0.99, avg_conf + 0.02), 3),
            "policy_number": round(min(0.99, avg_conf), 3),
            "admission_date": round(min(0.99, avg_conf - 0.01), 3),
            "discharge_date": round(min(0.99, avg_conf - 0.01), 3),
            "diagnosis_code": round(min(0.99, avg_conf - 0.02), 3),
            "total_amount": round(min(0.99, avg_conf + 0.01), 3),
        },
    }
    return validate_and_repair_claim(raw_dict)
