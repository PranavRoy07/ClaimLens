"""100% Offline AI Claims Q&A & Document Audit Engine.
Handles:
  - General questions from first-time users (what the app is for, how it works, doctor notes/prescriptions, privacy)
  - Graceful guidance when a user asks bill-specific questions before uploading a bill
  - Targeted single-fact answers (patient name, hospital, diagnosis, dates, medicines/prescriptions, totals)
  - Full RIGHT / WRONG / LIKELY FRAUD audit with rupee-level arithmetic proof, upcoding/duplicate detection, and SHAP drivers
  - Offline lexical retrieval over raw OCR text for arbitrary questions.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional

from src.models.fraud_detector import PROCEDURE_MEDIANS
from src.schemas import ClaimRecord


def build_bill_audit(rec: ClaimRecord) -> Dict[str, Any]:
    """Perform deterministic arithmetic, duplicate, upcoding, and date verification on a bill."""
    ex = rec.extracted
    fr = rec.fraud
    items = ex.line_items

    line_errors: List[str] = []
    computed_line_sum = 0.0
    for it in items:
        expected_amt = round(it.quantity * it.unit_price, 2)
        computed_line_sum += it.amount
        if abs(expected_amt - it.amount) > 1.0:
            line_errors.append(
                f"'{it.description}': {it.quantity} × ₹{it.unit_price:,.2f} = ₹{expected_amt:,.2f}, but billed ₹{it.amount:,.2f}."
            )
    computed_line_sum = round(computed_line_sum, 2)
    expected_grand = round(computed_line_sum + ex.tax_amount, 2)
    total_diff = round(ex.total_amount - expected_grand, 2)
    math_ok = (len(line_errors) == 0) and (abs(total_diff) <= 5.0)

    seen = {}
    duplicates: List[str] = []
    for it in items:
        sig = (it.description.strip().lower(), round(it.unit_price, 2), it.quantity)
        if sig in seen:
            duplicates.append(f"'{it.description}' (Qty {it.quantity}, ₹{it.amount:,.2f}) appears more than once.")
        seen[sig] = True

    upcoded: List[str] = []
    inflated_qty: List[str] = []
    for it in items:
        med = PROCEDURE_MEDIANS.get(it.category, 3500.0)
        ratio = it.unit_price / med
        if ratio > 2.4:
            upcoded.append(
                f"'{it.description}' billed at ₹{it.unit_price:,.2f} ({ratio:.1f}× typical {it.category} median of ₹{med:,.0f})."
            )
        if it.quantity > 9:
            inflated_qty.append(f"'{it.description}' has unusually high quantity ({it.quantity} units).")

    date_issue = None
    stay_days = None
    try:
        d_adm = date.fromisoformat(str(ex.admission_date)[:10])
        d_dis = date.fromisoformat(str(ex.discharge_date)[:10])
        stay_days = (d_dis - d_adm).days
        if stay_days < 0:
            date_issue = f"Discharge date ({ex.discharge_date}) is {abs(stay_days)} day(s) BEFORE admission date ({ex.admission_date})."
        elif stay_days > 30:
            date_issue = f"Hospitalization stay of {stay_days} days exceeds standard 30-day audit threshold."
    except Exception:
        date_issue = f"Unparseable admission/discharge dates ({ex.admission_date} → {ex.discharge_date})."

    issues: List[str] = []
    if not math_ok:
        issues.append(
            f"Totals mismatch: Line items (₹{computed_line_sum:,.2f}) + Tax (₹{ex.tax_amount:,.2f}) = ₹{expected_grand:,.2f}, "
            f"but Grand Total claims ₹{ex.total_amount:,.2f} (difference: ₹{total_diff:+,.2f})."
        )
    issues.extend(line_errors)
    issues.extend(duplicates)
    issues.extend(upcoded)
    issues.extend(inflated_qty)
    if date_issue:
        issues.append(date_issue)

    if fr.risk_level == "HIGH" or len(upcoded) > 0 or len(duplicates) > 0 or len(inflated_qty) > 0:
        verdict = "LIKELY_FRAUD"
        verdict_label = "LIKELY FRAUD — ESCALATE FOR AUDIT"
    elif not math_ok or date_issue or fr.flagged:
        verdict = "WRONG_BILLING_ERROR"
        verdict_label = "WRONG / BILLING ERROR — DO NOT AUTO-APPROVE"
    else:
        verdict = "RIGHT_VERIFIED"
        verdict_label = "RIGHT / VERIFIED CLEAN CLAIM"

    return {
        "verdict": verdict,
        "verdict_label": verdict_label,
        "math_ok": math_ok,
        "computed_line_sum": computed_line_sum,
        "expected_grand_total": expected_grand,
        "claimed_grand_total": ex.total_amount,
        "total_difference_inr": total_diff,
        "stay_days": stay_days,
        "issues": issues,
        "duplicates": duplicates,
        "upcoded": upcoded,
        "inflated_qty": inflated_qty,
        "date_issue": date_issue,
    }


def _answer_general_question(ql: str, has_bill: bool) -> Optional[str]:
    """Answer general questions about ClaimLens, capabilities, doctor notes/prescriptions, and greetings."""
    # Greetings
    if re.match(r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|namaste|help)[\s!?.]*$", ql):
        status = (
            "Your bill is loaded and ready — ask me anything about the patient, charges, math, or fraud risk!"
            if has_bill
            else "Upload a hospital bill, prescription, or discharge summary (PNG, JPG, or PDF) and click **Start Analysis**, or ask me what ClaimLens can do."
        )
        return f"Hello! I'm the **ClaimLens Offline Document-AI Assistant**.\n\n{status}"

    # What is this app used for / what can you do / how does it work?
    if any(p in ql for p in [
        "what is this app", "what can this app", "used for", "purpose of", "what do you do",
        "what can you do", "how does this work", "how it works", "about claimlens", "features",
        "who are you", "what are you",
    ]):
        return (
            "**ClaimLens** is a **100% offline Medical Insurance Document-AI & Fraud Audit system**.\n\n"
            "**What it is used for:**\n"
            "- **Reading Medical Documents Offline:** Scans uploaded hospital bills, discharge summaries, and printed prescriptions (PNG, JPG, PDF) using local OCR (Tesseract / RapidOCR) + OpenCV deskewing—no external API keys needed.\n"
            "- **Extracting Structured Claim Data:** Pulls out patient name, age, policy number, hospital, admission/discharge dates, ICD-10 diagnosis code, itemized charges, GST, and grand total.\n"
            "- **Verifying Right vs. Wrong vs. Fraud:** Recomputes line-item arithmetic & tax, catches duplicate charges, procedure upcoding, inflated quantities, and date inversions, and scores fraud risk with a local **GBDT + Isolation Forest + SHAP** model.\n"
            "- **Interactive Q&A & Human Review:** Lets adjusters or patients ask plain-English questions about any uploaded bill and correct low-confidence fields."
        )

    # Can you read doctor written notes / prescriptions / handwriting?
    if any(p in ql for p in [
        "doctor written", "handwritten", "handwriting", "written note", "doctor note",
        "doctor's note", "can you read", "prescription", "rx", "messy scan",
    ]) and not (has_bill and any(k in ql for k in ["in this", "on this", "from this", "my bill", "this bill", "this document"])):
        return (
            "**Yes — here is how ClaimLens handles doctor notes and prescriptions:**\n"
            "- **Printed / Typed Prescriptions & Discharge Summaries:** ClaimLens reads them 100% offline via local OCR, extracts patient details, diagnoses, medicines/line items, and dates, and lets you ask questions about them immediately.\n"
            "- **Handwritten Doctor Notes:** OpenCV first cleans, deskews, and denoises the scan, and local OCR extracts every legible word. Because cursive doctor handwriting can reduce OCR certainty, ClaimLens flags low-confidence fields in the **OCR Bill Scanner** so you can verify or edit any word in one click.\n\n"
            "Upload your prescription or doctor's note (PNG, JPG, or PDF) and click **Start Analysis** to test it right now!"
        )

    # Offline / API key / Privacy questions
    if any(p in ql for p in ["api key", "offline", "internet", "privacy", "safe", "secure", "cloud"]):
        return (
            "**100% Offline & Private — Zero API Keys Required:**\n"
            "- All OCR (Tesseract / RapidOCR), PDF parsing, arithmetic verification, GBDT + Isolation Forest fraud detection, SHAP explanations, and Q&A run locally on your machine.\n"
            "- Your medical bills and patient data (PHI) are never sent to any external cloud or third-party AI API."
        )

    return None


def answer_general_or_claim_question(rec: Optional[ClaimRecord], question: str, raw_ocr_text: str = "") -> Dict[str, Any]:
    """Answer ANY question—whether a bill is uploaded or not."""
    q = (question or "").strip()
    ql = q.lower()

    # 1. Check general app / capability / greeting questions first
    general_reply = _answer_general_question(ql, has_bill=rec is not None)
    if general_reply is not None:
        return {"answer": general_reply, "verdict": None, "audit": None}

    # 2. If NO bill is uploaded yet, guide the user clearly
    if rec is None:
        return {
            "answer": (
                "No hospital bill or prescription is uploaded yet! 📄\n\n"
                "To inspect a document (such as finding the **patient's name**, **medicines/notes**, **total math**, or checking whether it's **right, wrong, or fraud**):\n"
                "1. Click **Upload Bill (PNG / JPG / PDF)** on the left or in **Command Overview**.\n"
                "2. Click **Start Analysis** — this runs 100% offline local OCR, unlocks the **OCR Bill Scanner**, **Fraud Gauge & SHAP**, **Golden-Set Evals**, and **Drift & Registry** pages, and lets me answer every question about your bill!"
            ),
            "verdict": None,
            "audit": None,
        }

    # 3. Bill IS uploaded — run full grounded answer
    return answer_claim_question(rec, question, raw_ocr_text=raw_ocr_text or rec.raw_ocr_text)


def answer_claim_question(rec: ClaimRecord, question: str, raw_ocr_text: str = "") -> Dict[str, Any]:
    """Answer any natural-language question about an uploaded medical claim 100% offline."""
    q = (question or "").strip()
    ql = q.lower()
    ex = rec.extracted
    fr = rec.fraud
    audit = build_bill_audit(rec)
    ocr_text = raw_ocr_text or rec.raw_ocr_text or ""

    top_shap = fr.shap_explanations[:3]
    shap_lines = [
        f"- **{s.label}** (value `{s.value}`): `{s.shap_value:+.3f}` ({'increases risk' if s.shap_value >= 0 else 'reduces risk'})"
        for s in top_shap
    ]

    # Targeted single-fact questions so a new user asking "what is the name of the patient?" gets a crisp direct answer!
    if any(p in ql for p in ["patient name", "name of the patient", "name of patient", "who is the patient", "whose bill"]):
        conf = ex.field_confidences.get("patient_name", 0.95)
        return {
            "answer": (
                f"The patient's name on this document (`{rec.claim_id}`) is **{ex.patient_name}** "
                f"(Age: **{ex.patient_age}**, Policy No: `{ex.policy_number}`, OCR confidence: `{int(conf * 100)}%`)."
            ),
            "verdict": audit["verdict"],
            "audit": audit,
        }

    if any(p in ql for p in ["hospital name", "which hospital", "where was", "clinic name", "medical center"]):
        return {
            "answer": f"This bill was issued by **{ex.hospital_name}** ({ex.hospital_city}).",
            "verdict": audit["verdict"],
            "audit": audit,
        }

    if any(p in ql for p in ["policy number", "policy no", "insurance id"]):
        return {
            "answer": f"The policy number extracted from this bill is `{ex.policy_number}` (Patient: **{ex.patient_name}**).",
            "verdict": audit["verdict"],
            "audit": audit,
        }

    # Prescription / doctor notes / medicines inside the uploaded bill
    if any(k in ql for k in ["medicine", "medication", "drug", "prescription", "doctor note", "doctor written", "tablet", "antibiotic", "rx", "dosage", "pharmacy"]):
        med_items = [it for it in ex.line_items if it.category in ("Pharmacy", "Therapy", "Consultation") or any(w in it.description.lower() for w in ["med", "drug", "antibiotic", "iv", "pharma", "tab", "inj", "consult"])]
        ocr_med_lines = [
            ln.strip() for ln in ocr_text.splitlines()
            if any(w in ln.lower() for w in ["rx", "dr.", "doctor", "tab", "cap", "mg", "ml", "syrup", "inj", "antibiotic", "pharma", "medicine", "advice", "dose", "prescrib"])
        ]
        lines = [f"**Doctor Notes, Prescriptions & Pharmacy Details Found in `{rec.claim_id}`:**"]
        if med_items:
            lines.append("**Billed Pharmacy / Clinical Items:**")
            for it in med_items:
                lines.append(f"- **{it.description}** ({it.category}) — Qty `{it.quantity}`, ₹{it.amount:,.2f}")
        if ocr_med_lines:
            lines.append("\n**Matching Lines Read via Local OCR:**")
            for ln in ocr_med_lines[:8]:
                lines.append(f"- `{ln}`")
        if not med_items and not ocr_med_lines:
            lines.append("- No specific medication or handwritten prescription lines were detected in this document's OCR text. You can view all extracted lines by asking *'Show raw OCR text'*.")
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # Verdict — Is it right, wrong, fraud, genuine, approve, reject?
    if any(k in ql for k in ["fraud", "right", "wrong", "valid", "genuine", "fake", "approve", "reject", "verdict", "audit", "suspicious", "legit", "check this", "summary", "summarize"]):
        math_status = "Matches ✓" if audit["math_ok"] else f"Discrepancy of ₹{audit['total_difference_inr']:+,.2f} ⚠"
        lines = [
            f"### Verdict: **{audit['verdict_label']}**",
            f"- **Claim:** `{rec.claim_id}` — **{ex.patient_name}** ({ex.patient_age} yrs) at **{ex.hospital_name}** ({ex.hospital_city})",
            f"- **Fraud Risk:** **{fr.risk_level}** — Calibrated probability **{fr.calibrated_probability * 100:.1f}%** (GBDT: {fr.gbdt_probability * 100:.1f}%, Isolation Forest anomaly: {fr.isolation_anomaly_score * 100:.1f}%, Threshold: {fr.threshold_used * 100:.1f}%).",
            f"- **Math Verification:** Line items sum to **₹{audit['computed_line_sum']:,.2f}** + Tax **₹{ex.tax_amount:,.2f}** = **₹{audit['expected_grand_total']:,.2f}** vs. Claimed Grand Total **₹{audit['claimed_grand_total']:,.2f}** ({math_status}).",
        ]
        if audit["issues"]:
            lines.append("\n**Specific Issues Found:**")
            for iss in audit["issues"]:
                lines.append(f"- ⚠ {iss}")
        else:
            lines.append("\n- ✓ No billing errors, duplicate charges, date inversions, or price outliers detected.")
        lines.append("\n**Top SHAP Explainability Drivers:**")
        lines.extend(shap_lines)
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # Math / Totals / Tax / Subtotal
    if any(k in ql for k in ["math", "total", "subtotal", "tax", "gst", "calculation", "sum", "amount", "mismatch", "overcharge", "rupee", "cost", "price"]):
        lines = [
            f"**Financial & Arithmetic Audit for `{rec.claim_id}`:**",
            f"- Sum of {len(ex.line_items)} line items: **₹{audit['computed_line_sum']:,.2f}**",
            f"- Declared Subtotal: **₹{ex.subtotal:,.2f}**",
            f"- GST / Tax: **₹{ex.tax_amount:,.2f}**",
            f"- Expected Grand Total (`Line Sum + Tax`): **₹{audit['expected_grand_total']:,.2f}**",
            f"- Claimed Grand Total on Bill: **₹{audit['claimed_grand_total']:,.2f}**",
        ]
        if audit["math_ok"]:
            lines.append("- **Result:** ✓ The bill arithmetic is **correct**.")
        else:
            lines.append(f"- **Result:** ⚠ **WRONG TOTAL** — Claimed total differs by **₹{audit['total_difference_inr']:+,.2f}**.")
        if audit["upcoded"]:
            lines.append("\n**Price Outlier / Upcoding Alerts:**")
            lines.extend([f"- ⚠ {u}" for u in audit["upcoded"]])
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # Duplicates / Upcoding / Quantity anomalies
    if any(k in ql for k in ["duplicate", "upcod", "inflat", "quantity", "qty", "anomaly", "outlier"]):
        lines = [f"**Billing Anomaly Check for `{rec.claim_id}`:**"]
        if audit["duplicates"]:
            lines.append("**Duplicates Found:**")
            lines.extend([f"- ⚠ {d}" for d in audit["duplicates"]])
        else:
            lines.append("- ✓ No duplicate line items found.")
        if audit["upcoded"]:
            lines.append("**Upcoding / Overpriced Procedures:**")
            lines.extend([f"- ⚠ {u}" for u in audit["upcoded"]])
        else:
            lines.append("- ✓ All procedure unit prices are within normal market ranges.")
        if audit["inflated_qty"]:
            lines.append("**Inflated Quantities:**")
            lines.extend([f"- ⚠ {q_i}" for q_i in audit["inflated_qty"]])
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # SHAP / Why flagged
    if any(k in ql for k in ["shap", "why", "explain", "reason", "score", "driver", "feature"]):
        lines = [
            f"**SHAP Model Explanation for `{rec.claim_id}` ({fr.risk_level} Risk — {fr.calibrated_probability * 100:.1f}%):**",
            "Positive SHAP values push the claim toward fraud; negative values push it toward legitimate.",
        ]
        for s in fr.shap_explanations:
            lines.append(f"- **{s.label}** (`{s.value}`): `{s.shap_value:+.4f}`")
        if fr.triggered_rules:
            lines.append("\n**Triggered Deterministic Rules:**")
            lines.extend([f"- ⚠ {r}" for r in fr.triggered_rules])
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # Patient, Hospital, Policy, Diagnosis, Dates
    if any(k in ql for k in ["patient", "who", "hospital", "policy", "diagnosis", "icd", "disease", "date", "admit", "admission", "discharge", "stay", "days"]):
        stay_txt = f"{audit['stay_days']} day(s)" if audit["stay_days"] is not None else "Unknown"
        lines = [
            f"**Extracted Clinical & Episode Details (`{rec.claim_id}`):**",
            f"- **Patient:** {ex.patient_name} (Age: {ex.patient_age})",
            f"- **Policy Number:** `{ex.policy_number}`",
            f"- **Hospital:** {ex.hospital_name}, {ex.hospital_city}",
            f"- **Diagnosis (ICD-10):** `{ex.diagnosis_code}` — {ex.diagnosis_description}",
            f"- **Admission → Discharge:** `{ex.admission_date}` → `{ex.discharge_date}` ({stay_txt})",
            f"- **Language / Scan Quality:** {ex.language_mix} / `{ex.scan_quality}`",
        ]
        if audit["date_issue"]:
            lines.append(f"- ⚠ **Date Error:** {audit['date_issue']}")
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # Line items / breakdown / most expensive
    if any(k in ql for k in ["item", "line", "breakdown", "expensive", "highest", "charge", "procedure", "list"]):
        top_item = max(ex.line_items, key=lambda x: x.amount) if ex.line_items else None
        lines = [f"**Itemized Charges for `{rec.claim_id}` ({len(ex.line_items)} items):**"]
        for idx, it in enumerate(ex.line_items, 1):
            lines.append(f"{idx}. **{it.description}** [{it.category}] — Qty `{it.quantity}` × ₹{it.unit_price:,.2f} = **₹{it.amount:,.2f}**")
        if top_item:
            share = (top_item.amount / max(1.0, audit["computed_line_sum"])) * 100.0
            lines.append(f"\n**Highest-cost item:** {top_item.description} (**₹{top_item.amount:,.2f}**, {share:.1f}% of bill).")
        return {"answer": "\n".join(lines), "verdict": audit["verdict"], "audit": audit}

    # Raw OCR Text
    if any(k in ql for k in ["ocr", "raw", "read", "text", "scan"]):
        snippet = ocr_text.strip() if ocr_text.strip() else "\n".join(t.text for t in rec.tokens[:30])
        if not snippet:
            snippet = f"{ex.hospital_name} | Patient: {ex.patient_name} | Policy: {ex.policy_number} | Total: INR {ex.total_amount:,.2f}"
        return {
            "answer": f"**Offline OCR Text Read from `{rec.claim_id}` (Engine: `{rec.ocr_engine}`, Scan: `{ex.scan_quality}`):**\n```\n{snippet[:1600]}\n```",
            "verdict": audit["verdict"],
            "audit": audit,
        }

    # General Offline Lexical Retrieval over raw OCR lines + structured bill summary
    stop = {"the", "is", "are", "was", "were", "what", "which", "who", "how", "can", "you", "this", "that", "for", "with", "from", "about", "tell", "me", "in", "on", "of", "to", "a", "an"}
    query_terms = {t for t in re.findall(r"[a-z0-9]+", ql) if t not in stop and len(t) > 1}
    searchable_lines = []
    if ocr_text:
        searchable_lines.extend([ln.strip() for ln in ocr_text.splitlines() if ln.strip()])
    for it in ex.line_items:
        searchable_lines.append(f"{it.description} ({it.category}): Qty {it.quantity}, Rate ₹{it.unit_price:,.2f}, Amount ₹{it.amount:,.2f}")

    scored = []
    for ln in searchable_lines:
        terms = set(re.findall(r"[a-z0-9]+", ln.lower()))
        overlap = len(query_terms & terms)
        if overlap > 0:
            scored.append((overlap, ln))
    scored.sort(key=lambda x: x[0], reverse=True)

    resp = [
        f"**Claim `{rec.claim_id}` — {audit['verdict_label']}**",
        f"Patient **{ex.patient_name}** at **{ex.hospital_name}** | Diagnosis `{ex.diagnosis_code}` | Total **₹{ex.total_amount:,.2f}** | Fraud Risk **{fr.risk_level}** ({fr.calibrated_probability * 100:.1f}%).",
    ]
    if scored:
        resp.append("\n**Closest matching details read from your document:**")
        for _, ln in scored[:5]:
            resp.append(f"- {ln}")
    if audit["issues"]:
        resp.append("\n**Audit Flags:**")
        resp.extend([f"- ⚠ {iss}" for iss in audit["issues"][:3]])
    return {"answer": "\n".join(resp), "verdict": audit["verdict"], "audit": audit}
