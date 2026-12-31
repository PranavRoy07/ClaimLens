# ClaimLens — Problem Framing, Metrics & Cost Matrix (Phase 0)

## 1. Problem Statement
Indian health insurance claims arrive as messy, multi-page scanned hospital bills, prescriptions, and discharge summaries—often skewed, blurred, low-light, or mixing English and Hindi text. Manual claim adjudication is slow and vulnerable to billing errors and fraud (upcoding, duplicate line items, totals mismatch, inflated quantities, and date anomalies).

## 2. Target Structured Schema
- **Patient**: `patient_name`, `patient_age`, `policy_number`
- **Provider**: `hospital_name`, `hospital_city`
- **Episode**: `admission_date`, `discharge_date`, `diagnosis_code` (ICD-10), `diagnosis_description`
- **Financials**: `line_items` (`description`, `category`, `quantity`, `unit_price`, `amount`), `subtotal`, `tax_amount`, `total_amount`

## 3. Success Metrics & CI Gates
| Metric | Target | Enforcement |
|---|---|---|
| Field-level Macro F1 (150-doc golden set) | `>= 0.90` | GitHub Actions CI Eval Gate |
| Invalid JSON Output Rate | `< 1.0%` | Pydantic validator + retry-with-repair |
| Fraud Detector PR-AUC (held-out claims) | `>= 0.80` | Champion/Challenger promotion gate |
| Probability Calibration (Brier Score) | Reported | Platt scaling on validation split |
| Inference p95 Latency per Page | `< 3.0 s` | Live trace monitoring |
| Cost per Document vs. Hosted LLM API | `>= 60% reduction` | Cost benchmark table |
| Inter-Annotator Agreement (Cohen's Kappa) | `>= 0.80` | Phase 1 labeling QA |

## 4. Business Cost Matrix (Fraud Thresholding)
- **False Negative (Missed Fraud)**: Default `₹45,000` average payout leakage.
- **False Positive (Unnecessary Audit)**: Default `₹1,200` manual claims-adjuster review cost.
- Threshold `t*` is chosen automatically by minimizing `FN * C_missed + (FP + TP) * C_review`.
