# Responsible AI & Medical Data Privacy Policy (Phase 7)

## 1. PII Handling & Minimization
- ClaimLens includes a live **PII Redaction Mode** (`?redact_pii=true` and UI toggle) that masks `patient_name` and `policy_number` before exporting review logs or showing demos.
- Synthetic training data contains zero real patient Protected Health Information (PHI).

## 2. Human-in-the-Loop (HITL) Safeguards
- Fraud scores never auto-reject an insurance claim. High-risk claims (`calibrated_probability >= optimal_threshold`) are escalated to a human claims adjuster alongside exact **SHAP feature attributions** and deterministic billing-rule explanations.

## 3. Fairness & Slice Robustness
- Extraction F1 is audited across scan quality slices (`clean`, `skewed`, `blurred`, `low_light`, `mixed_hindi`) to detect performance disparities on regional/Hindi-mixed bills or lower-resolution mobile scans.

## 4. Data Retention
- Uploaded bill images in demo/staging environments are stored ephemerally and purged on container restart; production deployments enforce encrypted-at-rest storage with configurable 30-day retention.
