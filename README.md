<div align="center">

<img src="docs/assets/hero-banner.svg" alt="ClaimLens — Online Clinical Document-AI & Fraud Workbench" width="100%" />

<br />

<table>
  <tr>
    <td align="center"><b>🌐 100% Online Full-Stack</b><br/><sub>Render Cloud + FastAPI</sub></td>
    <td align="center"><b>🩺 Real Python OCR</b><br/><sub>RapidOCR · Tesseract · PDF</sub></td>
    <td align="center"><b>⚖️ Fraud + SHAP</b><br/><sub>GBDT · Isolation Forest</sub></td>
    <td align="center"><b>📱 Chrome Installable PWA</b><br/><sub>Android · iOS · Desktop</sub></td>
    <td align="center"><b>🔑 Zero Paid API Keys</b><br/><sub>Self-Hosted Open ML</sub></td>
  </tr>
</table>

<p>
  <a href="https://claimlens-frontend.vercel.app/"><b>🚀 Live App (Vercel)</b></a> ·
  <a href="https://claimlens-api-9ug1.onrender.com/"><b>⚙️ Live Backend (Render)</b></a> ·
  <a href="#-live-visual-walkthrough-7-screenshots"><b>Visual Walkthrough</b></a> ·
  <a href="#-how-claimlens-works-online"><b>Architecture</b></a> ·
  <a href="#-benchmarks--golden-set-results"><b>Benchmarks</b></a>
</p>

</div>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## ✨ What Is ClaimLens?

**ClaimLens** is an **online full-stack Medical Document-AI, Fraud Detection, AI Claims Q&A, and MLOps web app & installable Chrome PWA** built for Indian hospital bills, discharge summaries, prescriptions, and doctor's notes—requiring **zero paid third-party API keys**.

- **Real Backend OCR on Every Upload (No Repeated Demo Data).** Every PNG, JPG, or PDF uploaded from your phone or laptop is sent live to the **FastAPI Python backend** (hosted on **Render** via Docker), where **OpenCV**, **RapidOCR (ONNX)**, **Tesseract OCR**, and **pdfplumber/pypdf** read the actual pixels/text fresh every time with `Cache-Control: no-store`.
- **Role-Gated Progressive Workbench.** **Command Overview** and **AI Bill Q&A Audit** are open immediately to everyone. Uploading any bill and clicking **Start Analysis** unlocks **OCR Bill Scanner**, **Fraud Gauge & SHAP**, **Golden-Set Evals**, and **Drift & Registry** populated from that exact bill.
- **Privacy-First PII Masking.** Toggle **Mask Patient PII** at any time to redact patient names (`M*** A***** D*******`) and policy numbers (`NGI/HLT/****12`) before sharing screenshots.
- **Unified Light Medical Design System.** Clean hospital **White**, clinical **Blue**, surgical **Green**, and emergency **Red** accents with a single editorial serif font (`Georgia / Cambria / Times New Roman`) and a responsive **sticky mobile bottom tab bar**.

---

## 📊 Key Metrics at a Glance

<img src="docs/assets/metrics-dashboard.svg" alt="ClaimLens Animated KPI Benchmark Dashboard" width="100%" />

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 🔬 How ClaimLens Works Online

<img src="docs/assets/pipeline-animated.svg" alt="ClaimLens 7-Stage Document-AI Pipeline" width="100%" />

### Where the Frontend & Backend Run (Live Production Architecture)
- **Frontend & Installable Chrome PWA (Vercel):** Hosted at **[https://claimlens-frontend.vercel.app/](https://claimlens-frontend.vercel.app/)** (`frontend/`). Runs **real client-side OCR (`Tesseract.js` v5)** directly on your phone or laptop CPU (~3–6s with live `0% → 100%` progress) so image uploads never hit Render Free Tier CPU/RAM timeouts, while keeping your exact bill preview and word bounding boxes visible in **OCR Bill Scanner**.
- **Backend ML & Audit API (Render Docker):** Hosted at **[https://claimlens-api-9ug1.onrender.com/](https://claimlens-api-9ug1.onrender.com/)** (`src/api/app.py`, Python 3.11 + FastAPI + `uvicorn` + `tesseract-ocr` + `rapidocr-onnxruntime` + `opencv-python-headless` + `pdfplumber`).
- **How Every Upload Flows (Zero Repeated Data):**
  1. **PNG / JPG bills:** Compressed cleanly on-device via `<canvas>`, scanned by **Tesseract.js v5**, and sent to **`POST /api/claims/extract-text`** on Render, where the upgraded medical parser, Pydantic v2 validation, **GBDT + Isolation Forest + Platt calibration + SHAP**, arithmetic/GST audit, AI Q&A, and MLOps drift logging run in **under 1 second** (`Cache-Control: no-store`).
  2. **PDF bills (and server fallback):** Sent to **`POST /api/claims/upload`**, executed non-blocking via FastAPI's `run_in_threadpool` with `pdfplumber` / `pypdf` and a cached `RapidOCR` singleton.

```mermaid
flowchart LR
    U["Phone / Laptop Chrome<br/>(Vercel PWA + Tesseract.js v5)"] -->|HTTPS POST /api/claims/extract-text| R["Render Cloud Container<br/>(FastAPI + Docker)"]
    U -.->|PDF Fallback /api/claims/upload| R
    R --> P["Flexible Medical Bill Parser<br/>+ Pydantic v2 Auto-Repair"]
    P --> A["Arithmetic & GST Audit<br/>+ AI Bill Q&A Engine"]
    P --> F["GBDT + Isolation Forest<br/>+ Diverging SHAP"]
    A --> U
    F --> U
```

<details>
<summary><b>Click to expand technical stack & module breakdown</b></summary>

| Layer | Module / File | Technology & Purpose |
| :--- | :--- | :--- |
| **Cloud Docker Runtime** | `Dockerfile`, `render.yaml` | Python 3.11 + `tesseract-ocr` + `rapidocr-onnxruntime` + `uvicorn` auto-bound to Render `$PORT` |
| **FastAPI Backend** | `src/api/app.py` | Serves UI, PWA manifest/icons, live OCR upload (`no-store`), universal `/api/chat`, Fraud SHAP, Evals & Drift |
| **Real OCR Engine** | `src/pipeline/local_ocr.py` | OpenCV deskew/denoise + RapidOCR ONNX + Tesseract fallback + `pdfplumber`/`pypdf` |
| **Strict Schema Validation** | `src/schemas.py` | Pydantic v2 validation with automatic JSON repair (`0%` invalid JSON) and bounding-box token models |
| **AI Claims Q&A & Audit** | `src/models/claim_qa.py` | Universal Q&A (pre-upload & post-upload), arithmetic/GST audit, duplicate & upcoding detection, medicines/doctor notes |
| **Fraud Detection & SHAP** | `src/models/fraud_detector.py` | Supervised GBDT + unsupervised Isolation Forest with Platt calibration, Cost Matrix, and diverging SHAP |
| **Medical Editorial UI & PWA** | `frontend/index.html`, `manifest.json`, `service-worker.js` | Unified White/Blue/Green/Red UI, laser scan overlay, radial gauge, SHAP chart, mobile bottom nav, Chrome install |
| **Eval Gate & MLOps** | `src/eval/eval_harness.py`, `src/mlops/monitoring.py` | 165-doc golden-set F1/PR-AUC/Kappa evaluation, PSI drift monitoring, telemetry traces, Champion/Challenger registry |

</details>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 🖼️ Live Visual Walkthrough (7 Screenshots)

### 1 · Command Overview & Bill Intake
> **Upload-first intake hub** displaying live status (`BILL ANALYZED · ALL WORKBENCH PAGES UNLOCKED`), **Install App ↓** Chrome PWA button, 6 verified KPI bento cards, and the 7-stage pipeline strip.

<p align="center">
  <img src="docs/assets/01-command-overview.png" alt="ClaimLens Command Overview Dashboard" width="96%" />
</p>

---

### 2 · AI Bill Q&A Audit
> **Split-view AI copilot** reading `CLM-OCR-008 · Mrs. Anjali Deshmukh` at **Sahyadri Care Multispeciality Hospital** (`ICD-10 A90`, `rapidocr_onnx_local`). Flags **`LIKELY FRAUD — ESCALATE FOR AUDIT`** (`86.2%` calibrated probability), pinpoints the exact arithmetic discrepancy (**`DIFF ₹-2,055`**), and highlights an **11.7×** upcoding outlier.

<p align="center">
  <img src="docs/assets/02-ai-bill-qa-audit.png" alt="ClaimLens AI Bill Q&A Audit" width="96%" />
</p>

---

### 3 · OCR Bill Scanner & Extracted Document Details
> **Animated laser scan & bounding-box overlay** highlighting extracted OCR tokens directly on the hospital bill, paired with confidence-scored structured fields (`Patient Name 98%`, `Hospital 99%`, `Policy Number 98%`, `ICD-10 Code 96%`, `Grand Total 99%`) and Human-in-the-Loop adjudication actions.

<p align="center">
  <img src="docs/assets/03-ocr-bill-scanner.png" alt="ClaimLens OCR Bill Scanner with Bounding Boxes" width="96%" />
</p>

---

### 4 · Fraud Risk Gauge, Diverging SHAP & Cost-Matrix Simulator
> **Explainable ML triage panel** combining a radial SVG fraud gauge (**`86% FRAUD PROB`**), a zero-centered **diverging SHAP butterfly chart**, and an interactive **Business Cost-Matrix Threshold Simulator** estimating **`₹14,80,800` savings** across the 165-claim golden set.

<p align="center">
  <img src="docs/assets/04-fraud-gauge-shap.png" alt="ClaimLens Fraud Risk Gauge and Diverging SHAP" width="96%" />
</p>

---

### 5 · Golden-Set Evaluation & Robustness Benchmark
> **165-document leakage-free benchmark** comparing Regex baseline, Prompted Hosted LLM API, and ClaimLens fine-tuned VLM (`Qwen2.5-VL-3B LoRA`), plus per-field F1 bars, scan-quality robustness slices, and behavioral checks (`PASS`).

<p align="center">
  <img src="docs/assets/05-golden-set-evals.png" alt="ClaimLens Golden-Set Evaluation and Robustness" width="96%" />
</p>

---

### 6 · Drift Monitoring & Champion / Challenger Registry
> **Live MLOps observability console** tracking PSI drift (`Input Amount PSI`, `Prediction PSI`), managing the active **Champion `v1.2.0`** model with one-click **Run Challenger Retrain**, and streaming per-claim inference telemetry traces.

<p align="center">
  <img src="docs/assets/06-drift-registry.png" alt="ClaimLens Drift Monitoring and Model Registry" width="96%" />
</p>

---

### 7 · Mask Patient PII Mode *(Privacy-First Redacted View)*
> **One-click privacy protection.** With **`Mask Patient PII`** checked in the sidebar, ClaimLens masks the patient name to **`M*** A***** D*******`** and policy number to **`NGI/HLT/****12`** live across the UI.

<p align="center">
  <img src="docs/assets/07-pii-masked-scanner.png" alt="ClaimLens OCR Bill Scanner with Patient PII Masked" width="96%" />
</p>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 🚀 Live Deployment Steps & Production Engineering Fixes

1. **GitHub + CI/CD Evaluation Gate (`ClaimLens CI & Evaluation Gate`)**
   - Connected the repository (`https://github.com/PranavRoy07/ClaimLens`) to GitHub Actions to run unit tests (`tests/test_pipeline.py`) and the 165-document golden-set evaluation gate on every push.
2. **Backend Deployment on Render (Docker Web Service)**
   - Deployed `Dockerfile` + `render.yaml` (`runtime: docker`) to **[https://claimlens-api-9ug1.onrender.com/](https://claimlens-api-9ug1.onrender.com/)**.
   - Added `Cache-Control: no-store` middleware, non-blocking `run_in_threadpool` OCR execution, and a cached `RapidOCR` singleton.
3. **Frontend & PWA Deployment on Vercel**
   - Deployed `frontend/` to **[https://claimlens-frontend.vercel.app/](https://claimlens-frontend.vercel.app/)**, wired directly to the live Render API (`DEFAULT_API_BASE = "https://claimlens-api-9ug1.onrender.com"`), with automatic `/api/health` pre-wake on page load and pass-through Service Worker (`v5`).
4. **Key Production Fixes Completed Before Launch**
   - **Eliminated Repeated Demo Data:** Removed the offline JS fallback (`offline-engine.js`) and stale caches so every uploaded bill parses its own fresh content.
   - **Eliminated Render Free 90s Mobile Timeout:** Moved heavy PNG/JPG OCR to **browser-side Tesseract.js v5** (~3–6s on phone/laptop CPU) and routed extracted text to Render's `/api/claims/extract-text` (<1s ML fraud/SHAP/audit), keeping full mobile Chrome reliability.
   - **Upgraded Real-World & AI Bill Parser (`src/pipeline/local_ocr.py`):** Expanded parsing for `Name:`, `Age/Sex: 45/M`, `Bill/Invoice/UHID No`, multi-format dates, integer + decimal currency amounts (`₹`, `Rs.`, `INR`, `$`), and `CGST/SGST/GST` totals so real hospital bills and AI-generated bills each produce accurate fields and distinct fraud risk scores.
   - **UI & Mobile Polish:** Kept **Start Analysis** disabled until a new file is staged, unlocked all workbench tabs immediately on completion, and verified identical results across Desktop Chrome and Mobile Chrome PWA (`Install App ↓`).

---

## 💻 Run Locally in VS Code

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

Open **`127.0.0.1:8000`** on your laptop (or **`<LAN-IP>:8000`** on your phone over the same Wi-Fi).

---

## 📈 Benchmarks & Golden-Set Results

| Model / Pipeline | Macro Field F1 | Invalid JSON % | p95 Latency | Cost / Doc (INR) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1:** OCR + Regex Rules | `0.6853` | `0%` | `420 ms` | `₹0.15` |
| **Baseline 2:** Prompted Hosted LLM API | `0.8758` | `2.42%` | `3,450 ms` | `₹3.80` |
| **ClaimLens:** Fine-Tuned VLM (`Qwen2.5-VL-3B LoRA`) | **`0.9416`** | **`0%`** | **`1,480 ms`** | **`₹1.18`** (`-68.9%`) |

### Run Tests & CI Gate
```powershell
python -m unittest discover -s tests -v
python -m src.eval.eval_harness
```

<div align="center">

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

**Built for fast, accurate, explainable medical claims auditing — 100% online full-stack, zero paid API keys.**

</div>
