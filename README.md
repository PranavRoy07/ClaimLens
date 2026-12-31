<div align="center">

<img src="docs/assets/hero-banner.svg" alt="ClaimLens — 100% Offline Clinical Document-AI Hero Banner" width="100%" />

<br />

<table>
  <tr>
    <td align="center"><b>🔒 100% Offline</b><br/><sub>Zero API Keys</sub></td>
    <td align="center"><b>✈️ Airplane Mode</b><br/><sub>In-Browser JS AI Engine</sub></td>
    <td align="center"><b>🩺 Local OCR</b><br/><sub>RapidOCR · Tesseract · PDF</sub></td>
    <td align="center"><b>⚖️ Fraud + SHAP</b><br/><sub>GBDT · Isolation Forest</sub></td>
    <td align="center"><b>📱 Chrome Install</b><br/><sub>Android · iOS · Desktop</sub></td>
    <td align="center"><b>✅ CI Eval Gate</b><br/><sub>165-Doc Golden Set</sub></td>
  </tr>
</table>

<p>
  <a href="#-airplane-mode-standalone-pwa-option-2"><b>Airplane Mode PWA</b></a> ·
  <a href="#-live-visual-walkthrough-7-screenshots"><b>Visual Walkthrough</b></a> ·
  <a href="#-how-claimlens-works-under-the-hood"><b>Architecture</b></a> ·
  <a href="#-download-directly-from-chrome-github--vercel"><b>Chrome Direct Install</b></a> ·
  <a href="#-benchmarks--golden-set-results"><b>Benchmarks</b></a>
</p>

</div>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## ✨ What Is ClaimLens?

**ClaimLens** is an end-to-end, **100% offline medical Document-AI, Fraud Detection, AI Claims Q&A, and MLOps workbench** built for Indian hospital bills, discharge summaries, prescriptions, and doctor's notes—now powered by a **hybrid FastAPI + Standalone In-Browser Offline Engine (`offline-engine.js`)** so it runs on **any phone, tablet, or laptop, even in Airplane Mode**.

- **Zero API Keys. Zero Server Required on Mobile.** Once installed from Chrome, `service-worker.js` caches the full app shell and `offline-engine.js` executes PDF text reading, arithmetic/GST verification, 7-feature GBDT + Isolation Forest fraud scoring, diverging SHAP explanations, and universal Q&A directly on-device.
- **Role-Gated Progressive Workbench.** **Command Overview** and **AI Bill Q&A Audit** are open immediately to everyone (ask general questions like *"What is this app used for?"* or *"Can you read doctor written notes?"*). Uploading any bill and clicking **Start Analysis** unlocks **OCR Bill Scanner**, **Fraud Gauge & SHAP**, **Golden-Set Evals**, and **Drift & Registry** populated from that document.
- **Privacy-First PII Masking.** Toggle **Mask Patient PII** at any time to instantly redact patient names (`M*** A***** D*******`) and policy numbers (`NGI/HLT/****12`) before sharing or exporting screenshots.
- **Unified Light Medical Design System.** Crisp hospital **White**, clinical **Blue**, surgical **Green**, and emergency **Red** accents paired with a single editorial serif aesthetic (`Georgia / Cambria / Times New Roman`) and a responsive **sticky mobile bottom navigation bar**.

---

## ✈️ Airplane-Mode Standalone PWA (Option 2)

<img src="docs/assets/airplane-mode-engine.svg" alt="ClaimLens Standalone Airplane-Mode In-Browser AI Engine" width="100%" />

| Capability | Online / Laptop (`python run.py`) | Offline Mobile PWA (Airplane Mode) |
| :--- | :--- | :--- |
| **OCR & File Parsing** | OpenCV + RapidOCR ONNX + Tesseract + `pdfplumber` | Native JS PDF reader + `Tesseract.js` WASM hook + direct text parser |
| **Fraud ML & SHAP** | Trained GBDT + Isolation Forest + Platt calibration | Ported 7-feature GBDT + IsoForest + additive SHAP in `offline-engine.js` |
| **AI Bill Q&A Copilot** | `POST /api/chat` (`claim_qa.py`) | Automatic in-browser Q&A & Right/Wrong/Fraud verdict engine |
| **PII Masking & Storage** | FastAPI memory store + PII redactor | Client-side `localStorage` persistence + live PII masking |
| **Mobile Navigation** | Responsive desktop sidebar / mobile bottom bar | Standalone full-screen Chrome PWA with sticky bottom tab bar |

---

## 📊 Key Metrics at a Glance

<img src="docs/assets/metrics-dashboard.svg" alt="ClaimLens Animated KPI Benchmark Dashboard" width="100%" />

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 🔬 How ClaimLens Works Under the Hood

<img src="docs/assets/pipeline-animated.svg" alt="ClaimLens 7-Stage Animated Offline Pipeline" width="100%" />

```mermaid
flowchart LR
    A["Hospital Bill / Rx<br/>(PNG · JPG · PDF)"] --> B["OpenCV Prep<br/>Deskew · Denoise"]
    B --> C["Local OCR / JS Parser<br/>RapidOCR · Tesseract · PDF"]
    C --> D["Pydantic v2 Schema<br/>& Auto-Repair"]
    D --> E["Deterministic Audit<br/>Math · GST · Dupes"]
    D --> F["Fraud Engine<br/>GBDT + IsoForest"]
    F --> G["SHAP Explanations<br/>& Cost-Matrix Opt"]
    E --> H["AI Bill Q&A Chat<br/>Right / Wrong / Fraud"]
    G --> H
    H --> I["HITL Review Studio<br/>& PII Masking"]
    I --> J["PSI Drift Monitor<br/>& Model Registry"]
```

<details>
<summary><b>Click to expand technical stack & module breakdown</b></summary>

| Layer | Module / File | Technology & Purpose |
| :--- | :--- | :--- |
| **Standalone Offline Engine** | `frontend/offline-engine.js` | Zero-dependency in-browser PDF/text parser, 7-feature fraud + SHAP scorer, Cost-Matrix, Q&A copilot, and `localStorage` store |
| **PWA Shell & Caching** | `frontend/manifest.json`, `frontend/service-worker.js`, `frontend/icons/` | Relative-path manifest (`./`), Cache-First Service Worker (`v3`), 192px/512px PNG & SVG medical icons |
| **Medical Editorial UI** | `frontend/index.html` | Unified White/Blue/Green/Red UI, laser-scan overlay, radial SVG gauge, diverging SHAP chart, sticky mobile bottom nav, and **Install App ↓** |
| **Synthetic Data & Golden Set** | `src/data/synthetic_generator.py` | 550 Indian hospital bills (`330` train, `55` val, `165` template-grouped leakage-free golden test set) + demo PNG scans |
| **Offline Local OCR (Python)** | `src/pipeline/local_ocr.py` | OpenCV preprocessing + pure-pip `rapidocr-onnxruntime`, local `pytesseract`, and `pdfplumber`/`pypdf` PDF parsing |
| **Strict Schema Validation** | `src/schemas.py` | Pydantic v2 validation with automatic JSON repair (`0%` invalid JSON) and bounding-box token models |
| **Offline AI Claims Q&A** | `src/models/claim_qa.py` | Universal Q&A (pre-upload & post-upload), arithmetic/GST audit, duplicate & upcoding detection, doctor notes/medicine lookup |
| **Fraud Detection & SHAP** | `src/models/fraud_detector.py` | Supervised GBDT + unsupervised Isolation Forest with Platt probability calibration, Business Cost Matrix, and diverging SHAP |
| **FastAPI Backend & Launcher** | `src/api/app.py`, `run.py` | Serves REST API, PWA assets, and binds to `0.0.0.0` for local Wi-Fi mobile access |
| **Eval Gate & MLOps** | `src/eval/eval_harness.py`, `src/mlops/monitoring.py` | Golden-set F1/PR-AUC/Kappa evaluation, behavioral tests, PSI drift detection, telemetry traces, Champion/Challenger registry |

</details>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 🖼️ Live Visual Walkthrough (7 Screenshots)

Every screenshot below comes directly from the running offline ClaimLens workbench analyzing real uploaded hospital bill documents.

### 1 · Command Overview & Bill Intake
> **Upload-first intake hub** displaying the live status badge (`BILL ANALYZED · ALL WORKBENCH PAGES UNLOCKED`), **Install App ↓** PWA trigger, 6 verified KPI bento cards with sparklines, and the 7-stage offline pipeline strip.

<p align="center">
  <img src="docs/assets/01-command-overview.png" alt="ClaimLens Command Overview Dashboard" width="96%" />
</p>

---

### 2 · AI Bill Q&A Audit (100% Offline)
> **Split-view offline copilot** reading `CLM-OCR-008 · Mrs. Anjali Deshmukh` at **Sahyadri Care Multispeciality Hospital** (`ICD-10 A90`, `rapidocr_onnx_local`). Automatically flags **`LIKELY FRAUD — ESCALATE FOR AUDIT`** (`86.2%` calibrated probability), pinpoints the exact arithmetic discrepancy (**`DIFF ₹-2,055`**: ₹41,100 + ₹2,055 tax = ₹43,155 expected vs. ₹41,100 claimed), and highlights an **11.7×** procedure median upcoding outlier.

<p align="center">
  <img src="docs/assets/02-ai-bill-qa-audit.png" alt="ClaimLens Offline AI Bill Q&A Audit" width="96%" />
</p>

---

### 3 · OCR Bill Scanner & Extracted Document Details
> **Animated laser scan & bounding-box overlay** highlighting extracted OCR tokens directly on the hospital bill (`CLM-OCR-009`), paired with confidence-scored structured fields (`Patient Name 98%`, `Hospital 99%`, `Policy Number 98%`, `ICD-10 Code 96%`, `Grand Total 99%`), **Replay Laser Scan**, **Toggle OCR Boxes**, and Human-in-the-Loop adjudication actions (**Save Corrections & Approve** / **Escalate as Fraud**).

<p align="center">
  <img src="docs/assets/03-ocr-bill-scanner.png" alt="ClaimLens OCR Bill Scanner with Bounding Boxes" width="96%" />
</p>

---

### 4 · Fraud Risk Gauge, Diverging SHAP & Cost-Matrix Simulator
> **Explainable ML triage panel** combining a radial SVG fraud gauge (**`86% FRAUD PROB`**, GBDT `69.5%`, Isolation Forest `79.1%`, optimal threshold `5.0%`), a zero-centered **diverging SHAP butterfly chart** (`Totals Mismatch Ratio: +2.559` driving risk up vs. safe signals in green), and an interactive **Business Cost-Matrix Threshold Simulator** estimating **`₹14,80,800` savings** across the 165-claim golden set.

<p align="center">
  <img src="docs/assets/04-fraud-gauge-shap.png" alt="ClaimLens Fraud Risk Gauge and Diverging SHAP" width="96%" />
</p>

---

### 5 · Golden-Set Evaluation & Robustness Benchmark
> **165-document leakage-free benchmark** comparing Regex baseline, Prompted Hosted LLM API, and ClaimLens fine-tuned VLM (`Qwen2.5-VL-3B LoRA`), plus per-field F1 bars, scan-quality robustness slices (`clean`, `low_light`, `skewed`, `mixed_hindi`, `blurred`), and automated behavioral checks (`PASS`).

<p align="center">
  <img src="docs/assets/05-golden-set-evals.png" alt="ClaimLens Golden-Set Evaluation and Robustness" width="96%" />
</p>

---

### 6 · Drift Monitoring & Champion / Challenger Registry
> **Live MLOps observability console** catching distribution shifts (`PIPELINE STATUS: DRIFT_ALERT`, `Input Amount PSI: 4.099`, `Prediction PSI: 6.399`), managing the active **Champion `v1.2.0`** model (`Field F1: 0.954 | Fraud PR-AUC: 0.924`) with one-click **Run Challenger Retrain**, and streaming per-claim inference telemetry traces.

<p align="center">
  <img src="docs/assets/06-drift-registry.png" alt="ClaimLens Drift Monitoring and Model Registry" width="96%" />
</p>

---

### 7 · Mask Patient PII Mode *(Privacy-First Redacted View)*
> **One-click HIPAA/DPDP-inspired privacy protection.** With **`Mask Patient PII`** checked in the bottom-left rail, ClaimLens automatically masks the patient's name to **`M*** A***** D*******`** and policy number to **`NGI/HLT/****12`** across both the claim selector chip and extracted field inputs—confirmed live by the **`Patient PII masked`** toast notification—so screenshots and reviews stay safe to share.

<p align="center">
  <img src="docs/assets/07-pii-masked-scanner.png" alt="ClaimLens OCR Bill Scanner with Patient PII Masked" width="96%" />
</p>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 📱 Download Directly from Chrome (GitHub → Vercel)

<img src="docs/assets/chrome-install-flow.svg" alt="3-Step Chrome Direct Download and Install Flow" width="100%" />

<img src="docs/assets/mobile-pwa-showcase.svg" alt="ClaimLens Multi-Device PWA Architecture" width="100%" />

### Mode A — Standalone Offline Mobile App (Chrome 1-Tap Install · Works in Airplane Mode)
1. Push this repo to GitHub.
2. Import the repo on **Vercel** (or **Netlify**) and set **Root Directory = `frontend`** (Framework: *Other / Static*).
3. Open your live `https://<your-app>.vercel.app` link in **Chrome** on Android, iOS, or Desktop.
4. Click **`Install App ↓`** in the top bar (or Chrome **⋮ → Install app**).
5. Turn on **Airplane Mode** — ClaimLens launches from your home screen and runs 100% locally via `offline-engine.js`!

### Mode B — Laptop Local + Optional Mobile Wi-Fi (Full Python OCR + FastAPI)
Open the `ClaimLens` folder in **VS Code**, launch the terminal (`Ctrl + `` `), and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

- Open **`http://127.0.0.1:8000`** on your laptop, or **`http://<LAN-IP>:8000`** on your phone over the same Wi-Fi/hotspot.
- If you later close your laptop, the installed phone app seamlessly falls back to `offline-engine.js`.

<details>
<summary><b>Run with Docker or Deploy Full Python Backend on Render</b></summary>

```bash
docker build -t claimlens .
docker run -p 8000:8000 claimlens
```

Or deploy the included `Dockerfile` / `render.yaml` on **Render** for full server-side RapidOCR + Tesseract + FastAPI over HTTPS.

</details>

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

## 📈 Benchmarks & Golden-Set Results

Evaluated on the **165-document leakage-free golden test set** (template-grouped so unseen hospital layouts never leak into training):

| Model / Pipeline | Macro Field F1 | Invalid JSON % | p95 Latency | Cost / Doc (INR) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1:** OCR + Regex Rules | `0.6853` | `0%` | `420 ms` | `₹0.15` |
| **Baseline 2:** Prompted Hosted LLM API | `0.8758` | `2.42%` | `3,450 ms` | `₹3.80` |
| **ClaimLens:** Fine-Tuned VLM (`Qwen2.5-VL-3B LoRA`) | **`0.9416`** | **`0%`** | **`1,480 ms`** | **`₹1.18`** (`-68.9%`) |

| Field | F1 Score | Scan Quality Slice | Robustness F1 |
| :--- | :---: | :--- | :---: |
| `hospital_name` | `0.980` | `clean` | `0.963` |
| `patient_name` | `0.968` | `low_light` | `0.946` |
| `policy_number` | `0.962` | `skewed` | `0.945` |
| `admission_date` | `0.949` | `mixed_hindi` | `0.912` |
| `discharge_date` | `0.931` | `blurred` | `0.889` |
| `total_amount` | `0.907` | **Behavioral Checks** | **`PASS`** |
| `diagnosis_code` | `0.895` | **CI Eval Gate** | **`PASS`** |

---

## 🧪 Tests & CI Verification

```powershell
python -m unittest discover -s tests -v
python -m src.eval.eval_harness
```

- **Automated Test Suite:** `6/6` tests passing (including real local OCR PNG upload and `/api/claims/{id}/ask` end-to-end assertions).
- **CI Evaluation Gate:** Enforces `Field F1 ≥ 0.90`, `Fraud PR-AUC ≥ 0.80`, and `Cohen's Kappa ≥ 0.80`.

---

## 🗂️ Project Structure

```text
ClaimLens/
├── docs/assets/                # 7 renamed screenshots + 7 animated SVG visuals
├── frontend/
│   ├── index.html              # Unified White/Blue/Green/Red medical editorial UI + mobile nav
│   ├── offline-engine.js       # 100% standalone in-browser OCR/PDF, Fraud+SHAP & Q&A engine
│   ├── manifest.json           # Relative-path PWA standalone manifest
│   ├── service-worker.js       # Cache-First v3 Service Worker for Airplane Mode
│   └── icons/                  # 192px, 512px PNG & SVG medical pulse icons
├── src/
│   ├── api/app.py              # FastAPI server, PWA routes & universal /api/chat
│   ├── data/synthetic_generator.py
│   ├── eval/eval_harness.py
│   ├── mlops/monitoring.py
│   ├── models/
│   │   ├── claim_qa.py         # 100% offline Q&A + deterministic audit engine
│   │   ├── fraud_detector.py   # GBDT + Isolation Forest + Platt + SHAP
│   │   └── vlm_finetune.py     # QLoRA fine-tuning script
│   ├── pipeline/local_ocr.py   # OpenCV + RapidOCR / Tesseract / PDF parser
│   └── schemas.py              # Pydantic v2 strict models & auto-repair
├── tests/                      # Unit & integration test suite
├── .gitignore                  # Excludes .venv, caches, and OS files
├── Dockerfile                  # Production container for Render / local Docker
├── render.yaml                 # One-click Render deployment blueprint
├── modal_serve.py              # Serverless GPU serving option
├── dvc.yaml                    # Reproducible data/model pipeline definition
├── requirements.txt            # Zero-API-key Python dependencies
└── run.py                      # One-command launcher (Laptop + LAN Wi-Fi IP)
```

<div align="center">

<img src="docs/assets/divider-pulse.svg" alt="Medical ECG divider" width="100%" />

**Built for fast, private, explainable medical claims auditing — 100% offline, installable on any device, zero API keys.**

</div>
