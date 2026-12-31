# Model Card: `claimlens-qwen2.5-vl-3b-lora`

## Model Details
- **Base Model**: `Qwen/Qwen2.5-VL-3B-Instruct`
- **Adaptation**: 4-bit QLoRA (`r=16`, `alpha=32`, `dropout=0.05`, target modules: `q_proj, k_proj, v_proj, o_proj`)
- **Task**: Structured JSON extraction from scanned Indian medical insurance claims (mixed English/Hindi).
- **Serving**: vLLM / Modal serverless GPU + FastAPI orchestrator with Pydantic schema repair.

## Training & Evaluation Data
- **Dataset**: 550 synthetic Indian hospital bills generated across 10 distinct hospital layout templates with OpenCV scan degradations (`clean`, `skewed`, `blurred`, `low_light`, `mixed_hindi`).
- **Leakage Prevention**: Train, validation, and 150-document golden test sets are strictly partitioned by `template_id` so the model is evaluated on unseen hospital layouts.

## Intended Use & Limitations
- **Intended Use**: Decision-support extraction and fraud-risk triage for human claims reviewers.
- **Out-of-Scope**: Automated claim denial without human review.
- **Known Limitations**: Severely blurred or handwritten prescriptions lower extraction recall and are routed to the Human-in-the-Loop (HITL) review queue.
