"""Phase 5: Automated Test Suite for ClaimLens (including 100% Offline Local OCR & AI Claims Q&A)."""
from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app
from src.eval.eval_harness import run_eval_pipeline
from src.schemas import validate_and_repair_claim


class TestClaimLensPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["offline_mode"])
        self.assertGreaterEqual(data["claims_loaded"], 6)

    def test_pydantic_json_repair(self) -> None:
        raw = {
            "claim_id": "CLM-TEST-1",
            "patient_name": "Aarav Deshmukh",
            "patient_age": "42 yrs",
            "policy_number": "CLM-IND-123456",
            "hospital_name": "Apollo Hospitals Pune",
            "admission_date": "2026-11-01",
            "discharge_date": "2026-11-04",
            "diagnosis_code": "j18.9",
            "diagnosis_description": "Pneumonia",
            "line_items": [{"description": "Room", "category": "Accommodation", "quantity": 3, "unit_price": 4000, "amount": 12000}],
            "subtotal": "₹12,000.00",
            "tax_amount": 600.0,
            "total_amount": "Rs. 12,600.00",
        }
        claim, repairs = validate_and_repair_claim(raw)
        self.assertEqual(claim.total_amount, 12600.0)
        self.assertEqual(claim.patient_age, 42)
        self.assertEqual(claim.diagnosis_code, "J18.9")
        self.assertGreaterEqual(repairs, 3)

    def test_offline_local_ocr_upload_and_qa_chat(self) -> None:
        # Upload a real rendered hospital bill PNG and verify local Tesseract OCR reads it!
        demo_img = next(Path("data/demo_images").glob("CLM-*.png"))
        with demo_img.open("rb") as f:
            resp = self.client.post("/api/claims/upload", files={"file": (demo_img.name, f, "image/png")})
        self.assertEqual(resp.status_code, 200, resp.text)
        payload = resp.json()
        self.assertIn(payload["ocr_engine"], ("tesseract_local", "rapidocr_onnx_local"))
        claim_id = payload["record"]["claim_id"]
        self.assertTrue(len(payload["record"]["raw_ocr_text"]) > 40)

        # Ask the offline AI Claims Q&A Chat if the bill is right, wrong, or fraud
        qa = self.client.post(f"/api/claims/{claim_id}/ask", json={"question": "Is this bill right, wrong, or fraud?"})
        self.assertEqual(qa.status_code, 200)
        qa_data = qa.json()
        self.assertIn("Verdict:", qa_data["answer"])
        self.assertIn(qa_data["verdict"], ("RIGHT_VERIFIED", "WRONG_BILLING_ERROR", "LIKELY_FRAUD"))

        # Ask math verification
        qa_math = self.client.post(f"/api/claims/{claim_id}/ask", json={"question": "Verify the math and totals"})
        self.assertEqual(qa_math.status_code, 200)
        self.assertIn("Expected Grand Total", qa_math.json()["answer"])

    def test_extract_and_hitl_review_flow(self) -> None:
        resp = self.client.post("/api/claims/extract-text", json={
            "raw_text": "Fortis Hospital\nPatient Name: Meera Iyer (39 Y)\nPolicy No: CLM-IND-555111\nAdmission Date: 2026-12-01\nDischarge Date: 2026-12-03\nICD-10 Code: A90\nGrand Total: INR 24,500",
            "scan_quality": "clean",
        })
        self.assertEqual(resp.status_code, 200)
        claim_id = resp.json()["claim_id"]

        rev = self.client.patch(f"/api/claims/{claim_id}/review", json={
            "status": "APPROVED",
            "patient_name": "Meera R. Iyer",
            "reviewer_notes": "Verified against original discharge summary",
        })
        self.assertEqual(rev.status_code, 200)
        self.assertTrue(rev.json()["sent_to_label_studio"])

    def test_cost_matrix_and_monitoring(self) -> None:
        cm = self.client.post("/api/fraud/cost-matrix", json={"missed_fraud_cost": 50000, "manual_review_cost": 1000})
        self.assertEqual(cm.status_code, 200)
        self.assertIn("optimal_threshold", cm.json())

        drift = self.client.get("/api/monitoring/drift")
        self.assertEqual(drift.status_code, 200)
        self.assertIn("input_amount_psi", drift.json())

    def test_ci_eval_gate_passes(self) -> None:
        report = run_eval_pipeline(Path("data"))
        self.assertTrue(report["ci_gate_passed"])
        self.assertGreaterEqual(report["extraction_benchmark"]["models"]["claimlens_vlm_lora"]["macro_f1"], 0.90)
        self.assertGreaterEqual(report["fraud_benchmark"]["gbdt_pr_auc"], 0.80)


if __name__ == "__main__":
    unittest.main()
