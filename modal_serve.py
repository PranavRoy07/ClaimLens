"""Phase 7: Modal Serverless GPU Inference Deployment for ClaimLens Qwen2.5-VL-3B LoRA via vLLM."""
import modal

app = modal.App("claimlens-vlm-inference")
image = modal.Image.debian_slim(python_version="3.11").pip_install("vllm>=0.6.0", "fastapi[standard]")


@app.cls(gpu="L4", image=image, scaledown_window=120)
class ClaimLensVLM:
    @modal.enter()
    def load_model(self):
        from vllm import LLM
        self.llm = LLM(model="Qwen/Qwen2.5-VL-3B-Instruct", enable_lora=True, max_model_len=4096)

    @modal.fastapi_endpoint(method="POST")
    def extract(self, payload: dict) -> dict:
        from vllm import SamplingParams
        prompt = payload.get("prompt", "")
        outputs = self.llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=1024))
        return {"raw_json": outputs[0].outputs[0].text}
