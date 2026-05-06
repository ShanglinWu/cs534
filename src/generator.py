from __future__ import annotations
import re
import time
from dataclasses import dataclass
from pathlib import Path


MODEL_PATH = "/home/ubuntu/cs534_dynamic_rag/artifacts/models/llama2-7b-chat-hf"
ACTIONS = [0, 1, 3, 5, 7, 10]  # 0 = NoRet


@dataclass
class InferenceRequest:
    example_idx: int
    k: int
    prompt: str


@dataclass
class InferenceResult:
    example_idx: int
    k: int
    prediction: str
    prompt_tokens: int
    gen_seconds: float


def clean_response(text: str) -> str:
    text = text.strip()
    for sep in ["</s>", "\n", "[/INST]"]:
        if sep in text:
            text = text.split(sep)[0]
    return text.strip(" \"'")


def run_vllm_batch(
    requests: list[InferenceRequest],
    model_path: str = MODEL_PATH,
    tensor_parallel_size: int = 4,
    max_new_tokens: int = 24,
) -> list[InferenceResult]:
    """Run all inference requests in a single vLLM batch."""
    from vllm import LLM, SamplingParams

    print(f"Loading vLLM model with tensor_parallel_size={tensor_parallel_size}...", flush=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        dtype="float16",
        max_model_len=2560,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        stop=["</s>", "\n"],
    )

    prompts = [r.prompt for r in requests]
    print(f"Running vLLM batch inference on {len(prompts)} prompts...", flush=True)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.perf_counter() - t0
    per_prompt = elapsed / max(len(prompts), 1)
    print(f"vLLM finished in {elapsed:.1f}s ({per_prompt:.3f}s/prompt)", flush=True)

    results = []
    for req, out in zip(requests, outputs):
        text = out.outputs[0].text if out.outputs else ""
        pred = clean_response(text)
        prompt_toks = len(out.prompt_token_ids) if hasattr(out, "prompt_token_ids") else 0
        results.append(InferenceResult(
            example_idx=req.example_idx,
            k=req.k,
            prediction=pred,
            prompt_tokens=prompt_toks,
            gen_seconds=per_prompt,
        ))
    return results


def run_transformers_multiproc(
    requests: list[InferenceRequest],
    model_path: str = MODEL_PATH,
    max_new_tokens: int = 24,
    batch_size: int = 8,
) -> list[InferenceResult]:
    """Fallback: 4 GPU workers each running a 4-bit model."""
    import multiprocessing as mp
    import torch

    n_gpus = torch.cuda.device_count()
    gpu_ids = list(range(n_gpus))
    worker_requests: list[list[dict]] = [[] for _ in gpu_ids]
    for i, req in enumerate(requests):
        worker_idx = i % n_gpus
        worker_requests[worker_idx].append({
            "example_idx": req.example_idx,
            "k": req.k,
            "prompt": req.prompt,
        })

    payloads = [
        {
            "gpu_id": gpu_id,
            "model_path": model_path,
            "reqs": reqs,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
        }
        for gpu_id, reqs in zip(gpu_ids, worker_requests)
        if reqs
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(payloads)) as pool:
        worker_results = pool.map(_worker_fn, payloads)

    flat: list[InferenceResult] = []
    for batch in worker_results:
        flat.extend(batch)
    return flat


def _worker_fn(payload: dict) -> list[InferenceResult]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    gpu_id = payload["gpu_id"]
    torch.cuda.set_device(gpu_id)
    model_path = payload["model_path"]
    reqs = payload["reqs"]
    max_new_tokens = payload["max_new_tokens"]
    batch_size = payload["batch_size"]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map={"": gpu_id},
    )
    model.eval()

    results = []
    for start in range(0, len(reqs), batch_size):
        batch = reqs[start: start + batch_size]
        prompts = [r["prompt"] for r in batch]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=2400,
            padding=True,
        )
        prompt_lens = enc["attention_mask"].sum(dim=1).tolist()
        enc = {k: v.to(f"cuda:{gpu_id}") for k, v in enc.items()}
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - t0
        per_item = elapsed / len(batch)
        width = enc["input_ids"].shape[1]
        for req, row, ptoks in zip(batch, out, prompt_lens):
            new_toks = row[width:]
            text = tokenizer.decode(new_toks, skip_special_tokens=True)
            pred = clean_response(text)
            results.append(InferenceResult(
                example_idx=req["example_idx"],
                k=req["k"],
                prediction=pred,
                prompt_tokens=int(ptoks),
                gen_seconds=per_item,
            ))
    return results
