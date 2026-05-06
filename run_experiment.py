#!/usr/bin/env python3
"""
Dynamic Retrieval Policy for RAG — v4.
Key design:
  - Run inference on a large pool, keep only "solvable" examples
    (LLM gets EM=1 for at least one k) as training data.
  - Oracle is EM-based on clean training signal.
  - Test set is unfiltered (realistic distribution).
  - 411 features: 27 BM25/surface + 384-dim sentence embedding.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_hotpotqa, load_2wikimultihop, train_test_split
from src.metrics import compute_em
from src.retriever import get_top_k_docs, batch_extract_all_features
from src.prompts import build_prompt
from src.generator import InferenceRequest, run_vllm_batch, MODEL_PATH, ACTIONS
from src.classifiers import (
    features_to_matrix, train_and_eval_all,
    retrain_best, predict_actions,
)

# ── Configuration ────────────────────────────────────────────────────────────
HP_POOL_N  = 2000   # large pool to find solvable HP examples
W2_POOL_N  = 1000   # 2Wiki only has 1000 total
TRAIN_N    = 400    # target solvable train examples per dataset
TEST_N     = 150    # unfiltered test examples
SEED       = 42
MAX_NEW_TOKENS = 20
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

PAPER_BASELINES = {
    "hotpotqa": {
        "LLaMA2-7B Vanilla RAG":  0.166,
        "LLaMA2-7B+Reranker":     0.189,
        "LLaMA2-7B+SFT":          0.271,
        "Self-RAG (LLaMA2-7B)":   0.232,
        "Smart-RAG (LLaMA2-7B)":  0.234,
        "DynamicRAG (LLaMA2-7B)": 0.294,
    },
    "2wikimultihop": {
        "LLaMA2-7B Vanilla RAG":  0.179,
        "LLaMA2-7B+Reranker":     0.183,
        "LLaMA2-7B+SFT":          0.189,
        "Self-RAG (LLaMA2-7B)":   0.227,
        "Smart-RAG (LLaMA2-7B)":  0.220,
        "DynamicRAG (LLaMA2-7B)": 0.231,
    },
}


# ── Oracle ───────────────────────────────────────────────────────────────────

def oracle_label_em(grouped: dict, answers: list[str]) -> tuple[int, float]:
    """
    Pick the k with the highest EM. Tiebreak: smallest k (cheapest).
    Only called on solvable examples (max EM > 0), so k=0 dominance is gone.
    """
    scored = {k: compute_em(r.prediction, answers) for k, r in grouped.items()}
    best_em = max(scored.values())
    for k in ACTIONS:
        if k in scored and scored[k] >= best_em - 1e-9:
            return k, best_em
    return ACTIONS[-1], best_em


# ── Helpers ──────────────────────────────────────────────────────────────────

def build_requests(examples, base_idx: int) -> list[InferenceRequest]:
    reqs = []
    for i, ex in enumerate(examples):
        for k in ACTIONS:
            docs = None if k == 0 else get_top_k_docs(ex.question, ex.docs, k)
            reqs.append(InferenceRequest(base_idx + i, k, build_prompt(ex.question, docs)))
    return reqs


def group_results(all_res, n: int, offset: int) -> list[dict]:
    grouped = [{} for _ in range(n)]
    for r in all_res:
        li = r.example_idx - offset
        if 0 <= li < n:
            grouped[li][r.k] = r
    return grouped


def max_em_over_k(g: dict, answers: list[str]) -> float:
    if not g:
        return 0.0
    return max(compute_em(r.prediction, answers) for r in g.values())


def evaluate_actions(examples, grouped_list, pred_ks) -> dict:
    em_list, k_list, tok_list = [], [], []
    for ex, g, pk in zip(examples, grouped_list, pred_ks):
        r = g.get(pk)
        em_list.append(compute_em(r.prediction, ex.answers) if r else 0.0)
        k_list.append(float(pk))
        tok_list.append(r.prompt_tokens if r else 0)
    return {"em": float(np.mean(em_list)), "avg_k": float(np.mean(k_list)),
            "avg_prompt_tokens": float(np.mean(tok_list))}


def evaluate_fixed_k(examples, grouped_list, k_val) -> dict:
    return evaluate_actions(examples, grouped_list, [k_val] * len(examples))


def process_split(examples, g_list, answers_list, name, solvable_only=False):
    """Compute oracle labels and features. If solvable_only, filter first."""
    if solvable_only:
        keep = [i for i, (g, ex) in enumerate(zip(g_list, examples))
                if max_em_over_k(g, ex.answers) > 0]
        examples  = [examples[i]  for i in keep]
        g_list    = [g_list[i]    for i in keep]
        print(f"  {name}: {len(keep)} solvable out of {len(keep) + (len(g_list) - len(keep))} "
              f"({len(keep)/(len(keep) + (len(g_list)-len(keep)) + 1e-9):.1%})")

    oracle_ks = []
    for g, ex in zip(g_list, examples):
        ok, _ = oracle_label_em(g, ex.answers)
        oracle_ks.append(ok)

    feat_list = batch_extract_all_features(
        [ex.question for ex in examples], [ex.docs for ex in examples])
    em_dict_list = [{k: compute_em(g[k].prediction, ex.answers)
                     for k in ACTIONS if k in g}
                    for g, ex in zip(g_list, examples)]

    dist = {k: oracle_ks.count(k) for k in ACTIONS}
    pct_zero = oracle_ks.count(0) / max(len(oracle_ks), 1)
    print(f"  {name}: oracle dist={dist}  pct_k0={pct_zero:.1%}  n={len(examples)}")
    return examples, g_list, oracle_ks, feat_list, em_dict_list


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    t0 = time.perf_counter()
    print("=" * 65)
    print("Dynamic Retrieval Policy v4 — solvable-filtered training")
    print(f"pool: HP={HP_POOL_N}, 2Wiki={W2_POOL_N}  target_train={TRAIN_N}  test={TEST_N}")
    print("=" * 65, flush=True)

    rng = random.Random(SEED)

    # ── 1. Load large pools ───────────────────────────────────────
    print("\n[1] Loading datasets …", flush=True)
    hp_pool = load_hotpotqa("validation", n=HP_POOL_N, seed=SEED)
    w2_pool = load_2wikimultihop(n=W2_POOL_N, seed=SEED)
    print(f"  HotpotQA pool : {len(hp_pool)}")
    print(f"  2WikiMH  pool : {len(w2_pool)}", flush=True)

    # ── 2. Carve out unfiltered test sets first ───────────────────
    # Shuffle pool, reserve first TEST_N as test, rest as train candidates
    def split_pool(pool, test_n):
        idx = list(range(len(pool)))
        rng.shuffle(idx)
        test_idx  = idx[:test_n]
        cand_idx  = idx[test_n:]
        return [pool[i] for i in test_idx], [pool[i] for i in cand_idx]

    hp_test,  hp_cands  = split_pool(hp_pool,  TEST_N)
    w2_test,  w2_cands  = split_pool(w2_pool,  TEST_N)
    print(f"\n  HP  test={len(hp_test)}  candidates={len(hp_cands)}")
    print(f"  2Wiki test={len(w2_test)}  candidates={len(w2_cands)}", flush=True)

    # ── 3. Build inference requests ───────────────────────────────
    print("\n[2] Building inference requests …", flush=True)
    # Layout: hp_test | hp_cands | w2_test | w2_cands
    offsets = {
        "hp_test":  0,
        "hp_cands": len(hp_test),
        "w2_test":  len(hp_test) + len(hp_cands),
        "w2_cands": len(hp_test) + len(hp_cands) + len(w2_test),
    }
    all_reqs = []
    for key, exs in [("hp_test", hp_test), ("hp_cands", hp_cands),
                     ("w2_test", w2_test),  ("w2_cands", w2_cands)]:
        all_reqs.extend(build_requests(exs, offsets[key]))
    print(f"  Total requests: {len(all_reqs)}", flush=True)

    # ── 4. LLM inference ──────────────────────────────────────────
    print("\n[3] Running LLM inference (vLLM tp=4) …", flush=True)
    t_gen = time.perf_counter()
    try:
        all_res = run_vllm_batch(all_reqs, MODEL_PATH, tensor_parallel_size=4,
                                  max_new_tokens=MAX_NEW_TOKENS)
    except Exception as exc:
        print(f"  vLLM failed ({exc}), trying fallback …")
        from src.generator import run_transformers_multiproc
        all_res = run_transformers_multiproc(all_reqs, MODEL_PATH)
    gen_time = time.perf_counter() - t_gen
    print(f"  Done in {gen_time:.1f}s", flush=True)

    with (RESULTS_DIR / "raw_results_v4.json").open("w") as fh:
        json.dump([{"idx": r.example_idx, "k": r.k, "pred": r.prediction,
                    "tokens": r.prompt_tokens} for r in all_res], fh, indent=2)

    # ── 5. Group results ──────────────────────────────────────────
    print("\n[4] Filtering solvable training examples …", flush=True)
    hp_te_g  = group_results(all_res, len(hp_test),  offsets["hp_test"])
    hp_ca_g  = group_results(all_res, len(hp_cands), offsets["hp_cands"])
    w2_te_g  = group_results(all_res, len(w2_test),  offsets["w2_test"])
    w2_ca_g  = group_results(all_res, len(w2_cands), offsets["w2_cands"])

    # Filter candidates to solvable, then cap at TRAIN_N
    def filter_and_sample(cands, g_list, train_n):
        solvable_idx = [i for i, (g, ex) in enumerate(zip(g_list, cands))
                        if max_em_over_k(g, ex.answers) > 0]
        print(f"    solvable: {len(solvable_idx)} / {len(cands)} "
              f"({len(solvable_idx)/max(len(cands),1):.1%})")
        rng.shuffle(solvable_idx)
        chosen = solvable_idx[:train_n]
        return [cands[i] for i in chosen], [g_list[i] for i in chosen]

    hp_train, hp_tr_g = filter_and_sample(hp_cands, hp_ca_g, TRAIN_N)
    w2_train, w2_tr_g = filter_and_sample(w2_cands, w2_ca_g, TRAIN_N)
    print(f"  HotpotQA train: {len(hp_train)}  test: {len(hp_test)}")
    print(f"  2WikiMH  train: {len(w2_train)}  test: {len(w2_test)}", flush=True)

    # ── 6. Compute oracles + features ────────────────────────────
    print("\n[5] Computing oracle labels and features …", flush=True)
    hp_train, hp_tr_g, hp_tr_oracle, hp_tr_feat, hp_tr_em = process_split(
        hp_train, hp_tr_g, None, "hp_train", solvable_only=False)
    hp_test,  hp_te_g, hp_te_oracle, hp_te_feat, hp_te_em = process_split(
        hp_test,  hp_te_g, None, "hp_test",  solvable_only=False)
    w2_train, w2_tr_g, w2_tr_oracle, w2_tr_feat, w2_tr_em = process_split(
        w2_train, w2_tr_g, None, "w2_train", solvable_only=False)
    w2_test,  w2_te_g, w2_te_oracle, w2_te_feat, w2_te_em = process_split(
        w2_test,  w2_te_g, None, "w2_test",  solvable_only=False)

    # ── 7. Train classifiers ──────────────────────────────────────
    print("\n[6] Training classifiers …", flush=True)

    def run_clf(tr_feat, tr_oracle, te_feat, te_oracle, te_em_dicts, label):
        x_tr = features_to_matrix(tr_feat)
        y_tr = np.array(tr_oracle)
        x_te = features_to_matrix(te_feat)
        y_te = np.array(te_oracle)
        print(f"\n  {label}:")
        return train_and_eval_all(x_tr, y_tr, x_te, y_te, te_em_dicts, ACTIONS)

    hp_clfs = run_clf(hp_tr_feat, hp_tr_oracle, hp_te_feat, hp_te_oracle, hp_te_em, "HotpotQA")
    w2_clfs = run_clf(w2_tr_feat, w2_tr_oracle, w2_te_feat, w2_te_oracle, w2_te_em, "2WikiMH")

    # ── 8. Final test evaluation ──────────────────────────────────
    print("\n[7] Final test evaluation …", flush=True)

    def final_eval(ds_name, examples, g_list, oracle_ks, feat,
                   train_feat, train_oracle, clf_results):
        x_tr = features_to_matrix(train_feat)
        y_tr = np.array(train_oracle)
        x_te = features_to_matrix(feat)

        metrics = {}
        for k in ACTIONS:
            label = "noret" if k == 0 else f"fixed_k{k}"
            metrics[label] = evaluate_fixed_k(examples, g_list, k)
        metrics["oracle"] = evaluate_actions(examples, g_list, oracle_ks)

        clf_test = {}
        for r in clf_results:
            try:
                clf, _, inv = retrain_best(r.name, x_tr, y_tr)
                pks = predict_actions(clf, inv, x_te)
                clf_test[r.name] = evaluate_actions(examples, g_list, pks)
            except Exception as e:
                clf_test[r.name] = {"em": 0.0, "avg_k": 0.0, "error": str(e)}

        best_name = max(clf_results, key=lambda r: r.val_em).name
        metrics["dynamic_policy"] = clf_test.get(best_name, {})

        print(f"\n  {ds_name} Test Results:")
        print(f"  {'Method':<22} {'EM':>7}  {'avg_k':>6}  {'tokens':>7}")
        print(f"  {'-'*48}")
        for method, m in metrics.items():
            print(f"  {method:<22} {m.get('em',0):>7.4f}  {m.get('avg_k',0):>6.2f}  {m.get('avg_prompt_tokens',0):>7.0f}")
        print(f"\n  Per-classifier test EM:")
        for n, m in clf_test.items():
            marker = " ← best" if n == best_name else ""
            print(f"  {n:<22} EM={m.get('em',0):.4f}  avg_k={m.get('avg_k',0):.2f}{marker}")

        return metrics, clf_test, best_name

    hp_metrics, hp_clf_test, hp_best = final_eval(
        "HotpotQA", hp_test, hp_te_g, hp_te_oracle, hp_te_feat,
        hp_tr_feat, hp_tr_oracle, hp_clfs)
    w2_metrics, w2_clf_test, w2_best = final_eval(
        "2WikiMH",  w2_test, w2_te_g, w2_te_oracle, w2_te_feat,
        w2_tr_feat, w2_tr_oracle, w2_clfs)

    # ── 9. Save ───────────────────────────────────────────────────
    total_time = time.perf_counter() - t0
    summary = {
        "config": {
            "hp_pool_n": HP_POOL_N, "w2_pool_n": W2_POOL_N,
            "train_n": TRAIN_N, "test_n": TEST_N, "seed": SEED,
            "actions": ACTIONS, "oracle": "em_solvable_filtered",
            "features": "bm25_27+sent_emb_384",
        },
        "timing": {"total_seconds": round(total_time, 1), "generation_seconds": round(gen_time, 1)},
        "hotpotqa": {
            "test_metrics": hp_metrics, "clf_test": hp_clf_test, "best_classifier": hp_best,
            "oracle_dist": {str(k): hp_tr_oracle.count(k) for k in ACTIONS},
            "actual_train_n": len(hp_train),
            "clf_val_results": [{"name": r.name, "val_acc": r.val_acc,
                                  "val_em": r.val_em, "val_avg_k": r.val_avg_k}
                                 for r in hp_clfs],
        },
        "2wikimultihop": {
            "test_metrics": w2_metrics, "clf_test": w2_clf_test, "best_classifier": w2_best,
            "oracle_dist": {str(k): w2_tr_oracle.count(k) for k in ACTIONS},
            "actual_train_n": len(w2_train),
            "clf_val_results": [{"name": r.name, "val_acc": r.val_acc,
                                  "val_em": r.val_em, "val_avg_k": r.val_avg_k}
                                 for r in w2_clfs],
        },
        "paper_baselines": PAPER_BASELINES,
    }
    summary_path = RESULTS_DIR / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved to {summary_path}")
    print(f"Total time: {total_time:.1f}s = {total_time/60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
