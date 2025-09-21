# src/predict.py
# Two-stage inference with dynamic top-k and MC prior fusion:
# 1) Multiple-Choice selector -> get logits and take top-k candidates (temperature + margin)
# 2) QA reader -> run on each top-k paragraph and keep the best span by (QA score + MC log-prob prior)
#
# Usage:
# python -m src.predict \
#   --context dataset/context.json \
#   --test dataset/test.json \
#   --out prediction.csv \
#   --mc_dir models/mc_selector \
#   --qa_dir models/qa_reader \
#   --max_length 512 \
#   --doc_stride 128 \
#   --max_answer_len 32 \
#   --mc_topk 2 --mc_temp 1.1 --mc_margin 0.05 --mc_prior 0.2

import json
import csv
import argparse
from typing import List, Dict, Tuple, Any
import math

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
)

# ----------------------------- IO helpers -----------------------------

def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_context_map(ctx) -> Dict[int, str]:
    """
    Accepts either:
      - list[str] : paragraphs by index (0..N-1)
      - dict[str|int -> str] : paragraphs by id
    Returns dict[int] -> str
    """
    if isinstance(ctx, list):
        return {int(i): s for i, s in enumerate(ctx)}
    if isinstance(ctx, dict):
        return {int(k): v for k, v in ctx.items()}
    raise ValueError("Unsupported context.json format (expect list[str] or dict[id->str]).")

def load_test_items(obj) -> List[Dict[str, Any]]:
    """
    Accepts either:
      - list[{"id", "question", "paragraphs": [pid0, pid1, pid2, pid3]}]
      - {"data": [...same as above...]}
    Returns list of normalized items with str(id), question, pids(list[int])
    """
    items = obj["data"] if isinstance(obj, dict) and "data" in obj else obj
    out = []
    for ex in items:
        qid = str(ex["id"])
        q = ex["question"]
        pids = [int(x) for x in ex["paragraphs"]]
        out.append({"id": qid, "question": q, "pids": pids})
    return out

# ----------------------------- MC selection -----------------------------

@torch.no_grad()
def select_paragraph(
    mc_tok: AutoTokenizer,
    mc_model: AutoModelForMultipleChoice,
    question: str,
    candidates: List[str],
    max_length: int,
    device: torch.device,
) -> Tuple[int, List[float]]:
    """
    Returns (best_index, logits_list)
    """
    enc = mc_tok(
        [question] * len(candidates),
        candidates,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors=None,   # keep lists to preserve metadata consistency
    )
    input_ids = torch.tensor(enc["input_ids"]).unsqueeze(0).to(device)   # [1, C, L]
    attention_mask = torch.tensor(enc["attention_mask"]).unsqueeze(0).to(device)
    outputs = mc_model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits.squeeze(0)                                   # [C]
    best = int(torch.argmax(logits).item())
    return best, logits.tolist()

# ----------------------------- QA extraction -----------------------------

def _best_span_from_logits(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    valid_mask: List[bool],
    max_answer_len: int,
) -> Tuple[int, int, float]:
    """
    Find best (start, end) under:
      - start <= end
      - both indices valid (in-context tokens)
      - length <= max_answer_len
    Returns (start_idx, end_idx, score)
    """
    s = start_logits.clone()
    e = end_logits.clone()
    neg_inf = -1e30
    for i, ok in enumerate(valid_mask):
        if not ok:
            s[i] = neg_inf
            e[i] = neg_inf

    best_s, best_e, best_score = 0, 0, neg_inf
    L = s.size(0)
    for si in range(L):
        if s[si].item() <= neg_inf / 2:
            continue
        ej_max = min(L - 1, si + max_answer_len)
        for ej in range(si, ej_max + 1):
            if e[ej].item() <= neg_inf / 2:
                continue
            score = (s[si] + e[ej]).item()
            if score > best_score:
                best_s, best_e, best_score = si, ej, score
    return best_s, best_e, best_score

@torch.no_grad()
def extract_answer_return_score(
    qa_tok: AutoTokenizer,
    qa_model: AutoModelForQuestionAnswering,
    question: str,
    context: str,
    max_length: int,
    doc_stride: int,
    max_answer_len: int,
    device: torch.device,
) -> Tuple[str, float]:
    """
    Sliding-window QA inference with offset mapping.
    Returns (best_text, best_score) across all windows.
    """
    enc = qa_tok(
        question,
        context,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        padding="max_length",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_tensors=None,   # keep lists to preserve metadata & sequence_ids
    )

    input_ids = torch.tensor(enc["input_ids"]).to(device)            # [N, L]
    attention_mask = torch.tensor(enc["attention_mask"]).to(device)  # [N, L]

    outputs = qa_model(input_ids=input_ids, attention_mask=attention_mask)
    start_logits_all = outputs.start_logits        # [N, L]
    end_logits_all   = outputs.end_logits          # [N, L]

    best_text, best_score = "", -1e30

    num_feat = len(enc["input_ids"])
    for i in range(num_feat):
        offsets_i = enc["offset_mapping"][i]       # List[(start_char, end_char)]
        seq_ids_i = enc.sequence_ids(i)            # same length as offsets_i
        valid_mask = [sid == 1 and offsets_i[t] != (0, 0) for t, sid in enumerate(seq_ids_i)]

        s_logits = start_logits_all[i].detach().cpu()
        e_logits = end_logits_all[i].detach().cpu()

        si, ej, score = _best_span_from_logits(s_logits, e_logits, valid_mask, max_answer_len)




        start_char, _ = offsets_i[si]
        _, end_char = offsets_i[ej]
        if start_char is None or end_char is None:
            continue
        start_char = max(start_char, 0)
        end_char = max(end_char, 0)
        text = context[start_char:end_char] if end_char > start_char else ""

        if score > best_score:
            best_text, best_score = text, score

    return best_text.strip(), float(best_score)

# ----------------------------- Main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True, help="Path to context.json (list or dict).")
    ap.add_argument("--test", required=True, help="Path to test.json.")
    ap.add_argument("--out", required=True, help="Path to output prediction.csv.")
    ap.add_argument("--mc_dir", required=True, help="Folder of MC model (save_pretrained).")
    ap.add_argument("--qa_dir", required=True, help="Folder of QA model (save_pretrained).")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--max_answer_len", type=int, default=32)
    ap.add_argument("--mc_topk", type=int, default=2, help="Base top-k to evaluate with QA.")
    ap.add_argument("--mc_temp", type=float, default=1.1, help="Temperature for MC softmax.")
    ap.add_argument("--mc_margin", type=float, default=0.05, help="If (p1-p2)<margin, bump k by +1 (up to 4).")
    ap.add_argument("--mc_prior", type=float, default=0.2, help="Weight for log-prob prior from MC.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load artifacts
    mc_tok = AutoTokenizer.from_pretrained(args.mc_dir, use_fast=True)
    mc_model = AutoModelForMultipleChoice.from_pretrained(args.mc_dir).to(device).eval()

    qa_tok = AutoTokenizer.from_pretrained(args.qa_dir, use_fast=True)
    qa_model = AutoModelForQuestionAnswering.from_pretrained(args.qa_dir).to(device).eval()

    # Load data
    ctx_map = load_context_map(load_json(args.context))
    test_items = load_test_items(load_json(args.test))

    rows = []
    with torch.no_grad():
        for ex in test_items:
            qid = ex["id"]
            question = ex["question"]
            pids = ex["pids"]
            candidates = [ctx_map[int(pid)] for pid in pids]

            # 1) MC selection: get logits
            _, logits = select_paragraph(
                mc_tok, mc_model, question, candidates, args.max_length, device
            )
            logits_t = torch.tensor(logits)
            probs = torch.softmax(logits_t / max(1e-6, args.mc_temp), dim=-1)
            order = torch.argsort(probs, descending=True).tolist()

            # dynamic top-k
            k = max(1, min(args.mc_topk, len(candidates)))
            if len(order) >= 2 and (probs[order[0]].item() - probs[order[1]].item()) < args.mc_margin:
                k = min(4, k + 1)
            topk = order[:k]

            # 2) QA on top-k and choose best span by (QA score + MC log-prob prior)
            best_text, best_score = "", -1e30
            for idx in topk:
                cand = candidates[idx]
                text, qa_score = extract_answer_return_score(
                    qa_tok, qa_model, question, cand,
                    max_length=args.max_length,
                    doc_stride=args.doc_stride,
                    max_answer_len=args.max_answer_len,
                    device=device,
                )
                combined = qa_score + args.mc_prior * math.log(probs[idx].item() + 1e-9)
                if combined > best_score:
                    best_score, best_text = combined, text

            rows.append({"id": qid, "answer": best_text})

    # Write CSV
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
# src/predict.py
# Two-stage inference with dynamic top-k and MC prior fusion:
# 1) Multiple-Choice selector -> get logits and take top-k candidates (temperature + margin)
# 2) QA reader -> run on each top-k paragraph and keep the best span by (QA score + MC log-prob prior)
#
# Usage:
# python -m src.predict \
#   --context dataset/context.json \
#   --test dataset/test.json \
#   --out prediction.csv \
#   --mc_dir models/mc_selector \
#   --qa_dir models/qa_reader \
#   --max_length 512 \
#   --doc_stride 128 \
#   --max_answer_len 32 \
#   --mc_topk 2 --mc_temp 1.1 --mc_margin 0.05 --mc_prior 0.2

import json
import csv
import argparse
from typing import List, Dict, Tuple, Any
import math

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
)

# ----------------------------- IO helpers -----------------------------

def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_context_map(ctx) -> Dict[int, str]:
    """
    Accepts either:
      - list[str] : paragraphs by index (0..N-1)
      - dict[str|int -> str] : paragraphs by id
    Returns dict[int] -> str
    """
    if isinstance(ctx, list):
        return {int(i): s for i, s in enumerate(ctx)}
    if isinstance(ctx, dict):
        return {int(k): v for k, v in ctx.items()}
    raise ValueError("Unsupported context.json format (expect list[str] or dict[id->str]).")

def load_test_items(obj) -> List[Dict[str, Any]]:
    """
    Accepts either:
      - list[{"id", "question", "paragraphs": [pid0, pid1, pid2, pid3]}]
      - {"data": [...same as above...]}
    Returns list of normalized items with str(id), question, pids(list[int])
    """
    items = obj["data"] if isinstance(obj, dict) and "data" in obj else obj
    out = []
    for ex in items:
        qid = str(ex["id"])
        q = ex["question"]
        pids = [int(x) for x in ex["paragraphs"]]
        out.append({"id": qid, "question": q, "pids": pids})
    return out

# ----------------------------- MC selection -----------------------------

@torch.no_grad()
def select_paragraph(
    mc_tok: AutoTokenizer,
    mc_model: AutoModelForMultipleChoice,
    question: str,
    candidates: List[str],
    max_length: int,
    device: torch.device,
) -> Tuple[int, List[float]]:
    """
    Returns (best_index, logits_list)
    """
    enc = mc_tok(
        [question] * len(candidates),
        candidates,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors=None,   # keep lists to preserve metadata consistency
    )
    input_ids = torch.tensor(enc["input_ids"]).unsqueeze(0).to(device)   # [1, C, L]
    attention_mask = torch.tensor(enc["attention_mask"]).unsqueeze(0).to(device)
    outputs = mc_model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits.squeeze(0)                                   # [C]
    best = int(torch.argmax(logits).item())
    return best, logits.tolist()

# ----------------------------- QA extraction -----------------------------

def _best_span_from_logits(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    valid_mask: List[bool],
    max_answer_len: int,
) -> Tuple[int, int, float]:
    """
    Find best (start, end) under:
      - start <= end
      - both indices valid (in-context tokens)
      - length <= max_answer_len
    Returns (start_idx, end_idx, score)
    """
    s = start_logits.clone()
    e = end_logits.clone()
    neg_inf = -1e30
    for i, ok in enumerate(valid_mask):
        if not ok:
            s[i] = neg_inf
            e[i] = neg_inf

    best_s, best_e, best_score = 0, 0, neg_inf
    L = s.size(0)
    for si in range(L):
        if s[si].item() <= neg_inf / 2:
            continue
        ej_max = min(L - 1, si + max_answer_len)
        for ej in range(si, ej_max + 1):
            if e[ej].item() <= neg_inf / 2:
                continue
            score = (s[si] + e[ej]).item()
            if score > best_score:
                best_s, best_e, best_score = si, ej, score
    return best_s, best_e, best_score

@torch.no_grad()
def extract_answer_return_score(
    qa_tok: AutoTokenizer,
    qa_model: AutoModelForQuestionAnswering,
    question: str,
    context: str,
    max_length: int,
    doc_stride: int,
    max_answer_len: int,
    device: torch.device,
) -> Tuple[str, float]:
    """
    Sliding-window QA inference with offset mapping.
    Returns (best_text, best_score) across all windows.
    """
    enc = qa_tok(
        question,
        context,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        padding="max_length",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_tensors=None,   # keep lists to preserve metadata & sequence_ids
    )

    input_ids = torch.tensor(enc["input_ids"]).to(device)            # [N, L]
    attention_mask = torch.tensor(enc["attention_mask"]).to(device)  # [N, L]

    outputs = qa_model(input_ids=input_ids, attention_mask=attention_mask)
    start_logits_all = outputs.start_logits        # [N, L]
    end_logits_all   = outputs.end_logits          # [N, L]

    best_text, best_score = "", -1e30

    num_feat = len(enc["input_ids"])
    for i in range(num_feat):
        offsets_i = enc["offset_mapping"][i]       # List[(start_char, end_char)]
        seq_ids_i = enc.sequence_ids(i)            # same length as offsets_i
        valid_mask = [sid == 1 and offsets_i[t] != (0, 0) for t, sid in enumerate(seq_ids_i)]

        s_logits = start_logits_all[i].detach().cpu()
        e_logits = end_logits_all[i].detach().cpu()

        si, ej, score = _best_span_from_logits(s_logits, e_logits, valid_mask, max_answer_len)

        start_char, _ = offsets_i[si]
        _, end_char = offsets_i[ej]
        if start_char is None or end_char is None:
            continue
        start_char = max(start_char, 0)
        end_char = max(end_char, 0)
        text = context[start_char:end_char] if end_char > start_char else ""

        if score > best_score:
            best_text, best_score = text, score

    return best_text.strip(), float(best_score)

# ----------------------------- Main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True, help="Path to context.json (list or dict).")
    ap.add_argument("--test", required=True, help="Path to test.json.")
    ap.add_argument("--out", required=True, help="Path to output prediction.csv.")
    ap.add_argument("--mc_dir", required=True, help="Folder of MC model (save_pretrained).")
    ap.add_argument("--qa_dir", required=True, help="Folder of QA model (save_pretrained).")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--max_answer_len", type=int, default=32)
    ap.add_argument("--mc_topk", type=int, default=2, help="Base top-k to evaluate with QA.")
    ap.add_argument("--mc_temp", type=float, default=1.1, help="Temperature for MC softmax.")
    ap.add_argument("--mc_margin", type=float, default=0.05, help="If (p1-p2)<margin, bump k by +1 (up to 4).")
    ap.add_argument("--mc_prior", type=float, default=0.2, help="Weight for log-prob prior from MC.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load artifacts
    mc_tok = AutoTokenizer.from_pretrained(args.mc_dir, use_fast=True)
    mc_model = AutoModelForMultipleChoice.from_pretrained(args.mc_dir).to(device).eval()

    qa_tok = AutoTokenizer.from_pretrained(args.qa_dir, use_fast=True)
    qa_model = AutoModelForQuestionAnswering.from_pretrained(args.qa_dir).to(device).eval()

    # Load data
    ctx_map = load_context_map(load_json(args.context))
    test_items = load_test_items(load_json(args.test))

    rows = []
    with torch.no_grad():
        for ex in test_items:
            qid = ex["id"]
            question = ex["question"]
            pids = ex["pids"]
            candidates = [ctx_map[int(pid)] for pid in pids]

            # 1) MC selection: get logits
            _, logits = select_paragraph(
                mc_tok, mc_model, question, candidates, args.max_length, device
            )
            logits_t = torch.tensor(logits)
            probs = torch.softmax(logits_t / max(1e-6, args.mc_temp), dim=-1)
            order = torch.argsort(probs, descending=True).tolist()

            # dynamic top-k
            k = max(1, min(args.mc_topk, len(candidates)))
            if len(order) >= 2 and (probs[order[0]].item() - probs[order[1]].item()) < args.mc_margin:
                k = min(4, k + 1)
            topk = order[:k]

            # 2) QA on top-k and choose best span by (QA score + MC log-prob prior)
            best_text, best_score = "", -1e30
            for idx in topk:
                cand = candidates[idx]
                text, qa_score = extract_answer_return_score(
                    qa_tok, qa_model, question, cand,
                    max_length=args.max_length,
                    doc_stride=args.doc_stride,
                    max_answer_len=args.max_answer_len,
                    device=device,
                )
                combined = qa_score + args.mc_prior * math.log(probs[idx].item() + 1e-9)
                if combined > best_score:
                    best_score, best_text = combined, text

            rows.append({"id": qid, "answer": best_text})

    # Write CSV
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
