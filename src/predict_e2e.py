#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse, csv
from typing import List, Dict, Any, Tuple
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from tqdm.auto import tqdm


# ========== 1) 端到端格式轉換（把 4 段串成一個 big context） ==========
def to_end2end_rows(items: List[Dict[str, Any]],
                    ctx_map: Dict[int, str],
                    sep: str = " [PSEP] ") -> List[Dict[str, Any]]:
    """
    將原 test.json 的每題（含 paragraphs: list[int]）轉為端到端的單一 context。
    回傳 rows: [{"id", "question", "context"}]（test 無標答）。
    - ctx_map: paragraph_id -> 段落文字
    """
    rows = []
    for ex in items:
        qid = str(ex["id"])
        q   = ex["question"]

        # paragraphs 可能是 str 或 int，統一轉 int
        pids = [int(pid) for pid in ex["paragraphs"]]
        parts = [ctx_map[pid] for pid in pids]
        big_context = sep.join(parts)

        rows.append({
            "id": qid,
            "question": q,
            "context": big_context
        })
    return rows


# ========== 2) Tokenize（含 doc_stride 滑窗，保留 offset 與 example_id/context） ==========
def tokenize_examples(tokenizer, examples, max_len, doc_stride, pad_on_right=True):
    questions = [e["question"] for e in examples]
    contexts  = [e["context"]  for e in examples]
    enc = tokenizer(
        questions if pad_on_right else contexts,
        contexts  if pad_on_right else questions,
        max_length=max_len,
        truncation="only_second" if pad_on_right else "only_first",
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )

    sample_map = enc.pop("overflow_to_sample_mapping")
    example_ids, example_contexts = [], []
    # 只保留 context 區段的 offsets（非 context 的 token 設為 (0,0)）
    for i in range(len(sample_map)):
        ex = examples[sample_map[i]]
        example_ids.append(ex["id"])
        example_contexts.append(ex["context"])

        sequence_ids = enc.sequence_ids(i)
        offsets = enc["offset_mapping"][i]
        new_offsets = []
        # pad_on_right時，sequence_ids == 1 的區段是 context（HF QA 慣例）
        ctx_flag = (1 if pad_on_right else 0)
        for k, off in enumerate(offsets):
            if sequence_ids[k] == ctx_flag:
                new_offsets.append(off)
            else:
                new_offsets.append((0, 0))
        enc["offset_mapping"][i] = new_offsets

    enc["example_id"]      = example_ids
    enc["example_context"] = example_contexts
    return enc


# ========== 3) 由 logits 選最佳 span ==========
def select_best_spans(start_logits: torch.Tensor,
                      end_logits: torch.Tensor,
                      offsets: List[Tuple[int, int]],
                      max_answer_len: int = 30,
                      n_best: int = 20) -> List[Tuple[int, int, float]]:
    """
    回傳若干候選 (start_idx, end_idx, score)，score = start+end logit
    僅在 offsets 有效且長度不超過 max_answer_len 的情況納入。
    """
    k_s = min(n_best, start_logits.size(-1))
    k_e = min(n_best, end_logits.size(-1))
    starts = torch.topk(start_logits, k=k_s).indices.tolist()
    ends   = torch.topk(end_logits,   k=k_e).indices.tolist()

    prelim = []
    for s in starts:
        for e in ends:
            if e < s:
                continue
            if (e - s + 1) > max_answer_len:
                continue
            if offsets[s] == (0, 0) or offsets[e] == (0, 0):
                continue
            score = start_logits[s].item() + end_logits[e].item()
            prelim.append((s, e, score))

    prelim.sort(key=lambda x: x[2], reverse=True)
    return prelim[:n_best]


# ========== 4) DataLoader 的 collate ==========
def collate_fn_mixed(batch, tokenizer):
    import torch as T
    keep_cols = ["input_ids", "attention_mask"]
    if "token_type_ids" in batch[0]:
        keep_cols.append("token_type_ids")
    out = {}
    out["offset_mapping"]  = [b["offset_mapping"] for b in batch]
    out["example_id"]      = [b["example_id"] for b in batch]
    out["example_context"] = [b["example_context"] for b in batch]
    for key in keep_cols:
        tensors = [T.tensor(b[key]) for b in batch]
        pad_val = tokenizer.pad_token_id if key == "input_ids" else 0
        out[key] = T.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=pad_val)
    return out


# ========== 5) 讀入 context/test 的小工具 ==========
def load_context_map(path: str) -> Dict[int, str]:
    """修正版本 - 支援多種格式"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ctx_map = {}
    
    if isinstance(data, dict):
        for k, v in data.items():
            ctx_map[int(k)] = str(v)
    elif isinstance(data, list):
        for i, item in enumerate(data):
            if isinstance(item, dict):
                # [{"id": 0, "text": "..."}, ...]
                pid = item.get("id", item.get("pid", i))
                text = item.get("text", item.get("context", ""))
                ctx_map[int(pid)] = str(text)
            elif isinstance(item, str):
                # ["text0", "text1", ...]
                ctx_map[i] = item
            else:
                raise ValueError(f"不支援的元素類型: {type(item)}")
    else:
        raise ValueError(f"不支援的格式: {type(data)}")
        
    print(f"載入了 {len(ctx_map)} 個段落")
    return ctx_map


def load_test_items(path: str) -> List[Dict[str, Any]]:
    """
    支援兩種常見格式：
    A) {"data": [...]}，其中每筆含 {id, question, paragraphs: [pid0,pid1,pid2,pid3], ...}
    B) 直接是 list[...]。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "data" in data:
        items = data["data"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("test.json 格式需為 {'data': [...]} 或直接 list")
    return items


# ========== 6) 主程式：先轉換資料，再用單一已訓練模型做推論 ==========
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True, help="path to dataset/context.json")
    ap.add_argument("--test",    required=True, help="path to dataset/test.json")
    ap.add_argument("--model_dir", required=True, help="已訓練模型資料夾（含 config.json, pytorch_model.bin 等）")
    ap.add_argument("--output_csv", default="prediction.csv")
    ap.add_argument("--max_seq_length", type=int, default=512)
    ap.add_argument("--doc_stride",     type=int, default=128)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=16)
    ap.add_argument("--max_answer_length", type=int, default=30)
    ap.add_argument("--n_best_size",       type=int, default=20)
    ap.add_argument("--sep", type=str, default=" [PSEP] ", help="段落串接分隔符")
    args = ap.parse_args()

    # 1) 讀檔並轉端到端格式（in-memory）
    ctx_map = load_context_map(args.context)
    test_items = load_test_items(args.test)
    examples = to_end2end_rows(test_items, ctx_map, sep=args.sep)
    print(f"轉換了 {len(examples)} 個端到端範例")

    # 2) 載模型與 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device); model.eval()
    print(f"模型載入到 {device}")

    # 3) tokenize + doc_stride 切窗
    pad_on_right = tokenizer.padding_side == "right"
    tokenized = tokenize_examples(tokenizer, examples, args.max_seq_length, args.doc_stride, pad_on_right)
    print(f"Tokenization 產生了 {len(tokenized['input_ids'])} 個特徵")

    # 整理成 features（list of dict），供 DataLoader 使用
    keep_cols = ["input_ids","attention_mask","offset_mapping","example_id","example_context"]
    if "token_type_ids" in tokenized:
        keep_cols.append("token_type_ids")

    features = []
    for i in range(len(tokenized["input_ids"])):
        feat = {k: tokenized[k][i] for k in keep_cols}
        features.append(feat)

    loader = DataLoader(
        features,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn_mixed(b, tokenizer)
    )

    # 4) 推論：跨所有切片彙整每題最高分 span
    id2cands = defaultdict(list)  # ex_id -> [(text, score)]
    error_count = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Predict")):
            # 準備輸入
            in_keys = ["input_ids","attention_mask"]
            if "token_type_ids" in batch:
                in_keys.append("token_type_ids")
            feats = {k: v.to(device) for k, v in batch.items() if k in in_keys}

            out = model(**feats)
            start_logits = out.start_logits.cpu()
            end_logits   = out.end_logits.cpu()

            for i in range(start_logits.size(0)):
                ex_id   = batch["example_id"][i]
                offsets = batch["offset_mapping"][i]
                context = batch["example_context"][i]

                # 調試資訊
                if len(offsets) == 0:
                    print(f"警告: example {ex_id} 的 offsets 為空")
                    continue

                try:
                    prelim = select_best_spans(
                        start_logits[i], end_logits[i],
                        offsets,
                        max_answer_len=args.max_answer_length,
                        n_best=args.n_best_size
                    )
                    
                    for s, e, score in prelim:
                        if s >= len(offsets) or e >= len(offsets):
                            continue
                            
                        sc, ec = offsets[s][0], offsets[e][1]
                        if sc is None or ec is None or (sc == 0 and ec == 0):
                            continue
                        if sc < 0 or ec > len(context) or sc >= ec:
                            continue
                            
                        text = context[sc:ec].strip()
                        if text:
                            id2cands[ex_id].append((text, score))
                            
                except Exception as e:
                    error_count += 1
                    if error_count <= 5:  # 只顯示前5個錯誤
                        print(f"錯誤 {error_count}: example {ex_id}, logits shape: {start_logits[i].shape}, offsets len: {len(offsets)}")
                        print(f"  錯誤訊息: {e}")
                    continue

    if error_count > 0:
        print(f"總共遇到 {error_count} 個錯誤")

    # 5) 每題取分數最高的答案（若沒有候選，給空字串）
    final_pred = {}
    no_answer_count = 0
    
    for ex in examples:
        ex_id = ex["id"]
        cands = id2cands.get(ex_id, [])
        if not cands:
            final_pred[ex_id] = ""
            no_answer_count += 1
        else:
            cands.sort(key=lambda x: x[1], reverse=True)
            final_pred[ex_id] = cands[0][0]

    print(f"沒有找到答案的題目數: {no_answer_count}/{len(examples)}")

    # 6) 輸出 prediction.csv（id, prediction）
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "prediction"])
        for ex in examples:
            w.writerow([ex["id"], final_pred.get(ex["id"], "")])

    print(f"[OK] Wrote predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
