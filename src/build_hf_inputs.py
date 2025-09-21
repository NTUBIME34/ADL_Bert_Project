import json, csv, argparse, os

def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def load_ctx(ctx_path):
    ctx = load_json(ctx_path)
    if isinstance(ctx, list):
        return {int(i): s for i, s in enumerate(ctx)}  # list → index map
    if isinstance(ctx, dict):
        return {int(k): v for k, v in ctx.items()}     # dict of id->str
    raise ValueError("Unsupported context.json format")

def to_mc_csv(items, ctx, out_csv):
    fields = ["id","sent1","sent2","ending0","ending1","ending2","ending3","label"]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ex in items:
            qid = str(ex["id"])
            q   = ex["question"]
            pids = ex["paragraphs"]
            rel_global = int(ex["relevant"])
            label = pids.index(rel_global)  # position 0..3
            ends = [ctx[int(pid)] for pid in pids]
            w.writerow({"id": qid, "sent1": q, "sent2": "",
                        "ending0": ends[0], "ending1": ends[1],
                        "ending2": ends[2], "ending3": ends[3], "label": label})

def to_squad_json(items, ctx, out_json):
    """
    產出可被 `load_dataset('json', field='data')` 讀取的扁平 QA JSON。
    期望欄位：
      - id: str
      - question: str
      - context: str
      - answers: {"text": [..], "answer_start": [..]}  # 無答案則兩個陣列皆空
    參數說明：
      items: 可迭代，每筆 ex 至少含 {"id", "question", "relevant"}，
             並可選擇性含 {"answer": {"text": <str或list>, "start": <int或list>}} 或 list[{"text","start"}]
      ctx:   list[str]，用 ex["relevant"] 當索引取出對應 context
    """
    rows = []
    for ex in items:
        qid = str(ex["id"])
        q   = ex["question"]
        rel = int(ex["relevant"])
        context = ctx[rel]

        ans = ex.get("answer", None)
        texts, starts = [], []

        if isinstance(ans, dict) and ("text" in ans) and ("start" in ans):
            # 支援單一答案或多答案（list）
            if isinstance(ans["text"], list):
                texts  = [str(t) for t in ans["text"]]
                # 若 start 也是 list，逐一轉 int；否則視為單一起點套用到所有 text（不常見，用不到可刪）
                if isinstance(ans.get("start"), list):
                    starts = [int(s) for s in ans["start"]]
                else:
                    starts = [int(ans["start"])] * len(texts)
            else:
                texts  = [str(ans["text"])]
                starts = [int(ans["start"])]
        elif isinstance(ans, list):
            # 支援 list[{"text":..., "start":...}, ...]
            for a in ans:
                if "text" in a and "start" in a:
                    texts.append(str(a["text"]))
                    starts.append(int(a["start"]))
        else:
            # 無答案（SQuAD v2 風格）：保持空陣列
            texts, starts = [], []

        rows.append({
            "id": qid,
            "question": q,
            "context": context,
            "answers": {
                "text": texts,
                "answer_start": starts
            }
        })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"data": rows}, f, ensure_ascii=False, indent=2)


def to_end2end_squad_json(items, ctx_map, out_json, sep=" [PSEP] "):
    """
    端到端 QA 轉換：把每題的 4 個候選段落依原順序串成單一 context。
    ans start 需平移到串接後的位置。
    期望 items 內每筆至少有：
      - "id": str/int
      - "question": str
      - "paragraphs": list[int]  # 長度4，對應候選段落 id
      - "relevant": int          # 正解段落的全域 id
      - 可選 "answer": {"text": str, "start": int}  # 起點是在正解段落內部的偏移
    """
    rows = []
    for ex in items:
        qid = str(ex["id"])
        q   = ex["question"]
        pids = [int(pid) for pid in ex["paragraphs"]]
        parts = [ctx_map[pid] for pid in pids]

        # 串接，並記錄每段的 prefix 偏移
        offsets = []
        running = 0
        for i, part in enumerate(parts):
            offsets.append(running)
            running += len(part)
            if i < len(parts) - 1:
                running += len(sep)
        big_context = sep.join(parts)

        # 計算答案在 big_context 的起點
        ans = ex.get("answer", None)
        texts, starts = [], []
        if ans and ("text" in ans) and ("start" in ans):
            rel_global = int(ex["relevant"])
            rel_pos = pids.index(rel_global)  # 正解段落在4個中的位置
            base = offsets[rel_pos] + (len(sep) * rel_pos)
            texts  = [str(ans["text"])]
            starts = [base + int(ans["start"])]

        rows.append({
            "id": qid,
            "question": q,
            "context": big_context,
            "answers": {"text": texts, "answer_start": starts}
        })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"data": rows}, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out_dir", default="data_hf")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ctx   = load_ctx(args.context)
    train = load_json(args.train)
    valid = load_json(args.valid)

    to_mc_csv(train, ctx, os.path.join(args.out_dir, "mc_train.csv"))
    to_mc_csv(valid, ctx, os.path.join(args.out_dir, "mc_valid.csv"))
    to_squad_json(train, ctx, os.path.join(args.out_dir, "qa_train.json"))
    to_squad_json(valid, ctx, os.path.join(args.out_dir, "qa_valid.json"))
    print("Wrote: data_hf/mc_{train,valid}.csv and data_hf/qa_{train,valid}.json")

    to_end2end_squad_json(train, ctx, os.path.join(args.out_dir, "qa_end2end_train.json"))
    to_end2end_squad_json(valid, ctx, os.path.join(args.out_dir, "qa_end2end_valid.json"))
    print("Wrote: data_hf/qa_end2end_{train,valid}.json")





