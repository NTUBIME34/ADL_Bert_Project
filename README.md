# ADL HW1 – Chinese MRC with Two‑Stage Inference (MC selector + QA reader)

This repo trains a two‑stage system for Chinese machine reading comprehension:
1) Multiple-Choice (MC) paragraph selector
2) Extractive QA reader

Inference uses dynamic top‑k with temperature scaling and MC prior fusion.

---

## 0. Requirements

- Linux + CUDA GPU (recommended)
- Conda 23+ (Miniconda/Anaconda)

Create the environment:

```bash
cd /path/to/enviroment.yml
conda env create -f enviroment.yml
conda activate ADL_HW1
```

Quick sanity checks:

```bash
python -V
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import transformers, datasets, accelerate; print('ok')"
```

---

## 1. Data

Raw files (already included):
- dataset/context.json
- dataset/train.json, valid.json, test.json

Convert to HuggingFace format:

```bash
python -m src.build_hf_inputs \
  --context dataset/context.json \
  --train dataset/train.json \
  --valid dataset/valid.json \
  --out_dir data_hf
```

Outputs:
- data_hf/mc_train.csv, mc_valid.csv
- data_hf/qa_train.json, qa_valid.json

---

## 2. Train the MC selector

Mixed precision speeds up training and saves memory.

```bash
ACCELERATE_MIXED_PRECISION=fp16 \
python -m src.run_swag_no_trainer \
  --model_name_or_path hfl/chinese-macbert-base \
  --train_file data_hf/mc_train.csv \
  --validation_file data_hf/mc_valid.csv \
  --max_seq_length 512 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3e-5 \
  --num_train_epochs 6 \
  --num_warmup_steps 500 \
  --weight_decay 0.02 \
  --output_dir models/mc_selector_macbert
```

Notes:
- Effective batch size = per_device_train_batch_size × gradient_accumulation_steps × num_gpus.
- You can switch to hfl/chinese-roberta-wwm-ext for potentially better MC accuracy.

---

## 3. Train the QA reader

R-Drop and EMA improve stability and generalization.

```bash
ACCELERATE_MIXED_PRECISION=fp16 \
python -m src.run_qa_no_trainer \
  --model_name_or_path hfl/chinese-macbert-base \
  --train_file data_hf/qa_train.json \
  --validation_file data_hf/qa_valid.json \
  --max_seq_length 512 --doc_stride 256 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3e-5 \
  --num_train_epochs 8 \
  --num_warmup_steps 1500 \
  --weight_decay 0.02 \
  --n_best_size 100 --max_answer_length 128 \
  --rdrop_alpha 2.0 \
  --ema_decay 0.9995 \
  --seed 3407 \
  --output_dir models/qa_reader_macbert
```

Key args:
- max_seq_length/doc_stride: sliding window for long contexts (50% overlap here).
- rdrop_alpha: R-Drop regularization weight.
- ema_decay: Exponential Moving Average for final eval and predict.

---

## 4. Inference (two‑stage)

The predictor selects top‑k paragraphs by MC with temperature scaling and then runs QA on them. If the top‑2 MC probs are close, k is increased by +1 (up to 4).

```bash
python -m src.predict \
  --context dataset/context.json \
  --test dataset/test.json \
  --out prediction.csv \
  --mc_dir models/mc_selector_macbert \
  --qa_dir models/qa_reader_macbert \
  --max_length 512 --doc_stride 256 --max_answer_len 64 \
  --mc_topk 2 --mc_temp 1.1 --mc_margin 0.05 --mc_prior 0.2
```

- mc_temp: temperature for MC softmax (>=1 makes probs flatter).
- mc_margin: if p1 − p2 < margin, k := min(4, k+1).
- mc_prior: linear weight of MC log-prob prior in final QA score.

Output: prediction.csv in the project root.

---

## 5. Reproduce my results

To reproduce:
1) Create env (Section 0).
2) Build data (Section 1).
3) Train MC (Section 2).
4) Train QA (Section 3).
5) Run inference (Section 4).

Checkpoints:
- Trained models are stored under models/.
- You can also untar models/*.tar.gz to get my pre-trained checkpoints.

Set seeds for determinism:
- Use --seed 3407 in training scripts (already set for QA; add similarly for MC if supported).

---

## 6. Tips and troubleshooting

- CUDA OOM:
  - Reduce per_device_train_batch_size or max_seq_length.
  - Keep fp16 (ACCELERATE_MIXED_PRECISION=fp16).
- Slow dataloader:
  - Set workers via env: `export HF_DATASETS_DISABLE_PROGRESS_BARS=1`.
- Tokenizer speed:
  - Use `use_fast=True` (already used in scripts).
- EMA/R-Drop:
  - EMA is applied only during eval/predict and restored afterward.
  - Increase ema_decay slightly (e.g., 0.9995) if training is noisy.
- Multi‑GPU:
  - Configure Accelerate if needed: `accelerate config` and run with `accelerate launch`.

---

## 7. Project structure (key files)

- src/run_swag_no_trainer.py – MC training (SWAG-style multiple choice)
- src/run_qa_no_trainer.py – QA training with R-Drop + EMA
- src/predict.py – Two‑stage inference with dynamic top‑k + temp + MC prior
- src/build_hf_inputs.py – Convert raw dataset/* to data_hf/*
- enviroment.yml – Conda environment spec



