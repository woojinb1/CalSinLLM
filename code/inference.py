"""
Batched inference for CalSin-LLM (4-bit base model + LoRA adapter).

Configured through environment variables: MODEL_NAME, ADAPTER_DIR, TEST_FILE,
OUT_FILE, BATCH_SIZE, MAX_NEW_TOKENS, DO_SAMPLE.

Notes on batching:
  * tokenizer.padding_side = "left" (REQUIRED for autoregressive generation
    in a batch -- right-padding would make the model generate continuations
    of the pad tokens).
  * tokenizer(prompts, padding=True) builds a [B, L] tensor, then
    model.generate processes all B examples in a single forward pass per step.
  * Greedy decoding (do_sample=0, N=1) is mathematically identical to the
    sequential version. Only the wall-clock time changes.

Tuned for an A100 (80GB). With Qwen2.5-7B + 4-bit + LoRA + LoRA, BATCH_SIZE=16
is comfortable. For 40GB cards, use BATCH_SIZE=4-8.

Env vars (defaults shown):
  BATCH_SIZE=16   -- examples per forward pass
  MAX_NEW_TOKENS=512
  N=1             -- num return sequences (only =1 is supported here for
                     simplicity; use sequential script for beam search)
  DO_SAMPLE=0
"""

import json
import os
import re
import sys
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
ADAPTER_DIR = os.environ.get(
    "ADAPTER_DIR",
    "checkpoints/mp/orig",
)
TEST_FILE = os.environ.get(
    "TEST_FILE",
    "data/prompts/kononova/mp_rag.jsonl",
)
OUT_FILE = os.environ.get(
    "OUT_FILE",
    "predictions.jsonl",
)

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 16))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 512))
DO_SAMPLE = bool(int(os.environ.get("DO_SAMPLE", "0")))
TEMP = float(os.environ.get("TEMP", 0.7))
TOP_P = float(os.environ.get("TOP_P", 1.0))
N = int(os.environ.get("N", 1))

if N != 1:
    raise SystemExit(
        "BATCH_SIZE inference only supports N=1 for now. "
        "Use the sequential inference.py for multi-sample / beam search."
    )

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)


# ----- Model load -----------------------------------------------------------

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=(
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    ),
)

tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
# Crucial for batched generation: left-pad so all real tokens align at the
# rightmost positions and the model continues from there.
tok.padding_side = "left"

print(f"[INFO] Base model : {MODEL_NAME}")
print(f"[INFO] Adapter    : {ADAPTER_DIR}")
print(f"[INFO] Test file  : {TEST_FILE}")
print(f"[INFO] Out file   : {OUT_FILE}")
print(f"[INFO] Batch size : {BATCH_SIZE}")
print(f"[INFO] Max tokens : {MAX_NEW_TOKENS}")

base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    torch_dtype=(
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    ),
    device_map={"": 0},
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, ADAPTER_DIR)
model.eval()


# ----- Parsing helpers (mirror inference.py) --------------------------------

def _extract_first_json_object(text: str) -> Optional[str]:
    depth, start = 0, -1
    in_str, esc = False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                return text[start:i + 1]
    return None


def parse_sincal_output(text: str) -> Optional[dict]:
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    block = _extract_first_json_object(text)
    if block is not None:
        try:
            return json.loads(block)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


TARGET_RE = re.compile(r"target product '([^']+)'")
PRECS_RE = re.compile(r"precursors\s+(\[.*?\])")


def parse_user_meta(user_content: str):
    m_t = TARGET_RE.search(user_content)
    m_p = PRECS_RE.search(user_content)
    target = m_t.group(1) if m_t else ""
    if m_p:
        try:
            precs = json.loads(m_p.group(1).replace("'", '"'))
        except (json.JSONDecodeError, ValueError):
            precs = []
    else:
        precs = []
    return precs, target


def build_messages_for_infer(messages: List[Dict]) -> List[Dict]:
    if not messages:
        raise ValueError("messages empty")
    if messages[-1].get("role") == "assistant":
        return messages[:-1]
    return messages


# ----- Generation config ----------------------------------------------------

GEN_KW = dict(
    max_new_tokens=MAX_NEW_TOKENS,
    do_sample=DO_SAMPLE,
    temperature=TEMP,
    top_p=TOP_P,
    num_return_sequences=1,
    eos_token_id=tok.eos_token_id,
    pad_token_id=tok.pad_token_id,
)


# ----- Data load ------------------------------------------------------------

ds = load_dataset("json", data_files=TEST_FILE, split="train")
examples = list(ds)
print(f"[INFO] {len(examples)} examples loaded", flush=True)


# ----- Batched inference loop ----------------------------------------------

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


pred_count = 0
err_count = 0
total = len(examples)

with open(OUT_FILE, "w", encoding="utf-8") as w:
    for batch in chunks(examples, BATCH_SIZE):
        try:
            # Build prompts for the whole batch.
            prompts = []
            for ex in batch:
                msgs = build_messages_for_infer(ex["messages"])
                prompts.append(
                    tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                )

            # Left-padded batch tokenization.
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
            prefix_len = enc["input_ids"].shape[1]  # same for all rows with left-pad

            with torch.no_grad():
                gen = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    **GEN_KW,
                )

            # gen shape: [B, prefix_len + new_tokens]; slice off the input prefix.
            new_tokens = gen[:, prefix_len:]
            decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)

            for ex, out_text in zip(batch, decoded):
                parsed = parse_sincal_output(out_text)
                user_content = ex["messages"][1]["content"]
                precursors_list, target_formula = parse_user_meta(user_content)

                gt_text = (
                    ex["messages"][-1]["content"]
                    if ex["messages"][-1]["role"] == "assistant"
                    else ""
                )
                gt_parsed = parse_sincal_output(gt_text)

                rec = {
                    "target": target_formula,
                    "precursors": precursors_list,
                    "predictions": [{
                        "parsed": parsed,
                        "raw_output": out_text,
                    }],
                    "ground_truth": gt_parsed,
                    "n": 1,
                }
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pred_count += 1

            # Flush after each batch so progress is visible in the output file.
            w.flush()
            print(f"[PROGRESS] {pred_count}/{total} done, {err_count} errors", flush=True)

        except Exception as e:
            err_count += len(batch)
            for ex in batch:
                w.write(json.dumps({"error": repr(e), "raw": ex}, ensure_ascii=False) + "\n")
            w.flush()

print(f"[DONE] wrote {pred_count} preds to {OUT_FILE} (errors: {err_count})", flush=True)
