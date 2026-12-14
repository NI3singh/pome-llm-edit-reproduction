#!/usr/bin/env python3
"""GSM8K / MATH evaluation with the authors' prompt, sampling and answer extraction.

Mirrors Reproducible_Code/metamath/eval_gsm8k.py and eval_math.py: same prompt template,
same stop tokens, greedy decoding, same extraction rules. The only difference is that all
prompts are handed to vLLM in one call instead of the authors' manual batching, which does
not change a single generated token.
"""
import argparse
import json
import re
from fractions import Fraction as PyFraction

import jsonlines
from vllm import LLM, SamplingParams

import util

PROMPT = ("Below is an instruction that describes a task. "
          "Write a response that appropriately completes the request.\n\n"
          "### Instruction:\n{instruction}\n\n### Response: Let's think step by step.")
STOP = ["Question:", "Question", "USER:", "USER", "ASSISTANT:", "ASSISTANT",
        "Instruction:", "Instruction", "Response:", "Response"]


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass
    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        return False


def extract_answer_number(completion):
    text = completion.split('The answer is: ')
    if len(text) > 1:
        extract_ans = text[-1].strip()
        match = re.search(r'[\-+]?\d*[\.,/]?\d+', extract_ans)
        if match:
            if '/' in match.group():
                denominator = match.group().split('/')[1]
                numerator = match.group().split('/')[0]
                if is_number(denominator) and is_number(numerator):
                    if denominator == '0':
                        return round(float(numerator.replace(',', '')))
                    frac = PyFraction(match.group().replace(',', ''))
                    return round(float(frac.numerator / frac.denominator))
                return None
            if float(match.group().replace(',', '')) == float('inf'):
                return None
            return round(float(match.group().replace(',', '')))
    return None


def load_gsm8k(path, limit=0):
    ins, ans = [], []
    with open(path, "r", encoding="utf8") as f:
        for item in jsonlines.Reader(f):
            ins.append(PROMPT.format(instruction=item["query"]))
            a = item['response'].split('#### ')[1]
            ans.append(int(a.replace(',', '')))
    if limit:
        ins, ans = ins[:limit], ans[:limit]
    return ins, ans


def load_math(path, limit=0):
    ins, ans = [], []
    with open(path, "r", encoding="utf8") as f:
        for item in jsonlines.Reader(f):
            ins.append(PROMPT.format(instruction=item["instruction"]))
            sol = item['output']
            ans.append(util.remove_boxed(util.last_boxed_only_string(sol)))
    if limit:
        ins, ans = ins[:limit], ans[:limit]
    return ins, ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--data_file", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    args = ap.parse_args()

    if args.task == "gsm8k":
        prompts, golds = load_gsm8k(args.data_file, args.limit)
        max_tokens = 512
    else:
        prompts, golds = load_math(args.data_file, args.limit)
        max_tokens = 2048

    print("problems:", len(prompts), flush=True)
    sampling = SamplingParams(temperature=0.0, top_p=1, max_tokens=max_tokens, stop=STOP)
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory_utilization,
              tensor_parallel_size=1, dtype="bfloat16")
    outs = llm.generate(prompts, sampling)

    n_ok, n_invalid = 0, 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i, (o, gold) in enumerate(zip(outs, golds)):
            text = o.outputs[0].text
            if args.task == "gsm8k":
                pred = extract_answer_number(text)
                ok = (pred is not None) and (float(pred) == float(gold))
                if pred is None:
                    n_invalid += 1
            else:
                split = text.split('The answer is: ')
                pred = None
                ok = False
                if len(split) > 1:
                    cand = split[-1].split('.\n')[0].strip()
                    if cand.endswith('.'):
                        cand = cand[:-1]
                    pred = cand.strip()
                    ok = util.is_equiv(pred, gold)
                else:
                    n_invalid += 1
            n_ok += int(ok)
            f.write(json.dumps({"i": i, "ok": bool(ok), "pred": pred, "gold": gold,
                                "text": text[:2000]}, ensure_ascii=False) + "\n")
    acc = n_ok / len(prompts)
    print("TASK %s MODEL %s N %d ACC %.4f INVALID %d" % (args.task, args.model, len(prompts), acc, n_invalid),
          flush=True)
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump({"task": args.task, "model": args.model, "n": len(prompts),
                   "acc": acc, "invalid": n_invalid}, f, indent=2)


if __name__ == "__main__":
    main()
