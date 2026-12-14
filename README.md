# POME reproduction: post-hoc model editing on a 7B checkpoint

Reproduction of the central claim of *POME: Post Optimization Model Edit via Muon-style Projection* (arXiv:2510.06627), run end to end on a single NVIDIA L40S.

## What this project shows

- Reading a research claim and turning it into a falsifiable test, including the baseline the claim is measured against.
- Checkpoint surgery on a 7B model: singular value decomposition of a weight delta in float64, rank truncation, and writing a new checkpoint, with the memory budget of a single 48 GB GPU.
- Benchmark harness work: running GSM8K and MATH through vLLM with a fixed prompt, greedy decoding and the benchmark's own answer-extraction rules.
- Honest hyperparameter selection: the scaling factor is not stated in the paper for this checkpoint, so it was chosen on held-out data, never on the test set.

## The claim

Applying POME (up_proj layers, k = 0.5 rank) to the public MetaMath-Mistral-7B checkpoint raises GSM8K accuracy from 77.9% to 79.5% and MATH accuracy from 28.1% to 28.5%, with no extra data and no training (Table 3, page 7).

## Results

| model | GSM8K | MATH |
|---|---|---|
| paper, released checkpoint | 77.9% | 28.1% |
| paper, + POME | 79.5% | 28.5% |
| this run, released checkpoint | 78.09% (1030/1319) | 27.68% (1384/5000) |
| this run, + POME (alpha = 1) | 77.26% (1019/1319) | 28.08% (1404/5000) |

![accuracy](results/pome_accuracy.png)

## How to run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python code/make_heldout.py --n 300 --out results/heldout_gsm8k.jsonl
python code/pome_edit.py --base mistralai/Mistral-7B-v0.1 --ft meta-math/MetaMath-Mistral-7B \
  --out_root edited --alphas 1.0 1.5 2.0
python code/eval_driver.py --model edited/alpha_1.5 --task gsm8k \
  --data_file GSM8K_test.jsonl --out results/edited_gsm8k.jsonl
```

One GPU with 24 GB or more is enough for the evaluation; the edit keeps both checkpoints on the CPU and moves one layer at a time to the GPU.

## Layout

| path | what |
|---|---|
| `code/pome_edit.py` | the edit, memory-aware version of the released script |
| `code/eval_driver.py`, `code/util.py` | GSM8K and MATH evaluation with the authors' prompt and extraction |
| `code/make_heldout.py` | builds the held-out slice used to choose the scaling factor |
| `results/` | summary, figure and per-problem records |
| `logs/` | logs of every run |

