#!/usr/bin/env python3
"""POME edit, memory-aware reimplementation of the authors' pome.py.

Same mathematics as the released script: for every parameter whose name contains one of
--layer, take the difference between the fine-tuned and the pretrained weight, take its
SVD in float64, replace the singular values by sign(S) * sqrt(||S||^2 / n), zero everything
past the truncation rank, and add the result back to the pretrained weight.

Two differences from the released script, both for memory reasons on a single 48 GB GPU:
  * the two checkpoints are held on the CPU and each layer is moved to the GPU in turn;
  * the unit-alpha update is computed once per layer and then scaled, so several values of
    alpha cost only a save, not another SVD.
"""
import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--alphas", nargs="+", type=float, required=True)
    ap.add_argument("--truncation", type=float, default=0.5)
    ap.add_argument("--layer", nargs="+", default=["up_proj"])
    args = ap.parse_args()

    print("loading checkpoints", flush=True)
    ft = AutoModelForCausalLM.from_pretrained(args.ft, torch_dtype=torch.float32, device_map="cpu")
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32, device_map="cpu")
    tok = AutoTokenizer.from_pretrained(args.ft)
    base_params = dict(base.named_parameters())

    unit = {}
    for name, p in ft.named_parameters():
        if not any(l in name for l in args.layer):
            continue
        W = p.data.to("cuda", torch.float64)
        Wb = base_params[name].data.to("cuda", torch.float64)
        dW = W - Wb
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        n = int(S.shape[0] * args.truncation)
        s_norm = torch.norm(S)
        S_new = torch.sign(S) * torch.sqrt(s_norm * s_norm / n)
        S_new[n:] = 0
        unit[name] = (U @ torch.diag(S_new) @ Vh).to(torch.float32).cpu()
        print("edited", name, "rank kept", n, "of", S.shape[0], "||S||", float(s_norm), flush=True)
        del W, Wb, dW, U, S, Vh
        torch.cuda.empty_cache()

    for a in args.alphas:
        out = os.path.join(args.out_root, "alpha_%s" % str(a).replace(".", "_"))
        os.makedirs(out, exist_ok=True)
        for name, p in ft.named_parameters():
            if name in unit:
                p.data = (base_params[name].data + a * unit[name]).to(torch.float32)
        ft.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
