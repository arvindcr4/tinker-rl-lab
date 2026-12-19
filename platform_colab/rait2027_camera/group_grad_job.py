# /// script
# dependencies = ["torch>=2.3", "transformers>=4.56", "peft>=0.13", "numpy"]
# ///
"""RAIT2027 reviewer 4.4: per-group policy-gradient norms in real GRPO training, against p_hat(1 - p_hat).

Training stack is the Table I harness (platform_colab/p3_isocompute_groupsize.py): Qwen2.5-0.5B, LoRA r16 / alpha 32
on q_proj and v_proj, Adam 1e-4, T = 1.0, top_p = 1.0, 12 new tokens, sequence-mean log-prob, whitened advantages,
loss divided by the rollout count, no KL or ratio clip, grad-norm clip 1.0, one update per step. Per step,
16 prompts x G = 8; each prompt's task is drawn from TASKS so that per-group success rates span [0, 1].

For each group with non-zero reward variance, the gradient of its centred-advantage loss (A = r - mean, the
quantity in T3) is taken with autograd.grad over the LoRA parameters and its L2 norm recorded. The step's update
is the sum of the whitened group gradients, centred / (std + 1e-6), so the recorded gradients are the ones
trained on. Zero-variance groups have A = 0 and contribute an exact zero, recorded as such.

  python group_grad_job.py [--seeds 2001,...] [--steps 40] [--out DIR]

Writes one JSON per seed to --out and skips seeds whose JSON exists. Prints 'RESULT {json}'.
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
N_PROMPTS, G, MAX_NEW, LR, EPS, CLIP = 16, 8, 12, 1e-4, 1e-6, 1.0
TASKS = {
    "add1": ("+", (1, 9), (1, 9)),
    "add2": ("+", (1, 99), (1, 99)),
    "add3": ("+", (100, 999), (100, 999)),
    "mul12": ("*", (2, 9), (10, 99)),
    "mul2": ("*", (10, 99), (10, 99)),
}

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--seeds", default="2001,2002,2003,2004,2005")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument(
    "--out", default="/content/rait_r44" if Path("/content").is_dir() else "rait_r44_out"
)
ARGS = ap.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def problem(rng):
    task = rng.choice(list(TASKS))
    op, (a_lo, a_hi), (b_lo, b_hi) = TASKS[task]
    a, b = rng.randint(a_lo, a_hi), rng.randint(b_lo, b_hi)
    return (
        task,
        f"What is {a} {op} {b}? Answer with just the number.",
        a + b if op == "+" else a * b,
    )


def parse(text):
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def l2(tensors):
    return float(torch.sqrt(sum(t.float().pow(2).sum() for t in tensors)))


def run(seed):
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    rng = random.Random(seed)
    B = N_PROMPTS * G
    groups, steps = [], []

    for step in range(ARGS.steps):
        model.eval()
        probs = [problem(rng) for _ in range(N_PROMPTS)]
        enc = tok([q for _, q, _ in probs for _ in range(G)], return_tensors="pt", padding=True).to(
            DEV
        )
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=MAX_NEW,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tok.pad_token_id,
            )
        plen = enc["input_ids"].shape[1]
        comp = gen[:, plen:]
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        R = np.array(
            [float(parse(t) == probs[i // G][2]) for i, t in enumerate(texts)], dtype=np.float64
        ).reshape(N_PROMPTS, G)
        full = torch.cat([enc["input_ids"], comp], dim=1)
        attn = (full != tok.pad_token_id).long()

        model.train()
        train_grad = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        centred_sum = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        for j, (task, _, _) in enumerate(probs):
            r = R[j]
            p_hat, std = float(r.mean()), float(r.std())
            row = {
                "seed": seed,
                "step": step,
                "group": j,
                "task": task,
                "k": int(r.sum()),
                "p_hat": p_hat,
                "pcd": p_hat * (1 - p_hat),
                "std": std,
            }
            if std <= EPS:
                groups.append(
                    {
                        **row,
                        "zero_variance": True,
                        "grad_norm_centred": 0.0,
                        "grad_norm_whitened": 0.0,
                    }
                )
                continue
            rows = slice(j * G, (j + 1) * G)
            f, a = full[rows], attn[rows]
            logits = model(input_ids=f, attention_mask=a).logits[:, :-1, :].float()
            tgt = f[:, 1:]
            cm = torch.zeros_like(tgt, dtype=torch.float32)
            cm[:, plen - 1 :] = 1.0
            cm = cm * (tgt != tok.pad_token_id).float()
            tok_logp = F.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            seq_logp = (tok_logp * cm).sum(1) / cm.sum(1).clamp(min=1.0)
            adv_c = torch.tensor(r - p_hat, device=DEV, dtype=torch.float32)
            grads = torch.autograd.grad(-(adv_c * seq_logp).sum() / B, params)
            n_c = l2(grads)
            for tg, cs, gr in zip(train_grad, centred_sum, grads, strict=True):
                tg.add_(gr.float() / (std + EPS))
                cs.add_(gr.float())
            groups.append(
                {
                    **row,
                    "zero_variance": False,
                    "grad_norm_centred": n_c,
                    "grad_norm_whitened": n_c / (std + EPS),
                    "mean_completion_tokens": float(cm.sum(1).mean()),
                }
            )
            del logits, tok_logp, grads
        for p, tg in zip(params, train_grad, strict=True):
            p.grad = tg.to(p.dtype)
        train_norm = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        opt.step()
        opt.zero_grad(set_to_none=True)
        zv = float((R.std(1) <= EPS).mean())
        steps.append(
            {
                "seed": seed,
                "step": step,
                "mean_reward": float(R.mean()),
                "zvf": zv,
                "gu": 1 - zv,
                "mean_pcd": float((R.mean(1) * (1 - R.mean(1))).mean()),
                "grad_norm_centred_sum": l2(centred_sum),
                "grad_norm_train_preclip": train_norm,
            }
        )
        print(
            f"[s{seed}] step={step} reward={R.mean():.3f} zvf={zv:.3f} |g_train|={train_norm:.4f}",
            flush=True,
        )

    out = {
        "job": "rait2027_r44_group_grad",
        "seed": seed,
        "steps": ARGS.steps,
        "groups": groups,
        "step_log": steps,
        "wall_seconds": time.time() - t0,
        "config": {
            "model": MODEL,
            "lora": {"r": 16, "alpha": 32, "targets": ["q_proj", "v_proj"]},
            "optimizer": "Adam",
            "lr": LR,
            "prompts_per_step": N_PROMPTS,
            "group_size": G,
            "max_new": MAX_NEW,
            "generation_config": model.generation_config.to_dict(),
            "temperature": 1.0,
            "top_p": 1.0,
            "advantage_train": "whitened",
            "advantage_measured": "centred",
            "loss_divisor": B,
            "grad_clip": CLIP,
            "tasks": TASKS,
            "dtype": "bfloat16 base, LoRA grads in param dtype",
            "device": torch.cuda.get_device_name(0) if DEV == "cuda" else DEV,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    del model, opt
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    out_dir = Path(ARGS.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in (int(s) for s in ARGS.seeds.split(",")):
        path = out_dir / f"group_grad_s{seed}.json"
        if path.exists():
            continue
        result = run(seed)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        os.replace(tmp, path)
        print("RESULT " + json.dumps(result), flush=True)
    print("ALL_DONE", flush=True)


main()
