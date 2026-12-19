# /// script
# dependencies = ["torch>=2.3", "transformers>=4.56", "numpy"]
# ///
"""RAIT2027 reviewer 1: Table II's four arms at an equal rollout budget.

Same open trainer as zvf-program/colab-experiments/e3_open_audit.py, which produced Table II:
Qwen2.5-0.5B-Instruct, full fine-tune, AdamW 2e-6, 3 prompts per step, G0 = 4, 2 inner epochs over
cached old log-probs with ratio clipping, a + b with a, b in [11, 60], answer after '####',
T = 1.0, top_p = 0.95, 40 new tokens. Changes, all fixed before any run:
  * every arm stops sampling at --budget rollouts (E3 stopped at 10 steps, so arms used 120 to 186);
  * fp32 master weights (E3 stepped bf16 weights at lr 2e-6);
  * --heldout-n held-out items per seed, shared by all arms, operand pairs excluded from training,
    per-item correctness kept.

  python matched_arms_job.py [--arms grpo,drgrpo,dapo,adaptive_g] [--seeds 0,1,...] [--out DIR]

Writes one JSON per (arm, seed) to --out and skips units whose JSON exists. Prints 'RESULT {json}'.
"""

import argparse
import json
import os
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class Arm:
    centre_only: bool
    clip_lo: float
    clip_hi: float
    max_resample: int
    adaptive: bool


ARMS = {
    "grpo": Arm(centre_only=False, clip_lo=0.2, clip_hi=0.2, max_resample=0, adaptive=False),
    "drgrpo": Arm(centre_only=True, clip_lo=0.2, clip_hi=0.2, max_resample=0, adaptive=False),
    "dapo": Arm(centre_only=False, clip_lo=0.2, clip_hi=0.28, max_resample=2, adaptive=False),
    "adaptive_g": Arm(centre_only=False, clip_lo=0.2, clip_hi=0.2, max_resample=0, adaptive=True),
}

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BATCH, G0, GMAX, MAX_NEW, LR, INNER = 3, 4, 10, 40, 2e-6, 2
ADAPT_WINDOW, ADAPT_THRESHOLD, ADAPT_STEP = 2, 0.4, 2
OPERANDS = (11, 60)
EVAL_BATCH = 50

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--arms", default=",".join(ARMS))
ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--budget", type=int, default=192)
ap.add_argument("--heldout-n", type=int, default=200)
ap.add_argument("--out", default="/content/rait_r1" if Path("/content").is_dir() else "rait_r1_out")
ARGS = ap.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
PAD = tok.pad_token_id


def prompt_of(a, b):
    return tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": f"Compute {a} + {b}. Reason briefly, then put the final integer after '####'.",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def parse(text):
    m = re.findall(r"-?\d+", text.split("####")[-1])
    return int(m[0]) if m else None


def heldout_pairs(seed, n):
    rng, pairs = random.Random(10_000 + seed), []
    while len(pairs) < n:
        a, b = rng.randint(*OPERANDS), rng.randint(*OPERANDS)
        if (a, b) not in pairs and (b, a) not in pairs:
            pairs.append((a, b))
    return pairs


def training_pairs(seed, excluded):
    rng = random.Random(seed)
    while True:
        a, b = rng.randint(*OPERANDS), rng.randint(*OPERANDS)
        if (a, b) not in excluded:
            yield a, b


def seq_logprob(model, pids, gen_row, grad):
    gen_row = gen_row[gen_row != PAD]
    if gen_row.numel() == 0:
        return None
    ids = torch.cat([pids, gen_row]).unsqueeze(0)
    with torch.enable_grad() if grad else torch.no_grad():
        logits = model(ids).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return lp[:, pids.shape[0] - 1 :].sum()


def gen_group(model, prompt, gold, g):
    model.eval()
    enc = tok([prompt] * g, return_tensors="pt", padding=True).to(DEV)
    with torch.no_grad():
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            max_new_tokens=MAX_NEW,
            pad_token_id=PAD,
        )
    gens = out[:, enc.input_ids.shape[1] :]
    rewards = [
        1.0 if parse(t) == gold else 0.0 for t in tok.batch_decode(gens, skip_special_tokens=True)
    ]
    pids = enc.input_ids[0]
    old = [seq_logprob(model, pids, gens[i], grad=False) for i in range(g)]
    return pids, gens, rewards, old


@torch.no_grad()
def heldout_items(model, pairs):
    model.eval()
    correct = []
    for i in range(0, len(pairs), EVAL_BATCH):
        chunk = pairs[i : i + EVAL_BATCH]
        enc = tok([prompt_of(a, b) for a, b in chunk], return_tensors="pt", padding=True).to(DEV)
        out = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW, pad_token_id=PAD)
        texts = tok.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
        correct += [int(parse(t) == a + b) for t, (a, b) in zip(texts, chunk, strict=True)]
    return correct


def advantages(rewards, arm):
    m, s = statistics.fmean(rewards), statistics.pstdev(rewards)
    if s == 0.0:
        return None
    return [r - m for r in rewards] if arm.centre_only else [(r - m) / (s + 1e-6) for r in rewards]


def clipped_loss(new_lp, old_lp, adv, arm):
    ratio = torch.exp(new_lp - old_lp.detach())
    return -torch.min(ratio * adv, torch.clamp(ratio, 1 - arm.clip_lo, 1 + arm.clip_hi) * adv)


def run(name, seed):
    arm = ARMS[name]
    t0 = time.monotonic()
    random.seed(seed)
    torch.manual_seed(seed)
    held = heldout_pairs(seed, ARGS.heldout_n)
    excluded = {p for a, b in held for p in ((a, b), (b, a))}
    draws = training_pairs(seed, excluded)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    pre = heldout_items(model, held)

    g, rollouts, updates, gen_tokens, train_tokens = G0, 0, 0, 0, 0
    traj, seen = [], set()
    while rollouts + g <= ARGS.budget:
        recent = [t["zvf"] for t in traj[-ADAPT_WINDOW:]]
        if (
            arm.adaptive
            and len(recent) == ADAPT_WINDOW
            and statistics.fmean(recent) > ADAPT_THRESHOLD
        ):
            g = min(GMAX, g + ADAPT_STEP)
        groups, slot_rewards, sampled_zero, sampled = [], [], 0, 0
        for _ in range(BATCH):
            if rollouts + g > ARGS.budget:
                break
            a, b = next(draws)
            seen.add((a, b))
            for attempt in range(arm.max_resample + 1):
                if attempt and rollouts + g > ARGS.budget:
                    break
                pids, gens, rewards, old = gen_group(model, prompt_of(a, b), a + b, g)
                rollouts += g
                sampled += 1
                gen_tokens += int((gens != PAD).sum())
                adv = advantages(rewards, arm)
                sampled_zero += adv is None
                if adv is not None:
                    break
            slot_rewards.append(rewards)
            if adv is not None:
                groups.append((pids, gens, adv, old))
        if not slot_rewards:
            break
        for _ in range(INNER):
            opt.zero_grad(set_to_none=True)
            n_terms = 0
            for pids, gens, adv, old in groups:
                for i, a_i in enumerate(adv):
                    if a_i == 0 or old[i] is None:
                        continue
                    new = seq_logprob(model, pids, gens[i], grad=True)
                    train_tokens += int((gens[i] != PAD).sum())
                    clipped_loss(new, old[i], a_i, arm).sum().backward()
                    n_terms += 1
            if n_terms:
                opt.step()
                updates += 1
        slots = len(slot_rewards)
        traj.append(
            {
                "step": len(traj) + 1,
                "G": g,
                "slots": slots,
                "zvf": (slots - len(groups)) / slots,
                "sampled_groups": sampled,
                "sampled_zero_variance": sampled_zero,
                "rollouts_cum": rollouts,
                "slot_rewards": slot_rewards,
            }
        )
        print(
            f"[{name} s{seed}] step={len(traj)} G={g} zvf={traj[-1]['zvf']:.2f} rollouts={rollouts}",
            flush=True,
        )

    post = heldout_items(model, held)
    assert not seen & excluded, "held-out operand pair reached training"
    out = {
        "job": "rait2027_r1_matched_arms",
        "arm": name,
        "seed": seed,
        "budget": ARGS.budget,
        "total_rollouts": rollouts,
        "steps": len(traj),
        "actual_updates": updates,
        "heldout_n": len(held),
        "heldout_pre": statistics.fmean(pre),
        "heldout_post": statistics.fmean(post),
        "heldout_delta": statistics.fmean(post) - statistics.fmean(pre),
        "heldout_items_pre": pre,
        "heldout_items_post": post,
        "mean_zvf": statistics.fmean(t["zvf"] for t in traj),
        "zvf_sampled": sum(t["sampled_zero_variance"] for t in traj)
        / sum(t["sampled_groups"] for t in traj),
        "final_G": g,
        "generated_tokens": gen_tokens,
        "training_tokens": train_tokens,
        "wall_seconds": time.monotonic() - t0,
        "config": {
            "model": MODEL,
            "arm": asdict(arm),
            "batch": BATCH,
            "g0": G0,
            "gmax": GMAX,
            "max_new": MAX_NEW,
            "lr": LR,
            "inner": INNER,
            "adapt_window": ADAPT_WINDOW,
            "adapt_threshold": ADAPT_THRESHOLD,
            "adapt_step": ADAPT_STEP,
            "operands": OPERANDS,
            "generation_config": model.generation_config.to_dict(),
            "temperature": 1.0,
            "top_p": 0.95,
            "dtype": "float32",
            "device": torch.cuda.get_device_name(0) if DEV == "cuda" else DEV,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "trajectory": traj,
    }
    del model, opt
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    out_dir = Path(ARGS.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ARGS.arms.split(","):
        if name not in ARMS:
            raise SystemExit(f"unknown arm {name!r}; choose from {', '.join(ARMS)}")
    for seed in (int(s) for s in ARGS.seeds.split(",")):
        for name in ARGS.arms.split(","):
            path = out_dir / f"{name}_s{seed}.json"
            if path.exists():
                continue
            result = run(name, seed)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            os.replace(tmp, path)
            print("RESULT " + json.dumps(result), flush=True)
    print("ALL_DONE", flush=True)


main()
