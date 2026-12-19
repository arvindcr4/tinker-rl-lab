# RAIT2027 camera-ready: Colab runs

Two jobs for the reviewer items in section C of
`outputs/PES_Conference_Submissions_2026-09-25/RAIT2027/REVISION_CHECKLIST.md`. The design and the analysis are fixed in
`PREREGISTRATION.md` (hash in `PREREGISTRATION.sha256`). Commit that file before any full run.

| Job | Reviewer item | Units | Smoke on an L4 |
|---|---|---|---|
| `matched_arms_job.py` | R1: Table II at equal compute | 4 arms x 10 seeds, 192 rollouts each | 13-17 s per unit at 24 rollouts and 10 held-out items |
| `group_grad_job.py` | R4.4: real-gradient check of T3 | 5 seeds x 40 steps x 16 groups | 22 s for 3 steps |

Extrapolating from the smoke (not measured), the full runs take under an hour on one A100 with `launch.py`. On a GPU under
40 GB (an L4), `launch.py` runs R1 as one process over all ten seeds, because two fp32 fine-tunes plus R4.4 would likely
exceed its memory.

Both jobs run on the stock Colab image (torch 2.14, transformers 5.24 and peft 0.22 were preinstalled on 2026-12-19). Each
writes one JSON per unit and skips units already written, so a relaunch after a disconnect resumes where it stopped.

## Launch (one session; A100 if Colab has one, else L4)

```bash
cd platform_colab/rait2027_camera
colab new -s rait --gpu A100
colab upload -s rait matched_arms_job.py /content/matched_arms_job.py
colab upload -s rait group_grad_job.py /content/group_grad_job.py
colab exec -s rait -f launch.py
```

`launch.py` starts R4.4 and R1 in the background: on 40 GB or more, R1 seeds 0-4 and 5-9 as two processes. Each R1 process runs all four arms of its seeds
on the same GPU, as the pre-registration requires. Poll and fetch:

```bash
colab exec -s rait -f poll.py
colab exec -s rait -f pack.py && colab download -s rait /content/rait_results.tgz results/rait_results.tgz
tar xzf results/rait_results.tgz -C results && colab stop -s rait
uv run analyze.py results/ --out results/analysis.json
```

To split across Colab accounts, run `matched_arms_job.py --seeds 0,1,2` on one and `--seeds 3,4,5` on another. Never
split one seed's arms across GPU types.
