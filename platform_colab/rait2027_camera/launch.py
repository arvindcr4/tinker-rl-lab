"""Run inside the Colab kernel (colab exec -f launch.py). Starts each job unless it is already running."""

import subprocess

GPU_MIB = int(
    subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.split()[0]
)
# One fp32 R1 process used 11.3 GB on an L4 (22.5 GB), so two plus R4.4 do not fit and a small GPU runs R1 as one process.
R1 = (
    {"r1a": "0,1,2,3,4", "r1b": "5,6,7,8,9"}
    if GPU_MIB >= 40_000
    else {"r1a": "0,1,2,3,4,5,6,7,8,9"}
)
JOBS = {name: f"python matched_arms_job.py --seeds {seeds}" for name, seeds in R1.items()}
JOBS["r44"] = "python group_grad_job.py"
print("gpu MiB", GPU_MIB)

for name, cmd in JOBS.items():
    if subprocess.run(["pgrep", "-f", cmd], capture_output=True).returncode == 0:
        print("already running", name)
        continue
    subprocess.Popen(
        [
            "nohup",
            "bash",
            "-c",
            f"cd /content && {cmd} > {name}.log 2> {name}.err; echo EXIT=$? >> {name}.log",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print("started", name)
