"""Run inside the Colab kernel (colab exec -f launch.py). Starts each job unless it is already running."""

import subprocess

JOBS = {
    "r1a": "python matched_arms_job.py --seeds 0,1,2,3,4",
    "r1b": "python matched_arms_job.py --seeds 5,6,7,8,9",
    "r44": "python group_grad_job.py",
}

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
