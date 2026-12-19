"""Run inside the Colab kernel (colab exec -f poll.py)."""

import glob
import subprocess

for name in ("r1a", "r1b", "r44"):
    sh = f"grep -v ^RESULT /content/{name}.log | tail -n 2; grep -c Traceback /content/{name}.err"
    print(
        name,
        subprocess.run(sh, shell=True, capture_output=True, text=True)
        .stdout.strip()
        .replace("\n", " | "),
    )
print("r1 units", len(glob.glob("/content/rait_r1/*.json")), "of 40")
print("r44 units", len(glob.glob("/content/rait_r44/*.json")), "of 5")
