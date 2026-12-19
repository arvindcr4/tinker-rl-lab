"""Run inside the Colab kernel (colab exec -f pack.py), then colab download /content/rait_results.tgz."""

import glob
import subprocess

logs = sorted(
    glob.glob("/content/r1?.log") + glob.glob("/content/r1?.err") + glob.glob("/content/r44.*")
)
subprocess.run(
    ["tar", "czf", "/content/rait_results.tgz", "-C", "/content", "rait_r1", "rait_r44"]
    + [f.removeprefix("/content/") for f in logs],
    check=True,
)
print("packed /content/rait_results.tgz", len(logs), "logs")
