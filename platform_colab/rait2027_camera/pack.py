"""Run inside the Colab kernel (colab exec -f pack.py), then colab download /content/rait_results.tgz."""

import subprocess

subprocess.run(
    "cd /content && tar czf rait_results.tgz rait_r1 rait_r44 r1a.log r1b.log r44.log r1a.err r1b.err r44.err",
    shell=True,
    check=True,
)
print("packed /content/rait_results.tgz")
