import re
from pathlib import Path

thesis_dir = Path(
    "/Users/arvind/Developer/agentic_repos/tinker-rl-lab/reports/project_finish_2026-10-11/thesis"
)

bib_file = thesis_dir / "references.bib"
with open(bib_file, "r", encoding="utf-8") as f:
    bib_text = f.read()

bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,]+),", bib_text))
print(f"Total keys in references.bib: {len(bib_keys)}")

used_keys = set()

# In pandoc markdown, citations are [@key] or [@key1; @key2] or @key
for md in sorted(thesis_dir.glob("*.md")):
    text = md.read_text(encoding="utf-8")
    # Match [@key] or [@key; ...]
    for block in re.findall(r"\[([^\]]*@[^\]]+)\]", text):
        for k in re.findall(r"@([a-zA-Z0-9_\-\:]+)", block):
            used_keys.add((k.strip(), md.name))
    # Match inline citations e.g. "@shao2024deepseekmath"
    for k in re.findall(r"(?<![a-zA-Z0-9_])@([a-zA-Z][a-zA-Z0-9_\-\:]+)", text):
        if (
            "." in k
            or k.startswith("http")
            or k in ("sub", "table", "fig", "sec", "ref", "label", "eq")
        ):
            continue
        used_keys.add((k.strip(), md.name))

tex_cite_re = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])?\{([^}]+)\}")
for tex in sorted(thesis_dir.glob("*.tex")):
    text = tex.read_text(encoding="utf-8")
    for m in tex_cite_re.finditer(text):
        for k in m.group(1).split(","):
            used_keys.add((k.strip(), tex.name))

print(f"Total distinct (key, source) pairs: {len(used_keys)}")

missing = []
for k, src in sorted(used_keys):
    if k not in bib_keys:
        missing.append((k, src))

print(f"Keys cited but missing from references.bib: {len(missing)}")
for k, src in missing:
    print(f"  MISSING: [{k}] in {src}")

# Also check keys in references.bib that are NEVER cited
cited_keys = {k for k, src in used_keys}
unused = sorted(bib_keys - cited_keys)
print(f"Keys in references.bib not cited anywhere in thesis: {len(unused)}")
for k in unused:
    print(f"  UNUSED: [{k}]")
