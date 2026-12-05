import re
from pathlib import Path

bib_file = Path(
    "/Users/arvind/Developer/agentic_repos/tinker-rl-lab/reports/project_finish_2026-10-11/thesis/references.bib"
)
content = bib_file.read_text(encoding="utf-8")

# Parse entry by entry
entries = re.split(r"\n(?=@\w+\s*\{)", content)
print(f"Total entry chunks: {len(entries)}")

issues = []

for i, raw in enumerate(entries):
    raw = raw.strip()
    if not raw or raw.startswith("%"):
        continue
    # Check entry header
    m = re.match(r"@(\w+)\s*\{\s*([^,]+),", raw)
    if not m:
        issues.append(f"Chunk {i}: Could not parse entry header: {raw[:60]}")
        continue
    etype, key = m.group(1).lower(), m.group(2).strip()
    body = raw[m.end() :].rstrip()
    if not body.endswith("}"):
        issues.append(f"Key [{key}]: Does not end with closing brace '}}'")

    # Check braces balance
    open_braces = raw.count("{")
    close_braces = raw.count("}")
    if open_braces != close_braces:
        issues.append(f"Key [{key}]: Unbalanced braces ({open_braces} open, {close_braces} close)")

    # Check fields
    # extract field = {value} or field = "value" or field = number
    field_re = re.compile(r"([a-zA-Z0-9_-]+)\s*=\s*", re.MULTILINE)
    field_names = [fm.group(1).lower() for fm in field_re.finditer(body)]
    field_counts = {}
    for fn in field_names:
        field_counts[fn] = field_counts.get(fn, 0) + 1
    for fn, count in field_counts.items():
        if count > 1:
            issues.append(f"Key [{key}]: Duplicate field '{fn}' (appears {count} times)")

    # Check required fields by entry type
    if etype == "article":
        for req in ["author", "title", "journal", "year"]:
            if req not in field_counts:
                issues.append(f"Key [{key}] (article): Missing '{req}'")
    elif etype == "inproceedings":
        for req in ["author", "title", "booktitle", "year"]:
            if req not in field_counts:
                issues.append(f"Key [{key}] (inproceedings): Missing '{req}'")
    elif etype == "misc":
        for req in ["author", "title"]:
            if req not in field_counts:
                issues.append(f"Key [{key}] (misc): Missing '{req}'")
        if "year" not in field_counts and "date" not in field_counts:
            issues.append(f"Key [{key}] (misc): Missing 'year' or 'date'")

print(f"Total issues found: {len(issues)}")
for issue in issues:
    print(" - " + issue)
