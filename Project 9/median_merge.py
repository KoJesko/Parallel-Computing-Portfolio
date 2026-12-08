"""median_merge.py OUT TITLE RUN1 RUN2 ... -- per-value median of several runs of one program.

The lab programs print the same lines on every run; only the measured numbers change. For
each line, if every run has the same text around its numbers, each number is replaced by
the median of that number over the runs, printed in the original format (decimals,
scientific notation, column width). Lines whose text differs between runs (rare) are
copied from the first run. The raw runs stay untouched in results/raw/.
"""
import re
import statistics
import sys

NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def fmt_like(template, value):
    """Format value the way the token `template` was formatted."""
    if "e" in template.lower():
        mant = template.lower().split("e")[0]
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        s = f"{value:.{decimals}e}"
    elif "." in template:
        s = f"{value:.{len(template.split('.')[1])}f}"
    else:
        s = str(int(round(value)))
    return s


def merge_line(lines):
    skeletons = [NUM.sub("#", ln.replace(" ", "")) for ln in lines]
    if len(set(skeletons)) != 1:
        return lines[0]
    tokens = [NUM.findall(ln) for ln in lines]
    if any(len(t) != len(tokens[0]) for t in tokens):
        return lines[0]
    out, pos = [], 0
    for i, m in enumerate(NUM.finditer(lines[0])):
        tok = m.group(0)
        column = [t[i] for t in tokens]
        if len(set(column)) == 1:
            new = tok                                    # constant: keep exactly as printed
        else:
            new = fmt_like(tok, statistics.median(float(v) for v in column))
        # keep column alignment: absorb width changes into the spaces before the token
        start = m.start()
        lead = len(lines[0][pos:start]) - len(lines[0][pos:start].rstrip(" "))
        pre = lines[0][pos:start]
        if len(new) != len(tok) and lead > 0:
            pre = pre.rstrip(" ") + " " * max(1, lead - (len(new) - len(tok)))
        out.append(pre + new)
        pos = m.end()
    out.append(lines[0][pos:])
    return "".join(out)


def main():
    out_path, title, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    texts = [open(r).read().splitlines() for r in runs]
    n = min(len(t) for t in texts)
    merged = [merge_line([t[i] for t in texts]) for i in range(n)]
    if any(len(t) != n for t in texts):
        merged += texts[0][n:]
    with open(out_path, "w") as f:
        f.write(f"### command: {title}\n")
        f.write("\n".join(merged) + "\n")


if __name__ == "__main__":
    main()
