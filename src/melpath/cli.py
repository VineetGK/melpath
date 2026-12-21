"""Command line: melpath cohort | slides | evaluate | attention | cptac | external."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(prog="melpath", description=__doc__)
    ap.add_argument("step", choices=["cohort", "slides", "evaluate", "attention", "cptac", "external"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.step == "cohort":
        from .cohort import build
        print(json.dumps(build(a.data), indent=1))
    elif a.step == "slides":
        from .cohort import load
        from .slides import extract
        s = load(a.data, "slides", None)
        s = s[s["patient_id"].isin(load(a.data, "patients").index)]
        r = extract(s, a.data, a.workers)
        (a.data / "slide_failures.json").write_text(json.dumps(r["failed"], indent=1))
        print({**r, "failed": len(r["failed"])})
    elif a.step == "attention":
        from .evaluate import Dataset
        from .figures import attention_figure
        attention_figure(Dataset(a.data), a.data, a.out)
    elif a.step == "cptac":
        from .cptac import extract
        extract(a.data)
    elif a.step == "external":
        from .cptac import evaluate
        evaluate(a.data, a.out)
    else:
        from .evaluate import run
        run(a.data, a.out)


if __name__ == "__main__":
    main()
