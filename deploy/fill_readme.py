"""Fill the README's live-demo link and held-out results from the evaluation output.

    python deploy/fill_readme.py --demo-url https://huggingface.co/spaces/<user>/warehouse-agent
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def heldout_section(summary: dict) -> str:
    e2e = summary["end_to_end"]
    rows = []
    for system in ("baseline", "agent"):
        if system not in e2e:
            continue
        s, bt = e2e[system], e2e[system]["by_type"]
        cell = lambda t: f"{bt[t]['correct']}/{bt[t]['n']}" if t in bt else "n/a"
        sql_n = sum(bt[t]["n"] for t in ("sql", "hybrid") if t in bt)
        sql_c = sum(bt[t]["correct"] for t in ("sql", "hybrid") if t in bt)
        rows.append(f"| {system} | {sql_c}/{sql_n} | {cell('sql')} | {cell('hybrid')} | {cell('docs')} | {cell('guardrail')} |")
    return ("### Held-out results\n\n20 questions written after development was finished and run once, with no changes "
            "to prompts or code afterwards ([`results/heldout_eval_report.md`](results/heldout_eval_report.md)).\n\n"
            "| System | Execution accuracy (SQL + hybrid) | SQL | Hybrid | Documents | Guardrails |\n"
            "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-url", default=None)
    args = ap.parse_args()
    path = ROOT / "README.md"
    text = path.read_text()
    if args.demo_url:
        text = text.replace("<!-- DEMO_LINK -->", f"Live demo: [{args.demo_url}]({args.demo_url}) (free tier, limited questions per day)")
    summary_path = ROOT / "results" / "heldout_eval_summary.json"
    if summary_path.exists() and "<!-- HELDOUT_RESULTS -->" in text:
        text = text.replace("<!-- HELDOUT_RESULTS -->", heldout_section(json.loads(summary_path.read_text())))
    path.write_text(text)
    print("README updated")


if __name__ == "__main__":
    main()
