"""Command-line interface for HireMatch AI.

Examples:
    python app.py --cli --resume data/samples/resume_ml_student.txt --jd data/samples/jd_ml_intern.txt
    python app.py --cli --resume r.txt --jd j.txt --json
    python app.py --cli --sample
    python app.py --cli --stdin   # Interactive paste mode
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hirematch.config import SAMPLES_DIR
from hirematch.io_utils import read_document_text
from hirematch.pipeline import HireMatchPipeline
from hirematch.schemas import CompatibilityResult


def format_report(result: CompatibilityResult) -> str:
    """Format a CompatibilityResult into a crisp, readable terminal report."""
    lines: list[str] = []
    bar_width = 28
    filled = int(round((result.compatibility_score / 100.0) * bar_width))
    bar = "#" * filled + "-" * (bar_width - filled)

    lines.append("=" * 68)
    lines.append("  HireMatch AI — Resume & Job Compatibility Report")
    lines.append("=" * 68)
    lines.append(f"  Candidate : {result.candidate.title or 'Resume'}")
    lines.append(f"  Target JD : {result.job.title or 'Job Description'}")
    lines.append(f"  Score     : [{bar}] {result.compatibility_score:.1f} / 100  ({result.band})")
    lines.append("")
    lines.append(f"  Summary   : {result.explanation_summary}")
    lines.append("")
    lines.append("-" * 68)
    lines.append("  Compatibility Breakdown")
    lines.append("-" * 68)
    for f in result.factors:
        lines.append(
            f"  {f.name:<26} {f.weight*100:>4.0f}% wt | {f.score_out_of_100:>5.1f}/100 | +{f.weighted_points:>5.2f} pts"
        )
        lines.append(f"    -> {f.detail}")

    gap = result.gap_report
    lines.append("")
    lines.append("-" * 68)
    lines.append("  Skill Gap Analysis")
    lines.append("-" * 68)
    lines.append(
        f"  Required Coverage  : {gap.required_coverage * 100:.0f}% "
        f"({len(gap.matched_required)}/{len(gap.matched_required) + len(gap.missing_required)})"
    )
    lines.append(f"  Matched Required   : {', '.join(gap.matched_required) or 'None'}")
    lines.append(f"  Missing Required   : {', '.join(gap.missing_required) or 'None'}")
    if gap.matched_preferred or gap.missing_preferred:
        lines.append(
            f"  Preferred Coverage : {gap.preferred_coverage * 100:.0f}% "
            f"({len(gap.matched_preferred)}/{len(gap.matched_preferred) + len(gap.missing_preferred)})"
        )
        lines.append(f"  Matched Preferred  : {', '.join(gap.matched_preferred) or 'None'}")
        lines.append(f"  Missing Preferred  : {', '.join(gap.missing_preferred) or 'None'}")

    if gap.learning_priorities:
        lines.append("")
        lines.append("-" * 68)
        lines.append("  Suggested Learning Priorities")
        lines.append("-" * 68)
        for idx, item in enumerate(gap.learning_priorities[:8], start=1):
            lines.append(
                f"  {idx}. [{item.priority_level:<6} | {item.priority_score:>4.1f}] "
                f"{item.skill} ({item.requirement_type}, {item.category})"
            )
            lines.append(f"     Why    : {item.reason}")
            lines.append(f"     Action : {item.suggested_action}")

    lines.append("")
    lines.append("-" * 68)
    lines.append("  Extracted Entities & Profile Snapshot")
    lines.append("-" * 68)
    lines.append(f"  Candidate Exp (yrs): {result.candidate.experience_years:g}")
    lines.append(f"  Candidate Degrees  : {', '.join(result.candidate.entities.get('degrees', [])) or 'Unspecified'}")
    lines.append(f"  Total Skills Found : {len(result.candidate.skills)} (candidate) / {len(result.job.skills)} (job)")
    if result.candidate.entities.get("certifications"):
        lines.append(f"  Certifications     : {', '.join(result.candidate.entities['certifications'])}")
    lines.append("=" * 68)
    return "\n".join(lines)


def _read_multiline_prompt(label: str) -> str:
    print(f"\nPaste {label} below. Enter a single line containing END when finished:")
    buf: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        buf.append(line)
    return "\n".join(buf)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hirematch",
        description="HireMatch AI — NLP & ML Resume–Job Matcher, Skill Gap Analyzer, and Scorer.",
    )
    parser.add_argument("--resume", type=Path, help="Path to resume file (.txt, .md, optional .pdf/.docx).")
    parser.add_argument("--jd", type=Path, help="Path to job description file (.txt, .md, optional .pdf/.docx).")
    parser.add_argument("--sample", action="store_true", help="Run using bundled sample ML student resume & intern JD.")
    parser.add_argument("--stdin", action="store_true", help="Interactively paste resume and job description.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output instead of text report.")
    parser.add_argument("--output", type=Path, help="Optional file path to save the output report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.sample:
        resume_text = read_document_text(SAMPLES_DIR / "resume_ml_student.txt")
        jd_text = read_document_text(SAMPLES_DIR / "jd_ml_intern.txt")
    elif args.stdin:
        resume_text = _read_multiline_prompt("the RESUME text")
        jd_text = _read_multiline_prompt("the JOB DESCRIPTION text")
    elif args.resume and args.jd:
        resume_text = read_document_text(args.resume)
        jd_text = read_document_text(args.jd)
    else:
        parser.error("Provide --resume and --jd, or use --sample / --stdin.")
        return 2

    if not resume_text.strip() or not jd_text.strip():
        print("Error: Both resume and job description text must be non-empty.", file=sys.stderr)
        return 1

    pipeline = HireMatchPipeline()
    result = pipeline.match(resume_text, jd_text)
    rendered = json.dumps(result.to_dict(), indent=2) if args.json else format_report(result)

    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
