"""
Minimal CLI for the TRIBE v2 e-learning pipeline.

Usage examples:
  tribe2 analyze path/to/lesson.mp4 --subject "Intro to Python"
  tribe2 compare video_a.mp4 video_b.mp4 --objective "Write a for-loop from memory"
  tribe2 curriculum --load-scores scores.json
"""

from __future__ import annotations

import argparse
import json
import sys


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tribe2",
        description="TRIBE v2 E-Learning Cognitive Load Optimization Pipeline",
    )
    parser.add_argument(
        "--cache-folder", default="./cache",
        help="Directory for TRIBE v2 model checkpoint caching (default: ./cache)",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Disable LLM qualitative analysis (quantitative scores only)",
    )
    parser.add_argument(
        "--indent", type=int, default=2,
        help="JSON output indentation (default: 2)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ── analyze ─────────────────────────────────────────────────────────────
    analyze_p = sub.add_parser("analyze", help="Analyze a single content variant")
    analyze_p.add_argument("file", help="Path to .mp4 / .wav / .txt content file")
    analyze_p.add_argument("--subject", default="", help="Course subject / topic")
    analyze_p.add_argument("--format", default="", dest="fmt", help="Content format description")
    analyze_p.add_argument("--output", default="-", help="Output file path (default: stdout)")

    # ── compare ─────────────────────────────────────────────────────────────
    compare_p = sub.add_parser("compare", help="A/B compare two content variants")
    compare_p.add_argument("file_a", help="Path to Variant A")
    compare_p.add_argument("file_b", help="Path to Variant B")
    compare_p.add_argument("--objective", default="", help="Target learning objective")
    compare_p.add_argument("--output", default="-", help="Output file path (default: stdout)")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    from tribe_2.pipeline import ELearningOptimizationPipeline  # noqa: PLC0415

    pipeline = ELearningOptimizationPipeline(
        cache_folder=args.cache_folder,
        use_llm=not args.no_llm,
    )

    if args.command == "analyze":
        metadata = {}
        if args.subject:
            metadata["subject"] = args.subject
        if args.fmt:
            metadata["format"] = args.fmt
        result = pipeline.analyze_variant(args.file, metadata=metadata)

    elif args.command == "compare":
        result = pipeline.compare_variants(
            file_a=args.file_a, meta_a={},
            file_b=args.file_b, meta_b={},
            objective=args.objective,
        )

    else:
        parser.print_help()
        sys.exit(1)

    output_str = json.dumps(result, indent=args.indent, default=str)
    if args.output == "-":
        print(output_str)
    else:
        from pathlib import Path  # noqa: PLC0415
        Path(args.output).write_text(output_str, encoding="utf-8")
        print(f"Report written to {args.output}", file=sys.stderr)
