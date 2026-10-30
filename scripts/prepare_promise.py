#!/usr/bin/env python3
"""Prepare source-mapped metrics and all three graph views, then audit alignment."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-root", type=Path, default=Path("projects"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.output_root.resolve()
    combined = output / "promise"
    quality = combined / "quality"
    quality.mkdir(parents=True, exist_ok=True)
    report = quality / "data_quality.json"
    report.write_text(json.dumps({"ready_for_training": False, "reason": "Preparation in progress"}))
    (quality / "data_quality.md").write_text("# Dataset preparation audit\n\nPreparation is in progress. Training readiness has not been established.\n")
    commands = [
        ["preprocess_promise.py", "--projects-root", str(args.projects_root.resolve()), "--output-root", str(output)],
        ["extract_promise_ast.py", "--input-csv", str(combined / "promise_preprocessed_log1p.csv"),
         "--preprocess-summary", str(combined / "promise_preprocess_summary.json"), "--output-dir", str(combined / "ast")],
        ["extract_promise_cfg.py", "--input-csv", str(combined / "promise_preprocessed_log1p.csv"),
         "--preprocess-summary", str(combined / "promise_preprocess_summary.json"), "--output-dir", str(combined / "cfg")],
        ["extract_promise_ndg.py", "--input-csv", str(combined / "promise_preprocessed_log1p.csv"),
         "--preprocess-summary", str(combined / "promise_preprocess_summary.json"), "--output-dir", str(combined / "ndg")],
        ["audit_promise_data.py", "--output-root", str(output)],
    ]
    for command in commands:
        print(f"Running {command[0]}", flush=True)
        try:
            subprocess.run([sys.executable, str(repo / "scripts" / command[0]), *command[1:]], cwd=repo, check=True)
        except subprocess.CalledProcessError as error:
            report.write_text(json.dumps({"ready_for_training": False, "failed_stage": command[0]}))
            raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
