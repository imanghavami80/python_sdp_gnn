"""Multi-seed aggregation: equal-project then equal-seed means, paired differences."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_seeds


def project_metrics(f1_by_project, brier=0.2):
    rows = []
    for project, f1 in f1_by_project.items():
        row = {"project": project}
        for metric in run_seeds.METRICS:
            row[metric] = brier if metric == "brier_score" else f1
        rows.append(row)
    return pd.DataFrame(rows)


def test_project_macro_then_seed_mean_and_paired_difference():
    groups = {
        "base": {1: project_metrics({"a": 0.5, "b": 0.7}), 2: project_metrics({"a": 0.6, "b": 0.8})},
        "new": {1: project_metrics({"a": 0.6, "b": 0.8}, brier=0.1),
                2: project_metrics({"a": 0.5, "b": 0.7}, brier=0.3),
                3: project_metrics({"a": 1.0, "b": 1.0})},
    }
    summary = run_seeds.summarize_groups(groups, reference="base")
    assert summary["seeds"] == [1, 2]  # seed 3 lacks a baseline run
    assert summary["missing_seeds"]["base"] == [3]
    assert summary["groups"]["base"]["mean"]["f1"] == pytest.approx(0.65)
    assert summary["groups"]["base"]["per_seed"]["1"]["f1"] == pytest.approx(0.6)
    assert summary["groups"]["new"]["per_project_mean"]["a"]["f1"] == pytest.approx(0.55)
    paired = summary["paired_vs_reference"]["new"]
    assert paired["f1"]["mean_difference"] == pytest.approx(0.0)
    assert (paired["f1"]["seeds_better"], paired["f1"]["seeds_worse"]) == (1, 1)
    # A lower Brier score counts as better.
    assert (paired["brier_score"]["seeds_better"], paired["brier_score"]["seeds_worse"]) == (1, 1)
    text = run_seeds.markdown(summary, "t")
    assert "| f1 | 0.6500 (0.0707) | 0.6500 (0.0707) |" in text


def test_mismatched_projects_are_rejected():
    groups = {"a": {1: project_metrics({"x": 0.5})}, "b": {1: project_metrics({"y": 0.5})}}
    with pytest.raises(ValueError):
        run_seeds.summarize_groups(groups, reference=None)


def test_seed_presets():
    assert run_seeds.parse_seeds("dev") == list(run_seeds.DEV_SEEDS)
    assert run_seeds.parse_seeds("1,2") == [1, 2]
    assert not set(run_seeds.DEV_SEEDS) & set(run_seeds.FINAL_SEEDS)


def test_runner_options_before_double_dash_are_not_forwarded():
    args = run_seeds.parse_args(["run", "--root", "x", "--reuse-upstream-root", "y", "--seeds", "1",
                                 "--", "--threshold", "fixed"])
    assert str(args.reuse_upstream_root) == "y" and args.seeds == [1]
    assert args.extra == ["--threshold", "fixed"]
    assert run_seeds.parse_args(["run", "--root", "x"]).extra == []


def test_statistical_helpers():
    assert run_seeds.cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    assert run_seeds.cliffs_delta([1, 2], [1, 2]) == 0.0
    assert run_seeds.delta_magnitude(0.1) == 'negligible' and run_seeds.delta_magnitude(-0.5) == 'large'
    assert run_seeds.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_paired_tests_orientation_and_holm():
    rng = np.random.default_rng(0)
    projects = [f'p{i}' for i in range(6)]
    def group(shift):
        return {s: pd.DataFrame(dict(project=projects, f1=rng.random(6)*0.01 + .5 + shift, mcc=.3 + shift,
                                     pr_auc=.6, roc_auc=.7, brier_score=.2 - shift)) for s in (1, 2, 3)}
    groups = {'ref': group(0.), 'better': group(0.1), 'same': group(0.)}
    tests = run_seeds.paired_tests(groups, 'ref', [1, 2, 3])
    assert tests['better']['f1']['cliffs_delta'] == 1.0 and tests['better']['f1']['wilcoxon_p_holm'] < 0.01
    assert tests['better']['brier_score']['cliffs_delta'] == 1.0  # lower Brier counts as better
    assert tests['same']['pr_auc']['wilcoxon_p'] == 1.0 and tests['same']['pr_auc']['magnitude'] == 'negligible'
