"""Classic metric-only baselines: same splits, training rows only, summarizer-compatible output."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import classic_baselines
import run_seeds


def make_inputs(tmp_path, flip_test_labels=False):
    rng = np.random.default_rng(0)
    features = [f"m{i}" for i in range(4)]
    names = [f"c{i}" for i in range(60)]
    labels = np.array([0, 1] * 30)
    x = rng.normal(size=(60, 4)) + labels[:, None]
    x[3, 1] = np.nan  # a missing metric is imputed, not dropped
    data_root = tmp_path / "data"
    (data_root / "ndg").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(dataset_name="p", name=names, bug=labels, **{f: x[:, i] for i, f in enumerate(features)})
                 ).to_csv(data_root / "promise_preprocessed_log1p.csv", index=False)
    (data_root / "ndg" / "feature_names.json").write_text(json.dumps(features))
    parts = np.array(["train"] * 36 + ["validation"] * 12 + ["test"] * 12)
    split_labels = labels.copy()
    if flip_test_labels:
        split_labels[parts == "test"] = 1 - split_labels[parts == "test"]
    seed_dir = tmp_path / f"splits{int(flip_test_labels)}" / "seed_7"
    (seed_dir / "projects" / "p").mkdir(parents=True)
    (seed_dir / "summary.json").write_text("{}")
    pd.DataFrame(dict(dataset_name="p", name=names, split=parts, label=split_labels)).to_csv(
        seed_dir / "projects" / "p" / "split.csv", index=False)
    return data_root, seed_dir.parent


def test_outputs_match_the_run_layout_and_ignore_test_labels(tmp_path):
    data_root, splits = make_inputs(tmp_path)
    out = tmp_path / "out"
    classic_baselines.main(["--splits-root", str(splits), "--output-root", str(out), "--data-root", str(data_root)])
    for model in classic_baselines.MODELS:
        run = out / model / "seed_7"
        metrics = pd.read_csv(run / "metrics.csv")
        assert metrics.project.tolist() == ["p"] and metrics.test.iloc[0] == 12
        assert set(run_seeds.METRICS) <= set(metrics.columns)
        predictions = pd.read_csv(run / "projects" / "p" / "predictions.csv")
        assert len(predictions) == 12 and predictions.prediction.eq(predictions.probability >= 0.5).all()
        # Same split file as the GNN run, so summarize() treats them as matched.
        assert run_seeds.split_fingerprint(run) == run_seeds.split_fingerprint(splits / "seed_7")
        assert 7 in run_seeds.load_group(out / model)

    data_root2, splits_flipped = make_inputs(tmp_path, flip_test_labels=True)
    out2 = tmp_path / "out2"
    classic_baselines.main(["--splits-root", str(splits_flipped), "--output-root", str(out2),
                            "--data-root", str(data_root2)])
    for model in classic_baselines.MODELS:
        a = pd.read_csv(out / model / "seed_7" / "projects" / "p" / "predictions.csv")
        b = pd.read_csv(out2 / model / "seed_7" / "projects" / "p" / "predictions.csv")
        np.testing.assert_allclose(a.probability, b.probability, atol=1e-12)  # test labels never train the model
