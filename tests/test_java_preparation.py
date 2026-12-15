"""Source and bytecode counterexamples exercise the actual Java frontends."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import java_source
from preprocess_promise import (
    METRIC_COLUMNS, ProjectSpec, build_source_index, load_raw_projects,
    map_class_to_file, preprocess_frames, validate_project_frame, write_outputs,
)


def frame(names, bugs):
    return pd.DataFrame({"name": names, "bug": bugs, **{c: np.zeros(len(names)) for c in METRIC_COLUMNS}})


@pytest.mark.parametrize("labels", [[0, np.nan], [0, "bad"], [0, -1], [0, .5], [0, np.inf]])
def test_missing_or_invalid_labels_cannot_become_clean(labels):
    with pytest.raises(ValueError, match="bug labels"):
        validate_project_frame("sample", frame(["p.A", "p.B"], labels))


def require_java():
    if not shutil.which("java") or not shutil.which("javac"):
        pytest.skip("A JDK is required for Java frontend integration checks")
    if not (ROOT / "build/java_analysis/lib/javaparser-core-3.28.2.jar").exists():
        pytest.skip("Run scripts/java_source.py --setup-tools first")


def test_declaration_mapping_and_class_scoped_ast(tmp_path):
    require_java()
    source = tmp_path / "Main.java"
    source.write_text("package p; public class Main { void mainOnly() {} class Inner {} }\n"
                      "class Secondary { void secondaryOnly() {} }", encoding="utf-8")
    qualified, simple = build_source_index(tmp_path, "mapping-integration")
    for name in ["p.Main", "p.Secondary", "p.Main.Inner", "p.Main$Inner"]:
        assert map_class_to_file(name, qualified, simple)[0] == str(source)
    assert map_class_to_file("p.Main.DoesNotExist", qualified, simple)[0] is None
    result = java_source.analyze_sources(tmp_path, "mapping-integration", ["p.Main", "p.Secondary"])
    graphs = {g["name"]: g["nodes"] for g in result["graphs"]}
    assert "secondaryOnly" in {n["text_hint"] for n in graphs["p.Secondary"]}
    assert "mainOnly" not in {n["text_hint"] for n in graphs["p.Secondary"]}
    assert all(d["begin_line"] > 0 for d in result["declarations"])


def test_legacy_identifiers_and_super_field_parse_without_source_rewriting(tmp_path, monkeypatch):
    require_java()
    monkeypatch.setattr(java_source, "project_config", lambda _: {"language_level": "JAVA_1_4"})
    (tmp_path / "A.java").write_text(
        "class Base {int x;} class A extends Base {void f(){java.util.Enumeration enum=null; int n=super.x;}}")
    result = java_source.analyze_sources(tmp_path, "legacy-integration", ["A"])
    assert result["files"][0]["parse_ok"]
    assert "enum" in {n["text_hint"] for n in result["graphs"][0]["nodes"]}
    assert result["declarations"][0]["begin_line"] == 1


def test_invalid_source_cannot_supply_an_ast(tmp_path):
    require_java()
    (tmp_path / "Bad.java").write_text("class Bad {void broken( }")
    result = java_source.analyze_sources(tmp_path, "invalid-integration", ["Bad"])
    assert not result["files"][0]["parse_ok"]
    assert result["graphs"] == []
    assert result["declarations"] == []


def test_symbol_solver_respects_shadowing_inheritance_and_secondary_classes(tmp_path):
    require_java()
    (tmp_path / "A.java").write_text("package p; class A {void ping(){}} class B {void ping(){}}")
    (tmp_path / "C.java").write_text(
        "package p; class C extends A {A item; void f(B item){item.ping(); this.item.ping(); super.ping();}}")
    result = java_source.analyze_sources(tmp_path, "symbol-integration", ["p.A", "p.B", "p.C"], dependencies=True)
    calls = {(e["source_name"], e["target_name"]) for e in result["edges"] if e["edge_type"] == "METHOD_CALL"}
    assert calls == {("p.C", "p.A"), ("p.C", "p.B")}
    assert not result["unresolved_dependencies"]


def test_real_cfg_and_non_executable_interface_are_distinguished(tmp_path):
    require_java()
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "A.java").write_text("package p; class A { int f(int x){if(x>0)return 1; return 0;} }")
    (sources / "I.java").write_text("package p; interface I {void f();}")
    csv = tmp_path / "sample.csv"
    frame(["p.A", "p.I"], [1, 0]).to_csv(csv, index=False)
    specs = [ProjectSpec("cfg-integration", csv, sources)]
    results = preprocess_frames(specs, load_raw_projects(specs), "none", "project")
    output = tmp_path / "outputs"
    write_outputs(results, output, "none")
    cfg = output / "promise/cfg"
    subprocess.run([sys.executable, str(ROOT / "scripts/extract_promise_cfg.py"),
                    "--input-csv", str(output / "promise/promise_preprocessed_log1p.csv"),
                    "--preprocess-summary", str(output / "promise/promise_preprocess_summary.json"),
                    "--output-dir", str(cfg), "--build-dir", str(tmp_path / "bytecode")], check=True, capture_output=True)
    index = pd.read_csv(cfg / "graph_index.csv")
    assert index.name.tolist() == ["p.A"]
    unavailable = pd.read_csv(cfg / "unavailable_views.csv")
    assert unavailable.name.tolist() == ["p.I"]
    assert unavailable.reason.tolist() == ["no_executable_bytecode"]
    vocab = json.loads((cfg / "edge_type_vocab.json").read_text())
    names = {i: name for name, i in vocab.items()}
    edge_types = {names[int(t)] for t in np.load(index.edge_type_npy.iloc[0])}
    assert edge_types >= {"CFG_BRANCH_TRUE", "CFG_BRANCH_FALSE", "CFG_RETURN"}
    summary = json.loads((cfg / "cfg_summary.json").read_text())
    assert summary["parse_failure_details"] == [] and summary["validation_issue_details"] == []
    # Only tensors are written per class; there are no per-class JSON copies.
    assert "graph_json" not in index and not (cfg / "graphs").exists()
    assert not (output / "cfg-integration").exists()  # no per-project preprocessing folder


def test_incomplete_or_stale_preparation_cannot_enter_training(tmp_path):
    from ndg_common import load_base_ndgs

    directory = tmp_path / "promise/ndg"
    directory.mkdir(parents=True)
    index = directory / "graph_index.csv"
    pd.DataFrame([dict(dataset_name="sample", graph_json="unused", x_npy="unused", y_npy="unused",
                       edge_index_npy="unused", edge_type_npy="unused", resolution="javaparser_symbol_solver")]).to_csv(index, index=False)
    with pytest.raises(ValueError, match="Audited preparation required"):
        load_base_ndgs(index, 7)
    quality = directory.parent / "quality/data_quality.json"
    quality.parent.mkdir()
    quality.write_text(json.dumps({"ready_for_training": False}))
    with pytest.raises(ValueError, match="preparation is incomplete"):
        load_base_ndgs(index, 7)
    quality.write_text(json.dumps({"ready_for_training": True, "input_sha256": {str(index): "wrong"}}))
    with pytest.raises(ValueError, match="Data changed since"):
        load_base_ndgs(index, 7)
