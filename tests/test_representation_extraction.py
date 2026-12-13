"""Small Java counterexamples check AST and NDG semantics through the real JavaParser frontend."""
import itertools
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import java_source
from extract_promise_ast import NODE_TYPE_TO_ID, build_feature_matrix, records_to_tree
from thesis_project.features.ast_schema import FEATURE_DIM, ROLES, literal_category

_COUNTER = itertools.count()


def require_java():
    if not shutil.which("java") or not shutil.which("javac"):
        pytest.skip("A JDK is required for Java frontend integration checks")
    if not (ROOT / "build/java_analysis/lib/javaparser-core-3.28.2.jar").exists():
        pytest.skip("Run scripts/java_source.py --setup-tools first")


def write_sources(root: Path, sources: dict[str, str]) -> None:
    for name, code in sources.items():
        path = root / Path(*name.split(".")[:-1]) / f"{name.split('.')[-1]}.java"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")


def dependencies(tmp_path, body, extra=None):
    """METHOD_CALL targets of p.C, plus the analyzer's unresolved references."""
    require_java()
    sources = {
        "p.A": "package p; class A { void ping() {} B next() {return null;} }",
        "p.B": "package p; class B { void ping() {} }",
        "p.C": "package p; class C { A item; B other; " + body + " }",
    }
    sources.update(extra or {})
    root = tmp_path / f"src{next(_COUNTER)}"
    write_sources(root, sources)
    result = java_source.analyze_sources(root, f"ndg-semantics-{tmp_path.name}-{root.name}", sorted(sources),
                                         dependencies=True)
    calls = {e["target_name"] for e in result["edges"]
             if e["edge_type"] == "METHOD_CALL" and e["source_name"] == "p.C"}
    return calls, result["unresolved_dependencies"]


def test_field_shadowing_starts_at_declaration_and_ends_at_block(tmp_path):
    calls, _ = dependencies(tmp_path, "void f() { item.ping(); { B item = null; item.ping(); } item.ping(); }")
    assert calls == {"p.A", "p.B"}
    calls, _ = dependencies(tmp_path, "void f(B item) { item.ping(); }")
    assert calls == {"p.B"}


def test_explicit_this_bypasses_shadowing(tmp_path):
    calls, _ = dependencies(tmp_path, "void f(B item) { this.item.ping(); }")
    assert calls == {"p.A"}


def test_return_chain_resolves_next_receiver(tmp_path):
    calls, _ = dependencies(tmp_path, "void f() { item.next().ping(); }")
    assert calls == {"p.A", "p.B"}


def test_chained_fields_use_terminal_field_type(tmp_path):
    calls, _ = dependencies(tmp_path, "void f() { item.child.ping(); }", {"p.A": "package p; class A { B child; }"})
    assert calls == {"p.B"}


def test_block_scopes_do_not_escape(tmp_path):
    calls, _ = dependencies(tmp_path, "void f(){synchronized(this){B item=null;} item.ping();}")
    assert calls == {"p.A"}
    calls, _ = dependencies(tmp_path, "void f(){ { B item=null; } item.ping(); }")
    assert calls == {"p.A"}


def test_for_loop_variable_does_not_escape(tmp_path):
    # JavaParser's solver leaks loop variables; the analyzer renames them per loop (step 8).
    calls, _ = dependencies(tmp_path, "void f() { for(B item=null; false;) {item.ping();} item.ping(); }")
    assert calls == {"p.A", "p.B"}
    calls, _ = dependencies(tmp_path, "void f() { for(B item=null; false;) {} item.ping(); }")
    assert calls == {"p.A"}
    calls, _ = dependencies(tmp_path, "void f(java.util.List<B> xs) { for(B item: xs) {item.ping();} item.ping(); }")
    assert calls == {"p.A", "p.B"}


def test_for_each_iterable_and_nested_class_keep_their_own_scope(tmp_path):
    # The iterable is evaluated outside the loop variable's scope.
    calls, _ = dependencies(tmp_path, "void f() { for(B x: item.list()) {x.ping();} }", {
        "p.A": "package p; class A { java.util.List<B> list() {return null;} }"})
    assert calls == {"p.A", "p.B"}
    # An anonymous class field with the loop variable's name is not the loop variable.
    calls, _ = dependencies(tmp_path, "void f() { for(B item=null; false;) "
                            "{ new Runnable(){ A item; public void run(){item.ping();} }; } }")
    assert calls == {"p.A"}


def test_dependency_edges_report_how_often_they_occur(tmp_path):
    require_java()
    root = tmp_path / "multiplicity"
    write_sources(root, {"p.A": "package p; class A { void ping() {} }",
                         "p.C": "package p; class C { A a; void f() { a.ping(); a.ping(); a.ping(); } }"})
    result = java_source.analyze_sources(root, f"ndg-count-{tmp_path.name}", ["p.A", "p.C"], dependencies=True)
    counts = {(e["source_name"], e["target_name"], e["edge_type"]): e["count"] for e in result["edges"]}
    assert counts[("p.C", "p.A", "METHOD_CALL")] == 3
    assert counts[("p.C", "p.A", "FIELD_TYPE")] == 1


def test_static_import_inheritance_and_super(tmp_path):
    calls, _ = dependencies(tmp_path, "", {
        "p.A": "package p; class A { static void ping() {} }",
        "p.C": "package p; import static p.A.ping; class C {void f(){ping();}}",
    })
    assert calls == {"p.A"}
    calls, _ = dependencies(tmp_path, "", {"p.C": "package p; class C extends A { void f(){ping(); super.ping();} }"})
    assert calls == {"p.A"}


def test_nested_type_ownership_and_enum_constructor(tmp_path):
    calls, _ = dependencies(tmp_path, "void f(){new A.Inner().ping();}", {
        "p.A": "package p; class A {static class Inner {void ping(){}}}",
    })
    assert calls == {"p.A"}
    calls, _ = dependencies(tmp_path, "", {"p.C": "package p; enum C {X; C(){new B().ping();}}"})
    assert calls == {"p.B"}


def test_unresolvable_receivers_add_no_guessed_edge(tmp_path):
    calls, unresolved = dependencies(tmp_path, "void f(External item) { item.ping(); }")
    assert calls == set()
    assert unresolved


def syntax(tmp_path, code):
    """Run the production AST path (JavaParser records -> tree -> features) for class C."""
    require_java()
    root = tmp_path / f"ast{next(_COUNTER)}"
    write_sources(root, {"C": code})
    result = java_source.analyze_sources(root, f"ast-semantics-{tmp_path.name}-{root.name}", ["C"])
    nodes, edges = records_to_tree(result["graphs"][0]["nodes"])
    x, types = build_feature_matrix(nodes, edges)
    return nodes, edges, x, types


@pytest.mark.parametrize("a,b", [
    ("return a+b;", "return a-b;"),
    ("return a<b;", "return a>b;"),
    ("return a;", "return ++a;"),
    ("return 0;", "return null;"),
])
def test_ast_distinguishes_operators_and_literals(tmp_path, a, b):
    left = syntax(tmp_path, "class C { int a, b; Object f(){" + a + "} }")[2]
    right = syntax(tmp_path, "class C { int a, b; Object f(){" + b + "} }")[2]
    assert left.shape != right.shape or not np.array_equal(left, right)


def test_ast_preserves_roles_and_argument_order(tmp_path):
    nodes, edges, x, types = syntax(tmp_path, "class C {void f(){if(true) a(0,1); else b();} void a(int x,int y){} void b(){}}")
    roles = {n.role for n in nodes}
    assert {"condition", "thenStmt", "elseStmt", "arguments"} <= roles
    args = [n for n in nodes if n.role == "arguments"]
    assert [n.sibling_index for n in args] == [0, 1]
    assert x.shape[1] == FEATURE_DIM and np.isfinite(x).all()
    assert len(edges) == len(nodes) - 1
    assert all(int(x[n.node_id, 5]) == ROLES.index(n.role) for n in nodes)
    assert set(types.tolist()) <= set(NODE_TYPE_TO_ID.values())


@pytest.mark.parametrize("literal,category", [
    ("0xff", "INTEGER"), ("0x1p2", "FLOAT"), ("1L", "ONE"),
    ("1.0", "FLOAT"), ('"x"', "STRING"), ("'x'", "CHAR"), ("false", "BOOLEAN"),
])
def test_literal_categories(literal, category):
    assert literal_category(literal) == category


def test_ast_syntax_reaches_model_and_backward(tmp_path):
    import torch
    from thesis_project.models import ASTEncoderConfig, ASTGINEncoder
    torch.manual_seed(42)
    model = ASTGINEncoder(ASTEncoderConfig(
        num_node_types=len(NODE_TYPE_TO_ID), structural_feature_dim=FEATURE_DIM,
        hidden_dim=16, output_dim=8, num_layers=2, dropout=0.0,
    )).eval()
    outputs = []
    for op in ["+", "-"]:
        _, edges, x, types = syntax(tmp_path, f"class C {{ int f(){{return 1 {op} 0;}} }}")
        outputs.append(model(torch.from_numpy(x), torch.from_numpy(types), torch.tensor(edges).T))
    assert not torch.allclose(outputs[0], outputs[1])
    outputs[0].sum().backward()
    assert all(e.weight.grad is not None for e in model.syntax_embeddings)


def test_ndg_loader_requires_symbol_solver_inputs(tmp_path):
    import pandas as pd
    from ndg_common import load_base_ndgs

    index = tmp_path / "ndg.csv"
    row = {key: "unused" for key in (
        "dataset_name", "graph_json", "x_npy", "y_npy", "edge_index_npy", "edge_type_npy"
    )}
    for resolution in (None, "unsupported", "lexical_scope"):
        candidate = dict(row)
        if resolution is not None:
            candidate["resolution"] = resolution
        pd.DataFrame([candidate]).to_csv(index, index=False)
        with pytest.raises(ValueError, match="Scope-aware NDG inputs required"):
            load_base_ndgs(index, 7)
