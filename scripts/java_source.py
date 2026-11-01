"""Pinned, strict JavaParser frontend shared by preprocessing and graph extraction.

The cache key includes source bytes, language level, analyzer code and libraries.
No recovery tree or guessed declaration is accepted as a successful parse.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

from artifact_download import open_url

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build/java_analysis"
ARTIFACTS = {
    "com/github/javaparser/javaparser-core/3.28.2/javaparser-core-3.28.2.jar": "b5499a3b1c40b16c0671fabe478c9aafeab38160c6fde74a6c13f42d86716ecd",
    "com/github/javaparser/javaparser-symbol-solver-core/3.28.2/javaparser-symbol-solver-core-3.28.2.jar": "4cb097c0834427939c01f4169dd0bab20068673913341c5b6db27be1a7445098",
    "org/javassist/javassist/3.31.0-GA/javassist-3.31.0-GA.jar": "44b6b900ca352f4a0048e9428efab16582a014e10f8f65b4e58f5136c704624e",
    "com/google/guava/guava/33.6.0-jre/guava-33.6.0-jre.jar": "dc573e1fca4fd5454f4a5fd3d7da2df03002876a4175bafc14a95980dd7713b3",
    "com/google/guava/failureaccess/1.0.3/failureaccess-1.0.3.jar": "cbfc3906b19b8f55dd7cfd6dfe0aa4532e834250d7f080bd8d211a3e246b59cb",
    "com/google/code/gson/gson/2.13.2/gson-2.13.2.jar": "dd0ce1b55a3ed2080cb70f9c655850cda86c206862310009dcb5e5c95265a5e0",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_config(dataset_name: str) -> dict:
    config = json.loads((ROOT / "configs/java_projects.json").read_text())
    return config.get(dataset_name, {"language_level": "JAVA_8"})


def ensure_tools() -> str:
    libraries = []
    for artifact, checksum in ARTIFACTS.items():
        target = CACHE / "lib" / Path(artifact).name
        if not target.exists() or sha256(target) != checksum:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".part")
            try:
                request = urllib.request.Request("https://repo.maven.apache.org/maven2/" + artifact,
                                                 headers={"User-Agent": "four-view-java-analysis/1"})
                with open_url(request, timeout=60) as response:
                    temporary.write_bytes(response.read())
                if sha256(temporary) != checksum:
                    raise ValueError(f"Checksum mismatch: {artifact}")
                temporary.replace(target)
            except Exception as error:
                temporary.unlink(missing_ok=True)
                raise RuntimeError("Java analysis tools unavailable. Run: .venv/bin/python scripts/java_source.py --setup-tools") from error
        libraries.append(str(target))
    classpath = os.pathsep.join(libraries)
    java_file = ROOT / "scripts/JavaSourceAnalyzer.java"
    signature = hashlib.sha256((sha256(java_file) + classpath + str(ARTIFACTS)).encode()).hexdigest()
    classes = CACHE / "classes"
    stamp = classes / "signature.txt"
    if not stamp.exists() or stamp.read_text() != signature:
        classes.mkdir(parents=True, exist_ok=True)
        subprocess.run(["javac", "-encoding", "UTF-8", "-cp", classpath, "-d", str(classes), str(java_file)], check=True)
        stamp.write_text(signature)
    return os.pathsep.join([str(classes), classpath])


def project_dependencies(dataset_name: str) -> list[Path]:
    manifest = ROOT / "configs/java_dependencies.json"
    project = json.loads(manifest.read_text()).get(dataset_name, {}) if manifest.exists() else {}
    specifications = project.get("jars", [])
    jars = []
    for item in specifications:
        path = CACHE / "project_libs" / dataset_name / Path(item["artifact"]).name
        if not path.exists() or sha256(path) != item["sha256"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            try:
                with open_url("https://repo.maven.apache.org/maven2/" + item["artifact"], timeout=60) as response:
                    temporary.write_bytes(response.read())
                if sha256(temporary) != item["sha256"]:
                    raise ValueError(f"Project dependency checksum mismatch: {item['artifact']}")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        jars.append(path)
    if project.get('archives'):
        from extract_promise_cfg import ensure_official_release_bytecode
        for archive in project['archives']:
            archived_jars, _ = ensure_official_release_bytecode(
                archive['name'], CACHE / 'project_libs' / dataset_name / 'archives',
                specification=archive)
            jars.extend(archived_jars)
    return jars


def analyze_sources(source_root: Path, dataset_name: str, names: list[str] | None = None,
                    dependencies: bool = False) -> dict:
    """Index every declaration; optionally export requested class ASTs/dependencies."""
    classpath = ensure_tools()
    source_root = source_root.resolve()
    paths = sorted(source_root.rglob("*.java"))
    configuration = project_config(dataset_name)
    file_levels = {}
    for rule in configuration.get("language_overrides", []):
        for path in source_root.glob(rule["glob"]):
            file_levels[path.resolve()] = rule["language_level"]
    source_records = []
    digest = hashlib.sha256()
    for path in paths:
        data = path.read_bytes()
        # Old Java releases frequently use ISO-8859-1. Never discard bytes.
        try:
            data.decode("utf-8-sig", errors="strict")
            encoding = "UTF-8"
        except UnicodeDecodeError:
            encoding = "ISO-8859-1"
        record = {"path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(), "encoding": encoding,
                  "language_level": file_levels.get(path.resolve(), configuration["language_level"])}
        source_records.append(record)
        digest.update(json.dumps(record, sort_keys=True).encode())
    jars = sorted(source_root.rglob("*.jar")) if dependencies else []
    if dependencies:
        from extract_promise_cfg import ensure_official_release_bytecode
        release_jars, _ = ensure_official_release_bytecode(dataset_name, ROOT / "build/promise_cfg_release_cache")
        jars.extend(release_jars)
        jars.extend(project_dependencies(dataset_name))
    for path in jars:
        digest.update(str(path).encode())
        digest.update(sha256(path).encode())
    request = {"sources": source_records, "language_level": configuration["language_level"],
               "names": sorted(names or []), "dependencies": dependencies, "jars": [str(p) for p in jars]}
    digest.update(json.dumps({k: v for k, v in request.items() if k != "sources"}, sort_keys=True).encode())
    digest.update(sha256(ROOT / "scripts/JavaSourceAnalyzer.java").encode())
    digest.update(str(ARTIFACTS).encode())
    key = digest.hexdigest()
    directory = CACHE / "projects" / dataset_name / key
    result_path = directory / "analysis.json"
    if not result_path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        request_path = directory / "request.json"
        request_path.write_text(json.dumps(request))
        result = subprocess.run(["java", "-Xmx3g", "-cp", classpath, "JavaSourceAnalyzer",
                                 str(request_path), str(result_path)], text=True, capture_output=True)
        (directory / "analysis.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            result_path.unlink(missing_ok=True)
            raise RuntimeError(f"Java source analysis failed; see {directory / 'analysis.log'}")
    analysis = json.loads(result_path.read_text())
    analysis.update(cache_key=key, analysis_file=str(result_path), source_root=str(source_root))
    return analysis


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-tools", action="store_true")
    args = parser.parse_args()
    if args.setup_tools:
        ensure_tools()
        print("Pinned Java analysis tools ready.")
