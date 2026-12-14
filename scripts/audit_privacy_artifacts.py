"""Collect verifiable dependency and binary evidence, without claiming approval.

Designed for an exact-source CI checkout after builds. No real runtime input,
credentials, source contents, raw syscall traces or archive contents are emitted.
Package metadata, binary digests, archive structure and imported symbols are
leads for semantic review, not proof of absence of data collection.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BINARY_EXTENSIONS = {".png", ".gif", ".webp", ".ico", ".mp4", ".webm", ".jar",
                     ".wasm", ".so", ".dll", ".dylib", ".zip", ".pdf"}
NATIVE_SUFFIXES = {".so", ".pyd", ".dll", ".dylib"}
LEADS = re.compile(r"(?i)(socket|connect|sendto|sendmsg|http|curl|openat|fopen|write|unlink|execve|spawn)")


def command(argv: list[str], cwd: Path = ROOT) -> str:
    return subprocess.check_output(argv, cwd=cwd, text=True, timeout=120)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tracked(root: Path) -> list[str]:
    return sorted(filter(None, command(["git", "ls-files", "-z"], root).split("\0")))


def inspect_archive(path: Path) -> dict:
    # Inspect only the central directory; do not execute or extract members.
    with zipfile.ZipFile(path) as archive:
        items = archive.infolist()
        unsafe = 0
        classes = 0
        native = 0
        names = set()
        duplicates = 0
        for item in items:
            name = item.filename.replace("\\", "/")
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", name):
                unsafe += 1
            duplicates += name in names
            names.add(name)
            classes += p.suffix == ".class"
            native += p.suffix.lower() in NATIVE_SUFFIXES
        return {"members": len(items), "java_class_members": classes,
                "native_members": native, "unsafe_member_paths": unsafe,
                "duplicate_member_names": duplicates}


def inspect_tracked(root: Path) -> dict:
    locks, binaries = [], []
    for name in tracked(root):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("tracked nonregular file requires explicit review")
        if path.name == "Cargo.lock":
            packages = tomllib.loads(path.read_text(encoding="utf-8")).get("package", [])
            registry = [p for p in packages if p.get("source", "").startswith("registry+")]
            locks.append({"path": name, "sha256": sha256(path), "entries": len(packages),
                          "registry_entries": len(registry),
                          "missing_registry_checksum": sum(not re.fullmatch(r"[0-9a-f]{64}", p.get("checksum", "")) for p in registry),
                          "source_kinds": sorted({p.get("source", "local") for p in packages})})
        elif path.name == "package-lock.json":
            lock = json.loads(path.read_text(encoding="utf-8"))
            packages = [p for key, p in lock.get("packages", {}).items() if key and not p.get("link")]
            locks.append({"path": name, "sha256": sha256(path), "entries": len(packages),
                          "lock_version": lock.get("lockfileVersion"),
                          "missing_integrity": sum(not p.get("integrity") for p in packages),
                          "install_script_flags": sum(p.get("hasInstallScript") is True for p in packages)})
        with path.open("rb") as stream:
            prefix = stream.read(8192)
        binary = path.suffix.lower() in BINARY_EXTENSIONS or b"\0" in prefix
        if not binary:
            # Non-UTF-8 sources are separately handled by the all-language
            # inventory; this report is not their semantic classification.
            continue
        item = {"path": name, "sha256": sha256(path), "bytes": path.stat().st_size,
                "header_hex": prefix[:16].hex(), "semantic_review": "pending"}
        if path.suffix.lower() in {".jar", ".zip"}:
            item["archive"] = inspect_archive(path)
        binaries.append(item)
    return {"lockfiles": locks, "tracked_binary_candidates": binaries}


def native_evidence() -> dict:
    distributions = sorted(
        [{"name": d.metadata.get("Name", ""), "version": d.version}
         for d in importlib.metadata.distributions()],
        key=lambda d: (d["name"].lower(), d["version"]),
    )
    core = importlib.metadata.distribution("entroly-core")
    artifacts = []
    for member in core.files or ():
        if Path(str(member)).suffix.lower() not in NATIVE_SUFFIXES:
            continue
        path = Path(core.locate_file(member))
        dynamic = command(["readelf", "-d", "--wide", str(path)])
        symbols = command(["readelf", "--dyn-syms", "--wide", str(path)])
        needed = sorted(re.findall(r"Shared library: \[([^\]]+)\]", dynamic))
        leads = sorted({line.split()[-1] for line in symbols.splitlines()
                        if " UND " in line and line.split() and LEADS.search(line.split()[-1])})
        artifacts.append({"member": str(member), "sha256": sha256(path),
                          "bytes": path.stat().st_size, "needed": needed,
                          "import_symbol_leads": leads, "semantic_review": "pending"})
    if not artifacts:
        raise RuntimeError("exact-head installed native extension was not found")
    return {"installed_environment": distributions, "native_artifacts": artifacts,
            "scope": "installed Linux environment, not an independently verified dependency closure"}


def wasm_evidence() -> dict:
    path = ROOT / "entroly-wasm" / "pkg" / "entroly_wasm_bg.wasm"
    script = """const fs = require('node:fs');
const mod = new WebAssembly.Module(fs.readFileSync(process.argv[1]));
console.log(JSON.stringify(WebAssembly.Module.imports(mod)));"""
    imports = json.loads(command(["node", "-e", script, str(path)]))
    return {"wasm_artifact": {"sha256": sha256(path), "bytes": path.stat().st_size,
                             "imports": imports, "semantic_review": "pending"}}


def cargo_evidence(runtime: str) -> dict:
    manifest = "entroly-core/Cargo.toml" if runtime == "python" else "entroly-wasm/Cargo.toml"
    try:
        raw = command(["cargo", "metadata", "--locked", "--offline", "--format-version", "1",
                       "--manifest-path", manifest])
        metadata = json.loads(raw)
        packages = sorted(
            [{"name": p["name"], "version": p["version"], "source": p.get("source") or "local",
              "custom_build_target": any("custom-build" in t.get("kind", []) for t in p["targets"])}
             for p in metadata["packages"]],
            key=lambda p: (p["name"], p["version"], p["source"]),
        )
        return {"status": "resolved_metadata", "manifest": manifest, "packages": packages}
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        return {"status": "unavailable", "manifest": manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=("python", "node"), required=True)
    args = parser.parse_args()
    report = {"commit": command(["git", "rev-parse", "HEAD"]).strip(),
              "runtime": args.runtime, **inspect_tracked(ROOT),
              "cargo": cargo_evidence(args.runtime),
              "dependency_privacy_certified": False, "binary_privacy_certified": False}
    report.update(native_evidence() if args.runtime == "python" else wasm_evidence())
    print(json.dumps(report, indent=2, sort_keys=True))
    # Missing dependency metadata or malformed archive paths are blockers.
    return int(report["cargo"]["status"] != "resolved_metadata" or any(
        b.get("archive", {}).get("unsafe_member_paths", 0) or
        b.get("archive", {}).get("duplicate_member_names", 0)
        for b in report["tracked_binary_candidates"]
    ))


if __name__ == "__main__":
    raise SystemExit(main())
