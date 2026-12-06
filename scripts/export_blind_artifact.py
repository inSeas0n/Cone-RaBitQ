"""Double-blind submission hygiene checker and anonymized bundle exporter.

Verifies that tracked/exportable files in Cone-RaBitQ contain zero personal
filesystem paths, OS usernames, private workspace paths, or identifying emails
before conference artifact submission.

Usage:
    uv run python scripts/export_blind_artifact.py --check
    uv run python scripts/export_blind_artifact.py --out blind_dist/cone-rabitq-blind.zip
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "build",
        "dist",
        "out",
        "blind_dist",
        "data",
        "third_party",
        "node_modules",
    }
)

TEXT_SUFFIXES = frozenset(
    {
        ".bib",
        ".c",
        ".cc",
        ".cmake",
        ".cpp",
        ".h",
        ".hpp",
        ".js",
        ".json",
        ".lean",
        ".md",
        ".mjs",
        ".py",
        ".pyi",
        ".sh",
        ".tex",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
)

# Patterns that must NEVER leak into a double-blind submission bundle.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_user_path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("local_workspace_path", re.compile(r"[A-Za-z]:[\\/]+Antigravity[\\/]+", re.IGNORECASE)),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        base = Path(dirpath)
        for name in sorted(filenames):
            p = base / name
            if name.endswith(".local.tex"):
                continue
            if p.suffix.lower() in {".exe", ".pyd", ".so", ".dylib", ".obj", ".pdb", ".zip"}:
                continue
            files.append(p)
    return files


def scan_for_leaks(root: Path) -> list[str]:
    """Scan all exportable text files for identifying paths or metadata leaks."""
    findings: list[str] = []
    current_user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    user_re = (
        re.compile(rf"\b{re.escape(current_user)}\b", re.IGNORECASE)
        if len(current_user) >= 3
        else None
    )

    for path in _iter_repo_files(root):
        rel = path.relative_to(root).as_posix()
        if rel == "scripts/export_blind_artifact.py":
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            "CMakeLists.txt",
            "LICENSE",
            "Makefile",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(line):
                    findings.append(f"{rel}:{lineno}: [{label}] {line.strip()[:120]}")
            if user_re is not None and user_re.search(line):
                findings.append(f"{rel}:{lineno}: [host_username] {line.strip()[:120]}")
    return findings


def export_zip(root: Path, out_path: Path) -> int:
    """Create a deterministic, anonymized ZIP archive of the repository."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = _iter_repo_files(root)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            rel = path.relative_to(root).as_posix()
            info = zipfile.ZipInfo(filename=f"cone-rabitq/{rel}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, path.read_bytes())
    return len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or export double-blind Cone-RaBitQ bundle.")
    parser.add_argument("--check", action="store_true", help="Fail if any identifying leak exists.")
    parser.add_argument("--out", type=Path, default=None, help="Output anonymized ZIP path.")
    args = parser.parse_args(argv)

    findings = scan_for_leaks(REPO_ROOT)
    if findings:
        sys.stderr.write("Double-blind hygiene check FAILED:\n")
        for f in findings:
            sys.stderr.write(f"  - {f}\n")
        return 1

    if args.out is not None:
        count = export_zip(REPO_ROOT, args.out)
        sys.stdout.write(f"Exported {count} clean files to {args.out}\n")
    else:
        sys.stdout.write("Double-blind hygiene check PASSED (0 leaks).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
