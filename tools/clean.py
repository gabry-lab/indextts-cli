from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _iter_targets(repo_root: Path) -> list[Path]:
    targets: list[Path] = []

    for name in ["src/indextts","vendor","vendor_deps","build", "dist", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".eggs", ".tox"]:
        targets.append(repo_root / name)

    targets.extend(repo_root.glob("*.egg-info"))
    targets.extend((repo_root / "src").glob("*.egg-info"))

    excluded_dirnames = {".git", ".venv", "venv", "vendor", "vendor_deps", "tools"}
    for p in repo_root.rglob("__pycache__"):
        if any(part in excluded_dirnames for part in p.parts):
            continue
        targets.append(p)

    seen: set[Path] = set()
    out: list[Path] = []
    for p in targets:
        p = p.resolve()
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def _remove_path(p: Path) -> bool:
    if not p.exists() and not p.is_symlink():
        return False
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p)
    else:
        p.unlink()
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Clean build/cache artifacts")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root (default: current directory)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be removed")
    args = parser.parse_args(argv)

    repo_root: Path = args.root.resolve()
    targets = _iter_targets(repo_root)

    removed_any = False
    for p in targets:
        try:
            p.relative_to(repo_root)
        except Exception:
            continue

        if not p.exists() and not p.is_symlink():
            continue

        if args.dry_run:
            print(str(p))
            removed_any = True
            continue

        if _remove_path(p):
            print(str(p))
            removed_any = True

    if not removed_any:
        print("Nothing to clean")


if __name__ == "__main__":
    main()
