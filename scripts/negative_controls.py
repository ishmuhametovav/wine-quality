"""Demonstrate three real git-commit blocks in an isolated temporary repo."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(repo, *args, check=True):
    result = subprocess.run(
        args, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
        env={**os.environ, "SKIP": ""},
    )
    if check and result.returncode:
        raise RuntimeError(f"{args}: {result.stdout}")
    return result


def main():
    report = ROOT / "reports/LAB1"
    report.mkdir(parents=True, exist_ok=True)
    lines = []
    with tempfile.TemporaryDirectory(prefix="wine_negative_") as tmp:
        repo = Path(tmp)
        (repo / "scripts").mkdir()
        shutil.copy(ROOT / ".pre-commit-config.yaml", repo)
        shutil.copy(ROOT / "scripts/hooks.py", repo / "scripts")
        # The configuration smoke check requires the actual modules.
        shutil.copytree(ROOT / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "configs", repo / "configs")
        run(repo, "git", "init", "-q")
        run(repo, "git", "config", "user.name", "Lab1 negative control")
        run(repo, "git", "config", "user.email", "negative@example.invalid")
        run(repo, sys.executable, "-m", "pre_commit", "install")
        run(repo, "git", "add", ".")
        run(repo, "git", "commit", "-m", "baseline")
        cases = [
            ("bad_style.py", b"x = 1  \n", "python-style"),
            ("fake_secret.txt", b"test=" + b"ghp_" + b"A" * 36 + b"\n", "secret-scan"),
            ("oversized.bin", b"\x00" * (1024 * 1024 + 1), "file-size"),
        ]
        for filename, payload, expected in cases:
            path = repo / filename
            path.write_bytes(payload)
            run(repo, "git", "add", filename)
            result = run(repo, "git", "commit", "-m", f"Negative: {filename}", check=False)
            passed = (
                result.returncode != 0 and "Failed" in result.stdout
                and f"hook id: {expected}" in result.stdout
            )
            lines.extend([f"CASE {filename}; hook={expected}; exit={result.returncode}; "
                          f"verdict={'BLOCKED' if passed else 'FAIL'}", result.stdout])
            if not passed:
                (report / "precommit_block.log").write_text("\n".join(lines), encoding="utf-8")
                raise RuntimeError(f"Negative control failed: {filename}")
            run(repo, "git", "reset", "-q", "HEAD", "--", filename)
            path.unlink()
    (report / "precommit_block.log").write_text("\n".join(lines), encoding="utf-8")
    shutil.copy(ROOT / ".pre-commit-config.yaml", report / "precommit_config.yaml")
    print("All three negative commits BLOCKED. See reports/LAB1/precommit_block.log")


if __name__ == "__main__":
    main()
