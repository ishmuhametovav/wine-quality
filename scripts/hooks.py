"""Local pre-commit checks; run on the files passed by pre-commit."""

import ast
import re
import sys
from pathlib import Path

LIMIT = 1024 * 1024
PATTERNS = (
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"(?im)^\s*(?:api_key|api_token|password|secret)\s*[:=]\s*[\"'][^\s\"']{16,}[\"']"),
)


def inspect_file(mode, path):
    """Return failure details, if any, without displaying secret values."""
    if not path.is_file():
        return None
    size = path.stat().st_size
    if mode == "size":
        return f"size {size} exceeds {LIMIT}" if size > LIMIT else None
    if size > LIMIT:
        return None  # The independent file-size hook rejects oversized files.
    raw = path.read_bytes()
    if mode == "secrets":
        if any(pattern.search(raw) for pattern in PATTERNS):
            return "potential credential detected (value hidden)"
        return None
    if mode == "style":
        try:
            ast.parse(raw.decode("utf-8"), filename=str(path))
        except (SyntaxError, UnicodeError) as error:
            return str(error)
        for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if line.rstrip() != line or "\t" in line[:len(line) - len(line.lstrip())]:
                return f"line {number}: trailing whitespace or tab indentation"
    return None


def main():
    """Check files and return nonzero on a violation."""
    mode, *names = sys.argv[1:]
    failed = False
    for name in names:
        problem = inspect_file(mode, Path(name))
        if problem:
            print(f"{name}: {problem}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
