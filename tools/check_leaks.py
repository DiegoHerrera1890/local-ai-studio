#!/usr/bin/env python3
"""Block anything personal from reaching the public repository.

Run by the pre-commit hook and by CI. Standard library only.

    python tools/check_leaks.py            # files git would commit (or the whole tree)
    python tools/check_leaks.py --staged   # only what is staged

It looks for API keys and passwords, private keys, e-mail addresses, absolute
paths from someone's disk, private IP addresses, files that should never be
committed, and images that still carry metadata.

Personal words (your name, company, folders) must not be written here, because
this file is public. Put them, one per line, in the git-ignored file
.leakcheck-private.txt; they are matched case-insensitively in every file.

A false positive on one line can be silenced with the comment: leakcheck: allow
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIVATE_LIST = ROOT / ".leakcheck-private.txt"
ALLOW = b"leakcheck: allow"
MAX_BYTES = 20 * 1024 * 1024

PATTERNS: dict[str, re.Pattern[bytes]] = {
    "API key / token": re.compile(
        rb"sk-ant-[\w-]{10,}|\bsk-[A-Za-z0-9_-]{20,}|\bhf_[A-Za-z0-9]{20,}|\bgh[pousr]_[A-Za-z0-9]{20,}"
        rb"|github_pat_\w{20,}|\bAIza[\w-]{30,}|\bAKIA[0-9A-Z]{16}\b|\bxox[baprs]-[\w-]{10,}"
    ),
    "private key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "hard-coded secret": re.compile(
        rb"""(?i)(api[_-]?key|secret|passw(or)?d|auth[_-]?token)["']?\s*[:=]\s*["'][^"'\s]{8,}["']"""
    ),
    "e-mail address": re.compile(rb"[\w.%+-]+@[\w-]+\.[\w.-]*[A-Za-z]{2,}"),
    "absolute path": re.compile(
        rb"""(?<![\w/.])[A-Za-z]:[\\/]+[\w.$%~-]+|(?<![\w.])/(?:home|Users)/[\w.-]+|\\\\[\w.-]+\\[\w$.-]+"""
    ),
    "private IP": re.compile(rb"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
}
SAFE_EMAIL = re.compile(rb"@(?:[\w-]+\.)*(?:example\.(?:com|org|net)|users\.noreply\.github\.com)\b|^git@", re.I)
FORBIDDEN_NAME = re.compile(
    r"(^|/)(\.env(\..+)?|id_(rsa|ed25519)|credentials(\.\w+)?|secrets?\.\w+|.*\.(pem|key|jks|keystore|p12|pfx)"
    r"|.*\.(safetensors|gguf|ckpt|pt|pth|onnx)|.*\.(log|err|docx|xlsx|pdf))$",
    re.I,
)
SKIP = {"LICENSE", "tools/check_leaks.py", "tests/test_web.py", "tests/test_check_leaks.py"}


def files(staged: bool) -> list[Path]:
    cmd = (["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"] if staged
           else ["git", "ls-files", "--cached", "--others", "--exclude-standard"])
    try:
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [ROOT / line for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):  # not a git repo yet
        ignored = {".git", "__pycache__", ".pytest_cache", ".venv", "env"}
        return [p for p in ROOT.rglob("*") if p.is_file() and not ignored & set(p.relative_to(ROOT).parts)
                and p != PRIVATE_LIST]


def private_lines() -> list[str]:
    if not PRIVATE_LIST.exists():
        return []
    lines = (w.strip() for w in PRIVATE_LIST.read_text(encoding="utf-8").splitlines())
    return [w for w in lines if w and not w.startswith("#")]


def private_words() -> list[bytes]:
    return [w.lower().encode() for w in private_lines() if not w.startswith("!")]


def allowed_phrases() -> list[bytes]:
    """Lines starting with "!" are exempt, e.g. the GitHub account in the repo's own URLs."""
    return [w[1:].lower().encode() for w in private_lines() if w.startswith("!")]


def image_metadata(data: bytes, suffix: str) -> bool:
    if suffix == ".png":
        return any(tag in data for tag in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"))
    if suffix in (".jpg", ".jpeg"):
        return b"Exif\x00\x00" in data[:65536]
    return False


def scan(path: Path, words: list[bytes], allowed: tuple[bytes, ...] | list[bytes] = ()) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    found: list[str] = []
    if FORBIDDEN_NAME.search(rel) and path != PRIVATE_LIST:
        found.append(f"{rel}: this type of file must not be published")
    try:
        data = path.read_bytes()
    except OSError:
        return found
    if len(data) > MAX_BYTES:
        found.append(f"{rel}: larger than {MAX_BYTES // 1024 // 1024} MB")
    if image_metadata(data, path.suffix.lower()):
        found.append(f"{rel}: image contains metadata; re-save it without it")
    lowered = data.lower()
    for phrase in allowed:
        lowered = lowered.replace(phrase, b"")
    for word in words:  # binaries too: names hide in metadata and compiled files
        if word in lowered:
            found.append(f"{rel}: contains a word from .leakcheck-private.txt")
    if b"\x00" in data[:4096] or rel in SKIP:
        return found
    for number, line in enumerate(data.splitlines(), 1):
        if ALLOW in line:
            continue
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(line):
                if label == "e-mail address" and SAFE_EMAIL.search(match.group()):
                    continue
                found.append(f"{rel}:{number}: {label}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    words = private_words()
    allowed = allowed_phrases()
    targets = files(args.staged)
    problems = [p for path in targets if path.is_file() for p in scan(path, words, allowed)]
    for problem in problems:  # the matched text is never printed, so CI logs stay clean
        print(f"LEAK  {problem}")
    private_note = f"{len(words)} private words" if words else "no private word list"
    print(f"{len(targets)} files checked, {private_note}: {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
