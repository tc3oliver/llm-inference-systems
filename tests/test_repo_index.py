"""Guards for the indexes that keep the record cumulative.

Every research thread must be registered in research-threads/README.md, and
every relative Markdown link must resolve, because paths here are never
renamed and other pages reach the work through them.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THREADS = ROOT / "research-threads"
FENCE = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.DOTALL | re.MULTILINE)
CODE_SPAN = re.compile(r"`[^`\n]*`")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _tracked(*pathspec):
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *pathspec],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [ROOT / name for name in out.split("\0") if name]


def test_every_thread_is_registered():
    index = (THREADS / "README.md").read_text()
    top = THREADS.relative_to(ROOT).parts[0]
    entries = set()
    for path in _tracked(top):
        rel = path.relative_to(THREADS).parts
        entries.add(rel[0] + ("/" if len(rel) > 1 else ""))
    entries.discard("README.md")
    missing = []
    for name in sorted(entries):
        if f"]({name}" not in index:
            missing.append(name)
    assert not missing, f"not in research-threads/README.md: {missing}"


def test_relative_links_resolve():
    broken = []
    for md in _tracked("*.md"):
        text = CODE_SPAN.sub("", FENCE.sub("", md.read_text(errors="ignore")))
        for target in LINK.findall(text):
            if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            path = target.split("#", 1)[0]
            if path and not (md.parent / path).exists():
                broken.append(f"{md.relative_to(ROOT)} -> {target}")
    assert not broken, "broken relative links:\n" + "\n".join(broken)
