"""Upload a release directory to Hugging Face. Refuses unless --publish is given and
the README's Quality section contains no "not measured". The token is read by
huggingface_hub (HF_TOKEN or the cached login) and never printed.

Needs huggingface_hub: `uv run --with huggingface_hub python upload.py DIR --repo tc3oliver/NAME --publish`
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def quality_section(readme: str) -> str | None:
    # level 2 or 3; the section ends at the next heading of any level up to 3
    m = re.search(r"^###? Quality\n(.*?)(?=^###? |\Z)", readme, flags=re.DOTALL | re.MULTILINE)
    return m.group(1) if m else None


def check(folder: Path) -> list[str]:
    """Reasons the folder must not be uploaded; empty means clear."""
    readme = folder / "README.md"
    if not readme.exists():
        return ["README.md missing"]
    problems = []
    q = quality_section(readme.read_text())
    if q is None:
        problems.append("README has no Quality section")
    elif "not measured" in q.lower():
        problems.append("Quality section contains 'not measured'")
    problems += [f"secret-looking file: {f.name}" for f in folder.rglob(".env*")]
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--repo", required=True, help="e.g. tc3oliver/<name>")
    p.add_argument("--publish", action="store_true")
    a = p.parse_args(argv)
    problems = check(a.folder)
    if problems:
        print("refusing to upload:", *problems, sep="\n  ")
        return 1
    if not a.publish:
        print("checks passed; dry run, pass --publish to upload")
        return 0
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, private=False, exist_ok=True)
    api.upload_folder(folder_path=str(a.folder), repo_id=a.repo)
    print(f"uploaded to {a.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
