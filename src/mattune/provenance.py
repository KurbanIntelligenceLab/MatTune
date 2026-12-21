"""Record the source revision when running from a Git checkout."""
from pathlib import Path
import shlex
import subprocess
import sys


def provenance():
    root = Path.cwd()
    commit = dirty = None
    if (root / ".git").exists() and (root / "src/mattune").is_dir():
        def git(*args):
            return subprocess.check_output(["git", *args], text=True).strip()
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    return dict(git_commit=commit, git_dirty=dirty, command=shlex.join(sys.argv))
