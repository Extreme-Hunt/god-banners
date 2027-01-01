"""Keeps the finished pictures on their own git branch, which only ever has one commit."""

import os
import subprocess
import tempfile
from pathlib import Path

from .files import Problem

BRANCH = "banners"


def save_branch(repo, folder, files):
    """Make `files` (paths inside `folder`) the whole content of the branch. Return False if they already are.

    The commit is built next to the working copy, so whatever is checked out stays as it is.
    """
    folder = Path(folder).resolve()
    with tempfile.TemporaryDirectory() as scratch:
        env = os.environ | {"GIT_INDEX_FILE": str(Path(scratch) / "index")}

        def git(*args, text=""):
            command = ["git", "-C", str(repo), *args]
            try:
                done = subprocess.run(command, env=env, input=text.encode(), capture_output=True)  # as bytes: Windows would add \r
            except FileNotFoundError as error:
                raise Problem("git is not installed, or cannot be found.") from error
            if done.returncode:
                raise Problem(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
            return done.stdout.decode().strip()

        if f"branch refs/heads/{BRANCH}" in git("worktree", "list", "--porcelain").splitlines():
            raise Problem(f"The {BRANCH} branch is checked out. Switch to another branch first, such as main.")
        names = sorted(Path(f).as_posix() for f in files)
        paths = "".join(f"{folder.as_posix()}/{name}\n" for name in names)
        hashes = git("hash-object", "-w", "--no-filters", "--stdin-paths", text=paths).split()
        entries = "".join(f"100644 {digest}\t{name}\n" for digest, name in zip(hashes, names, strict=True))
        git("update-index", "--add", "--index-info", text=entries)
        tree = git("write-tree")
        if git("for-each-ref", f"refs/heads/{BRANCH}", "--format=%(tree) %(parent)") == tree:
            return False
        commit = git("commit-tree", tree, "-m", "RuneScape banners")  # no parent: this is the only commit
        git("update-ref", f"refs/heads/{BRANCH}", commit)
        return True
