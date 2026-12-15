# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use real Git history so squash messages cannot substitute for author sign-offs."""

import subprocess

import pytest

from scripts.ci.check_dataset_dco import check_commits


@pytest.fixture
def git(tmp_path, monkeypatch):
    for key in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(key, raising=False)

    def run(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    run("init", "-q", "-b", "main")
    run("config", "user.name", "Test Author")
    run("config", "user.email", "test@example.com")
    run("config", "commit.gpgsign", "false")
    run("commit", "-q", "--allow-empty", "-m", "Existing history")
    return run


def test_accepts_signoffs_on_every_new_commit_only(tmp_path, git):
    base = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-s", "-m", "Candidate")
    git("commit", "--allow-empty", "-s", "-m", "Correction")
    assert check_commits(tmp_path, base, git("rev-parse", "HEAD")) == 2


@pytest.mark.parametrize(
    "message",
    [
        "Unsigned",
        "Wrong person\n\nSigned-off-by: Other Author <test@example.com>",
        "Wrong email\n\nSigned-off-by: Test Author <other@example.com>",
        "Example\n\nSigned-off-by: Test Author <test@example.com>\n\nNot a trailer",
    ],
)
def test_signed_merge_cannot_hide_an_unsigned_side_branch(tmp_path, git, message):
    base = git("rev-parse", "HEAD")
    git("switch", "-q", "-c", "side")
    git("commit", "--allow-empty", "-m", message)
    unsigned = git("rev-parse", "HEAD")
    git("switch", "-q", "main")
    git("merge", "--no-ff", "--signoff", "-m", "Merge candidate", "side")
    with pytest.raises(ValueError, match=unsigned):
        check_commits(tmp_path, base, git("rev-parse", "HEAD"))


def test_rejects_empty_and_stale_ranges(tmp_path, git):
    base = git("rev-parse", "HEAD")
    with pytest.raises(ValueError, match="distinct"):
        check_commits(tmp_path, base, base)
    git("switch", "-q", "-c", "candidate")
    git("commit", "--allow-empty", "-s", "-m", "Candidate")
    head = git("rev-parse", "HEAD")
    git("switch", "-q", "main")
    git("commit", "--allow-empty", "-s", "-m", "Concurrent change")
    with pytest.raises(ValueError, match="current base"):
        check_commits(tmp_path, git("rev-parse", "HEAD"), head)
