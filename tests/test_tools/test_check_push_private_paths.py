# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Tests for the pushed-range private-path guard.

"""Tests for ``tools/check_push_private_paths.sh`` against real git repositories.

Each test builds a throwaway repository with a bare ``origin``, so the guard
reads real commits, real remote-tracking refs and real pre-push input.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ZERO = "0" * 40
GIT = shutil.which("git")
BASH = shutil.which("bash")


def _find_guard() -> Path:
    """Return the guard script of the repository holding this test."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "tools" / "check_push_private_paths.sh"
        if candidate.is_file():
            return candidate
    message = "tools/check_push_private_paths.sh"
    raise FileNotFoundError(message)


GUARD = _find_guard()


def _environment() -> dict[str, str]:
    """Return an environment that isolates git from the user's configuration."""
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "Guard Test",
        "GIT_AUTHOR_EMAIL": "guard@example.invalid",
        "GIT_COMMITTER_NAME": "Guard Test",
        "GIT_COMMITTER_EMAIL": "guard@example.invalid",
    }


def _git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return its trimmed standard output."""
    if GIT is None:
        message = "git is required by these tests"
        raise RuntimeError(message)
    run = subprocess.run(
        [GIT, "-C", str(repo), *args],
        capture_output=True,
        check=True,
        env=_environment(),
        text=True,
    )
    return run.stdout.strip()


def _guard(
    repo: Path,
    *args: str,
    stdin: str = "",
) -> subprocess.CompletedProcess[str]:
    """Run the guard in ``repo`` with ``args`` and ``stdin``."""
    if BASH is None:
        message = "bash is required by these tests"
        raise RuntimeError(message)
    return subprocess.run(
        [BASH, str(GUARD), *args],
        input=stdin,
        capture_output=True,
        check=False,
        cwd=repo,
        env=_environment(),
        text=True,
    )


def _commit(
    repo: Path,
    message: str,
    write: dict[str, str] | None = None,
    delete: tuple[str, ...] = (),
) -> str:
    """Write and delete files, commit, and return the new commit id."""
    for rel, text in (write or {}).items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        _git(repo, "add", "--", rel)
    for rel in delete:
        _git(repo, "rm", "-q", "--", rel)
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _pre_push(
    repo: Path,
    local: str,
    remote_oid: str,
    ref: str = "refs/heads/main",
) -> subprocess.CompletedProcess[str]:
    """Run the guard as git's pre-push hook for one pushed ref."""
    line = f"{ref} {local} {ref} {remote_oid}\n"
    return _guard(repo, "pre-push", "origin", "unused-url", stdin=line)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a clone with one clean commit already on ``origin/main``."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    origin.mkdir()
    work.mkdir()
    _git(origin, "init", "-q", "--bare", "-b", "main")
    _git(work, "init", "-q", "-b", "main")
    _git(work, "remote", "add", "origin", str(origin))
    _commit(work, "base", {"README.md": "public\n", "src/module.py": "x = 1\n"})
    _git(work, "push", "-q", "origin", "main")
    return work


# --- the rules -------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ".coordination/handovers/X/notes.md",
        "nested/.coordination/file.txt",
        "04_ARCANE_SAPIENCE/disposition/working_identity.md",
        "agentic-shared/CREDENTIALS.md",
        "docs/internal/TODO.md",
        "packages/app/docs/internal/plan.md",
        "CLAUDE.md",
        "sub/dir/claude.md",
        "AGENTS.md",
        "GEMINI.md",
        "agentic/SHARED_RULES.md",
        "SHARED_INSTRUCTIONS.md",
        "team_rules.md",
        "Mixed_Instructions.md",
        "docs/TEAM_RULES.md",
        "x/y/AGENT_INSTRUCTIONS.md",
        "docs/SHARED_RULES.MD",
        "HANDOVER_2026-12-03T001148Z_seat_boot.md",
        "x/SESSION_20261203T0140Z_notes.md",
        "BROADCAST_2026-12-02T2130Z_push.md",
        "DECISION_2026-12-03T022009Z_owner.md",
        "REVIEW_20261203T011112Z_seat-0a1b2c3d_rfc.md",
        "SIGN_OFF_20261203T011750Z_group.md",
        "REQUEST_20261203T0211Z_to_reader.md.sha256",
        "NOTE_20261203T0300Z_history.md",
        "agent_2026-12-03T014005Z_0a1b2c3d_progress.md",
        "seat-r1_2026-12-01T120000Z_4e5f6a7b_review.md",
        "agent-x_2026-06-27T201741_durable_notes.md",
        "agent-y_2026-07-08T2351_round_01.md",
        "HANDOVER_agent_2026-10-03T234135Z_quality.md",
        "HANDOVER_2026-11-09T203245755275Z_codec.md",
        "HANDOVER_2026-07-18T1130_seat_9dcc_matrix.md",
        "REPLY_2026-11-03T211038Z_from_reader.md",
        "NOTICE_2026-11-02T161047Z_receipt.md",
        "SUPERSESSION_2026-11-21T210053Z_designs.md",
        "BACKLOG_20261203T0300Z_group.md",
        "AUDIT_INDEX_2026-12-01T0000Z.md",
        "CODEX.md",
        "GROK.md",
        "docs/kimi.md",
        ".claude/settings.local.json",
        "tools/.codex/state.json",
        ".gemini/notes.md",
        "x/agentic_project_memory/memory.json",
        "gemini_20261203T215758Z_0a1b2c3d_session.md",
        "x/agent_20261203T0140Z_notes.md",
        "docs/internal",
        ".coordination",
        "sub/.claude",
        "04_Arcane_Sapience/disposition.md",
        "DOCS/INTERNAL/plan.md",
        ".Coordination/a.md",
        ".handovers/X/notes.md",
        "docs/session_logs/day.md",
        "Session_Logs/x.md",
        "session_logs",
        "ACK_20261203T223230Z_x.md",
        "CROSSCHECK_20261203T2005Z_x.md",
        "PICKUP_2026-12-03T221900Z_x.md",
        "READBACK_20261203T214916Z_x.md",
        "RETURN_20261203T2150Z_x.md",
        "ROUTING_20261203T223115Z_x.md",
        "RULING_20261203T2227Z_x.md",
    ],
)
def test_rule_refuses_private_paths(path: str) -> None:
    """Refuse every private directory, agent file and record name."""
    run = _guard(Path.cwd(), "classify", path)
    assert run.returncode == 0
    assert run.stdout.startswith("refused\t"), run.stdout


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/guide/install_profiles.md",
        "docs/internal_api.md",
        "internal/docs/x.md",
        "coordination/notes.md",
        "src/agents.py",
        "docs/agents/overview.md",
        "CLAUDE.md.example/readme.txt",
        "RULES.md",
        "docs/RULES_OF_THUMB.md",
        "REVIEW_GUIDE.md",
        "HANDOVER.md",
        "tests/fixtures/review_2026.json",
        "CHANGELOG.md",
        "Agent_2026-12-03T014005Z_0a1b2c3d_progress.md",
        "SESSION_2026.md",
        "BACKLOG.md",
        "notes_2026-12-03.md",
        "release_2026_notes.md",
        "docs/agents-guide/overview.md",
        "src/agent_memory.py",
        "docs/internal.md",
        "handovers/notes.md",
        "RETURN_POLICY.md",
        "docs/routing_2026.md",
        "docs/internals/overview.md",
        "docs/team_rules.md",
        "docs/tutorials/28_learning_rules.md",
        "sub/agent_instructions.md",
        "docs/Learning_Rules.md",
        "docs/session_log.md",
        "session_logs.md",
        "docs/session_logs_guide/overview.md",
    ],
)
def test_rule_allows_public_paths(path: str) -> None:
    """Allow public paths that only resemble private ones."""
    run = _guard(Path.cwd(), "classify", path)
    assert run.returncode == 0
    assert run.stdout == f"allowed\t{path}\n"


# --- the pushed range ------------------------------------------------------


def test_clean_push_passes(repo: Path) -> None:
    """Pass a push whose commits and tip are all public."""
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "feature", {"src/feature.py": "y = 2\n"})
    run = _pre_push(repo, head, remote)
    assert run.returncode == 0, run.stderr
    assert "1 commit(s) and 1 tree(s) clean" in run.stderr


def test_pre_push_lines_ending_in_crlf_are_read(repo: Path) -> None:
    """Read a pre-push line that ends in CRLF, as Git for Windows can pass it."""
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "feature", {"src/feature.py": "y = 2\n"})
    line = f"refs/heads/main {head} refs/heads/main {remote}\r\n"
    run = _guard(repo, "pre-push", "origin", "unused-url", stdin=line)
    assert run.returncode == 0, run.stderr
    assert "1 commit(s) and 1 tree(s) clean" in run.stderr


def test_doubled_carriage_returns_are_read(repo: Path) -> None:
    """Read a line ending in CR CR LF, which a text-mode writer on Windows produces."""
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "feature", {"src/feature.py": "y = 3\n"})
    line = f"refs/heads/main {head} refs/heads/main {remote}\r\r\n"
    run = _guard(repo, "pre-push", "origin", "unused-url", stdin=line)
    assert run.returncode == 0, run.stderr
    assert "1 commit(s) and 1 tree(s) clean" in run.stderr


def test_crlf_input_still_refuses_a_private_path(repo: Path) -> None:
    """A CRLF line ending never hides a private path in the pushed range."""
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "plant", {".coordination/sessions/log.md": "x\n"})
    line = f"refs/heads/main {head} refs/heads/main {remote}\r\n"
    run = _guard(repo, "pre-push", "origin", "unused-url", stdin=line)
    assert run.returncode == 1
    assert ".coordination/sessions/log.md" in run.stderr


def test_crlf_does_not_turn_a_fifth_field_into_a_valid_line(repo: Path) -> None:
    """A line with an extra field stays malformed when it ends in CRLF."""
    remote = _git(repo, "rev-parse", "origin/main")
    line = f"refs/heads/main {remote} refs/heads/main {remote} extra\r\n"
    run = _guard(repo, "pre-push", "origin", "unused-url", stdin=line)
    assert run.returncode == 2
    assert "malformed pre-push input line" in run.stderr


def test_path_planted_in_a_non_head_commit_is_refused(repo: Path) -> None:
    """Refuse a private file that a later commit of the range deletes."""
    remote = _git(repo, "rev-parse", "origin/main")
    planted = _commit(repo, "plant", {".coordination/sessions/log.md": "x\n"})
    _commit(repo, "remove", delete=(".coordination/sessions/log.md",))
    head = _commit(repo, "clean tip", {"src/feature.py": "y = 2\n"})
    tip_paths = _git(repo, "ls-tree", "-r", "--name-only", head)
    assert ".coordination" not in tip_paths
    run = _pre_push(repo, head, remote)
    assert run.returncode == 1
    assert f"commit {planted[:12]}: .coordination/sessions/log.md" in run.stderr


def test_new_branch_reads_every_commit_not_on_the_remote(repo: Path) -> None:
    """Read every commit of a new branch that the remote does not hold."""
    _git(repo, "switch", "-q", "-c", "topic")
    planted = _commit(repo, "plant", {"AGENTS.md": "instructions\n"})
    _commit(repo, "remove", delete=("AGENTS.md",))
    head = _commit(repo, "tip")
    run = _pre_push(repo, head, ZERO, ref="refs/heads/topic")
    assert run.returncode == 1
    assert f"commit {planted[:12]}: AGENTS.md" in run.stderr


def test_already_tracked_private_file_is_refused_through_the_tree(
    repo: Path,
) -> None:
    """Refuse a push whose tip still tracks a private file."""
    _commit(repo, "plant on main", {"docs/internal/TODO.md": "x\n"})
    _git(repo, "push", "-q", "origin", "main")
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "unrelated", {"src/feature.py": "y = 2\n"})
    run = _pre_push(repo, head, remote)
    assert run.returncode == 1
    assert f"tree of {head[:12]}: docs/internal/TODO.md" in run.stderr


def test_symlink_named_like_a_private_directory_is_refused(repo: Path) -> None:
    """Refuse a symlink that git lists as the leaf path ``docs/internal``."""
    remote = _git(repo, "rev-parse", "origin/main")
    (repo / "docs").mkdir()
    (repo / "docs" / "internal").symlink_to("/nonexistent/private")
    _git(repo, "add", "--", "docs/internal")
    _git(repo, "commit", "-q", "-m", "link")
    head = _git(repo, "rev-parse", "HEAD")
    run = _pre_push(repo, head, remote)
    assert run.returncode == 1
    assert "docs/internal —" in run.stderr


def test_submodule_named_like_a_private_directory_is_refused(repo: Path) -> None:
    """Refuse a gitlink that git lists as the leaf path ``.coordination``."""
    remote = _git(repo, "rev-parse", "origin/main")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{remote},.coordination")
    _git(repo, "commit", "-q", "-m", "gitlink")
    head = _git(repo, "rev-parse", "HEAD")
    run = _pre_push(repo, head, remote)
    assert run.returncode == 1
    assert ".coordination —" in run.stderr


def test_tracked_pre_push_hook_is_executable() -> None:
    """Require the tracked hook to be executable: git skips one that is not."""
    root = GUARD.parents[1]
    listed = _git(root, "ls-files", "--stage", "--", ".githooks/pre-push")
    assert listed.startswith("100755 "), listed


def test_deleting_a_private_file_is_allowed(repo: Path) -> None:
    """Pass a push that only removes a private file."""
    _commit(repo, "plant on main", {"CLAUDE.md": "x\n"})
    _git(repo, "push", "-q", "origin", "main")
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "remove it", delete=("CLAUDE.md",))
    run = _pre_push(repo, head, remote)
    assert run.returncode == 0, run.stderr


def test_merge_bringing_in_a_private_file_is_refused(repo: Path) -> None:
    """Refuse a private file that arrives through a merged branch."""
    remote = _git(repo, "rev-parse", "origin/main")
    _git(repo, "switch", "-q", "-c", "side")
    _commit(repo, "side plant", {"04_ARCANE_SAPIENCE/x.md": "x\n"})
    _git(repo, "switch", "-q", "main")
    _commit(repo, "main work", {"src/feature.py": "y = 2\n"})
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    head = _commit(repo, "drop it", delete=("04_ARCANE_SAPIENCE/x.md",))
    run = _pre_push(repo, head, remote)
    assert run.returncode == 1
    assert "04_ARCANE_SAPIENCE/x.md" in run.stderr


def test_file_added_by_the_merge_commit_itself_is_refused(repo: Path) -> None:
    """Refuse a private file that only the merge commit adds."""
    remote = _git(repo, "rev-parse", "origin/main")
    _git(repo, "switch", "-q", "-c", "side")
    _commit(repo, "side work", {"src/side.py": "z = 3\n"})
    _git(repo, "switch", "-q", "main")
    _commit(repo, "main work", {"src/feature.py": "y = 2\n"})
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "side")
    (repo / "SESSION_RULES.md").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "SESSION_RULES.md")
    _git(repo, "commit", "-q", "-m", "merge with extra content")
    merge = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, "drop it", delete=("SESSION_RULES.md",))
    run = _pre_push(repo, head, remote)
    assert run.returncode == 1
    assert f"commit {merge[:12]}: SESSION_RULES.md" in run.stderr


def test_unfetched_remote_tip_falls_back_to_remote_tracking_refs(
    repo: Path,
) -> None:
    """Read every unpublished commit when the remote tip is unknown here."""
    planted = _commit(repo, "plant", {"GEMINI.md": "x\n"})
    _commit(repo, "remove", delete=("GEMINI.md",))
    head = _commit(repo, "tip")
    run = _pre_push(repo, head, "1" * 40)
    assert run.returncode == 1
    assert f"commit {planted[:12]}: GEMINI.md" in run.stderr


def test_branch_deletion_publishes_nothing(repo: Path) -> None:
    """Pass a push that only deletes a remote branch."""
    remote = _git(repo, "rev-parse", "origin/main")
    run = _pre_push(repo, ZERO, remote, ref="refs/heads/old")
    assert run.returncode == 0, run.stderr


def test_input_without_a_trailing_newline_is_read(repo: Path) -> None:
    """Read the last pushed ref even without a final newline."""
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "plant", {"CLAUDE.md": "x\n"})
    line = f"refs/heads/main {head} refs/heads/main {remote}"
    run = _guard(repo, "pre-push", "origin", "url", stdin=line)
    assert run.returncode == 1
    assert "CLAUDE.md" in run.stderr


@pytest.mark.parametrize(
    "line",
    [
        "only three fields\n",
        "refs/heads/main not-an-oid refs/heads/main " + ZERO + "\n",
        "a " + ZERO + " b " + ZERO + " extra\n",
    ],
)
def test_malformed_input_fails_closed(repo: Path, line: str) -> None:
    """Refuse the push when the hook input cannot be read."""
    run = _guard(repo, "pre-push", "origin", "url", stdin=line)
    assert run.returncode == 2
    assert "malformed pre-push input line" in run.stderr


def test_pre_push_without_a_remote_name_fails_closed(repo: Path) -> None:
    """Refuse the push when git passes no remote name."""
    run = _guard(repo, "pre-push")
    assert run.returncode == 2


def test_check_mode_reads_a_range_and_a_tree(repo: Path) -> None:
    """Refuse a range that carries a record name, and pass a clean tree."""
    base = _git(repo, "rev-parse", "HEAD")
    record = "x/HANDOVER_2026-12-03T001148Z_a.md"
    _commit(repo, "plant", {record: "x\n"})
    head = _commit(repo, "remove", delete=(record,))
    refused = _guard(repo, "check", "--range", f"{base}..{head}", "--tree", head)
    assert refused.returncode == 1
    assert record in refused.stderr
    clean = _guard(repo, "check", "--tree", head)
    assert clean.returncode == 0, clean.stderr


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("check",),
        ("check", "--range"),
        ("check", "--tree", ""),
        ("check", "--bogus", "x"),
        ("unknown-command",),
    ],
)
def test_bad_arguments_fail_closed(repo: Path, args: tuple[str, ...]) -> None:
    """Refuse when the arguments do not say what to check."""
    run = _guard(repo, *args)
    assert run.returncode == 2
    assert "cannot check the push" in run.stderr


def test_unknown_revision_fails_closed(repo: Path) -> None:
    """Refuse when git cannot resolve a range."""
    run = _guard(repo, "check", "--range", "no-such-ref..HEAD")
    assert run.returncode == 2
    assert "git rev-list" in run.stderr


def test_unknown_tree_fails_closed(repo: Path) -> None:
    """Refuse when git cannot list a tree."""
    run = _guard(repo, "check", "--tree", "no-such-ref")
    assert run.returncode == 2
    assert "git ls-tree" in run.stderr


def test_unreadable_commit_tree_fails_closed(repo: Path) -> None:
    """Refuse when git cannot list the paths a selected commit changes."""
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "feature", {"src/unreadable.py": "z = 3\n"})
    tree = _git(repo, "rev-parse", f"{head}^{{tree}}")
    stored = repo / ".git" / "objects" / tree[:2] / tree[2:]
    # Git stores objects read-only; Windows refuses to delete a read-only file.
    stored.chmod(stat.S_IREAD | stat.S_IWRITE)
    stored.unlink()
    run = _guard(repo, "check", "--range", f"{remote}..{head}")
    assert run.returncode == 2
    assert "git diff-tree" in run.stderr


def test_outside_a_repository_fails_closed(tmp_path: Path) -> None:
    """Refuse when the guard does not run inside a git repository."""
    run = _guard(tmp_path, "check", "--range", "HEAD")
    assert run.returncode == 2


def test_temporary_listing_is_removed(repo: Path, tmp_path: Path) -> None:
    """Leave no temporary file behind, whether the push passes or not."""
    scratch = tmp_path / "scratch-tmp"
    scratch.mkdir()
    remote = _git(repo, "rev-parse", "origin/main")
    head = _commit(repo, "plant", {"CLAUDE.md": "x\n"})
    line = f"refs/heads/main {head} refs/heads/main {remote}\n"
    if BASH is None:
        message = "bash is required by these tests"
        raise RuntimeError(message)
    run = subprocess.run(
        [BASH, str(GUARD), "pre-push", "origin", "url"],
        input=line,
        capture_output=True,
        check=False,
        cwd=repo,
        env={**_environment(), "TMPDIR": str(scratch)},
        text=True,
    )
    assert run.returncode == 1
    assert list(scratch.iterdir()) == []
