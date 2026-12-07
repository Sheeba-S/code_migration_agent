"""GitHub repository cloning into an isolated workspace for Py2Go."""

from __future__ import annotations

import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from git import GitCommandError, Repo

GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
DEFAULT_WORKSPACE_ROOT = Path("workspace")


class RepositoryError(ValueError):
    """Raised when a repository URL is invalid or cloning fails."""


@dataclass(frozen=True)
class ClonedRepository:
    """Metadata describing a cloned repository on disk."""

    url: str
    owner: str
    repo_name: str
    local_path: Path
    branch: str
    commit_sha: str
    commit_message: str


def parse_github_url(repo_url: str) -> tuple[str, str, str]:
    """Validate a public GitHub URL and return ``(canonical_url, owner, repo)``."""
    raw = (repo_url or "").strip()
    if not raw:
        raise RepositoryError("Please enter a GitHub repository URL.")

    parsed = urlparse(raw)
    if parsed.scheme not in {"https", "http"}:
        raise RepositoryError(
            "Repository URL must start with https:// or http://."
        )
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise RepositoryError(
            "Only public github.com repository URLs are supported."
        )

    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        raise RepositoryError(
            "Repository URL must follow https://github.com/<owner>/<repo>."
        )

    owner = parts[0]
    repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]

    if not GITHUB_SEGMENT_RE.match(owner) or not GITHUB_SEGMENT_RE.match(repo):
        raise RepositoryError("Repository owner or name contains invalid characters.")

    canonical_url = f"https://github.com/{owner}/{repo}.git"
    return canonical_url, owner, repo


def _handle_remove_readonly(func, path: str, _exc_info) -> None:
    """Clear read-only attributes on Windows before retrying file deletion."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree cleanly across Windows and POSIX."""
    if not path.exists():
        return
    try:
        shutil.rmtree(path, onexc=_handle_remove_readonly)
    except TypeError:
        shutil.rmtree(path, onerror=_handle_remove_readonly)


def clone_repository(
    repo_url: str,
    *,
    workspace_root: Path | str = DEFAULT_WORKSPACE_ROOT,
    overwrite: bool = True,
    depth: int = 1,
) -> ClonedRepository:
    """Clone a public GitHub repository into ``workspace_root/<owner>__<repo>``."""
    canonical_url, owner, repo_name = parse_github_url(repo_url)

    root = Path(workspace_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target_dir = root / f"{owner}__{repo_name}"

    if target_dir.exists():
        if overwrite:
            _safe_rmtree(target_dir)
        else:
            raise RepositoryError(
                f"Target workspace already exists: {target_dir}"
            )

    try:
        clone_kwargs: dict[str, object] = {}
        if depth > 0:
            clone_kwargs["depth"] = depth
        repo = Repo.clone_from(canonical_url, str(target_dir), **clone_kwargs)
    except GitCommandError as exc:
        _safe_rmtree(target_dir)
        raise RepositoryError(
            f"Failed to clone repository '{canonical_url}': {exc.stderr or exc}"
        ) from exc

    try:
        branch = (
            repo.active_branch.name
            if not repo.head.is_detached
            else "detached-head"
        )
        head_commit = repo.head.commit
        commit_sha = head_commit.hexsha[:12]
        commit_message = (head_commit.message or "").strip().splitlines()[0] if head_commit.message else ""
    finally:
        repo.close()

    return ClonedRepository(
        url=f"https://github.com/{owner}/{repo_name}",
        owner=owner,
        repo_name=repo_name,
        local_path=target_dir,
        branch=branch,
        commit_sha=commit_sha,
        commit_message=commit_message,
    )
