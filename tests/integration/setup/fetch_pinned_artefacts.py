#!/usr/bin/env python3
"""Fetch and verify the pinned CausalIQ third-party artefacts.

Downloads the artefacts recorded in the ``third-party-binaries``
repository from their GitHub releases and verifies each SHA256.  The
script uses the standard library only and runs unchanged on Windows,
Linux and macOS.

Pinned artefacts:

- ``tetrad``: the causal-cmd 1.3.0 JAR, stored as
  ``.artifacts/causal-cmd-1.3.0.jar``
- ``r``: R 4.5.1, the Windows installer on Windows and the source
  distribution elsewhere, stored under ``.artifacts/r/``
- ``bnlearn``: the bnlearn 5.0.2 source tarball, stored under
  ``.artifacts/r/``

Authentication uses ``--token`` or the ``GH_TOKEN``/``GITHUB_TOKEN``
environment variable, because the releases live in a private
repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "causaliq/third-party-binaries"
R_DIR = ".artifacts/r"

#: Pinned artefacts, keyed by target name.
ARTEFACTS: dict[str, Any] = {
    "tetrad": {
        "tag": "causal-cmd-1.3.0-causaliq.1",
        "asset": "causal-cmd-1.3.0-jar-with-dependencies.jar",
        "sha256": (
            "AD888C038AD6E1E48339CDB3E58520FA"
            "9169E6825DE7C2F979989F8B869CED4E"
        ),
        "dest": ".artifacts/causal-cmd-1.3.0.jar",
    },
    "r": {
        "win": {
            "tag": "r-4.5.1-causaliq.2",
            "asset": "R-4.5.1-win.exe",
            "sha256": (
                "8555C189390349924F23104C8AF9C5A9322"
                "81434CD6719C4CCCE3D74574627C3"
            ),
            "dest": f"{R_DIR}/R-4.5.1-win.exe",
        },
        "posix": {
            "tag": "r-4.5.1-causaliq.2",
            "asset": "R-4.5.1.tar.gz",
            "sha256": (
                "B42A7921400386645B10105B91C687287"
                "87DB5C4C83C9F6C30ACDCE632E1BB70"
            ),
            "dest": f"{R_DIR}/R-4.5.1.tar.gz",
        },
    },
    "bnlearn": {
        "tag": "bnlearn-5.0.2-causaliq.1",
        "asset": "bnlearn_5.0.2.tar.gz",
        "sha256": (
            "BCA9768842A7715B6BB0EACCD920E9262"
            "6A72CBD3B7E33D80F1D11D8D9DB8C14"
        ),
        "dest": f"{R_DIR}/bnlearn_5.0.2.tar.gz",
    },
}


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Drop the GitHub token when a redirect leaves the API host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Return the redirected request without its bearer token."""
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        host = urllib.parse.urlsplit(newurl).hostname
        if new is not None and host != "api.github.com":
            new.remove_header("Authorization")
        return new


def _token(cli_value: str | None) -> str:
    """Return the GitHub token from the argument or the environment."""
    token = (
        cli_value
        or os.environ.get("GH_TOKEN")
        or os.environ.get("GITHUB_TOKEN")
    )
    if not token:
        raise SystemExit("set GH_TOKEN or GITHUB_TOKEN, or pass --token")
    return token


def _open(url: str, token: str, accept: str) -> Any:
    """Return an open response for a GitHub API request."""
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    opener = urllib.request.build_opener(_StripAuthOnRedirect)
    return opener.open(request)


def _resolve_asset(repo: str, tag: str, asset: str, token: str) -> str:
    """Return the API URL of ``asset`` in the release tagged ``tag``."""
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    with _open(url, token, "application/vnd.github+json") as resp:
        release = json.loads(resp.read().decode("utf-8"))
    for item in release.get("assets", []):
        if item.get("name") == asset:
            return str(item["url"])
    raise SystemExit(f"asset {asset!r} not found in release {tag!r}")


def _sha256_file(path: Path) -> str:
    """Return the uppercase SHA256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _download(url: str, token: str, dest: Path, expected: str) -> None:
    """Stream ``url`` to ``dest`` and verify its SHA256 before keeping it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    with _open(url, token, "application/octet-stream") as resp:
        with tmp.open("wb") as out:
            for chunk in iter(lambda: resp.read(1 << 18), b""):
                digest.update(chunk)
                out.write(chunk)
    actual = digest.hexdigest().upper()
    if actual != expected:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"SHA256 mismatch for {dest.name}: "
            f"expected {expected}, got {actual}"
        )
    tmp.replace(dest)


def _spec(target: str) -> dict[str, str]:
    """Return the pinned specification for a target on this platform."""
    if target == "r":
        return dict(ARTEFACTS["r"]["win" if os.name == "nt" else "posix"])
    return dict(ARTEFACTS[target])


def _fetch(target: str, args: argparse.Namespace, token: str) -> None:
    """Fetch, verify and report one artefact."""
    spec = _spec(target)
    for key in ("tag", "asset", "sha256", "url"):
        value = getattr(args, key)
        if value:
            spec[key] = value
    dest = args.out_root / spec["dest"]
    expected = spec["sha256"].upper()
    if dest.exists() and _sha256_file(dest) == expected:
        print(f"{target}: {spec['asset']} already verified at {dest}")
        return
    url = spec.get("url") or _resolve_asset(
        args.repo, spec["tag"], spec["asset"], token
    )
    _download(url, token, dest, expected)
    print(f"{target}: {spec['asset']} verified -> {dest}")


def main(argv: list[str] | None = None) -> int:
    """Fetch the requested artefacts and return a shell exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--target",
        action="append",
        choices=["tetrad", "r", "bnlearn"],
        dest="targets",
        help="artefact to fetch; repeatable, defaults to all",
    )
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--token")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument("--tag", help="override the release tag")
    parser.add_argument("--asset", help="override the asset name")
    parser.add_argument("--sha256", help="override the expected checksum")
    parser.add_argument("--url", help="download this URL instead of the API")
    args = parser.parse_args(argv)
    overrides = (args.tag, args.asset, args.sha256, args.url)
    if any(overrides) and len(args.targets or []) != 1:
        parser.error("--tag/--asset/--sha256/--url need a single --target")
    token = _token(args.token)
    for target in args.targets or ["tetrad", "r", "bnlearn"]:
        _fetch(target, args, token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
