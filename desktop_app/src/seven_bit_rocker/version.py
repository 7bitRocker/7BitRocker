"""Application metadata, versioning, and update endpoints for 7-Bit Rocker."""

from __future__ import annotations

import re

APP_NAME = "7-Bit Rocker"
APP_SHORT_NAME = "7BR"
APP_TITLE_DISPLAY = "7-BIT ROCKER"
APP_TAGLINE = "Chart Less, Rock More"
APP_ATTRIBUTION = "The Last Bit is Up to You"
APP_VERSION = "1.0.0"
ENGINE_VERSION = "8.0.0"

GITHUB_REPO = "7bitRocker/7BitRocker"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO}"
GITHUB_ISSUES_URL = f"https://github.com/{GITHUB_REPO}/issues"
VERSION_CHECK_URL = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/version.json"
RELEASES_URL = f"https://github.com/{GITHUB_REPO}/releases"
PAYPAL_HOSTED_BUTTON_ID = "5FH8QPEUENC9U"
DONATE_URL = f"https://www.paypal.com/ncp/payment/{PAYPAL_HOSTED_BUTTON_ID}"
UPDATE_TIMEOUT_SECONDS = 2.0


_SEMVER_RE = re.compile(
    r"(?:^|[^0-9A-Za-z])[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?\s*$"
)


def parse_semver(version_str: str) -> tuple[int, ...]:
    """Parse core numeric release tuple `(major, minor, patch)` from a semantic version string."""
    s = str(version_str or "").strip()
    m = _SEMVER_RE.search(s)
    if m:
        parts = [int(m.group(1)), int(m.group(2))]
        if m.group(3) is not None:
            parts.append(int(m.group(3)))
        if m.group(4) is not None:
            parts.append(int(m.group(4)))
        return tuple(parts)
    cleaned = s.lstrip("vV").split("-", 1)[0].split("+", 1)[0]
    nums = re.findall(r"\d+", cleaned)
    if not nums:
        return (0,)
    return tuple(int(part) for part in nums[:4])


def _semver_sort_key(version_str: str) -> tuple[tuple[int, ...], int, tuple[tuple[int, int | str], ...]] | None:
    s = str(version_str or "").strip()
    m = _SEMVER_RE.search(s)
    if not m:
        core = parse_semver(s)
        if core == (0,) and not re.search(r"\d", s):
            return None
        core_pad = core + (0,) * max(0, 4 - len(core))
        return (core_pad, 1, ())
    core = [
        int(m.group(1)),
        int(m.group(2)),
        int(m.group(3)) if m.group(3) is not None else 0,
        int(m.group(4)) if m.group(4) is not None else 0,
    ]
    pre_raw = m.group(5)
    if not pre_raw:
        return (tuple(core), 1, ())
    pre_tokens: list[tuple[int, int | str]] = []
    for tok in pre_raw.split("."):
        if tok.isdigit():
            pre_tokens.append((0, int(tok)))
        else:
            pre_tokens.append((1, tok.lower()))
    return (tuple(core), 0, tuple(pre_tokens))


def is_newer_version(remote_version: str, local_version: str = APP_VERSION) -> bool:
    """Return True strictly when remote_version is newer than local_version (SemVer 2.0 pre-release safe)."""
    r_key = _semver_sort_key(remote_version)
    l_key = _semver_sort_key(local_version)
    if r_key is None or l_key is None:
        return False
    return r_key > l_key
