# -*- coding: utf-8 -*-
"""Redact the raw Bilibili comment exports before anything is published.

The raw exports carry real usernames, numeric user IDs, avatar image URLs and
free-text bios for a few thousand real people who did not consent to their
data being redistributed. This script produces a redacted copy safe to commit
to a public repository:

- 用户ID / 用户名 (user id / username) -> a stable per-dataset pseudonym
  (hash of the real user id, so the same commenter's rows stay linkable to
  each other without revealing who they are).
- 评论ID (comment id) -> dropped. Keeping the real comment ID would let
  anyone look the comment back up via Bilibili's API and re-identify the
  pseudonym. Nothing downstream needs it.
- 上级评论ID (parent comment id) -> pseudonymized the same way rather than
  dropped, because research_report.py uses "is this field non-null" to filter
  out reply comments. Hashing preserves that null/non-null signal (a hash of a
  real ID is still non-null) while destroying the ID's ability to look the
  parent comment up.
- 头像 (avatar URL), 个性签名 (bio) -> dropped outright. A bio is free text
  and can contain a real name, contact info, or other identifying detail that
  no automated rule can safely filter.
- IP属地 (IP location) -> kept as-is. It is already province-level in the
  source export, which is coarse enough that it does not identify an
  individual on its own.
- Comment text, timestamp, likes, replies, level, gender -> kept unchanged;
  they are the actual data the analysis is about.

Run once per raw file:
    python src/anonymize.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REDACTED = ROOT / "data" / "redacted"

DROP_COLUMNS = ["评论ID", "头像", "个性签名"]


def pseudonymize(user_id, salt: str) -> str:
    """Stable, non-reversible pseudonym for one user within one dataset.

    Salted per-dataset so the same real person gets a different pseudonym in
    each dataset, which avoids linking someone's activity across videos.
    """
    digest = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()[:10]
    return f"user_{digest}"


def redact_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    salt = path.stem
    df["用户名"] = df["用户ID"].map(lambda uid: pseudonymize(uid, salt))
    df["用户ID"] = df["用户ID"].map(lambda uid: pseudonymize(uid, salt))
    # Preserve null vs non-null (that's all research_report.py needs to tell
    # a top-level comment from a reply) without keeping a real, lookup-able ID.
    df["上级评论ID"] = df["上级评论ID"].map(
        lambda pid: pseudonymize(pid, salt + ":parent") if pd.notna(pid) and str(pid).strip() else pid
    )
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    return df


def main() -> None:
    REDACTED.mkdir(parents=True, exist_ok=True)
    for path in sorted(RAW.glob("*.csv")):
        out = redact_file(path)
        out_path = REDACTED / path.name
        out.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"{path.name}: {len(out)} rows -> {out_path}")


if __name__ == "__main__":
    main()
