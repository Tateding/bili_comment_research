# -*- coding: utf-8 -*-
"""Shared paths, dataset registry and loading for the Bilibili comment scripts.

The scripts used to hardcode ``bilibili.csv`` and write into the current working
directory, so they only ran from the old ``bili/`` folder. Everything now
resolves against the project root, and each script takes ``--dataset`` so the
same pipeline can be run for either video.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw"
REDACTED = PROJECT_ROOT / "data" / "redacted"
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"

# The public repo ships only the redacted exports (see anonymize.py) -- the raw
# files carry real usernames/user IDs/avatars and are never committed. Point
# the default dataset registry at the redacted copies so a fresh clone is
# reproducible without anyone's personal data. Pass --input to point at your
# own raw export instead.
DATASETS = {
    "early_retirement": REDACTED / "early_retirement_investing_comments.csv",
    "permanent_portfolio": REDACTED / "permanent_portfolio_comments.csv",
}
DEFAULT_DATASET = "early_retirement"

# Columns the analysis scripts actually read. 评论ID and 头像/个性签名 are
# deliberately not required: they carry no analytical value and are dropped
# by anonymize.py, so a redacted file legitimately lacks them.
COLUMNS = [
    "上级评论ID", "用户ID", "用户名", "用户等级",
    "性别", "评论内容", "评论时间", "回复数", "点赞数",
    "IP属地", "是否是大会员",
]


def resolve_io(description: str = "") -> tuple[Path, Path, str]:
    """Parse the shared CLI options and return ``(input_path, outdir, dataset)``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        default=DEFAULT_DATASET,
        help="which comment export to analyse",
    )
    parser.add_argument("--input", type=Path, default=None, help="override the input CSV path")
    parser.add_argument("--outdir", type=Path, default=None, help="override the output directory")
    args = parser.parse_args()

    input_path = args.input or DATASETS[args.dataset]
    if not input_path.exists():
        raise SystemExit(f"input not found: {input_path}")
    outdir = args.outdir or (OUTPUTS / args.dataset)
    outdir.mkdir(parents=True, exist_ok=True)
    return input_path, outdir, args.dataset


def load_comments(path: Path) -> pd.DataFrame:
    """Load a comment export, validating the expected columns are present.

    The exports carry a UTF-8 BOM, which ``utf-8-sig`` strips. Reading the real
    header (rather than ``header=None, skiprows=1``) means a change in column
    order is tolerated and a change in column names fails loudly.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path.name} is missing expected columns: {missing}")
    df = df[df["评论内容"].notna()].copy()
    df["评论内容"] = df["评论内容"].astype(str)
    df["点赞数"] = pd.to_numeric(df["点赞数"], errors="coerce").fillna(0).astype(int)
    df["回复数"] = pd.to_numeric(df["回复数"], errors="coerce").fillna(0).astype(int)
    df["用户等级"] = pd.to_numeric(df["用户等级"], errors="coerce").fillna(0).astype(int)
    df["评论时间"] = pd.to_datetime(df["评论时间"], errors="coerce")
    return df
