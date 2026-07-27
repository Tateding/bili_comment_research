# Bilibili Comment Research

A comment-research project analyzing long-term investing / passive-investing
discussions on two Bilibili videos: an "early retirement" video and a
"permanent portfolio" video. It classifies comments into sentiment and
argument categories using rule-based (keyword/regex) classifiers, then
generates HTML research reports.

The comments themselves are in Chinese, so the classification keyword lists,
category labels, and generated report prose are in Chinese by necessity --
they describe and quote Chinese-language text for a Chinese-speaking reader.
Code, comments, and this README are in English.

## Privacy

The raw comment exports carry real Bilibili usernames, numeric user IDs,
avatar URLs, and free-text bios for a few thousand real people who did not
consent to their data being redistributed. **Raw exports are never committed
to this repository.**

What ships instead is a redacted copy (`data/redacted/`), produced by
`src/anonymize.py`:

- username / user ID -> a stable, salted-hash pseudonym per dataset
- comment ID -> dropped (a real ID would let anyone look the comment back up
  via Bilibili's API and re-identify the pseudonym)
- parent-comment ID -> pseudonymized rather than dropped, because
  `research_report.py` uses "is this field non-null" to filter out replies;
  hashing preserves that signal while destroying the ID's lookup capability
- avatar URL, bio -> dropped outright (free text can contain identifying
  detail no automated rule can safely filter)
- IP location -> kept as-is; it is already province-level in the source
  export, coarse enough not to identify an individual on its own
- comment text, timestamp, likes, replies, level, gender -> kept unchanged;
  this is the actual data the analysis is about

If you have your own raw scrape, run `python src/anonymize.py` to produce the
redacted files, or pass `--input <path>` to any analysis script to point it at
your own raw export directly (not recommended for anything you intend to
publish).

## Data

```text
data/redacted/early_retirement_investing_comments.csv   # 3361 comments, committed
data/redacted/permanent_portfolio_comments.csv          # 1314 comments, committed
data/raw/                                                # your own raw scrape, gitignored
```

## Running

All scripts resolve paths against the project root and take a `--dataset`
option, so the same pipeline runs for either video. From the repo root:

```powershell
python .\projects\bili_comment_research\src\research_report.py --dataset early_retirement
```

Datasets: `early_retirement` (3361 comments) and `permanent_portfolio` (1314).
`--input` and `--outdir` override the defaults.

| Script | Purpose | Extra deps |
| --- | --- | --- |
| `classify_opinions.py` | 9-category viewpoint classification -> `output_classified.csv` | none beyond `pandas` |
| `research_report.py` | argument-dimension research report | none beyond `pandas` |
| `analyze_v4.py` | sentiment report with 10 charts + word cloud | `jieba`, `plotly`, `wordcloud` |

`analyze_v4.py` fails with an explicit install hint (rather than a raw
`ModuleNotFoundError`) if its plotting dependencies are missing:

```bash
pip install jieba plotly wordcloud
```

## Outputs

Written per dataset:

```text
outputs/early_retirement/{research_report,analysis_report}.html
outputs/early_retirement/output_classified.csv
outputs/early_retirement/charts/
outputs/permanent_portfolio/...
```

## Known Limitations

- The sentiment rules in `analyze_v4.py` and the argument rules in
  `research_report.py` are separate keyword lists that overlap but have
  drifted apart. They are deliberately left unmerged: consolidating them
  would silently change the published numbers. Merge only alongside a
  labelled test sample.
- Negation is matched by substring, so a construction like `不是不推荐` can
  be scored the wrong way.
- The `CORRECTNESS` scores in `classify_opinions.py` are subjective priors
  assigned per category, not measured values. Treat them as an opinion, not
  data.
