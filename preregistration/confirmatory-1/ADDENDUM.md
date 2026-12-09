# Addendum of 9 Dec 2026: the confirmatory analysis script

Added while the confirmatory runs were going and before any of their scores was read.

Two frozen files do not apply the amendment of 9 Dec as written:

- `baselines.py` cuts its own 50/50 split by a seed-1233 shuffle of the prompts it finds,
  while the amendment fixes 100 calibration and 200 held-out prompts from `split.json`;
- `fq_an.py` has no groups (H4 is about groups of 5) and expects Llama file names.

`confirm_conf1.py` applies the amendment's split and rules (H1 to H5, rule B for groups,
groups from distinct held-out prompts) and takes every per-answer statistic from the
frozen code: it imports `baselines.py` after checking its SHA-256 and computes drift as
`fq_an.py` does. With `--frozen` it also runs both frozen scripts unchanged on renamed
copies of the run files, so the report gives results under both plans, as section 5 of
`PREREG.md` requires. The amendment's split is the confirmatory one; the frozen scripts'
own split is reported as a robustness check.

How each verdict is read is stated in the script's docstring: a 95% Clopper-Pearson
interval wholly on one side of the bound decides a single-answer rate; group rates (1,000
draws from a finite set) and the H5 comparison use point estimates.
