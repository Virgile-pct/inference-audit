# inference-audit

Checking from outside that an LLM inference node serves the model it claims, by comparing
the top-20 logprobs it returns with a reference running the same engine on another backend.
This is the work behind [Mesh-LLM/mesh-llm#1233](https://github.com/Mesh-LLM/mesh-llm/issues/1233).
A standalone auditing tool will live here; for now the repository holds the pre-registration
of the confirmatory runs of the technical report.

## Report

Pourchet, V. (2026). *Checking that a peer-to-peer inference node serves the model it claims:
honest noise, substitutions and forgery on llama.cpp* (version 1). Zenodo.
[doi:10.5281/zenodo.25084303](https://doi.org/10.5281/zenodo.25084303)

The deposit holds the report, its code and result files, the network verdicts, both revealed
audit corpora, and the raw generations of every lab run. Section 8 reports the confirmatory run
pre-registered below, with the hypotheses that were not supported.

## Pre-registration

`preregistration/confirmatory-1/` was committed before any confirmatory measurement started.
The commit's timestamp is the freeze date. It contains:

- `PREREG.md`: questions, hypotheses H1 to H5, statistics, and the amendment of 9 Dec 2026
  that fixes the prompts, the model files, the backend pairs and the group rule;
- `select_prompts.py`: chooses the 300 prompts from the two sealed audit corpora by
  SHA-256, after checking each corpus against its published commitment (both corpora are
  revealed now, on #1233 and in the Zenodo deposit);
- `fixe_conf1.ps1`: the measurement driver; `genscore.cpp` and `add_cand.py`: the
  measurement tool and the candidate merger it calls;
- `baselines.py`, `fq_an.py`: the analysis code;
- `manifest_conf1.json`: SHA-256 of the twelve GGUF files;
- `SHA256SUMS`: hashes of all of the above.

`ADDENDUM.md` and `confirm_conf1.py` were added on 9 Dec, during the runs and before any score
was read: the frozen analysis scripts did not apply the amendment's split as written (see the addendum).

Results under this plan, including hypotheses that are not supported, are in section 8 of the report.

## Licence

Apache-2.0, like Mesh LLM.
