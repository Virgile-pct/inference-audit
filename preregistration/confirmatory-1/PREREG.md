# Pre-registered analysis plan (#1233 technical report)

Draft of 4 Dec 2026. To be frozen, hashed (SHA-256) and the hash published next to the sealed corpus commitment **before** the confirmatory runs below start. Anything run before the freeze is exploratory and is reported as such.

## 1. Questions

- **Q1 (honest floor).** For a fixed GGUF file and llama.cpp commit, how far apart are the node's top-20 logprobs and a same-engine reference on another backend, with no substitution?
- **Q2 (substitution).** Does the pilot's truncated KL flag whole-GGUF quantization substitutions served as the claimed file, one answer at a time and in groups?
- **Q3 (forgery).** Do the text check (greedy) and the drift statistic (sampled) flag answers written by another model or quant whose logprobs come from the claimed model?
- **Q4 (baselines).** On the same pairs and splits, how do LOGIC-style KS, first-token tracking and MMD (Model Equality Testing) compare?

## 2. Hypotheses (confirmatory)

- **H1.** Held-out honest false-alarm rate of the single-answer pilot rule is at most 5% (upper end of a 95% Clopper-Pearson interval), on every backend pair.
- **H2.** Q4_K_M and Q4_K_S served as Q8_0 are flagged in at least 95% of single answers, on every family.
- **H3.** Q6_K served as Q8_0 is flagged in at least 90% of single answers and 99% of groups of 5.
- **H4.** Quantized forgers (cheap quant decodes, claimed file prefills) are flagged by drift in at least 90% of groups of 5 at T 0.7, at a held-out honest group false-alarm rate of at most 5%.
- **H5.** The pilot's single-answer detection rate is at least that of each baseline on every substitution pair.

Each hypothesis is reported as supported, not supported, or inconclusive (interval straddles the bound). No hypothesis is dropped after the data are seen.

## 3. Data

- **Prompts.** The sealed audit corpus; for each run a fixed subset of 100 prompts chosen by SHA-256 of (corpus hash, run name), not by hand.
- **Models.** Three families (Qwen, Gemma, Llama) with Q8_0 as the claimed file; substitutes Q6_K, Q4_K_M, Q4_K_S. File SHA-256 recorded in the artifact manifest.
- **Backends.** Node: CUDA (RTX 4070 Ti), Vulkan (Radeon 780M). Reference: CPU. Same llama.cpp commit for all.
- **Decoding.** T 0.7, seed 1233, 200 tokens; greedy (T 0) runs for the text check. One answer per prompt for the pilot; two or more for MMD.

## 4. Statistics

- **Unit of split: the prompt.** Honest prompts are shuffled with seed 1233 and cut in half: calibration and held out. A prompt never appears in both halves; substitutes are evaluated on all their answers.
- **Pilot rule.** Threshold = highest honest divergence in the calibration half; an answer is flagged above it. Groups of n: threshold = highest mean over 1,000 draws of n calibration answers.
- **Drift rule.** Threshold = lowest honest drift in the calibration half, minimum 32 tokens per answer; groups as above.
- **Text rule (greedy).** Agreement with the reference's first choice, teacher-forced; threshold = lowest honest agreement, with the margin rule of `adjudicate.py` (inconclusive band).
- **Reported for every cell.** Rate, 95% Clopper-Pearson interval, number of answers and distinct prompts, AUC (ties half) against honest answers, and group rates for n = 3, 5, 10.
- **Repeated splits.** As a robustness check only: 1,000 random prompt splits, mean and 5th/95th percentiles. The fixed seed-1233 split is the confirmatory one.
- **Minimum length.** Answers under 8 tokens (pilot, baselines) or 32 tokens (drift) are excluded and counted.

## 5. Stopping and exclusions

- A run is excluded only for a recorded machine failure (non-zero exit, truncated file), and then re-run in full with the same seed. Exclusions are listed.
- No threshold, statistic or minimum length is tuned after the confirmatory data are seen. Changes go into a dated amendment, and results under both plans are reported.

## 6. Exploratory (not tested as hypotheses)

Load (64 requests in flight), colder forgers, MMD under greedy decoding, and any backend or model added after the freeze.

## 7. Amendments

**4 Dec 2026, before the confirmatory runs.**
- Group rule: the confirmatory tables report both rule A (extreme mean of random calibration groups) and rule B (group mean against the single-answer threshold). Rule B was found on exploratory data (`group_rule.py`): rule A's group false alarms reached 3% on Llama 8B with 50 calibration answers.
- Calibration size: at least 100 distinct calibration prompts per model and setting, since the single-answer false-alarm rate is 1/(N+1) (`calib_n.py`).
- LOGIC baseline: its published rule is to accept only when the KS p-value reaches 0.95; the earlier reading p < 0.05 is reported alongside.
- Added after the freeze, exploratory under section 6: the quantized forger, serving settings (flash attention, KV cache), long answers, the 30B-A3B MoE.

**9 Dec 2026, before the confirmatory runs. This amendment and the files it names are what is frozen.** Where it differs from sections 3 and 4, it replaces them.

- **Prompts.** `select_prompts.py` (SHA-256 recorded with the freeze) keys every prompt of the sealed corpora v1 (`787982ea…`) and v2 (`d99afd40…`) by SHA-256 of both commitments, the run name `confirmatory-1`, the corpus and the index, after checking each corpus against its published commitment. The 300 smallest keys are kept: 100 calibration prompts and 200 held-out prompts, by a seed-1233 shuffle. The same 300 prompts serve every family and backend. This replaces the per-run subset of 100, which the amendment of 4 Dec (at least 100 calibration prompts) made too small; 200 held-out answers let H1 tolerate up to 4 false alarms (Clopper-Pearson upper bound 5.0%).
- **Families and files.** Claimed file Q8_0, substitutes Q6_K, Q4_K_M, Q4_K_S, in three families:
  - Qwen2.5-0.5B-Instruct: Q8_0 and Q4_K_M from the official Qwen GGUF repository; Q6_K and Q4_K_S quantized from the official fp16 file with `llama-quantize` of the same llama.cpp commit, without an importance matrix.
  - Gemma 4 E4B: Q8_0 from ggml-org; Q6_K and Q4_K_M as in the exploratory runs; Q4_K_S quantized from the BF16 file as above.
  - Llama 3.1 8B Instruct: Q8_0, Q6_K, Q4_K_M, Q4_K_S from bartowski.
  The SHA-256 of every file is added to the manifest before the first run.
- **Backend pairs.** Pair A: node on CUDA (RTX 4070 Ti), reference on CPU (Ryzen 7 7800X3D). Pair B: node on CPU, reference on CUDA, as in the deployment. Vulkan leaves the confirmatory plan: the Radeon 780M cannot hold the top-20 scoring pass of the 8B models (4 Dec). H1 is tested on pairs A and B; H2, H3 and H5 on pair A.
- **Forgers (H4).** For each family, the Q4_K_M and Q4_K_S answers of pair A, with the top 20 of the claimed Q8_0 from a prefill on CUDA, judged by drift on the CPU reference.
- **Groups.** Group hypotheses (H3, H4) are decided with rule B (group mean against the single-answer threshold), chosen now because rule A's group threshold fails for nodes outside its calibration backends (section 7 of the report). Rule A is reported alongside. Groups are drawn from distinct held-out prompts, 1,000 draws.
- **Decoding.** T 0.7, seed 1233, 200 tokens, for every confirmatory run. Greedy runs (the text check) are not part of any hypothesis and stay exploratory.
- **Analysis code.** `falsification/baselines.py` and `falsification/fq_an.py` at the frozen hashes; a script added for the confirmatory tables only reads their outputs.
