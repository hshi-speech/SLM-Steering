# Experiment map

Internal code names used in reports, summaries, logs and the paper, and what they are now.

| Directory | Internal name | Dates (2026) | Question | Models | Pre-registered commit | Final code | Reads from | Produces for later rounds |
|---|---|---|---|---|---|---|---|---|
| `experiments/01_audio_silence_steering` | "round 0" replication, "information audit", "step 1" controls, "designs A/B/C" | Dec 18-21 | Does audio-minus-silence steering replicate; where do its gains come from | 5 | (not pre-registered) | - | `data/mmau/test_mini.parquet` | `cache/mmau_<tag>.pt`, `cache/tok_<tag>.pt`, `cache/head_omni7b.pt` |
| `experiments/02_intermediate_layer_lens` | TFO-01 | Dec 21 | Intermediate-layer letter lens as a label-free correction rule | 3 | `e82b69e` | `8324330` | round-0 caches (readout check) | `results/items.json`, `results/pairing_<tag>.json`, `cache/perm_<tag>.pt` (all rotations x audio/silence/mismatch) |
| `experiments/03_error_anatomy` | TFO-02 | Dec 21-22 | Not heard vs heard-but-unused; caption-then-answer; label-free debias | 3 | (config committed first, `8f66bbb`) | `a70d197` | 02 items/pairing | - |
| `experiments/04_question_first_listening` | TFO-03 | Dec 22 | Question-first and re-listen templates | 3 | `8c8d645` | `2679d21` (report `a28a451`) | 02 items/pairing/perm cache | `cache/cond_<tag>_<cond>.npz` (14 conditions) |
| `experiments/05_acoustic_verification_rule` | TFO-04 | Dec 22 | Frozen acoustic-evidence rule for B-vs-L disagreements; equal-budget baselines | 3 | `49b9d13` | `cd70b81` (report `1ce96ac`) | 04 condition caches, 02 perm cache | - |
| `experiments/06_published_methods_replication` | TFO-05 | Dec 22-23 | Controlled replication of MATA, AAD, TCD, VTI-audio, crop, sink, prompt vote | 3 | `27511f0` | `2ce2a8f` (post-hoc `e06241f`) | 02 items/pairing, 04 B and B_S caches | - |

Model tags: `q2a_instruct` = Qwen2-Audio-7B-Instruct, `r1aqa` = R1-AQA, `qwen25omni`/`omni7b` = Qwen2.5-Omni-7B,
`omni3b` = Qwen2.5-Omni-3B, `voxtral` = Voxtral-Mini-3B-2507.

## Paths

* The scripts ran at `/home/zixiongsu/steering/` with the per-round directories named `TFO-01` ... `TFO-05`;
  absolute paths in scripts and configs still say so.
* Relative cross-round references in `config.json`, `run_all.sh` and `run_chain.sh` of experiments 3-6
  (`../TFO-01/...`, `../TFO-03/...`) were rewritten to the new directory names when the repository was
  reorganised. Nothing else in those files changed; `git diff <pre-registered commit> -- config.json` shows it.
* `cache/` directories (model caches, 26 GB in total) are not in the repository. Experiment 1 results that were
  written flat into one `results/` folder were sorted into `results/{replication,controls,audit,designs}` here;
  the scripts still write to `results/`.

## History

Experiments 2-6 were imported with `git subtree add` from their per-round repositories (hashes preserved) and then
renamed. The imported commits store files at their own root, so `git log --follow` does not cross the import; a round's history is the second parent of its import commit: `git log 5c35c48^2` (experiment 2), `f20741b^2` (3), `38df54d^2` (4), `5e082b5^2` (5), `4954cf5^2` (6). Three commits of experiment 6 were
re-authored on import (5b211ed -> a33b13d, 14fad24 -> 2ce2a8f, 7c25a5b -> e06241f; identical trees).
