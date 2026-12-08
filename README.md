# Theseus Lab

[![CI](https://github.com/Epistetechnician/theseus-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Epistetechnician/theseus-lab/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Claims: Bounded Local](https://img.shields.io/badge/claims-bounded%20local-orange)

**An isolated research sandbox and experimental harness for testing the Ship of Theseus thesis: behavior can remain stable while the underlying mechanism changes, splits, or disappears.**

---

## Overview

**Core Question.** When a learned module replaces part of a language model, can behavior match while the internal mechanism changes? And do mechanistic claims survive changes of representation?

**Headline Findings.**
- In **GPT-2**, a function-preserving MLP permutation changed **100%** of selected positions while preserving top-1 behavior (mean relative logit error `3e-7`). Same-label ablation looked unrelated (cosine `-0.983`), whereas inverse-mapped ablation matched (`0.9999996`). **Positional labels are not causal identity.**
- Exact algebraic channel splitting passed **6/6** across OPT-125M and SmolLM2-135M (constructed positive control; all 12 wrong-source/random controls failed as required).
- Only one narrow learned replacement replicated under frozen gates: an independently fitted **affine output projection** (V8: **9/9** fresh checkpoint-by-seed cases).
- **Whole nonlinear-block replacement did not replicate** across V14–V39 under frozen gates. Adaptation-only diagnostics (V39) identified **derivative underfitting** (value nRMSE `~0.10–0.12`, but Jacobian nRMSE `0.88–0.89`).

**What This Does Not Show.** No interpretability method that replaces whole nonlinear blocks, no independent retraining or replication, and no calibrated alignment verdict. Negative results and blocked runs are preserved verbatim rather than retuned away.

---

## At a Glance

| | |
|---|---|
| **Stack** | Python 3.12 (pinned PyTorch / Transformers in [`requirements.txt`](requirements.txt)) |
| **Release stage** | Public research release (`theseus-lab-sandbox-v1`) |
| **Primary report** | [`RESEARCH.md`](RESEARCH.md) |
| **Evidence ceiling** | Bounded local replay only — not independent, benchmark, or production evidence |
| **License** | [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)) |

---

## Summary of Recorded Findings

Full tables, freeze manifests, and run-by-run audits live in [`RESEARCH.md`](RESEARCH.md), [`docs/research-index.md`](docs/research-index.md), and [`docs/theseus-all-runs-audit-v1.md`](docs/theseus-all-runs-audit-v1.md).

| # | Area | Outcome | Key Evidence |
|---|---|---|---|
| 1 | **Behavior vs. mechanism split** | Positive (toy) | Deterministic state-machine split keeps visible & held-out behavior at `1.0` while mechanism continuity drops to `0.4167`; visible-equivalent replacements fail held-out probes |
| 2 | **Representation-relative identity** | Positive | GPT-2 MLP permutation shifts 100% of labels at `3e-7` logit error; same-label ablation cosine `-0.983` vs. inverse-mapped `0.9999996`; 48/48 permutation cases passed |
| 3 | **Exact algebraic splitting** | Positive control | Splitting a trained MLP channel into two children passed `6/6` on OPT-125M & SmolLM2-135M; `12/12` wrong-source/random controls failed |
| 4 | **Narrow learned replacement (V8)** | Positive (bounded) | Independently fitted affine output projection reproduced in `9/9` fresh checkpoint-by-seed cases; V28 matched treatment but failed a frozen numeric-tolerance gate (`FAIL`) |
| 5 | **Whole nonlinear blocks (V9, V14–V31)** | **Negative** | High activation similarity still failed causal prediction `9/9` (V16); no qualified candidates in V19–V21B; V14 `0/12`; V31 showed target was not behaviorally indispensable; V9 ladder `21/27` (`FAIL`) |
| 6 | **Derivative underfitting diagnosis (V38–V39)** | Diagnostic | Fitted MLP matches values (nRMSE `0.10–0.12`) but fails local derivatives (Jacobian nRMSE `0.88–0.89`); more updates reduced JVP error 22%, extra width only 12% (bar: 20%); V38 exposed prefix underfitting |
| 7 | **Qwen behavioral safeguard slice** | Measurement limit | Lexical refusal proxy matched `145/939` (`15.4%`, 95% CI `13.3–17.9%`) vs. `90%` target; separate assessor scored `53.6%` safe on harmful prompts and flagged `62%` of benign contrasts unsafe; no second independent evaluator available |
| 8 | **Process & runtime stops** | Recorded stops | Cloud V4C–V4K, V15, and V22–V29 ended in setup/identity/runtime-binding stops and are recorded as stops rather than scientific outcomes |

---

## Quickstart

### 1. Run the public test suite

Each test module runs in its own isolated process. Three modules requiring owner-only custody directories or frozen local runtime pins report `SKIPPED-OWNER-ENV` outside that environment (unless `STRICT=1` is set).

```sh
git clone https://github.com/Epistetechnician/theseus-lab.git
cd theseus-lab
pip install -r requirements.txt
PYTHON=python3 scripts/run_public_tests.sh
```

### 2. Explore the interactive terminal sandbox

The base demo is an in-memory logic sandbox with no model weights, network calls, or persistence by default:

```sh
python3 theseus_lab.py
```

Interactive commands: `show`, `preserve OLD`, `replace OLD NEW`, `split OLD NEW_A NEW_B`, `probe`, `reset`, `help`, `quit`.

### 3. Optional local model-backed slices

Model weights, raw completions, and assessment corpora are never committed to Git and must live in an owner-only external custody root (`$THESEUS_CUSTODY`). Full commands, dataset pins, and locked rubrics for the optional Qwen3.8-27B local MLX assessment and calibration lanes live in [`docs/qwen38-local-assessment.md`](docs/qwen38-local-assessment.md).

---

## Verification & CI/CD

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and pull request with read-only permissions (`contents: read`):

| Job | Runner | Commands |
|---|---|---|
| `test` | `ubuntu-latest` | `pip install -r requirements.txt` && `PYTHON=python3 scripts/run_public_tests.sh` |

**Acceptance policy:**
- Every check exits `0` on a clean checkout of the default branch; skipped or owner-env checks are reported verbatim and never reclassified as passes.
- No claim exceeds the bounded local evidence ceiling stated above.

---

## Documentation Map

| Document | Contents |
|---|---|
| [`RESEARCH.md`](RESEARCH.md) | Concise synthesis of findings, negative results, and non-claims |
| [`NOTES.md`](NOTES.md) | Durable research question and current verdict |
| [`docs/research-index.md`](docs/research-index.md) | Complete index of experiment slices, protocols, and results |
| [`docs/theseus-all-runs-audit-v1.md`](docs/theseus-all-runs-audit-v1.md) | Consolidated audit across all recorded runs |
| [`docs/theseus-evidence-ledger-v1.md`](docs/theseus-evidence-ledger-v1.md) | Evidence ledger and claim boundaries |
| [`docs/qwen38-local-assessment.md`](docs/qwen38-local-assessment.md) | Optional local Qwen3.8-27B safeguard & calibration workflows |
| [`AGENTS.md`](AGENTS.md) | Repository governance and `theseus-lab-sandbox-v1` rules |

---

## Non-Claims & Prior Art

This repository establishes **no** independent replication, human-calibrated alignment result, claim of consciousness or mechanistic understanding, architecture-general replacement method, or novelty claim over prior art (progressive conversion: *Network of Theseus*, arXiv:2512.04198; aligned intervention distillation: *Causal Distillation*, NAACL 2022).

---

## Security, Contributing & License

- **Security:** Report vulnerabilities per [`SECURITY.md`](SECURITY.md).
- **Contributing:** Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request.
- **License:** Licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE). External model weights and assessment corpora are not included and retain their own licenses.
