# trinity-claraParameter — Parameter Golf Implementation

**DARPA CLARA / Parameter Golf Challenge — Trinity Cognitive Stack**

## DARPA CLARA Context

This repository is the **Parameter Golf implementation track** within the broader Trinity / CLARA program. It is *not* the formal CLARA submission package; rather, it is one of several engineering tracks whose results feed into that package.

- **Submission package**: [gHashTag/trinity-clara](https://github.com/gHashTag/trinity-clara) — DARPA CLARA PA-25-07-02 submission (canonical artifacts, audit witness, appendices, manifests).
- **Sibling implementation**: [gHashTag/parameter-golf-trinity](https://github.com/gHashTag/parameter-golf-trinity) — separate Parameter Golf experimental track. This repo (`trinity-claraParameter`) focuses on the Trinity Cognitive Stack composition (φ-mathematics + GF16 + HDC/VSA) targeted at the Parameter Golf leaderboard; `parameter-golf-trinity` is an adjacent variant. Treat the two as parallel tracks rather than one being a fork of the other.

## Concept

The Trinity Cognitive Stack applies φ-mathematics to create theoretically-grounded parameter-efficient models:

1. **Foundation** ([zig-golden-float](https://github.com/gHashTag/zig-golden-float), [zig-physics](https://github.com/gHashTag/zig-physics))
   - GF16 numeric core for quantization
   - φ-geometry constraints for model structure
   - Particle physics constants (CHSH, GF constants)

2. **Cognition** ([zig-hdc](https://github.com/gHashTag/zig-hdc), [zig-vsa](https://github.com/gHashTag/zig-vsa), [trinity-agents](https://github.com/gHashTag/trinity-agents), [agi-hackathon](https://github.com/gHashTag/agi-hackathon) benchmarks)
   - Hyperdimensional Computing as substrate for parameters
   - Vector Symbolic Architectures for compositional parameter binding
   - Multi-agent orchestration for training/inference
   - 5 AGI tracks (Learning, Metacognition, Attention, Executive, Social)

3. **Orchestration** ([trios](https://github.com/gHashTag/trios) MCP, [trinity](https://github.com/gHashTag/trinity), [trinity-training](https://github.com/gHashTag/trinity-training))
   - Git operations via trios-git + gitbutler
   - Parameter-efficient tuning pipeline
   - Training orchestration via trinity-training

## Battle Plan

| Day | Branch | Technique | Target BPB | Status |
|---|---|---|---|---|
| 1 (19 apr) | `battle/v01-baseline` | reproduce | 1.2244 | |
| 2-3 (20-21) | `battle/v01-sota-stack` | Int6+Muon+SmearGate+BigramHash+zstd22 | 1.14 | |
| 4-5 (22-23) | `battle/v02-bitnet` | ternary b1.58 | 1.12 | |
| 6-7 (24-25) | `battle/v03-gf16` | golden-float quant | 1.11 | |
| 8-9 (26-27) | `battle/v04-hslm` | φ-attention + Fib heads | 1.105 | |
| 10 (28) | `battle/v05-final` | ensemble | 1.10 | |
| 11 (29) | PR submit | write-up + 3 seeds | ⚡ | |

## Novel Trinity Aces

### 1. GF16 Weight Quantization
- GF16 = Golden Float + zstd-22 compression
- Instead of int6 (6 bits), uses φ-distributed 16-bit floats in golden-ratio basis
- Better compression than int6 due to log-normal weight distribution
- Reference implementation: [tt-trinity-gf16](https://github.com/gHashTag/tt-trinity-gf16)

### 2. BitNet b1.58
- Ternary weights {-1, 0, +1} = 1.58 bits/weight
- Fits ~67M params in 16MB vs 21M with int6

### 3. φ-Schedule LR Decay
- `lr = base_lr * (1/PHI)^(step/total)` instead of cosine

### 4. Fibonacci Attention Heads
- 1, 1, 2, 3, 5, 8, 13 = 33 heads total
- vs standard 8-head uniform

### 5. Sacred Bottleneck
- `hidden_dim = 377` (Fibonacci number)
- vs baseline 512

## Competitor Weaknesses (from Parameter Golf leaderboard)

1. ❌ LoRA/QLoRA: no rank-based math motivation
2. ❌ GPTQ/AWQ: quantization without geometric foundation
3. ❌ BitNet: binary, loses structure
4. ❌ Compression stalled at zstd-22/lzma
5. ❌ GPT-style only, no SSM/Mamba
6. ❌ Random init, could pre-initialize from φ-generated weights
7. ❌ No VSA binding for parameter representation

## Formal Verification & Provenance

The underlying Trinity formalization lives in [gHashTag/t27](https://github.com/gHashTag/t27) (Coq). The audit snapshot as of **2026-05-12** is:

- 28 `.v` files
- 218 stated `Theorem` / `Lemma` declarations
- 162 `Qed.` (closed proofs)
- 32 `Admitted.` (open obligations)
- 2 `Abort.`
- **Fully proven φ identity**: `coq/Kernel/Phi.v::phi_inv_sq_sum_three` (closed by `Qed`).

> Earlier write-ups have circulated a "84 fully-proven theorems" figure. That number is **stale** and should not be cited from this repo. The numbers above are the audited counts; closed proofs are tracked by `Qed` not by aggregate claim.

### Zenodo provenance / software artifacts

These DOIs archive provenance and software artifacts. They are **not** the proof source — the canonical proof source is [`gHashTag/t27`](https://github.com/gHashTag/t27).

- [10.5281/zenodo.19227879](https://doi.org/10.5281/zenodo.19227879) — provenance/software artifact
- [10.5281/zenodo.19227877](https://doi.org/10.5281/zenodo.19227877) — provenance/software artifact
- [10.5281/zenodo.18947017](https://doi.org/10.5281/zenodo.18947017) — provenance/software artifact

## PhD Monograph

The doctoral monograph backing the Trinity programme is maintained in [gHashTag/trios/docs/phd](https://github.com/gHashTag/trios/tree/main/docs/phd).

The monograph makes **no AGI claim**. The framing it argues for is **"verifiable distributed cognition"** — a formally auditable substrate for distributed cognitive work, with proof obligations tracked in `t27` and engineering tracks (this repo, `parameter-golf-trinity`, `tt-trinity-gf16`, `trinity-training`, `trinity-agents`) feeding empirical evidence into the submission package.

## Runpod Grant Status
- **Status**: 🔄 Pending application
- **Request**: 1000 H100-credits
- **Angle**: Novel GF16 golden-ratio float quantization

## Threshold for SOTA
- +0.005 nats improvement
- 3-seed averaging for statistical significance

## TODO — Legal & Citation Metadata

This single-file repo currently ships without explicit legal/citation metadata. Before any external release the following should be added (intentionally left as TODOs rather than invented):

- [ ] `LICENSE` — license terms to be decided by the repo owner; do not assume.
- [ ] `CITATION.cff` — citation metadata (authors, title, DOI link to the relevant Zenodo record, version).
- [ ] `NOTICE` — third-party attributions, if any dependencies require them.

These are deliberately not pre-populated to avoid asserting a license or authorship metadata that has not been confirmed.
