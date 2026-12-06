![Pallium banner](banner.svg)

# Pallium

**Angular displacement as a training primitive for open-weight models.**

Status: DRAFT — HOLD  
Evidence label: Open (hypothesis). No experiment has been run.

Pallium is the instrument that measures and (eventually) steers the bearing of a residual stream. It does not claim to have solved weight editing. It claims that the measurement should be angular, not merely value-based, and that any proposed edit must pass a control that value-space methods cannot trivially match.

## Reading order

1. [PAPER.md](PAPER.md) — the hypothesis, definitions, control, and HOLD gate.
2. `src/pallium/` — the measurement and rotation-application tools.
3. This README.

## Core claim (Open)

A sequence of pure rotation operators, computed by a meta-model from a task description, can move the residual-stream bearing of a frozen open-weight model onto a correct next-token direction that an equal-budget value-space edit cannot reach.

Falsified if every successful angular sequence is matched by an equal-cost value-space edit, or if the angular method fails the control in Section 4 of the paper.

## Tool

The package in `src/pallium/` provides:

- `measure_displacement(h_in, h_out)` — arccos of normalized residual-stream dot product.
- `apply_rotation(weight, rotation_matrix)` — applies a pure orthogonal factor while preserving the stretch.
- CLI entry point for agents: `python -m pallium measure` and `python -m pallium apply`.

Any agent touching this repo must read PAPER.md first. The math is the interface. Do not invent value-space shortcuts and call them angular.

## Dependency

Bug2Eval is expected as a sibling or installed dependency for regression capture of any failed bearing. See `requirements.txt`.

## What is not claimed

- No demonstration.
- No replacement of gradient descent.
- No consciousness or non-computational mechanism.

## HOLD Gate

> Hypothesis only. Control not yet run. All quantitative statements are Open.

---

*Initialized 2026-12-06. Additive descendant of WeightCrack and Interior Web Transformer.*
