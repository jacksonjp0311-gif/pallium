# Agent instructions for Pallium

Read PAPER.md completely before any edit or measurement.

## Math you must use

- Angular displacement: \(\theta = \arccos(\langle h_{in}, h_{out}\rangle / (\|h_{in}\| \|h_{out}\|))\)
- Rotation from SVD: \(W = U \Sigma V^\top\). Apply only to the orthogonal factor.
- Never collapse a pure-rotation proposal into a value-space edit and call it angular.

## Control (mandatory before any Observed claim)

A pure-rotation sequence must produce a final bearing that no equal-budget value-space edit can match on a frozen held-out set. If it cannot, the result is Open or Rejected.

## Bug2Eval

Any failed control, unstable \(\theta\), or non-orthogonal rotation must be captured as a regression case via Bug2Eval.

## Anti-jobs

- Do not promote on score gains that the Colorado-style beyond-reach test recovers.
- Do not claim the method works until the Section 4 control is passed.
- Do not invent consciousness or non-computational mechanisms.

Status remains Open until evidence moves it.
