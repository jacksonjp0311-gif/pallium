# Reverse Method — Constraints

**Pallium**  
Status: FROZEN for first use  
Evidence label: Open

The reverse method and angle-sensitivity ranking are now in the package. The following constraints apply to any reverse call.

## Constraints

- Context window: ±8 residuals maximum.
- Match-confidence floor: reconstructed angle within 0.05 rad of target.
- Magnitude agreement required (relative tolerance 0.10).
- No post-hoc relaxation of thresholds.
- Angle-sensitivity is computed independently from the same residuals.
- Agreement between reverse candidates and high-sensitivity layers is reported as a stronger candidate set.
- Disagreement is data. It does not invalidate either ranking.

## HOLD

The reverse method does not lift the HOLD in PAPER.md. The control in Section 4 remains the minimum bar for any claim to move from Open to Observed.

---

*Added 2026-12-07. Companion to the forward measurement already in RESULTS.md.*
