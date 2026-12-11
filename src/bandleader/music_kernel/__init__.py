"""Formal Music Theory Kernel & Proof-Oriented Checker (v0.1 — single source of truth).

Implements the 3-class rule model agreed by Councils #1, #2, and #3 + @advocate:
  1. HARD structural (non-waivable): Layer 0 time/duration validity, wind/vocal monophony,
     physical instrument range, max sample transposition, per-player resource limits.
  2. HARD profile (`L_ensemble` joint multi-instrument legality + licensed exceptions):
     versioned Low-Interval Limits table (`C4=60`), sustained vocal clash protection,
     wind breath budget, note role / explicit license tokens.
  3. SOFT (kept strictly outside the checker — belongs in generator/CP-SAT).

Empty-mask invariant: ONLY `Rest` is unconditionally legal (`Rest in Legal`).
`SustainPrevious` is NEVER blindly legal across a chord/vocal/breath boundary.
"""
