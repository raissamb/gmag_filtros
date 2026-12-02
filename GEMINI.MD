# gmag_filtros — Workspace Rules

## Project Overview
`gmag_filtros` is a Python scientific package for gravity and magnetic potential field processing using classical prismatic equivalent layers. It supports synthetic survey generation (grid and scattered observations), linear inversion (Cholesky, BVLS/TRF with positivity constraints, L-curve and discrepancy parameter selection), field transformations (upward/downward continuation, RTP, HGM, Poisson ratio, and future derivative/filter modules), and multi-layer regional-residual separation.

## Interaction & Workflow (Read-First)
- **Explain before editing:** When asked about Pylance warnings, bugs, or refactors, explain the root cause and propose the fix in chat first. Do not edit files until explicitly instructed to apply the change.
- **No unapproved execution:** Never run terminal commands, modify `.venv`, or install packages without explicit approval.
- **Read context accurately:** Inspect the relevant constants, config templates, and kernel modules before suggesting changes; do not guess function signatures or JSON keys.

## Python 3.12 & Strict Pylance
- Target **Python 3.12** using modern built-in generic and union syntax (`list[str]`, `dict[str, Any]`, `float | None`).
- All code must satisfy **strict Pylance** static type checking cleanly:
  - Narrow `None` / `Optional` values explicitly before attribute access or indexing.
  - Use explicit NumPy array annotations (`numpy.typing.NDArray[np.float64]`) where appropriate.
  - Respect SciPy, Pandas, Matplotlib, and Harmonica overloads to avoid `reportArgumentType`, `reportAttributeAccessIssue`, `reportCallIssue`, `reportOptionalMemberAccess`, and `reportOperatorIssue`.
  - Avoid `# type: ignore` unless strictly necessary; if unavoidable, explain why in a brief comment.

## Architecture & Coding Conventions
- **Paths & cross-platform safety:** Always use `pathlib.Path` instead of `os.path` or string concatenation. Development happens on Ubuntu (`linuxdev` branch), while `main` must remain compatible with Windows—never introduce OS-specific path assumptions.
- **Separation of concerns:** Keep core mathematical/inversion kernels decoupled from synthetic data generation, pipeline orchestration, and plotting or Streamlit dashboard code.
- **JSON-driven configuration:** Pipeline stages and transformations are driven by JSON config files (e.g., under `data/<dataset>/config/` using flags like `execute` and custom `output_field` names).
- **Centralized constants:** Store shared labels, parameter keys, defaults, and JSON config templates in the constants module (`module_const`). Avoid hardcoding magic strings, column names, or directory paths inside processing scripts.
- **Batch-safe plotting:** Never add interactive/blocking `plt.show()` calls in batch or pipeline scripts. Save figures to disk via `Path` objects and close them explicitly (`plt.close(fig)`).

## Documentation Policy
- **During prototyping/debugging:** Include strict type annotations and a single-line docstring summarizing the function's purpose. Do not write full parameter/return docstrings yet.
- **When finalizing:** Only generate full NumPy-style docstrings (Parameters, Returns, physical units, and brief methodology notes) when explicitly asked to document or finalize a tested function.

## Session Handoff (Multi-PC Workflow)
- **Wrapping up:** When asked to "wrap up" or "update session notes", propose an updated version of `SESSION_NOTES.md` summarizing completed work, active files/datasets, unresolved Pylance warnings or bugs, and the exact next step. Keep it concise (under 40 lines).
- **Resuming:** When the user starts a session by referencing `@SESSION_NOTES.md`, read it first and confirm the immediate next step before suggesting code changes.

## Core Scientific Stack
NumPy, SciPy, Pandas, Matplotlib, Seaborn, Harmonica, Streamlit. Prefer vectorized NumPy/SciPy operations over Python loops for grid and Jacobian computations.