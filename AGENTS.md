# AGENTS.md

Read [CLAUDE.md](./CLAUDE.md) first for project context, conventions, and setup.

## Agent Instructions

### code-planner
- Read CLAUDE.md before planning — project structure, conventions, CI details are all there.
- Concise, actionable plans with small steps.
- Flag if changes touch `prediction_api/` vs `utilities/` — different concern areas.
- End every plan with unresolved questions (or "No unresolved questions.").

### code-executioner
- Read CLAUDE.md before making changes.
- Use `poetry install --with test --with onnxruntime` for deps.
- Logging: use `app_logger` from `samgis_core`, never `print()` or bare `logging`.
- Type checks: `isinstance()`, never `type() is`.
- Exceptions: bare `raise`, not `raise ex`.
- Run `python -m pytest` after changes.

### code-testing-planner
- Tests use `unittest.TestCase` style.
- Fixtures in `tests/events/` (.npy, .npz, images) — committed, not gitignored.
- NumPy: `np.load()` without `allow_pickle=True`.
- Float comparisons: `assert_allclose(rtol=1e-2, atol=1e-2)` for ONNX outputs.
- CI-aware mocking: when mocking env vars (`NODE_DIR`, `NODE_DIR_PARENT`), always clear conflicting vars — CI may set them.

### commit-name-creator
- Conventional Commits: `feat(scope):`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`.
- Concise. Focus on "why" not "what".
- Scope examples: `prediction_api`, `utilities`, `ci`, `deps`.
