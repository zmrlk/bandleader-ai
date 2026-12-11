# Contributing to Bandleader AI

Thank you for your interest in contributing. This project follows strict licensing, verification, and reproducibility standards.

## Hard Rules

1. **Permissive licenses only:** Code contributions are licensed under **Apache-2.0**. Do not introduce GPL, AGPL, CC-BY-NC, or CC-BY-SA dependencies or weights. In particular, do not add imports of `soxr`, `pedalboard`, `fluidsynth`, `librosa`, `demucs`, or `espeak`.
2. **No copyrighted audio or personal data:** Never commit commercial recordings, separated stems, copyrighted MIDI transcriptions, personal voice samples, or absolute local paths (`/Users/...`, `/home/...`). Use synthetic DSP test signals or CC0 fixtures.
3. **Fail-closed verification:** Every boundary (external model output, score IR, vocal notation, audio gates) must validate inputs explicitly and fail closed on invalid data rather than silently falling back.
4. **Tests required:** Add deterministic unit tests (including negative/rejection tests) under `tests/` and verify the full suite passes.

## Local Setup & Checks

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests examples
```

## Pull Request Checklist

- [ ] `pytest` passes with 0 failures (including `tests/test_oss_hygiene.py`).
- [ ] `ruff check src tests examples` passes with 0 errors.
- [ ] New third-party libraries or optional external models are documented in `NOTICE`.
- [ ] No binary audio files, checkpoints, or personal paths are staged.
