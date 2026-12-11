# Bandleader AI

**Local, modular AI Music Ear, Formal Music Theory Kernel, Masked System-1 Arranger, Vocalist, and Pure-Python SFZ Engine.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)

Bandleader AI is an open architecture for building **listening, music-theory-verified AI ensembles** that run locally on standard hardware (CPU / Apple Silicon).

Instead of asking a single monolithic generative model to output raw audio waveforms or flat MIDI, Bandleader AI separates **hearing**, **formal musical verification**, **decision making**, and **deterministic acoustic execution** into four strictly bounded layers.

---

## Core Idea: Separate Thinking from Playing

In ensemble music, timing jitter above `10–20 ms` breaks the groove, while unverified note generation produces low-interval mud, vocal clashes, and physically impossible parts. Bandleader AI enforces four strict boundaries:

```mermaid
flowchart LR
    Audio["Raw Audio / Stems"] --> Ear["1. The Ear (DSP + Optional Neural Clock)"]
    Ear -->|"BeatGrid, Harmony HMM,\nDramaturgy, Vocal F0"| Dir["2. System 2: Section Director\n(High-level arc / optional local LLM)"]
    Ear -->|"Bar features & cues"| S1["3. System 1: Masked Musician Router\n(Hard Masking + FSM + ABSTAIN)"]
    Dir -->|"Validated SectionPlan"| S1
    S1 -->|"ScoreIR / VocalScore"| Kernel["Formal Music Kernel (Fail-Closed)\nRanges, Monophony, Berklee LIL,\nVocal Collisions, Breath Budgets"]
    Kernel -->|"Verified ScoreIR + Witnesses"| Exec["4. Deterministic Hands & Render\n(Rudiments, SFZ Engine, Optional Vocoders)"]
    Kernel -->|"Violations (Witnesses)"| S1
```

### What "The Ear" Does

The listening subsystem ("The Ear") converts audio into structured, bar-aligned musical evidence using pure NumPy/SciPy DSP (plus optional permissive MIT/Apache-2.0 neural models when installed):

- **Beat & Meter Clock (`drum_director.ear_v2`, `music_kernel.rhythm_grid`):** Bar-by-bar dramaturgy, `TempoMap`, energy curves, stop/drop detection, 16th-note accent maps, vocal breath windows, and section boundary detection from drumless audio.
- **Functional Harmony & Monophonic F0 (`music_kernel.functional_ear`):** Beat-synchronous 24-key / 24-chord Viterbi HMM on vocal-free Constant-Q chroma, plus key/tessitura-constrained YIN + Viterbi pitch tracking for bass and lead melodies.
- **Percussion & Polyphonic/Ensemble Ears (`music_kernel.drum_ear_nmf`, `combo_band_ear`, `voice_stream_ear`, `polyphonic_ear`, `orchestral_layer_ear`):** NMF percussion decomposition, rhythm-section stream separation, and harmonic voicing extraction.
- **Vocal Ear & Canonical Score (`vocalist.transcriber`, `vocalist.schema`, `vocalist.phonetics`, `vocalist.phrase_performance`):** Centered 64 ms Viterbi YIN CMNDF F0 extraction with breath detection, syllable-to-note alignment (`VocalScore`), MIDI Type 1 export with pitch bends, and harmonic-comb vocal mel conditioning.

### Formal Music Kernel (Fail-Closed)

Every symbolic ensemble arrangement (`ScoreIR`) is checked jointly across all active players by `bandleader.music_kernel.checker` against a versioned rule table (`src/bandleader/music_kernel/rules.json`, scientific `C4 = 60`):

| Category | Enforced Invariants |
| :--- | :--- |
| **Hard Structural** | Positive durations, valid MIDI velocity `1..127`, known instruments, physical `[midi_min, midi_max]` ranges, strict monophony for monophonic voices, bounded sample transposition. |
| **Hard Ensemble / Profile** | Local chord/tension membership or precondition-checked license (e.g., `dominant_b9` only on dominant chords), joint **Berklee Low Interval Limits** across *all* simultaneous instruments (catching bass + keys/brass clashes), vocal `m2`/`m9` collision blocking, and wind breath budgets (`max_phrase_s`, `min_breath_s`). |
| **Audio & Ear Gates** | Post-render acoustic sanity gates (`music_kernel.audio_gates`, `music_kernel.ear_gate`) and A/B comparator metrics (`music_kernel.abs_comparator`). |

Violations emit structured `RuleWitness` objects rather than silently passing broken scores.

---

## Repository Layout

```text
src/bandleader/
├── music_kernel/       # Formal checker, rules.json, Functional Ear, NMF Drum Ear, Ensemble Ears, Audio Gates
├── drum_director/      # AI Ear v2 (PMR), Qwen Section Director, ONNX Router, Rudiment Engine, Percussion SFZ
├── arranger_s1/        # System-1 hard masking and bar-level decision router
├── vocalist/           # VocalScore schema, PL/EN syllabifier, Viterbi YIN F0, phrase performance, BigVGAN/Chiaki adapters
├── sfz_engine.py       # Pure-Python multi-layer SFZ renderer + room IR convolution
├── sfz_orchestra.py    # Multi-section orchestral SFZ renderer
├── schema.py           # Core symbolic score structures
├── tempo_map.py        # Non-metronomic beat/tempo mapping
├── theory.py           # Scale, chord, and interval primitives
└── midi_export.py      # Standard MIDI Type 1 export
examples/
└── synthetic_ear_demo.py   # Self-contained offline demo (no external weights or audio required)
tests/
├── test_oss_hygiene.py     # Enforces zero copyleft imports, zero personal paths, zero committed audio binaries
└── test_*.py               # Deterministic unit & negative-case test suite
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full technical design, data contracts, and layer boundaries.

---

## Quick Start

Requires **Python 3.11+**. The core library installs with only permissive scientific Python dependencies (`numpy`, `scipy`, `soundfile`, `mido`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the self-contained synthetic Ear + Formal Kernel + VocalScore demo
python examples/synthetic_ear_demo.py

# Run the deterministic unit & OSS hygiene test suite
pytest
```

### Optional Extras

External neural models and acoustic SFZ sample libraries are **not bundled** in this repository:

- `pip install -e ".[midi]"` — `pretty_midi` utilities
- `pip install -e ".[onnx]"` — ONNX Runtime + tokenizers for System-1 router, Chiaki-Vocoder, or Basic Pitch ONNX
- `pip install -e ".[torch]"` — PyTorch for `VocalAcousticNet` and `BigVGAN-v2`
- `pip install -e ".[beat]"` — CPJKU `beat_this` (MIT) neural beat tracker (loaded without `soxr`)

Set `BANDLEADER_SOUNDFONTS_DIR` to point `sfz_engine.py` at your local CC0/CC-BY SFZ libraries (see [NOTICE](NOTICE) for exact upstream links and licenses).

---

## Scope & Honest Limitations

- **Research & engineering toolkit, not a one-click commercial DAW:** Audio rendering quality depends heavily on external SFZ sample libraries and (for vocals) external MIT/Apache-2.0 vocoder weights.
- **No bundled audio or copyrighted material:** This repository contains zero commercial audio, stems, MIDI transcriptions of copyrighted songs, or pre-trained model weights.
- **Pure DSP vs. optional neural clock:** Core DSP ear routines run strictly offline with NumPy/SciPy; neural beat tracking (`beat_this`) and polyphonic ONNX helpers require explicitly installing those optional packages and their checkpoints.
- **Zero copyleft policy:** Core modules fail-closed if forbidden libraries (`soxr`, `pedalboard`, `fluidsynth`) are pulled in, and CI enforces zero GPL/NC dependencies.

---

## License & Attributions

- Source code in this repository is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
- Third-party optional sample libraries and neural checkpoints are documented in [NOTICE](NOTICE).
- Security reporting and local-first threat model are documented in [SECURITY.md](SECURITY.md).
- Contribution guidelines and PR hygiene gates are in [CONTRIBUTING.md](CONTRIBUTING.md).
