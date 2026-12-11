# Bandleader AI — Architecture Specification

This document describes the modular architecture of Bandleader AI: how acoustic signals enter **The Ear**, how decisions are split between slow musical direction (**System 2**) and fast constrained execution (**System 1**), and how the **Formal Music Kernel** enforces fail-closed invariants before any audio is synthesized.

---

## 1. Design Principles

1. **Timing isolation:** High-latency models (LLMs, global form planners) never schedule millisecond-level notes. Sub-beat timing and groove live in deterministic engines and low-latency masked routers.
2. **Evidence before generation:** Musicians listen before playing. Every arrangement decision consumes structured perceptual evidence (`BeatGrid`, `BarDramaturgy`, harmonic chroma/chords, vocal F0/breaths, stop cues).
3. **Fail-closed boundaries:** External model outputs (JSON section plans, System-1 token decisions, transcribed note lists) are treated as untrusted inputs. Invalid ranges, unknown instruments, or unsupported chord tensions fail explicitly with witnesses rather than silently clamping or randomizing.
4. **Joint ensemble verification:** Music theory rules are checked across the *entire simultaneous ensemble* (`L_ensemble`), not one track in isolation. A bass note and a piano left-hand voicing that look valid alone can still violate Berklee Low Interval Limits together.
5. **Permissive license hygiene:** Core modules run exclusively on BSD/MIT/Apache-2.0 Python libraries and optional CC0/CC-BY/MIT/Apache-2.0 assets.

---

## 2. Four-Layer Architecture

### Layer 1 — The Ear (Acoustic-to-Symbolic Perceptual Representation)

Modules: `bandleader.drum_director.ear_v2`, `bandleader.music_kernel.functional_ear`, `bandleader.music_kernel.drum_ear_nmf`, `bandleader.music_kernel.rhythm_grid`, `bandleader.music_kernel.combo_band_ear`, `bandleader.music_kernel.voice_stream_ear`, `bandleader.music_kernel.polyphonic_ear`, `bandleader.music_kernel.orchestral_layer_ear`, `bandleader.vocalist.transcriber`.

Responsibilities:
- **Temporal clock:** Extract non-metronomic `TempoMap` / `BeatGrid` (pure DSP onset autocorrelation or optional pure-MIT `beat_this` without `soxr`).
- **Bar-level dramaturgy (`BarDramaturgy`):** Measure per-bar RMS energy, 4-bar energy deltas, pulse clarity, 16th-note ensemble/bass accent grids, stop/drop cues, vocal activity, and breath windows from drumless backing audio.
- **Functional harmony:** Beat-synchronous 24-key + 24-chord Viterbi HMM over vocal-free harmonic Constant-Q chroma.
- **Pitch & vocal contours:** Pure-NumPy/SciPy centered Viterbi YIN CMNDF F0 tracking for bass, lead, and vocal melodies with vibrato/slope estimation and breath segmentation.
- **Percussion decomposition:** NMF-based kick/snare/cymbal separation with residual gates to prevent phantom hits during pure snare/tenor pickups.

### Layer 2 — System 2: Section Director & Arranger

Modules: `bandleader.drum_director.director_qwen`, `bandleader.music_kernel.conductor`, `bandleader.music_kernel.phrase_composer`.

Responsibilities:
- Operate on macro structure (sections, 4/8-bar phrases, dynamic arcs, instrumentation shifts).
- Translate user instructions or autonomous dramaturgy maps into structured `SectionPlan` / `BarDecision` contracts.
- Validate every LLM/planner output strictly against whitelisted enums, dynamic bounds, and acoustic stop-gates (`ABSTAIN` / tacet on silence or rubato breaks).

### Layer 3 — System 1: Masked Musician Decisions & Formal Music Kernel

Modules: `bandleader.arranger_s1.*`, `bandleader.drum_director.router_onnx`, `bandleader.music_kernel.{schema,checker,rules.json,ear_gate,audio_gates,abs_comparator}`.

Responsibilities:
- **Hard Masking:** Before choosing an action per bar, narrow the valid candidate set by:
  1. *Harmonic/rhythmic mask* (meter, active chord, stop cues),
  2. *Kinematic mask* (physical hand/limb/breath feasibility),
  3. *Ensemble lock mask* (kick-to-bass alignment, unison brass hits, vocal clearance).
- **Explicit `ABSTAIN`:** When confidence is low or ensemble cues indicate a break, emit silence/hold rather than hallucinated notes.
- **Formal Music Kernel (`checker.py` + `rules.json`):**
  - `S0_TIME_VALID`, `S1_INSTRUMENT_KNOWN`, `S2_INSTRUMENT_RANGE`, `S3_MONOPHONY`, `S4_SAMPLE_TRANSPOSE`
  - `P1_ROLE_OR_LICENSE` (precondition-verified harmonic tensions)
  - `P2_LOW_INTERVAL_LIMIT` (joint multi-instrument Berklee LIL table)
  - `P3_VOCAL_COLLISION` (blocks unlicensed `m2`/`m9` clashes against active vocal F0)
  - `P4_BREATH_BUDGET` (enforces wind `max_phrase_s` and `min_breath_s`)

### Layer 4 — Deterministic Hands, Vocalist & Acoustic Render

Modules: `bandleader.drum_director.rudiment_engine`, `bandleader.drum_director.percussion_sfz`, `bandleader.sfz_engine`, `bandleader.sfz_orchestra`, `bandleader.vocalist.*`, `bandleader.midi_export`.

Responsibilities:
- **Instrument synthesis:** Pure-Python multi-velocity SFZ rendering with round-robin selection, damper release modeling, crossfade looping, and shared concert-room IR convolution.
- **Vocalist pipeline:**
  - Symbolic notation (`VocalScore` + `VocalToken` + `PitchContourPoint`) aligned to `TempoMap`, with PL/EN rule-based syllabifier (no `espeak`) and ASCII-safe SMF lyrics export.
  - Phrase-level harmonic comb conditioning (`phrase_performance.py`) and optional neural vocoder synthesis via MIT `BigVGAN-v2` (`bigvgan_vocoder.py`) or Apache-2.0 `Chiaki-Vocoder` (`chiaki_vocoder.py`).
  - Optional loopback-only (`127.0.0.1`) recording and audit studio (`studio_app.py`, `recording_session.py`).

---

## 3. Data Contracts

| Contract | Module | Purpose |
| :--- | :--- | :--- |
| `BeatGrid` / `TempoMap` | `music_kernel.functional_ear`, `tempo_map` | Non-metronomic beat and bar timeline |
| `BarDramaturgy` | `drum_director.ear_v2` | Bar-level acoustic features, accents, vocal breaths, stop cues |
| `ScoreIR` / `ScoreNote` / `ChordContext` | `music_kernel.schema` | Joint multi-instrument symbolic score verified by the kernel |
| `CheckResult` / `RuleWitness` | `music_kernel.schema`, `music_kernel.checker` | Deterministic verification verdict and pinpoint violation witnesses |
| `VocalScore` / `VocalToken` | `vocalist.schema` | Syllable-aligned melody + continuous F0 contour contract |

---

## 4. Verification & Quality Gates

- **Unit & negative tests (`tests/test_*.py`):** Every kernel invariant and ear module has positive pass tests and negative rejection tests.
- **OSS hygiene test (`tests/test_oss_hygiene.py`):** Blocks personal absolute paths, forbidden/copyleft imports, missing governance files, and accidentally committed audio/model binaries in CI.
