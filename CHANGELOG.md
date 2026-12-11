# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-11

### Added
- **The Ear (`drum_director.ear_v2`, `music_kernel.functional_ear`, `music_kernel.drum_ear_nmf`, `music_kernel.rhythm_grid`, `music_kernel.polyphonic_ear`, `music_kernel.voice_stream_ear`, `music_kernel.combo_band_ear`, `music_kernel.orchestral_layer_ear`):** Deterministic NumPy/SciPy acoustic analysis extracting beat/bar grids, 24-key/24-chord Viterbi harmony, vocal breath windows, stop/drop cues, and section boundaries without GPL or `soxr` dependencies.
- **Formal Music Kernel (`music_kernel.schema`, `music_kernel.checker`, `music_kernel.rules.json`, `music_kernel.ear_gate`, `music_kernel.audio_gates`):** Witness-producing, fail-closed music-theory verifier enforcing physical instrument ranges, monophony, Berklee Low Interval Limits across joint ensembles, vocal collision prevention, and wind breath budgets.
- **System-1 / System-2 Decision Layers (`arranger_s1`, `drum_director.router_onnx`, `drum_director.director_qwen`, `drum_director.rudiment_engine`):** Separation between high-level section direction and low-latency masked bar-level decisions with explicit `ABSTAIN`.
- **Vocalist Subsystem (`vocalist`):** Canonical `VocalScore` schema with `TempoMap` + MIDI Type 1 export, Viterbi YIN CMNDF F0 transcriber, rule-based PL/EN syllabifier, phrase performance harmonic comb, and optional MIT/Apache-2.0 neural vocoder adapters (`BigVGAN-v2`, `Chiaki-Vocoder`).
- **Pure-Python SFZ Renderer (`sfz_engine`, `sfz_orchestra`, `drum_director.percussion_sfz`):** Multi-layer SFZ acoustic playback with room IR convolution and zero FluidSynth/GM `.sf2` dependencies.
- **Self-contained synthetic demo (`examples/synthetic_ear_demo.py`)** and **CI hygiene gate (`tests/test_oss_hygiene.py`)**.
