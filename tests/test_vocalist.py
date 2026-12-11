"""Behavioral, negative, and license-isolation tests for bandleader.vocalist."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from bandleader.tempo_map import TempoMap, TempoPoint
from bandleader.vocalist import (
    BIGVGAN_MEL_CONFIG,
    DEFAULT_BIGVGAN_DIR,
    DEFAULT_CHIAKI_MODEL_PATH,
    AcousticModelConfig,
    BigVGANVocoder,
    ChiakiMelConfig,
    ChiakiVocoder,
    PitchContourPoint,
    TrainingSample,
    VocalScore,
    VocalToken,
    VocalValidationError,
    apply_melody_to_score,
    assert_license_clean,
    audit_recording,
    build_polish_test_b_prompts,
    build_slaney_mel_basis,
    compute_slaney_mel_spectrogram,
    create_studio_server,
    export_recording_kit,
    extract_pitch_contour,
    highpass_vocal_audio,
    load_acoustic_checkpoint,
    run_test_b_training,
    save_acoustic_checkpoint,
    synthesize_score_to_mel,
    train_acoustic_model,
    midi_to_hz,
    midi_to_note_name,
    modulate_audio_to_score,
    note_name_to_midi,
    quantize_score_to_scale,
    render_melody_guide,
    seconds_to_beat,
    syllabify_text,
    transcribe_audio_array,
    write_stereo_flac,
)


def _synth_vowel_sequence(
    notes_midi: list[int | None],
    durations_s: list[float],
    sr: int = 24000,
) -> np.ndarray:
    """Generate a harmonic vowel-like signal with known MIDI notes and optional silent/breath gaps."""
    rng = np.random.default_rng(42)
    chunks: list[np.ndarray] = []
    for note, dur in zip(notes_midi, durations_s):
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        if note is None:
            # Low-amplitude high-frequency breath noise.
            chunks.append(0.015 * rng.normal(0.0, 1.0, size=n))
            continue
        f0 = midi_to_hz(float(note))
        sig = (
            0.55 * np.sin(2.0 * math.pi * f0 * t)
            + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
            + 0.14 * np.sin(2.0 * math.pi * 3.0 * f0 * t)
            + 0.06 * np.sin(2.0 * math.pi * 4.0 * f0 * t)
        )
        env = np.ones(n, dtype=np.float64)
        edge = min(int(0.015 * sr), n // 4)
        if edge > 1:
            env[:edge] = np.linspace(0.0, 1.0, edge)
            env[-edge:] = np.linspace(1.0, 0.0, edge)
        chunks.append(0.5 * sig * env)
    return np.concatenate(chunks).astype(np.float32)


class TestPhoneticsAndSchema(unittest.TestCase):
    def test_polish_syllabification_separates_onset_nucleus_and_coda(self) -> None:
        units = syllabify_text("Wieczór na Kazimierzu, uciekaj głośno!", language="pl")
        texts = [u.text for u in units]
        self.assertGreaterEqual(len(texts), 10)
        # Polish softening 'i' before vowel must keep consonant+i inside the next syllable onset.
        self.assertIn("mie", texts)
        self.assertIn("cie", texts)
        # Polish digraph 'cz' and vowel nuclei must stay separated from onset consonants.
        cz_syllables = [u for u in units if "tʂ" in u.phonemes]
        self.assertTrue(cz_syllables, f"Expected Polish digraph phoneme in {units}")
        for u in units:
            self.assertTrue(u.vowel_nucleus, f"Syllable {u.text!r} missing vowel nucleus")

    def test_english_syllabification_handles_silent_e(self) -> None:
        units = syllabify_text("Evening in the state of mind", language="en")
        state_units = [u for u in units if u.word_index == 3]
        self.assertEqual(len(state_units), 1)
        self.assertEqual(state_units[0].text, "state")

    def test_note_name_roundtrip_and_polish_h_alias(self) -> None:
        self.assertEqual(midi_to_note_name(60), "C4")
        self.assertEqual(note_name_to_midi("C4"), 60)
        self.assertEqual(note_name_to_midi("H3"), 59)
        self.assertEqual(note_name_to_midi("F#4"), 66)
        self.assertEqual(note_name_to_midi("Bb3"), 58)

    def test_negative_validation_rejects_bad_vocal_scores(self) -> None:
        tpts = (TempoPoint(beat=0.0, bpm=100.0, mode="a_tempo"),)
        # Overlapping tokens must fail closed.
        t1 = VocalToken(kind="syllable", text="ma", start_s=0.0, end_s=0.4, start_beat=0.0, duration_beats=0.6)
        t2 = VocalToken(kind="syllable", text="ma", start_s=0.3, end_s=0.7, start_beat=0.5, duration_beats=0.6)
        bad_overlap = VocalScore(
            language="pl", sample_rate=24000, duration_s=1.0, tokens=(t1, t2), contour=(), tempo_points=tpts
        )
        with self.assertRaises(VocalValidationError):
            bad_overlap.validate()

        # Out-of-range MIDI note must fail closed.
        bad_tok = VocalToken(
            kind="syllable", text="hi", start_s=0.0, end_s=0.2, start_beat=0.0, duration_beats=0.3, midi_note=125
        )
        with self.assertRaises(VocalValidationError):
            bad_tok.validate()

        # Unknown vocal mode must fail closed.
        bad_mode = VocalToken(
            kind="syllable", text="hi", start_s=0.0, end_s=0.2, start_beat=0.0, duration_beats=0.3, mode="opera_auto"
        )
        with self.assertRaises(VocalValidationError):
            bad_mode.validate()

        # Empty syllable text must fail closed.
        bad_empty = VocalToken(
            kind="syllable", text="   ", start_s=0.0, end_s=0.2, start_beat=0.0, duration_beats=0.3
        )
        with self.assertRaises(VocalValidationError):
            bad_empty.validate()

        # Non-finite contour value must fail closed.
        bad_pt = PitchContourPoint(time_s=0.1, hz=float("nan"), midi_float=60.0, confidence=0.9, voiced=True, energy_db=-10.0)
        with self.assertRaises(VocalValidationError):
            bad_pt.validate()


class TestTranscriberAndModulator(unittest.TestCase):
    def test_transcriber_recovers_exact_notes_and_rubato_beats(self) -> None:
        # Three clear notes (C4=60, E4=64, G4=67) separated by a breath/pause.
        audio = _synth_vowel_sequence([60, None, 64, None, 67], [0.40, 0.22, 0.40, 0.22, 0.45], sr=24000)
        tmap = TempoMap(
            [
                TempoPoint(beat=0.0, bpm=80.0, mode="rubato_free"),
                TempoPoint(beat=2.0, bpm=120.0, mode="a_tempo"),
            ]
        )
        score = transcribe_audio_array(
            audio,
            24000,
            language="pl",
            lyrics="łódź ćma żółć",
            tempo_map=tmap,
            source_name="synth_triad.wav",
        )
        score.validate()
        syls = [t for t in score.tokens if t.kind == "syllable"]
        self.assertEqual([t.midi_note for t in syls], [60, 64, 67])
        for tok in syls:
            self.assertLess(abs(tok.cents_offset), 25.0)
        pauses = [t for t in score.tokens if t.kind in ("breath", "silence")]
        self.assertGreaterEqual(len(pauses), 2)

        # Verify TempoMap beat inversion accuracy.
        for tok in syls:
            roundtrip_s = tmap.beat_to_seconds(tok.start_beat)
            self.assertAlmostEqual(roundtrip_s, tok.start_s, places=2)
        self.assertGreater(seconds_to_beat(tmap, 1.5), 1.5)

        # JSON roundtrip and MIDI export must preserve data cleanly.
        reloaded = VocalScore.from_dict(score.to_dict())
        self.assertEqual(len(reloaded.tokens), len(score.tokens))
        self.assertIn("C4", score.to_notation_text())

        with tempfile.TemporaryDirectory() as tmp:
            mid_path = score.to_midi_file(Path(tmp) / "melody.mid")
            mf = mido.MidiFile(str(mid_path))
            notes_on = [msg.note for tr in mf.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0]
            self.assertEqual(notes_on, [60, 64, 67])

    def test_td_psola_modulation_shifts_measured_audio_pitch(self) -> None:
        # Start with a steady A3 (57, 220 Hz) vowel and modulate it up by a major third to C#4 (61).
        sr = 24000
        audio = _synth_vowel_sequence([57], [0.60], sr=sr)
        orig_score = transcribe_audio_array(audio, sr, language="pl", lyrics="aa")
        target_score = apply_melody_to_score(orig_score, ["C#4"], flatten_ratio=1.0, vibrato_depth_cents=0.0)

        modulated_44k = modulate_audio_to_score(audio, sr, orig_score, target_score, out_sr=44100)
        self.assertEqual(modulated_44k.ndim, 2)
        self.assertEqual(modulated_44k.shape[1], 2)

        # Re-analyze the modulated output to prove actual pitch shift occurred in audio.
        contour_after, _, _ = extract_pitch_contour(modulated_44k, 44100)
        voiced_midis = [p.midi_float for p in contour_after if p.voiced and p.midi_float is not None]
        self.assertGreater(len(voiced_midis), 20)
        med_after = float(np.median(voiced_midis))
        self.assertAlmostEqual(med_after, 61.0, delta=0.45)

        # Guide renderer and 44.1 kHz stereo FLAC writer must produce readable audio.
        guide = render_melody_guide(target_score, out_sr=44100)
        self.assertEqual(guide.shape[1], 2)
        with tempfile.TemporaryDirectory() as tmp:
            flac_path = write_stereo_flac(Path(tmp) / "guide.flac", guide, sr=44100)
            info = sf.info(str(flac_path))
            self.assertEqual(info.samplerate, 44100)
            self.assertEqual(info.channels, 2)
            self.assertEqual(info.format, "FLAC")

    def test_scale_quantizer_and_negative_inputs(self) -> None:
        audio = _synth_vowel_sequence([61, 66], [0.35, 0.35], sr=24000)
        score = transcribe_audio_array(audio, 24000, language="pl", lyrics="ta da")
        quantized = quantize_score_to_scale(score, root_midi=60, scale_name="major", strength=1.0)
        c_major_pcs = {0, 2, 4, 5, 7, 9, 11}
        for tok in quantized.tokens:
            if tok.kind == "syllable" and tok.midi_note is not None:
                self.assertIn(tok.midi_note % 12, c_major_pcs)

        with self.assertRaises(VocalValidationError):
            quantize_score_to_scale(score, root_midi=60, scale_name="nonexistent_scale")
        with self.assertRaises(VocalValidationError):
            apply_melody_to_score(score, [])
        with self.assertRaises(VocalValidationError):
            transcribe_audio_array(np.zeros(0, dtype=np.float32), 24000)

    def test_silent_audio_produces_zero_hallucinated_notes(self) -> None:
        silence = np.zeros(24000, dtype=np.float32)
        score = transcribe_audio_array(silence, 24000, language="pl")
        syls = [t for t in score.tokens if t.kind == "syllable"]
        self.assertEqual(syls, [])
        self.assertEqual(score.summary_stats()["pitched_syllable_count"], 0)

    def test_strong_second_harmonic_does_not_cause_octave_jump(self) -> None:
        # Vocal timbre with dominant 2nd harmonic (common in male chest singing) must track F0, not 2*F0.
        sr = 24000
        t = np.arange(int(0.5 * sr), dtype=np.float64) / float(sr)
        f0 = midi_to_hz(55.0)  # G3 (~196 Hz)
        sig = (
            0.22 * np.sin(2.0 * math.pi * f0 * t)
            + 0.65 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
            + 0.20 * np.sin(2.0 * math.pi * 3.0 * f0 * t)
        ).astype(np.float32)
        contour, _, _ = extract_pitch_contour(sig, sr)
        voiced_midis = [p.midi_float for p in contour if p.voiced and p.midi_float is not None]
        self.assertGreater(len(voiced_midis), 30)
        self.assertAlmostEqual(float(np.median(voiced_midis)), 55.0, delta=0.35)

    def test_license_isolation_in_fresh_subprocess(self) -> None:
        assert_license_clean()
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys\n"
            "import numpy as np\n"
            "from bandleader.vocalist import transcribe_audio_array, quantize_score_to_scale, render_melody_guide\n"
            "t = np.arange(12000, dtype=np.float32) / 24000.0\n"
            "sig = 0.4 * np.sin(2 * np.pi * 220.0 * t)\n"
            "sc = transcribe_audio_array(sig, 24000, language='pl', lyrics='test')\n"
            "q = quantize_score_to_scale(sc, root_midi=60, scale_name='major')\n"
            "_ = render_melody_guide(q)\n"
            "bad = [m for m in ('soxr', 'pedalboard', 'fluidsynth', 'basic_pitch', 'librosa') if m in sys.modules]\n"
            "assert not bad, f'Forbidden modules loaded: {bad}'\n"
            "print('LICENSE_CLEAN_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            env={"PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("LICENSE_CLEAN_OK", proc.stdout)

    def test_negative_license_guard_fails_closed_when_forbidden_module_injected(self) -> None:
        sys.modules["soxr"] = object()  # type: ignore[assignment]
        try:
            with self.assertRaisesRegex(RuntimeError, "soxr"):
                assert_license_clean()
        finally:
            sys.modules.pop("soxr", None)


class TestChiakiVocoder(unittest.TestCase):
    def test_slaney_mel_basis_and_spectrogram_shape_and_bounds(self) -> None:
        cfg = ChiakiMelConfig()
        basis = build_slaney_mel_basis(cfg)
        self.assertEqual(basis.shape, (128, 1025))
        self.assertTrue(np.all(np.isfinite(basis)))
        self.assertTrue(np.all(basis >= 0.0))

        audio = _synth_vowel_sequence([60], [0.50], sr=44100)
        mel = compute_slaney_mel_spectrogram(audio, 44100, cfg=cfg)
        self.assertEqual(mel.ndim, 2)
        self.assertEqual(mel.shape[1], 128)
        self.assertGreater(mel.shape[0], 30)
        self.assertTrue(np.all(np.isfinite(mel)))

    def test_negative_chiaki_missing_model_and_bad_inputs(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ChiakiVocoder(model_path="/nonexistent/chiaki_missing.onnx")

        with self.assertRaises(VocalValidationError):
            compute_slaney_mel_spectrogram(np.zeros(0, dtype=np.float32), 44100)

        if not DEFAULT_CHIAKI_MODEL_PATH.is_file():
            self.skipTest("Optional local Chiaki-Vocoder ONNX weights not installed")

        voc = ChiakiVocoder(DEFAULT_CHIAKI_MODEL_PATH)
        with self.assertRaises(VocalValidationError):
            voc.synthesize(np.zeros((10, 64), dtype=np.float32), np.zeros(10, dtype=np.float32))
        with self.assertRaises(VocalValidationError):
            voc.synthesize(np.zeros((10, 128), dtype=np.float32), np.full(10, -5.0, dtype=np.float32))
        with self.assertRaises(VocalValidationError):
            voc.synthesize(np.full((10, 128), float("nan"), dtype=np.float32), np.zeros(10, dtype=np.float32))

    def test_chiaki_vocoder_resynthesizes_pitched_vowel_cleanly_on_cpu(self) -> None:
        if not DEFAULT_CHIAKI_MODEL_PATH.is_file():
            self.skipTest("Optional local Chiaki-Vocoder ONNX weights not installed")
        voc = ChiakiVocoder(DEFAULT_CHIAKI_MODEL_PATH)
        audio = _synth_vowel_sequence([60], [0.45], sr=44100)
        orig = transcribe_audio_array(audio, 44100, language="pl", lyrics="aa")
        target = apply_melody_to_score(orig, ["E4"], flatten_ratio=1.0, vibrato_depth_cents=0.0)

        out = voc.resynthesize_with_score(audio, 44100, target, stretch_vowels_factor=1.5)
        self.assertEqual(out.ndim, 2)
        self.assertEqual(out.shape[1], 2)
        self.assertGreater(out.shape[0], audio.shape[0])
        self.assertTrue(np.all(np.isfinite(out)))

        contour_after, _, _ = extract_pitch_contour(out, 44100)
        voiced_midis = [p.midi_float for p in contour_after if p.voiced and p.midi_float is not None]
        self.assertGreater(len(voiced_midis), 20)
        self.assertAlmostEqual(float(np.median(voiced_midis)), 64.0, delta=0.45)


class TestRecordingKitAndAcousticModel(unittest.TestCase):
    def test_recording_kit_and_auditor_pass_and_fail_closed(self) -> None:
        prompts = build_polish_test_b_prompts(base_midi=48)
        self.assertTrue(any(p.split == "holdout" for p in prompts))
        with self.assertRaises(VocalValidationError):
            build_polish_test_b_prompts(base_midi=12)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script_path, guides = export_recording_kit(tmp_dir, base_midi=48)
            self.assertTrue(script_path.is_file())
            self.assertEqual(len(guides), len(prompts))

            # Clean dry vowel take with silent room margin must pass audit.
            clean = np.concatenate(
                [
                    np.zeros(22050, dtype=np.float32),
                    _synth_vowel_sequence([52, 55, 57], [0.6, 0.6, 0.6], sr=44100),
                    np.zeros(22050, dtype=np.float32),
                ]
            )
            clean_path = tmp_dir / "clean_take.wav"
            sf.write(str(clean_path), clean, 44100)
            ok_res = audit_recording(clean_path)
            self.assertTrue(ok_res.passed, msg=f"Unexpected issues: {ok_res.issues}")

            # Clipped low-SR take must fail closed.
            bad_path = tmp_dir / "clipped_take.wav"
            sf.write(str(bad_path), np.ones(16000, dtype=np.float32), 16000)
            bad_res = audit_recording(bad_path)
            self.assertFalse(bad_res.passed)
            self.assertGreaterEqual(len(bad_res.issues), 2)

    def test_acoustic_model_trains_on_mps_or_cpu_and_synthesizes_from_score(self) -> None:
        audio = _synth_vowel_sequence([52, 55, 57], [0.40, 0.40, 0.45], sr=44100)
        score = transcribe_audio_array(audio, 44100, language="pl", lyrics="sa ma la")
        sample = TrainingSample.from_audio_and_score(audio, 44100, score)

        tiny_cfg = AcousticModelConfig(hidden_dim=64, num_layers=2)
        model, losses, device = train_acoustic_model(
            [sample],
            config=tiny_cfg,
            steps=25,
            lr=5e-3,
            prefer_mps=True,
        )
        self.assertIn(device, ("mps", "cpu"))
        self.assertEqual(len(losses), 25)
        self.assertLess(losses[-1], losses[0] * 0.75)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = save_acoustic_checkpoint(model, Path(tmp) / "acoustic_test.pt", mel_cfg=BIGVGAN_MEL_CONFIG)
            reloaded, reloaded_mel_cfg = load_acoustic_checkpoint(ckpt, prefer_mps=False)
            self.assertEqual(reloaded_mel_cfg, BIGVGAN_MEL_CONFIG)
            pred_mel, f0_hz = synthesize_score_to_mel(reloaded, score, mel_cfg=reloaded_mel_cfg)
            self.assertEqual(pred_mel.shape[1], 128)
            self.assertEqual(pred_mel.shape[0], f0_hz.shape[0])
            self.assertTrue(np.all(np.isfinite(pred_mel)))

            if DEFAULT_CHIAKI_MODEL_PATH.is_file():
                voc = ChiakiVocoder(DEFAULT_CHIAKI_MODEL_PATH)
                wav_44k = voc.synthesize(pred_mel, f0_hz)
                self.assertEqual(wav_44k.ndim, 2)
                self.assertEqual(wav_44k.shape[1], 2)

    def test_highpass_attenuates_sub_vocal_rumble_and_preserves_voice(self) -> None:
        sr = 44100
        t = np.arange(sr, dtype=np.float64) / float(sr)
        rumble = np.sin(2.0 * math.pi * 35.0 * t).astype(np.float32)
        voice = np.sin(2.0 * math.pi * 220.0 * t).astype(np.float32)
        hp_rumble = highpass_vocal_audio(rumble, sr, cutoff_hz=80.0)
        hp_voice = highpass_vocal_audio(voice, sr, cutoff_hz=80.0)
        rumble_db = 20.0 * math.log10(float(np.sqrt(np.mean(hp_rumble**2)) + 1e-12) / float(np.sqrt(np.mean(rumble**2))))
        voice_db = 20.0 * math.log10(float(np.sqrt(np.mean(hp_voice**2)) + 1e-12) / float(np.sqrt(np.mean(voice**2))))
        self.assertLess(rumble_db, -18.0)
        self.assertGreater(voice_db, -1.0)

    def test_train_cli_end_to_end_pipeline_renders_unseen_holdout_flac(self) -> None:
        if not DEFAULT_CHIAKI_MODEL_PATH.is_file():
            self.skipTest("Optional local Chiaki-Vocoder ONNX weights not installed")
        with tempfile.TemporaryDirectory() as tmp:
            takes_dir = Path(tmp) / "takes"
            out_dir = Path(tmp) / "out"
            takes_dir.mkdir()
            clean = np.concatenate(
                [
                    np.zeros(22050, dtype=np.float32),
                    _synth_vowel_sequence([48, 52, 55, 60], [0.45, 0.45, 0.45, 0.45], sr=44100),
                    np.zeros(22050, dtype=np.float32),
                ]
            )
            sf.write(str(takes_dir / "01_samogloski_a_e_i_o.wav"), clean, 44100)
            sf.write(str(takes_dir / "07_fraza_holdout_test.wav"), clean, 44100)

            rep = run_test_b_training(
                takes_dir,
                out_dir,
                vocoder_kind="chiaki",
                steps=8,
                model_config=AcousticModelConfig(hidden_dim=64, num_layers=2),
            )
            self.assertEqual(rep["takes_total"], 2)
            self.assertEqual(rep["takes_trained"], 1)
            self.assertTrue(Path(rep["checkpoint"]).is_file())
            self.assertTrue(Path(rep["holdout_flac"]).is_file())
            info = sf.info(rep["holdout_flac"])
            self.assertEqual(info.samplerate, 44100)
            self.assertEqual(info.channels, 2)
            self.assertEqual(info.format, "FLAC")

    def test_negative_acoustic_training_rejects_empty_samples(self) -> None:
        with self.assertRaises(VocalValidationError):
            train_acoustic_model([], steps=5)

    def test_bigvgan_vocoder_validation_and_short_synthesis(self) -> None:
        with self.assertRaises(FileNotFoundError):
            BigVGANVocoder(model_dir="/nonexistent/bigvgan_missing")
        if not (DEFAULT_BIGVGAN_DIR / "bigvgan_generator.pt").is_file():
            self.skipTest("Optional local BigVGAN-v2 weights not installed")
        voc = BigVGANVocoder(DEFAULT_BIGVGAN_DIR, prefer_mps=True)
        with self.assertRaises(VocalValidationError):
            voc.synthesize(np.zeros((8, 64), dtype=np.float32))
        with self.assertRaises(VocalValidationError):
            voc.synthesize(np.full((8, 128), float("nan"), dtype=np.float32))
        short_audio = _synth_vowel_sequence([55], [0.25], sr=44100)
        recon = voc.reconstruct_audio(short_audio, 44100)
        self.assertEqual(recon.ndim, 2)
        self.assertEqual(recon.shape[1], 2)
        self.assertTrue(np.all(np.isfinite(recon)))

    def test_studio_app_api_upload_audit_and_negative_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                create_studio_server(tmp, host="0.0.0.0", port=0)

            server = create_studio_server(tmp, host="127.0.0.1", port=0, vocoder_kind="chiaki", train_steps=4)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/state", timeout=5) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(state["prompts"]), 7)

                # Path traversal prompt_id must fail closed with 400.
                req_bad = urllib.request.Request(
                    f"{base}/api/upload?prompt_id=../../evil",
                    data=b"RIFF" + b"\x00" * 60,
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_bad, timeout=5)
                self.assertEqual(ctx.exception.code, 400)

                # Non-RIFF payload must fail closed with 400.
                req_junk = urllib.request.Request(
                    f"{base}/api/upload?prompt_id=01_samogloski_a_e_i_o",
                    data=b"NOT_A_WAV_PAYLOAD" * 10,
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(req_junk, timeout=5)
                self.assertEqual(ctx2.exception.code, 400)

                # Valid clean take must pass audit and return pitch summary.
                clean = np.concatenate(
                    [
                        np.zeros(22050, dtype=np.float32),
                        _synth_vowel_sequence([52, 55, 57], [0.6, 0.6, 0.6], sr=44100),
                        np.zeros(22050, dtype=np.float32),
                    ]
                )
                wav_tmp = Path(tmp) / "client_clean.wav"
                sf.write(str(wav_tmp), clean, 44100, subtype="PCM_24")
                req_ok = urllib.request.Request(
                    f"{base}/api/upload?prompt_id=01_samogloski_a_e_i_o",
                    data=wav_tmp.read_bytes(),
                    method="POST",
                    headers={"Content-Type": "audio/wav"},
                )
                with urllib.request.urlopen(req_ok, timeout=10) as resp:
                    verdict = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(verdict["passed"], msg=f"Unexpected verdict: {verdict}")
                self.assertIsNotNone(verdict["pitch"]["median_note"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
