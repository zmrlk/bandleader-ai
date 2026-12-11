"""Local guided vocal recording studio web app for Test B (127.0.0.1 only).

Guides the singer step-by-step through the Polish Test B script, plays headphone
reference guides, records raw uncompressed 44.1 kHz WAV via Web Audio API (with
browser DSP filters disabled), and runs instant fail-closed quality + pitch audits.
"""

from __future__ import annotations

import argparse
import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .recording_session import (
    RecordingAuditResult,
    RecordingPrompt,
    audit_recording,
    build_polish_test_b_prompts,
    export_recording_kit,
)
from .schema import assert_license_clean, midi_to_note_name
from .transcriber import extract_pitch_contour

MAX_UPLOAD_BYTES = 50 * 1024 * 1024

_POLISH_ISSUE_HINTS: tuple[tuple[str, str], ...] = (
    ("sample_rate", "Zbyt niska częstotliwość próbkowania — użyj mikrofonu 44.1/48 kHz."),
    ("duration", "Nagranie jest za krótkie (< 1.5 s) — zaśpiewaj całą frazę do końca."),
    ("clipping", "Przester (CLIP) — odsuń się o 10–15 cm od mikrofonu lub ścisz czułość wejścia."),
    ("too quiet", "Za cicho — podejdź bliżej mikrofonu (ok. 15–20 cm) i zaśpiewaj pełniejszym głosem."),
    ("room noise", "Za dużo szumu tła lub pogłosu — wyłącz wentylator i śpiewaj w stronę zasłony/szafy."),
)


def _translate_issues_pl(issues: tuple[str, ...]) -> list[str]:
    translated: list[str] = []
    for raw in issues:
        matched = next((msg for key, msg in _POLISH_ISSUE_HINTS if key in raw), None)
        translated.append(matched if matched is not None else raw)
    return translated


def _evaluate_take(wav_path: Path) -> dict[str, Any]:
    """Run fail-closed recording audit plus F0 pitch range check for immediate singer feedback."""
    audit: RecordingAuditResult = audit_recording(wav_path)
    y, sr = sf.read(str(wav_path), dtype="float32")
    contour, _, _ = extract_pitch_contour(y, int(sr))
    voiced_midis = [p.midi_float for p in contour if p.voiced and p.midi_float is not None]

    pitch_info: dict[str, Any]
    extra_issues: list[str] = []
    if len(voiced_midis) < 10:
        pitch_info = {"voiced_frames": len(voiced_midis), "median_note": None, "range_notes": None}
        extra_issues.append("Nie wykryto wyraźnego śpiewanego głosu — sprawdź czy wybrany jest właściwy mikrofon.")
    else:
        p10, p50, p90 = np.percentile(voiced_midis, [10, 50, 90])
        pitch_info = {
            "voiced_frames": len(voiced_midis),
            "median_note": midi_to_note_name(int(round(float(p50)))),
            "range_notes": f"{midi_to_note_name(int(round(float(p10))))} – {midi_to_note_name(int(round(float(p90))))}",
        }

    issues_pl = _translate_issues_pl(audit.issues) + extra_issues
    passed = audit.passed and len(extra_issues) == 0
    return {
        "passed": passed,
        "audit": audit.to_dict(),
        "pitch": pitch_info,
        "issues_pl": issues_pl,
    }


_STUDIO_HTML = """<!doctype html>
<html lang="pl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bandleader AI — Studio Nagraniowe (Test B)</title>
  <style>
    :root {
      --bg: #0f1218;
      --card: #171c26;
      --border: #273042;
      --text: #eef2f8;
      --muted: #98a4bc;
      --accent: #4f8cff;
      --ok: #2ecc71;
      --bad: #ff5c6c;
      --warn: #f5b041;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap { max-width: 880px; margin: 0 auto; padding: 24px 18px 60px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 18px; }
    h1 { margin: 0; font-size: 24px; letter-spacing: -0.02em; }
    .sub { color: var(--muted); font-size: 14px; }
    .banner {
      background: #1d2433;
      border: 1px solid var(--border);
      border-left: 4px solid var(--warn);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 18px;
      font-size: 14px;
    }
    .steps-bar {
      display: grid;
      grid-template-columns: repeat(7, 1fr);
      gap: 8px;
      margin-bottom: 18px;
    }
    .step-pill {
      padding: 10px 6px;
      border-radius: 8px;
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
      text-align: center;
      cursor: pointer;
      min-height: 44px;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    .step-pill.active { border-color: var(--accent); color: var(--text); background: #1d273b; }
    .step-pill.ok { border-color: var(--ok); color: #b8f5cf; }
    .step-pill.bad { border-color: var(--bad); color: #ffc1c7; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      margin-bottom: 18px;
    }
    .tag {
      display: inline-block;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 3px 8px;
      border-radius: 999px;
      background: #23314d;
      color: #a9c6ff;
      margin-right: 8px;
    }
    .tag.holdout { background: #3e2845; color: #f0b3ff; }
    .lyrics {
      font-size: 28px;
      font-weight: 700;
      margin: 14px 0 8px;
      letter-spacing: -0.01em;
    }
    .notes {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #9ec1ff;
      font-size: 15px;
      margin-bottom: 10px;
    }
    .hint { color: var(--muted); font-size: 14px; margin-bottom: 18px; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px; }
    button {
      border: none;
      border-radius: 10px;
      padding: 12px 18px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      min-height: 44px;
      color: var(--text);
      background: #263248;
    }
    button:hover:not(:disabled) { filter: brightness(1.12); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-rec { background: #d63b4c; }
    .btn-rec.recording { background: #ff2b45; animation: pulse 1.1s infinite; }
    .btn-primary { background: var(--accent); }
    .btn-ok { background: #1f8f4e; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.72; } }
    .meter-box { margin: 12px 0 16px; }
    .meter-label { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
    .meter-track { width: 100%; height: 14px; background: #0c0f15; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
    .meter-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #2ecc71 0%, #f5b041 78%, #ff4757 100%); transition: width 40ms linear; }
    .clip-badge { color: var(--bad); font-weight: 700; display: none; }
    .verdict {
      border-radius: 10px;
      padding: 14px 16px;
      margin-top: 14px;
      border: 1px solid var(--border);
      background: #131822;
    }
    .verdict.ok { border-color: var(--ok); background: #102419; }
    .verdict.bad { border-color: var(--bad); background: #291318; }
    .verdict h3 { margin: 0 0 6px; font-size: 16px; }
    .metrics { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--muted); margin-top: 8px; }
    .metrics b { color: var(--text); }
    audio { width: 100%; margin-top: 10px; }
    .row-opts { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; font-size: 14px; color: var(--muted); margin-bottom: 14px; }
    .nav-footer { display: flex; justify-content: space-between; gap: 10px; margin-top: 16px; }
    .train-card { border-color: #314b7a; }
    .status-line { font-size: 14px; color: var(--muted); margin-top: 8px; }
    @media (max-width: 640px) {
      .steps-bar { grid-template-columns: repeat(4, 1fr); }
      .lyrics { font-size: 22px; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Studio Nagraniowe — Test B (Twój głos PL)</h1>
      <div class="sub" id="progressSummary">Ładowanie…</div>
    </header>

    <div class="banner">
      <strong>Zasada nr 1:</strong> załóż <strong>zamknięte słuchawki</strong> (najlepiej na kablu, bez Bluetooth),
      stań ok. 15–20 cm od mikrofonu w cichym pokoju. Aplikacja automatycznie wyłącza „telefoniczne” filtry przeglądarki
      i nagrywa czysty 44.1 kHz WAV, a potem od razu ocenia nagranie.
    </div>

    <div class="steps-bar" id="stepsBar"></div>

    <div class="card">
      <div>
        <span class="tag" id="stepSection"></span>
        <span class="tag" id="stepSplit"></span>
        <span class="sub" id="stepBpm"></span>
      </div>
      <div class="lyrics" id="stepLyrics"></div>
      <div class="notes" id="stepNotes"></div>
      <div class="hint" id="stepInstruction"></div>

      <div class="row-opts">
        <label><input type="checkbox" id="chkPlayGuide" checked /> Graj przewodnik (klik + nuty) w słuchawkach przy nagrywaniu</label>
        <label>Głośność przewodnika: <input type="range" id="guideVol" min="0.05" max="0.8" step="0.05" value="0.25" /></label>
      </div>

      <div class="controls">
        <button id="btnPlayGuide">▶ Posłuchaj przewodnika</button>
        <button id="btnRec" class="btn-rec">● Nagraj ten krok</button>
        <button id="btnStop" disabled>■ Zatrzymaj i oceń</button>
      </div>

      <div class="meter-box">
        <div class="meter-label">
          <span id="recState">Gotowy do nagrania</span>
          <span class="clip-badge" id="clipBadge">PRZESTER (CLIP)!</span>
          <span id="recTimer">0.0 s</span>
        </div>
        <div class="meter-track"><div class="meter-fill" id="meterFill"></div></div>
      </div>

      <div id="verdictBox"></div>

      <div class="nav-footer">
        <button id="btnPrev">← Poprzedni</button>
        <button id="btnNext" class="btn-primary">Następny krok →</button>
      </div>
    </div>

    <div class="card train-card">
      <h2 style="margin: 0 0 8px; font-size: 18px;">Krok końcowy: Naucz model śpiewać Twoim głosem</h2>
      <div class="sub">
        Gdy zaliczysz kroki treningowe (1–6), kliknij poniżej — wytrenujemy <code>VocalAcousticNet</code> na Apple Silicon MPS
        i zaśpiewamy <strong>ślepą frazę 7 (hold-out)</strong> z samego tekstu i nut przez <code>BigVGAN-v2 (MIT)</code>.
      </div>
      <div class="controls" style="margin-top: 14px;">
        <button id="btnTrain" class="btn-ok" disabled>Uruchom trening na MPS + zaśpiewaj frazę testową</button>
      </div>
      <div class="status-line" id="trainStatus">Czeka na zaliczenie nagrań treningowych (minimum 1, zalecane 6/6).</div>
      <div id="trainResult"></div>
    </div>
  </div>

<script>
let prompts = [];
let takesState = {};
let currentIdx = 0;

let audioCtx = null;
let micStream = null;
let sourceNode = null;
let processorNode = null;
let recordedChunks = [];
let recSampleRate = 44100;
let isRecording = false;
let recStartMs = 0;
let timerId = null;
let hadClip = false;
let guideAudioEl = new Audio();

function el(id) { return document.getElementById(id); }

async function loadState() {
  const res = await fetch('/api/state');
  const data = await res.json();
  prompts = data.prompts;
  takesState = data.takes || {};
  renderStepsBar();
  renderCurrentStep();
  updateTrainButton();
}

function renderStepsBar() {
  const bar = el('stepsBar');
  bar.innerHTML = '';
  let okCount = 0;
  prompts.forEach((p, idx) => {
    const st = takesState[p.prompt_id];
    const div = document.createElement('button');
    div.className = 'step-pill' + (idx === currentIdx ? ' active' : '');
    let badge = '○';
    if (st) {
      if (st.passed) { div.classList.add('ok'); badge = '✓'; okCount++; }
      else { div.classList.add('bad'); badge = '!'; }
    }
    div.innerHTML = `<strong>${idx + 1}. ${badge}</strong><span>${p.split === 'holdout' ? 'Hold-out' : p.section}</span>`;
    div.onclick = () => { if (!isRecording) { currentIdx = idx; renderStepsBar(); renderCurrentStep(); } };
    bar.appendChild(div);
  });
  el('progressSummary').textContent = `Zaliczone: ${okCount} z ${prompts.length}`;
}

function renderCurrentStep() {
  const p = prompts[currentIdx];
  if (!p) return;
  el('stepSection').textContent = `Krok ${currentIdx + 1}/${prompts.length} · ${p.section}`;
  const sp = el('stepSplit');
  sp.textContent = p.split === 'holdout' ? 'ŚLEPY TEST (HOLD-OUT)' : 'TRENING';
  sp.className = 'tag' + (p.split === 'holdout' ? ' holdout' : '');
  el('stepBpm').textContent = `${Math.round(p.bpm)} BPM`;
  el('stepLyrics').textContent = p.lyrics;
  el('stepNotes').textContent = 'Nuty: ' + p.notes.join('  ·  ');
  el('stepInstruction').textContent = p.instruction;
  el('btnPrev').disabled = currentIdx === 0;
  el('btnNext').disabled = currentIdx === prompts.length - 1;
  renderVerdict(takesState[p.prompt_id], p.prompt_id);
}

function renderVerdict(st, promptId) {
  const box = el('verdictBox');
  if (!st) {
    box.innerHTML = '<div class="verdict"><h3>Brak nagrania dla tego kroku</h3><div class="sub">Posłuchaj przewodnika, kliknij „Nagraj ten krok”, zaśpiewaj po 4 klikach odliczania i zatrzymaj.</div></div>';
    return;
  }
  const cls = st.passed ? 'ok' : 'bad';
  const title = st.passed ? '✓ ZALICZONE — jakość idealna do treningu!' : '✕ DO POPRAWKI — nagraj ten krok jeszcze raz';
  const issuesHtml = st.issues_pl && st.issues_pl.length
    ? '<ul>' + st.issues_pl.map(i => `<li>${i}</li>`).join('') + '</ul>'
    : '<div class="sub">Brak przesterów, czysty poziom głosu i niski szum tła.</div>';
  const a = st.audit || {};
  const pt = st.pitch || {};
  box.innerHTML = `
    <div class="verdict ${cls}">
      <h3>${title}</h3>
      ${issuesHtml}
      <div class="metrics">
        <span>Czas: <b>${a.duration_s ?? '-'} s</b></span>
        <span>Poziom głosu: <b>${a.rms_db ?? '-'} dB</b></span>
        <span>Szum tła: <b>${a.noise_floor_db ?? '-'} dB</b></span>
        <span>SNR: <b>${a.snr_db ?? '-'} dB</b></span>
        <span>Przestery: <b>${a.clipped_samples ?? 0}</b></span>
        <span>Twoje nuty: <b>${pt.range_notes ?? 'brak'} (mediana ${pt.median_note ?? '-'})</b></span>
      </div>
      <audio controls src="/api/take?prompt_id=${encodeURIComponent(promptId)}&t=${Date.now()}"></audio>
    </div>
  `;
}

function updateTrainButton() {
  const trainOk = prompts.filter(p => p.split === 'train' && takesState[p.prompt_id]?.passed).length;
  el('btnTrain').disabled = trainOk < 1;
  if (trainOk >= 6) {
    el('trainStatus').textContent = `Masz komplet ${trainOk}/6 nagrań treningowych — możesz uruchomić trening!`;
  } else if (trainOk >= 1) {
    el('trainStatus').textContent = `Masz ${trainOk}/6 zaliczonych nagrań treningowych (możesz już przetestować albo dograć resztę dla lepszej jakości).`;
  }
}

el('btnPlayGuide').onclick = () => {
  const p = prompts[currentIdx];
  guideAudioEl.pause();
  guideAudioEl.src = `/api/guide?prompt_id=${encodeURIComponent(p.prompt_id)}`;
  guideAudioEl.volume = parseFloat(el('guideVol').value);
  guideAudioEl.play();
};

el('btnPrev').onclick = () => { if (currentIdx > 0) { currentIdx--; renderStepsBar(); renderCurrentStep(); } };
el('btnNext').onclick = () => { if (currentIdx < prompts.length - 1) { currentIdx++; renderStepsBar(); renderCurrentStep(); } };

function encodeWav24Mono(samples, sampleRate) {
  const n = samples.length;
  const bytesPerSample = 3;
  const dataSize = n * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);
  function writeStr(off, s) { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); }
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, 24, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);
  let offset = 44;
  for (let i = 0; i < n; i++) {
    let s = Math.max(-1, Math.min(1, samples[i]));
    let v = Math.round(s * 8388607);
    if (v < 0) v += 16777216;
    view.setUint8(offset++, v & 0xff);
    view.setUint8(offset++, (v >> 8) & 0xff);
    view.setUint8(offset++, (v >> 16) & 0xff);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

el('btnRec').onclick = async () => {
  const p = prompts[currentIdx];
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
        sampleRate: 44100,
      }
    });
  } catch (err) {
    alert('Brak dostępu do mikrofonu: ' + err.message);
    return;
  }

  audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 44100 });
  recSampleRate = audioCtx.sampleRate;
  sourceNode = audioCtx.createMediaStreamSource(micStream);
  processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
  recordedChunks = [];
  hadClip = false;
  el('clipBadge').style.display = 'none';

  processorNode.onaudioprocess = (ev) => {
    if (!isRecording) return;
    const ch = ev.inputBuffer.getChannelData(0);
    recordedChunks.push(new Float32Array(ch));
    let peak = 0;
    for (let i = 0; i < ch.length; i++) {
      const a = Math.abs(ch[i]);
      if (a > peak) peak = a;
    }
    el('meterFill').style.width = Math.min(100, Math.round(peak * 115)) + '%';
    if (peak >= 0.99) { hadClip = true; el('clipBadge').style.display = 'inline'; }
  };

  sourceNode.connect(processorNode);
  processorNode.connect(audioCtx.destination);
  isRecording = true;
  recStartMs = performance.now();
  el('btnRec').classList.add('recording');
  el('btnRec').disabled = true;
  el('btnStop').disabled = false;
  el('recState').textContent = 'NAGRYWANIE… zaśpiewaj frazę';
  timerId = setInterval(() => {
    el('recTimer').textContent = ((performance.now() - recStartMs) / 1000).toFixed(1) + ' s';
  }, 100);

  if (el('chkPlayGuide').checked) {
    guideAudioEl.pause();
    guideAudioEl.src = `/api/guide?prompt_id=${encodeURIComponent(p.prompt_id)}`;
    guideAudioEl.volume = parseFloat(el('guideVol').value);
    guideAudioEl.play();
  }
};

el('btnStop').onclick = async () => {
  if (!isRecording) return;
  isRecording = false;
  clearInterval(timerId);
  guideAudioEl.pause();
  el('btnRec').classList.remove('recording');
  el('btnStop').disabled = true;
  el('recState').textContent = 'Oceniam nagranie…';

  if (processorNode) processorNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (audioCtx) await audioCtx.close();
  el('meterFill').style.width = '0%';

  const totalLen = recordedChunks.reduce((acc, a) => acc + a.length, 0);
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const chunk of recordedChunks) { merged.set(chunk, off); off += chunk.length; }

  const wavBlob = encodeWav24Mono(merged, recSampleRate);
  const p = prompts[currentIdx];
  try {
    const res = await fetch(`/api/upload?prompt_id=${encodeURIComponent(p.prompt_id)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: wavBlob,
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.error || 'Błąd zapisu');
    takesState[p.prompt_id] = result;
    renderStepsBar();
    renderVerdict(result, p.prompt_id);
    updateTrainButton();
    el('recState').textContent = result.passed ? 'Gotowe — nagranie zaliczone!' : 'Gotowe — sprawdź uwagi poniżej.';
  } catch (err) {
    el('recState').textContent = 'Błąd oceny: ' + err.message;
  } finally {
    el('btnRec').disabled = false;
  }
};

el('btnTrain').onclick = async () => {
  el('btnTrain').disabled = true;
  el('trainStatus').textContent = 'Trening VocalAcousticNet na Apple Silicon MPS + synteza BigVGAN-v2 (MIT)… to potrwa ok. 30–60 s.';
  el('trainResult').innerHTML = '';
  try {
    const res = await fetch('/api/train', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Błąd treningu');
    el('trainStatus').textContent = `Gotowe! Urządzenie: ${data.device}, wytrenowano na ${data.takes_trained} nagraniach (loss ${data.loss_start} → ${data.loss_end}).`;
    el('trainResult').innerHTML = `
      <div class="verdict ok" style="margin-top: 12px;">
        <h3>Ślepa fraza testowa zaśpiewana przez Twój model (z samego tekstu i nut!):</h3>
        <div class="sub">${data.holdout_notation}</div>
        <audio controls src="/api/holdout_result?t=${Date.now()}"></audio>
      </div>
    `;
  } catch (err) {
    el('trainStatus').textContent = 'Błąd treningu: ' + err.message;
  } finally {
    updateTrainButton();
  }
};

loadState();
</script>
</body>
</html>
"""


class StudioState:
    """In-memory server state bound to a single local Test B workspace directory."""

    def __init__(self, work_dir: Path, base_midi: int = 48, vocoder_kind: str = "bigvgan", train_steps: int = 400) -> None:
        assert_license_clean()
        self.work_dir = work_dir
        self.takes_dir = work_dir / "takes"
        self.guides_dir = work_dir / "guides"
        self.run_dir = work_dir / "studio_run"
        self.takes_dir.mkdir(parents=True, exist_ok=True)
        self.base_midi = base_midi
        self.vocoder_kind = vocoder_kind
        self.train_steps = train_steps
        self.prompts: tuple[RecordingPrompt, ...] = build_polish_test_b_prompts(base_midi=base_midi)
        self.prompt_ids: frozenset[str] = frozenset(p.prompt_id for p in self.prompts)
        self.lock = threading.Lock()
        self.last_holdout_path: Path | None = None

        # Ensure guide FLAC tracks exist before serving.
        if not all((self.guides_dir / f"{p.prompt_id}_guide.flac").is_file() for p in self.prompts):
            export_recording_kit(work_dir, base_midi=base_midi)

    def current_takes_map(self) -> dict[str, Any]:
        takes: dict[str, Any] = {}
        for p in self.prompts:
            wav_path = self.takes_dir / f"{p.prompt_id}.wav"
            if wav_path.is_file():
                takes[p.prompt_id] = _evaluate_take(wav_path)
        return takes


def make_studio_handler(state: StudioState) -> type[BaseHTTPRequestHandler]:
    """Create a fail-closed HTTP request handler bound to StudioState."""

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                self._send_json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _parse_prompt_id(self, query: str) -> str | None:
            params = urllib.parse.parse_qs(query)
            pid = params.get("prompt_id", [""])[0]
            if pid not in state.prompt_ids:
                return None
            return pid

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/":
                body = _STUDIO_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                prompts_payload = [
                    {
                        "prompt_id": p.prompt_id,
                        "section": p.section,
                        "split": p.split,
                        "lyrics": p.lyrics,
                        "notes": list(p.notes),
                        "bpm": p.bpm,
                        "instruction": p.instruction,
                    }
                    for p in state.prompts
                ]
                self._send_json({"prompts": prompts_payload, "takes": state.current_takes_map()})
                return

            if parsed.path == "/api/guide":
                pid = self._parse_prompt_id(parsed.query)
                if pid is None:
                    self._send_json({"error": "Invalid prompt_id"}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_file(state.guides_dir / f"{pid}_guide.flac", "audio/flac")
                return

            if parsed.path == "/api/take":
                pid = self._parse_prompt_id(parsed.query)
                if pid is None:
                    self._send_json({"error": "Invalid prompt_id"}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_file(state.takes_dir / f"{pid}.wav", "audio/wav")
                return

            if parsed.path == "/api/holdout_result":
                if state.last_holdout_path is None:
                    self._send_json({"error": "No training result yet"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_file(state.last_holdout_path, "audio/flac")
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/api/upload":
                pid = self._parse_prompt_id(parsed.query)
                if pid is None:
                    self._send_json({"error": "Invalid prompt_id"}, status=HTTPStatus.BAD_REQUEST)
                    return
                length_raw = self.headers.get("Content-Length", "0")
                try:
                    length = int(length_raw)
                except ValueError:
                    self._send_json({"error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if length <= 44 or length > MAX_UPLOAD_BYTES:
                    self._send_json({"error": "Upload size out of allowed bounds"}, status=HTTPStatus.BAD_REQUEST)
                    return
                raw_bytes = self.rfile.read(length)
                if not raw_bytes.startswith(b"RIFF"):
                    self._send_json({"error": "Expected uncompressed WAV (RIFF) upload"}, status=HTTPStatus.BAD_REQUEST)
                    return
                dest = state.takes_dir / f"{pid}.wav"
                with state.lock:
                    dest.write_bytes(raw_bytes)
                    try:
                        evaluation = _evaluate_take(dest)
                    except Exception as exc:
                        dest.unlink(missing_ok=True)
                        self._send_json({"error": f"Audio audit failed: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                        return
                self._send_json(evaluation)
                return

            if parsed.path == "/api/train":
                with state.lock:
                    try:
                        from .train_cli import run_test_b_training

                        report = run_test_b_training(
                            state.takes_dir,
                            state.run_dir,
                            vocoder_kind=state.vocoder_kind,
                            steps=state.train_steps,
                            base_midi=state.base_midi,
                        )
                        state.last_holdout_path = Path(report["holdout_flac"])
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                        return
                self._send_json(report)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return StudioHandler


def create_studio_server(
    work_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    base_midi: int = 48,
    vocoder_kind: str = "bigvgan",
    train_steps: int = 400,
) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server for the local vocal recording studio."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Vocal studio server must bind strictly to loopback (127.0.0.1 or localhost).")
    state = StudioState(Path(work_dir), base_midi=base_midi, vocoder_kind=vocoder_kind, train_steps=train_steps)
    return ThreadingHTTPServer((host, port), make_studio_handler(state))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local guided vocal recording studio on 127.0.0.1.")
    parser.add_argument("--work-dir", default="out/vocalist_step_b", help="Workspace directory for guides and takes.")
    parser.add_argument("--port", type=int, default=8765, help="Local TCP port on 127.0.0.1.")
    parser.add_argument("--base-midi", type=int, default=48, help="Anchor MIDI note for guide melodies (48 = C3).")
    parser.add_argument("--vocoder", default="bigvgan", choices=("bigvgan", "chiaki"), help="Vocoder for Test B synthesis.")
    parser.add_argument("--steps", type=int, default=400, help="MPS training steps when triggered from UI.")
    args = parser.parse_args(argv)

    server = create_studio_server(
        args.work_dir,
        host="127.0.0.1",
        port=args.port,
        base_midi=args.base_midi,
        vocoder_kind=args.vocoder,
        train_steps=args.steps,
    )
    print(f"Bandleader Vocal Studio running at http://127.0.0.1:{args.port}/ (work_dir={args.work_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
