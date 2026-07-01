const CAPTURE_INTERVAL_MS = 220;
const MIN_COMMIT_CONFIDENCE = 0.58;
const STABILITY_THRESHOLD = 5;
const RECENT_TOKEN_LIMIT = 10;
const TOP_CANDIDATE_LIMIT = 5;

const state = {
  cameraStream: null,
  cameraRunning: false,
  modelReady: false,
  sendingFrame: false,
  recognitionLoopActive: false,
  recognitionLoopToken: 0,
  statusPollHandle: null,
  latencySamples: [],
  recentTokens: [],
  lastPrediction: null,
  builder: null,
};

function getEl(id) {
  return document.getElementById(id);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function formatPercent(value, digits = 1) {
  return `${(Number(value || 0) * 100).toFixed(digits)}%`;
}

function formatMs(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '-- ms';
  }
  return `${Number(value).toFixed(1)} ms`;
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function setChipState(el, stateValue, text) {
  if (!el) {
    return;
  }
  el.dataset.state = stateValue;
  el.textContent = text;
}

function basename(path) {
  if (!path) {
    return 'None';
  }
  const parts = String(path).split(/[/\\]/);
  return parts[parts.length - 1] || String(path);
}

class WordBuilder {
  constructor({ cooldownSeconds = 0.8, stabilityThreshold = 5 } = {}) {
    this.cooldownSeconds = cooldownSeconds;
    this.stabilityThreshold = stabilityThreshold;
    this.clear();
  }

  update(character, confidence, timestamp = performance.now() / 1000) {
    const normalized = this._normalizeCharacter(character);

    if (normalized === null) {
      this.pendingCharacter = null;
      this.pendingCount = 0;
      this.awaitingRelease = false;
      return this.snapshot(confidence, character);
    }

    if (normalized !== this.lastCommittedCharacter) {
      this.awaitingRelease = false;
    }

    if (normalized === this.pendingCharacter) {
      this.pendingCount += 1;
    } else {
      this.pendingCharacter = normalized;
      this.pendingCount = 1;
    }

    const canCommit = this.pendingCount >= this.stabilityThreshold;
    const cooldownElapsed = (timestamp - this.lastAppendTime) >= this.cooldownSeconds;
    const isBlockedRepeat = this.awaitingRelease && normalized === this.lastCommittedCharacter;

    if (canCommit && cooldownElapsed && !isBlockedRepeat) {
      if (normalized === 'space') {
        this.addSpace();
      } else if (normalized === 'del') {
        this.deleteLast();
      } else if (normalized !== 'nothing') {
        this.currentWord += normalized;
        this.lastCharacter = normalized;
        this.lastCommittedCharacter = normalized;
        this.lastAppendTime = timestamp;
        this.awaitingRelease = true;
      }

      this.pendingCount = 0;
      this.pendingCharacter = null;
    }

    return this.snapshot(confidence, character);
  }

  addSpace() {
    if (this.currentWord) {
      this.currentSentence = this.currentSentence
        ? `${this.currentSentence} ${this.currentWord}`
        : this.currentWord;
    }

    this.currentWord = '';
    this.lastCharacter = null;
    this.lastAppendTime = performance.now() / 1000;
  }

  deleteLast() {
    if (this.currentWord) {
      this.currentWord = this.currentWord.slice(0, -1);
    } else if (this.currentSentence) {
      const tokens = this.currentSentence.split(/\s+/).filter(Boolean);
      tokens.pop();
      this.currentSentence = tokens.join(' ');
    }

    this.lastCharacter = this.currentWord ? this.currentWord.slice(-1) : null;
    this.lastAppendTime = performance.now() / 1000;
  }

  clear() {
    this.currentWord = '';
    this.currentSentence = '';
    this.lastCharacter = null;
    this.lastCommittedCharacter = null;
    this.pendingCharacter = null;
    this.pendingCount = 0;
    this.awaitingRelease = false;
    this.lastAppendTime = performance.now() / 1000;
  }

  snapshot(confidence = 0, detectedCharacter = null) {
    const sentence = this.currentWord
      ? (this.currentSentence ? `${this.currentSentence} ${this.currentWord}` : this.currentWord)
      : this.currentSentence;

    return {
      detected_character: detectedCharacter,
      confidence,
      current_word: this.currentWord,
      current_sentence: sentence,
    };
  }

  _normalizeCharacter(character) {
    if (character === null || character === undefined) {
      return null;
    }

    const normalized = String(character).trim().toLowerCase();
    if (!normalized) {
      return null;
    }

    if (['space', 'del', 'nothing'].includes(normalized)) {
      return normalized;
    }

    if (normalized.length === 1 && /[a-z]/i.test(normalized)) {
      return normalized.toUpperCase();
    }

    if (/^[a-z]+$/i.test(normalized) && normalized.length <= 5) {
      return normalized.toUpperCase();
    }

    return null;
  }
}

function updateLatencyChip(roundTripMs, processingMs) {
  const latencyChip = getEl('latencyChip');
  const latencyValue = getEl('latencyValue');
  const roundTripValue = getEl('roundTripValue');

  if (typeof roundTripMs === 'number') {
    state.latencySamples.push(roundTripMs);
    if (state.latencySamples.length > 20) {
      state.latencySamples.shift();
    }
  }

  const average = state.latencySamples.length
    ? state.latencySamples.reduce((sum, value) => sum + value, 0) / state.latencySamples.length
    : null;

  const label = average === null ? '--' : `${average.toFixed(1)} ms avg`;
  setChipState(latencyChip, roundTripMs !== null ? 'busy' : 'idle', `Latency: ${label}`);

  if (latencyValue) {
    latencyValue.textContent = formatMs(processingMs);
  }
  if (roundTripValue) {
    roundTripValue.textContent = formatMs(roundTripMs);
  }
}

function updateStabilityMeter() {
  const meter = getEl('stabilityMeter');
  const text = getEl('stabilityText');

  const width = Math.min((state.builder?.pendingCount || 0) / STABILITY_THRESHOLD, 1) * 100;
  if (meter) {
    meter.style.width = `${width}%`;
  }
  if (text) {
    const pending = state.builder?.pendingCount || 0;
    text.textContent = `Stability gate: ${pending} / ${STABILITY_THRESHOLD} matching frames`;
  }
}

function renderTranscript(snapshot) {
  const currentWord = getEl('currentWord');
  const currentSentence = getEl('currentSentence');
  const wordCount = getEl('wordCount');
  const tokenStrip = getEl('tokenStrip');

  const word = snapshot.current_word || '-';
  const sentence = snapshot.current_sentence || 'No recognized text yet.';

  if (currentWord) {
    currentWord.textContent = word;
  }
  if (currentSentence) {
    currentSentence.textContent = sentence;
  }
  if (wordCount) {
    wordCount.textContent = String(snapshot.current_word ? snapshot.current_word.length : 0);
  }

  const tokens = sentence.split(/\s+/).filter(Boolean);
  if (tokenStrip) {
    tokenStrip.innerHTML = '';
    if (!tokens.length) {
      tokenStrip.innerHTML = '<div class="placeholder">Your committed words will appear here.</div>';
    } else {
      tokens.forEach((token, index) => {
        const pill = document.createElement('span');
        pill.className = `token${index === tokens.length - 1 && snapshot.current_word ? ' is-active' : ''}`;
        pill.textContent = token;
        tokenStrip.appendChild(pill);
      });
    }
  }
}

function renderCandidates(candidates) {
  const container = getEl('candidateList');
  if (!container) {
    return;
  }

  container.innerHTML = '';

  if (!Array.isArray(candidates) || !candidates.length) {
    container.innerHTML = '<div class="placeholder">No live candidates yet. Start the camera and hold a gesture steady.</div>';
    return;
  }

  candidates.slice(0, TOP_CANDIDATE_LIMIT).forEach((candidate, index) => {
    const label = candidate?.label ?? 'Unknown';
    const confidence = Number(candidate?.confidence ?? 0);
    const row = document.createElement('article');
    row.className = 'candidate-row';
    row.innerHTML = `
      <div class="candidate-head">
        <strong>${escapeHtml(label)}</strong>
        <span class="candidate-score">${index + 1} • ${formatPercent(confidence)}</span>
      </div>
      <div class="candidate-bar"><span style="width: ${Math.max(0, Math.min(100, confidence * 100))}%"></span></div>
    `;
    container.appendChild(row);
  });
}

function renderStatusDetails(status) {
  const container = getEl('statusDetails');
  if (!container) {
    return;
  }

  container.innerHTML = '';

  const items = [
    ['Runtime', status.model_ready ? 'Ready' : 'Needs training'],
    ['Model file', basename(status.model_path)],
    ['Missing', status.missing?.length ? status.missing.join(', ') : 'None'],
    ['Web root', basename(status.web_root)],
  ];

  items.forEach(([label, value]) => {
    const chip = document.createElement('div');
    chip.className = 'status-chip';
    chip.innerHTML = `<span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong>`;
    container.appendChild(chip);
  });
}

function updateOverlayState() {
  const overlayCamera = getEl('overlayCamera');
  const overlayModel = getEl('overlayModel');
  const cameraChip = getEl('cameraChip');
  const apiChip = getEl('apiChip');
  const statusMessage = getEl('statusMessage');

  const cameraState = state.cameraRunning ? 'ready' : 'idle';
  const cameraLabel = state.cameraRunning ? 'Camera live' : 'Camera idle';
  const modelState = state.modelReady ? 'ready' : 'error';
  const modelLabel = state.modelReady ? 'Model ready' : 'Model missing';

  setChipState(overlayCamera, cameraState, cameraLabel);
  setChipState(overlayModel, modelState, modelLabel);
  setChipState(cameraChip, cameraState, `Camera: ${state.cameraRunning ? 'live' : 'idle'}`);
  setChipState(apiChip, state.modelReady ? 'ready' : 'error', `Model: ${state.modelReady ? 'ready' : 'needs training'}`);

  if (statusMessage) {
    if (state.modelReady && state.cameraRunning) {
      statusMessage.textContent = 'Camera is live. Hold a hand sign steady to build words.';
    } else if (state.cameraRunning && !state.modelReady) {
      statusMessage.textContent = 'Camera is live, but the model artifacts are still missing.';
    } else if (!state.modelReady) {
      statusMessage.textContent = 'Run preprocessing and training to activate live predictions.';
    } else {
      statusMessage.textContent = 'Model ready. Press Start camera to begin recognition.';
    }
  }
}

function updateConfidenceDisplay(prediction) {
  const letter = getEl('liveLetter');
  const overlayLetter = getEl('liveOverlayLetter');
  const confidence = getEl('liveConfidence');
  const overlayConfidence = getEl('liveOverlayConfidence');

  const label = prediction?.label ?? '-';
  const conf = prediction?.confidence ?? 0;

  if (letter) {
    letter.textContent = label;
  }
  if (overlayLetter) {
    overlayLetter.textContent = label;
  }
  if (confidence) {
    confidence.textContent = formatPercent(conf);
  }
  if (overlayConfidence) {
    overlayConfidence.textContent = formatPercent(conf);
  }
}

function pushRecentToken(token) {
  if (!token) {
    return;
  }

  state.recentTokens.push(token);
  if (state.recentTokens.length > RECENT_TOKEN_LIMIT) {
    state.recentTokens.shift();
  }
}

function renderRecentTokens() {
  const tokenStrip = getEl('tokenStrip');
  if (!tokenStrip) {
    return;
  }

  if (!state.recentTokens.length) {
    return;
  }

  const existing = Array.from(tokenStrip.querySelectorAll('.token'));
  const last = existing[existing.length - 1];
  if (last) {
    last.classList.add('is-active');
  }
}

function applyPredictionResponse(data, roundTripMs) {
  state.lastPrediction = data;
  const confidence = Number(data?.confidence ?? 0);
  const label = data?.detected ? data.label : null;
  const usableCharacter = confidence >= MIN_COMMIT_CONFIDENCE ? label : null;

  updateConfidenceDisplay(data);
  updateLatencyChip(roundTripMs, data?.processing_ms ?? roundTripMs);

  if (data?.detected && label) {
    pushRecentToken(label);
  }

  const snapshot = state.builder.update(usableCharacter, confidence);
  renderTranscript(snapshot);
  renderCandidates(data?.top_candidates || []);
  updateStabilityMeter();
  renderRecentTokens();
}

async function sendFrameToApi() {
  if (!state.cameraRunning || !state.modelReady || state.sendingFrame) {
    return;
  }

  const video = getEl('cameraFeed');
  const canvas = getEl('captureCanvas');
  if (!video || !canvas || !video.videoWidth || !video.videoHeight) {
    return;
  }

  state.sendingFrame = true;
  try {
    const targetWidth = Math.min(640, video.videoWidth);
    const targetHeight = Math.round((targetWidth / video.videoWidth) * video.videoHeight);
    canvas.width = targetWidth;
    canvas.height = targetHeight;

    const context = canvas.getContext('2d', { willReadFrequently: false });
    if (!context) {
      return;
    }

    context.save();
    context.translate(targetWidth, 0);
    context.scale(-1, 1);
    context.drawImage(video, 0, 0, targetWidth, targetHeight);
    context.restore();

    const blob = await new Promise((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', 0.8);
    });

    if (!blob) {
      return;
    }

    const started = performance.now();
    const response = await fetch('/api/predict-frame', {
      method: 'POST',
      headers: {
        'Content-Type': 'image/jpeg',
      },
      body: blob,
    });

    const payload = await response.json();
    const roundTripMs = performance.now() - started;

    if (!response.ok || !payload.ok) {
      updateLatencyChip(roundTripMs, payload.processing_ms ?? roundTripMs);
      if (payload?.error) {
        getEl('statusMessage').textContent = payload.error;
      }
      if (response.status === 503) {
        state.modelReady = false;
        updateOverlayState();
      }
      return;
    }

    applyPredictionResponse(payload, roundTripMs);
  } catch (error) {
    console.warn('Prediction frame failed', error);
  } finally {
    state.sendingFrame = false;
  }
}

async function recognitionLoop(loopToken) {
  try {
    while (state.cameraRunning && state.modelReady && state.recognitionLoopToken === loopToken) {
      await sendFrameToApi();
      await sleep(CAPTURE_INTERVAL_MS);
    }
  } finally {
    if (state.recognitionLoopToken === loopToken) {
      state.recognitionLoopActive = false;
      state.recognitionLoopToken = 0;
    }
  }
}

function startRecognitionLoop() {
  if (!state.cameraRunning || !state.modelReady || state.recognitionLoopActive) {
    return;
  }

  state.recognitionLoopActive = true;
  const token = ++state.recognitionLoopToken;
  recognitionLoop(token).catch((error) => {
    console.warn('Recognition loop stopped', error);
  });
}

function stopRecognitionLoop() {
  state.recognitionLoopActive = false;
  state.recognitionLoopToken += 1;
}

async function refreshStatus() {
  try {
    const response = await fetch('/api/status', { cache: 'no-store' });
    const status = await response.json();
    state.modelReady = Boolean(status.model_ready);
    renderStatusDetails(status);
    updateOverlayState();
    return status;
  } catch (error) {
    console.warn('Status refresh failed', error);
    state.modelReady = false;
    updateOverlayState();
    const statusMessage = getEl('statusMessage');
    if (statusMessage) {
      statusMessage.textContent = 'Unable to reach the local prediction API.';
    }
    return null;
  }
}

async function startCamera() {
  await refreshStatus();

  if (!navigator.mediaDevices?.getUserMedia) {
    getEl('statusMessage').textContent = 'Camera APIs are not available in this browser.';
    return;
  }

  if (state.cameraRunning) {
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    });

    state.cameraStream = stream;
    state.cameraRunning = true;

    const video = getEl('cameraFeed');
    if (video) {
      video.srcObject = stream;
      await video.play();
    }

    updateOverlayState();
    if (state.modelReady) {
      startRecognitionLoop();
    }
  } catch (error) {
    console.warn('Camera start failed', error);
    getEl('statusMessage').textContent = 'Camera permission was denied or the camera could not start.';
    state.cameraRunning = false;
    updateOverlayState();
  }
}

function stopCamera() {
  stopRecognitionLoop();
  state.cameraRunning = false;
  state.sendingFrame = false;

  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
    state.cameraStream = null;
  }

  const video = getEl('cameraFeed');
  if (video) {
    video.srcObject = null;
  }

  updateOverlayState();
  updateLatencyChip(null, null);
}

function clearTranscript() {
  state.builder.clear();
  state.recentTokens = [];
  renderTranscript(state.builder.snapshot());
  updateStabilityMeter();
  renderCandidates([]);
}

function deleteLast() {
  state.builder.deleteLast();
  renderTranscript(state.builder.snapshot());
  updateStabilityMeter();
}

function commitSpace() {
  state.builder.addSpace();
  renderTranscript(state.builder.snapshot());
  updateStabilityMeter();
}

async function copySentence() {
  const text = state.builder.snapshot().current_sentence.trim();
  if (!text) {
    return;
  }

  try {
    await navigator.clipboard.writeText(text);
    getEl('statusMessage').textContent = 'Sentence copied to clipboard.';
  } catch (error) {
    console.warn('Clipboard copy failed', error);
    getEl('statusMessage').textContent = 'Clipboard access was blocked by the browser.';
  }
}

function speakSentence() {
  const text = state.builder.snapshot().current_sentence.trim();
  if (!text || !window.speechSynthesis) {
    return;
  }

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1;
  utterance.pitch = 1;
  window.speechSynthesis.speak(utterance);
}

function bindKeyboardShortcuts() {
  window.addEventListener('keydown', (event) => {
    if (event.target && ['INPUT', 'TEXTAREA'].includes(event.target.tagName)) {
      return;
    }

    if (event.code === 'Space') {
      event.preventDefault();
      commitSpace();
    } else if (event.code === 'Backspace') {
      event.preventDefault();
      deleteLast();
    } else if (event.key.toLowerCase() === 'c') {
      event.preventDefault();
      clearTranscript();
    } else if (event.key.toLowerCase() === 's') {
      event.preventDefault();
      speakSentence();
    }
  });
}

async function bootstrap() {
  state.builder = new WordBuilder({
    cooldownSeconds: 0.8,
    stabilityThreshold: STABILITY_THRESHOLD,
  });

  const hostLink = getEl('hostLink');
  if (hostLink) {
    hostLink.textContent = 'http://127.0.0.1:8000/';
  }

  renderTranscript(state.builder.snapshot());
  updateStabilityMeter();
  renderCandidates([]);
  updateOverlayState();

  getEl('startCameraBtn').addEventListener('click', startCamera);
  getEl('stopCameraBtn').addEventListener('click', stopCamera);
  getEl('clearBtn').addEventListener('click', clearTranscript);
  getEl('deleteBtn').addEventListener('click', deleteLast);
  getEl('commitSpaceBtn').addEventListener('click', commitSpace);
  getEl('copySentenceBtn').addEventListener('click', copySentence);
  getEl('speakSentenceBtn').addEventListener('click', speakSentence);

  bindKeyboardShortcuts();

  await refreshStatus();

  state.statusPollHandle = window.setInterval(async () => {
    const status = await refreshStatus();

    if (status?.model_ready && state.cameraRunning) {
      startRecognitionLoop();
    }
  }, 4000);

  if (state.modelReady) {
    getEl('statusMessage').textContent = 'Model ready. Start the camera to begin live recognition.';
  }
}

bootstrap();
