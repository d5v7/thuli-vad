import { SpeechDecision } from '/decision.js';

const $ = id => document.getElementById(id);
const decision = new SpeechDecision();
let stream, context, source, node, muted, controller;
let running = false, busy = false, calibration = null, generation = 0;

function show(message) { $('message').textContent = message; }
function buttons(active) {
  $('start').disabled = active;
  $('stop').disabled = !active;
  $('calibrate').disabled = !active || calibration !== null;
}
function resetDisplay() {
  $('state').textContent = 'Ready to listen';
  $('hint').textContent = 'Start the microphone to see live predictions.';
  $('score').textContent = '—';
  $('fill').style.width = '0%';
  $('meter').setAttribute('aria-valuenow', '0');
}

async function shutdown() {
  running = false;
  generation++;
  controller?.abort();
  node?.disconnect(); source?.disconnect(); muted?.disconnect();
  stream?.getTracks().forEach(track => track.stop());
  if (context && context.state !== 'closed') await context.close();
  stream = context = source = node = muted = controller = undefined;
  calibration = null;
  decision.reset();
  buttons(false);
  resetDisplay();
}

async function processAudio(bytes, run) {
  if (!running || run !== generation) return;
  if (busy) {
    decision.reset();
    calibration = null;
    buttons(true);
    show('Some audio was skipped because inference is too slow. Calibration was cancelled; try again.');
    return;
  }
  busy = true;
  try {
    const response = await fetch('/probabilities', {
      method: 'POST', headers: { 'Content-Type': 'application/octet-stream' },
      body: bytes, signal: controller.signal,
    });
    if (!response.ok) throw new Error(`Inference failed (${response.status})`);
    const { probabilities } = await response.json();
    if (!running || run !== generation) return;
    for (const p of probabilities) {
      if (calibration) {
        calibration.push(p);
        $('hint').textContent = `Listening to background: ${Math.min(100, Math.round(calibration.length / 64 * 100))}%`;
        if (calibration.length >= 64) {
          const thresholds = decision.calibrate(calibration);
          calibration = null;
          buttons(true);
          show(`Calibration complete. Speech threshold: ${Math.round(thresholds.startThreshold * 100)}%.`);
        }
      }
      const speech = calibration ? false : decision.update(p);
      $('state').textContent = calibration ? 'Calibrating…' : speech ? 'Speech detected' : 'Listening';
      if (!calibration) $('hint').textContent = speech ? 'The model detects speech.' : 'No speech detected right now.';
      const percent = Math.max(0, Math.min(100, p * 100));
      $('score').textContent = `${percent.toFixed(0)}%`;
      $('fill').style.width = `${percent}%`;
      $('meter').setAttribute('aria-valuenow', String(Math.round(percent)));
    }
  } catch (error) {
    if (error.name !== 'AbortError' && run === generation) {
      await shutdown();
      show(`Stopped: ${error.message}`);
    }
  } finally { busy = false; }
}

$('start').addEventListener('click', async () => {
  $('start').disabled = true;
  show('Requesting microphone access…');
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) throw new Error('This browser does not support microphone audio worklets on localhost.');
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    context = new AudioContext({ sampleRate: 16000 });
    if (context.sampleRate !== 16000) throw new Error('This browser could not create 16 kHz audio. Try a different browser.');
    await context.audioWorklet.addModule('/worklet.js');
    source = context.createMediaStreamSource(stream);
    node = new AudioWorkletNode(context, 'frame-collector');
    muted = context.createGain(); muted.gain.value = 0;
    source.connect(node); node.connect(muted); muted.connect(context.destination);
    await context.resume();
    controller = new AbortController();
    running = true;
    const run = ++generation;
    node.port.onmessage = event => processAudio(event.data, run);
    buttons(true);
    $('state').textContent = 'Listening';
    $('hint').textContent = 'No speech detected right now.';
    show('Microphone is active.');
  } catch (error) {
    await shutdown();
    show(`Could not start: ${error.message}`);
  }
});

$('calibrate').addEventListener('click', () => {
  calibration = [];
  decision.reset();
  buttons(true);
  $('state').textContent = 'Calibrating…';
  show('Stay quiet for about two seconds; include your normal background noise.');
});
$('stop').addEventListener('click', async () => { await shutdown(); show('Microphone stopped.'); });
window.addEventListener('pagehide', () => { stream?.getTracks().forEach(track => track.stop()); });
