/** Stateful hysteresis and optional speech-free background calibration. */
export class SpeechDecision {
  constructor({ startThreshold = 0.5, endThreshold = 0.35, startFrames = 2, endFrames = 5 } = {}) {
    if (!(endThreshold >= 0 && endThreshold < startThreshold && startThreshold <= 1)) {
      throw new RangeError('Expected 0 <= endThreshold < startThreshold <= 1');
    }
    if (![startFrames, endFrames].every(n => Number.isInteger(n) && n >= 1)) {
      throw new RangeError('Frame counts must be positive integers');
    }
    this.baseStart = this.startThreshold = startThreshold;
    this.baseEnd = this.endThreshold = endThreshold;
    this.startFrames = startFrames;
    this.endFrames = endFrames;
    this.reset();
  }

  reset() { this.isSpeech = false; this.count = 0; }

  calibrate(probabilities) {
    const values = Array.from(probabilities);
    if (values.length < 10 || values.some(p => !Number.isFinite(p) || p < 0 || p > 1)) {
      throw new RangeError('Expected at least 10 finite probabilities in [0, 1]');
    }
    values.sort((a, b) => a - b);
    const noise = values[Math.ceil(0.95 * values.length) - 1];
    this.startThreshold = Math.max(this.baseStart, Math.min(0.95, noise + 0.05));
    this.endThreshold = Math.max(this.baseEnd, this.startThreshold - (this.baseStart - this.baseEnd));
    this.reset();
    return { startThreshold: this.startThreshold, endThreshold: this.endThreshold };
  }

  update(probability) {
    if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
      throw new RangeError('Expected a finite probability in [0, 1]');
    }
    const crossing = this.isSpeech ? probability < this.endThreshold : probability >= this.startThreshold;
    this.count = crossing ? this.count + 1 : 0;
    if (this.count >= (this.isSpeech ? this.endFrames : this.startFrames)) {
      this.isSpeech = !this.isSpeech;
      this.count = 0;
    }
    return this.isSpeech;
  }
}
