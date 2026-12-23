/** ONNX Runtime Web adapter. Pass an imported onnxruntime-web module and model URL. */
export async function createDetector(ort, modelUrl) {
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  return {
    async probability(frame) {
      if (!(frame instanceof Float32Array) || frame.length !== 512 ||
          frame.some(x => !Number.isFinite(x) || Math.abs(x) > 1)) {
        throw new TypeError('Expected 512 finite mono samples in [-1, 1] at 16 kHz');
      }
      const result = await session.run({ audio: new ort.Tensor('float32', frame, [1, 512]) });
      return result.speech_probability.data[0];
    },
    async dispose() { await session.release(); },
  };
}
