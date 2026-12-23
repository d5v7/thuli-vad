# Thuli VAD: market comparison and evaluation report

Research date: 23 December 2026. Status: prototype; no independent accuracy benchmark has been run.

## Findings

Thuli's ONNX model is **29,271 bytes** and was trained on approximately one hour each of English and ten Indian languages. This is a small model file, but no claim about its accuracy, runtime footprint, speed, or comparative Indian-language performance has been established. The practical microphone test reported speech scores increasing with speech but also triggering on music. This is an observation from one setup, not a quantified false-positive rate.

Thuli was trained from random initialization using **Silero VAD 6.2.3-generated labels**. On a sampled set of teacher-labeled test frames, its reported F1 versus those labels was 0.927–0.973 across ten Indian-language configurations, 7,680 frames total. These are teacher-agreement scores, not accuracy against human annotations. The threshold was 0.5; frames were sampled from shards and are not independent clips. English was not included. Recording-level disjointness was not verified. No result should be used as evidence that Thuli matches or exceeds Silero.

## Alternatives

| Detector | Verified attributes | How it compares / limits |
| --- | --- | --- |
| **Thuli pilot** | ONNX file 29,271 bytes; 16 kHz, 512 samples (32 ms), frame-only model; browser inference uses ONNX Runtime Web. | Small artifact and Indian-language training focus; accuracy and speed unverified. A model size excludes runtime, application, audio processing and memory. |
| **[Silero VAD](https://github.com/snakers4/silero-vad)** | MIT-licensed; supports 8 and 16 kHz. Its [current repository ONNX file](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/data/silero_vad.onnx) is listed as 2.22 MB. | Strong baseline, and Thuli's labeling teacher. Current upstream artifact may differ from the pinned 6.2.3 teacher. Record version and exact bytes when comparing. The rough file-size ratio versus Thuli is 76:1; this is not an end-to-end footprint or speed comparison. |
| **[TEN VAD](https://github.com/TEN-framework/ten-vad)** | 16 kHz; examples include a 256-sample/16 ms hop; ONNX, native and browser options. Its maintainers report platform-specific timings and sizes, and publish a reproducible comparison script. | Relevant real-time competitor. Its maintainers' comparisons do not measure Thuli. Repository says Apache 2.0 **with additional conditions**: review the exact model, library, licenses and notices before commercial use. |
| **[WebRTC VAD](https://github.com/serenadeai/webrtcvad)** | Native VAD with 10, 20 or 30 ms PCM frames and adjustable aggressiveness. | Good low-compute baseline. This is a library rather than a standalone ONNX model, so binary and runtime footprint must be measured instead of comparing file sizes directly. Review the actual implementation and license used. |
| **[pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0)** | MIT model; accepts voice activity and other segmentation tasks; access requires accepting Hugging Face conditions. | Useful richer offline segmentation reference. It is a different workflow and not automatically an appropriate low-latency or size baseline; measure the actual pipeline and permissions. |

## Reproducible evaluation before release

1. Build independent train/validation/test partitions at speaker and source-recording level. Gather continuous, human-annotated test recordings of English and each target Indian language, with separate speakers, accents, devices, quiet/distant speech, realistic noise, instrumental music and singing. Define whether singing, laughter and background TV count as speech. Keep this set out of model development and teacher labeling.
2. Pin exact versions and hashes of Thuli, Silero 6.2.3, TEN VAD and WebRTC VAD; document input sample rates, framing, model state, look-ahead, resampling and licenses. Tune thresholds and smoothing only on the validation set. Include Thuli with calibration off and on; calibrate only on speech-free background separate from test labels.
3. On the same test recordings, report speech/non-speech frame precision, recall, F1, false positive and miss rates, and event-level onset/offset errors and false triggers per hour of non-speech. Report results per language and noise condition, test duration, speaker counts and uncertainty; include music-only results. Do not report teacher agreement as independent accuracy.
4. Measure cold start, p50/p95 inference time, real-time factor, peak memory, model and runtime download size and total deployment footprint. Use named desktop and low-end Android hardware; compare full pipelines under stated threading and smoothing settings. The current demo batches four frames (128 ms) before sending audio to Python, so its visible latency is not model inference time.
5. Publish as an experimental research artifact only after documenting exact weights hash, licenses, provenance, evaluation results and known failure cases. Do not claim superior accuracy, reliability, or language coverage without evidence. Document the code and weights licenses separately.

## Evidence and caveats

- [IndicVoices dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices): language coverage, CC BY 4.0 designation and gated access. Verify source and redistribution terms for the actual release.
- [TEN VAD repository](https://github.com/TEN-framework/ten-vad): performance claims and platform measurements are the maintainer's, not independently reproduced here.
- [WebRTC VAD interface](https://github.com/serenadeai/webrtcvad): framing and modes refer to that binding; results may vary by implementation.
- An [MLS VAD benchmark](https://huggingface.co/datasets/guynich/multilingual_librispeech_test_vad) is available for additional exploration, but its labels are automatically derived and its language coverage does not replace a human-reviewed Indian-language test set.
