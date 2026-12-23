# Performance and VAD comparison

**Status: experimental pilot.** Thuli has not been evaluated against human-annotated audio or run in a shared benchmark against other VADs. The figures below compare artifacts and input cadence; they do not compare detection quality or measured speed.

## What is known about Thuli

- **Model file:** 29,271-byte ONNX artifact; SHA-256 in `checksums.txt`. This does not include the runtime, capture code, buffering or memory.
- **Input:** 16 kHz mono audio in 512-sample (32 ms) frames. The project’s local demo batches four frames at a time and applies optional thresholding and smoothing, so end-to-end response time is not 32 ms.
- **Training:** approximately one hour each of English and ten Indian languages, with frame labels derived from Silero VAD 6.2.3.
- **Informal human observation:** one person reported scores increasing during speech and reacting to music. No controlled recording, human annotations, confusion matrix or false-trigger count was supplied. See [HUMAN_TEST_REPORT.md](HUMAN_TEST_REPORT.md).
- **Independent precision, recall, F1, false-trigger rate, onset/offset error, CPU/GPU speed and memory:** **not measured**.

## Teacher-agreement diagnostic

![Teacher-agreement F1 chart, not independent accuracy](figures/teacher-agreement.png)

The ten Indian-language F1 values were computed on sampled frames using automatically generated Silero labels as the reference. They range from 0.927 to 0.973; the reference labels are from the same teacher family used during training. English was not evaluated in this diagnostic. Frame samples are correlated, are not independent recordings, and the reported rounded values cannot establish real-world accuracy or model superiority. Original full-precision prediction results were not available for this release.

## Artifact-size comparison

![Thuli and Silero ONNX model-file size comparison](figures/model-size-comparison.png)

Thuli is 29,271 bytes. The [Silero VAD v6.2.3 ONNX file](https://github.com/snakers4/silero-vad/blob/v6.2.3/src/silero_vad/data/silero_vad.onnx) is displayed by GitHub as **2.22 MB**, an approximate, rounded value. The ratio is roughly 76 to 1 for these **files only**. It says nothing about comparative accuracy, full download size, memory or inference speed. Silero VAD 6.2.3 was also the teacher used to generate Thuli's labels.

[TEN VAD's maintainers](https://github.com/TEN-framework/ten-vad) report a 306 KB Linux library in their published measurements, but a native library and an ONNX model file are not directly comparable artifacts. WebRTC is also a library. They are deliberately excluded from this file-size chart until equivalent deployment packages can be measured.

## Input cadence comparison

![Input frame and hop durations, not detection latency](figures/frame-duration-comparison.png)

| Detector | Published or implemented input cadence | Accuracy versus Thuli |
| --- | --- | --- |
| Thuli pilot | 512 samples / 32 ms at 16 kHz, no overlap | No independent ground-truth benchmark |
| [Silero VAD](https://github.com/snakers4/silero-vad) | 512 samples / 32 ms at 16 kHz for the referenced streaming path | Not measured on the same human-labeled data |
| [TEN VAD](https://github.com/TEN-framework/ten-vad) | Published 16 kHz hops: 160 or 256 samples / 10 or 16 ms | Not measured on the same human-labeled data |
| [WebRTC VAD binding](https://github.com/serenadeai/webrtcvad) | 10, 20 or 30 ms PCM input frames | Not measured on the same human-labeled data |
| [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0) | Speech segmentation pipeline with different input and buffering | Not measured on the same human-labeled data |

Frame or hop length alone is not end-to-end latency. Models may have different state, receptive fields, buffering, smoothing or look-ahead. The Thuli web demo additionally batches 128 ms of audio before sending it for inference.

## Required independent comparison

1. Collect and independently annotate recording-disjoint audio for English and all ten languages, with varied speakers, microphones, quiet and distant speech, instrumental music, noise and pauses. Define how singing, laughter and background speech are labeled. Prevent shared recordings and speakers from crossing splits.
2. Pin versions, model hashes, settings and licenses for Thuli, Silero, TEN VAD and WebRTC. Choose thresholds and smoothing using validation data only. Compare calibration on and off, using separate speech-free calibration audio.
3. On the same held-out recordings, report frame precision, recall and F1; false triggers per hour of non-speech; and speech onset and offset errors. Report test durations and speaker counts by language and condition, plus uncertainty.
4. Measure cold start, p50/p95 inference time, real-time factor, peak memory, runtime download and complete deployment footprint on named hardware, including a low-end device. Capture preprocessing and buffering latency separately.

No claim that Thuli is more accurate, faster, or more reliable than another model is supported by the current evidence.
