# Reproducing the multilingual pilot

`notebooks/multilingual.ipynb` is a portable starting point for a local or hosted notebook environment. It pins the recorded dataset revisions, uses a streaming shuffle buffer of 1,000 with seed 42, labels frames using Silero VAD 6.2.3, and trains on CPU or a Kaggle GPU. Set `THULI_PROJECT_DIR` if needed, accept IndicVoices access conditions, and authenticate securely with Hugging Face. Keep tokens out of code and outputs.

The data preparation output is organized by language and split. Each manifest records its revision and frame counts. Audio must be resampled to 16 kHz mono; this pipeline does that before framing. Do not include the audio, personal information, credentials, optimizer checkpoints, or downloaded data in the public repository.

IndicVoices' speaker ID is used as a proxy for recording ID in the pilot. It ensures each identified speaker is assigned to one split but does not verify that a multi-speaker source recording stays in one split. Teacher labels are not ground truth. Evaluation needs separately reviewed, speaker- and recording-disjoint continuous audio, including music and noise.

The original model's reported results and limitations are documented in `model-card/PERFORMANCE_REPORT.md` and the eleven source manifests under `model-card/manifests/`.

Prepared shards and checkpoints in temporary notebook environments can disappear after a session restart. Save and restore them before changing accelerator or ending a session. Resuming requires the same shard paths, contents and random seed. The export command rejects ONNX model files of 1,000,000 bytes or larger.
