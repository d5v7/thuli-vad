# Contributing to Thuli VAD

Thanks for helping improve Thuli. The project is an experimental pilot: its independent accuracy, per-language reliability and real-world performance have not yet been established. Test reports, reproducible examples, documentation and code are all welcome.

## Help test the model

We especially welcome testing across English and Indian languages, accents, microphones, distances and noisy environments. Try normal and quiet speech, pauses, music, fans and other non-speech sounds. Please report:

- Language, speaking style, approximate distance and environment.
- Operating system, browser, device and microphone, when known.
- Whether calibration was used and the threshold shown by the demo.
- What happened, what you expected, and simple steps to reproduce.
- The model or repository version and approximate frequency of the problem, if available.

Use the [testing report](https://github.com/d5v7/thuli-vad/issues/new?template=testing-report.yml). Do not post personal information, private conversations or other people's recordings without permission. A clear written description is useful when audio cannot be shared. A single test observation is not an accuracy benchmark.

## Set up the project

```sh
git clone https://github.com/d5v7/thuli-vad.git
cd thuli-vad
python -m venv .venv
# Linux/macOS
. .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[inference,test]'
python -m pytest -q
python demo/server.py
```

Open `http://localhost:8765` to test the microphone demo. Install the `train` and `data` extras separately if working on training; see [training instructions](docs/TRAINING.md). Run the checks relevant to your change and describe anything you could not test.

## Make a change

1. For larger changes, open an issue describing the problem and proposed approach.
2. Create a branch and make a focused change. Include tests when they verify meaningful behavior.
3. Run `python -m pytest -q` and any additional checks appropriate to the change.
4. Open a pull request explaining the problem, the change, how you tested it and relevant limitations.

Keep secrets, raw private recordings, datasets, `.pt` checkpoints and generated data out of commits. The included ONNX model is intentionally tracked. If you propose training data or weights, document provenance, licenses, consent, splits and how results were evaluated.

## Evaluation claims

Teacher-labeled F1 measures agreement with the teacher; it is not human-verified accuracy. Provide independent labels, test conditions, sample sizes, false-trigger rates and reproducible comparisons before claiming improved quality. Report uncertain or missing results honestly.

Contributors are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Original project contributions are provided under [Apache License 2.0](LICENSE); third-party contributions retain their own terms and must be identified.
