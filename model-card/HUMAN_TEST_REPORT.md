# Informal human microphone test

## Evidence status

One person manually tried the local microphone demo and reported the observations below. This is an **informal listening check**, not a human-annotated benchmark and not verification of the labels or F1 values in the teacher-agreement chart. Recording files, timestamps, device details and repeatable test counts were not provided. These observations cannot establish accuracy, recall, false-positive rates, or per-language performance.

## Reported observations

- With the microphone active and before calibration, the displayed model speech score was typically around 30–48% in that setup.
- While the person spoke, the displayed score rose above 70%.
- Calibration raised the decision threshold above 50%. The application's default start threshold is 0.5; background calibration may raise it.
- Music and other sounds also caused the model to react. The observation indicates a possible non-speech false-positive issue, but no count or controlled measurement was recorded.

The scores are model outputs, not measured probabilities that the audio contains speech. Their behavior depends on the microphone, room, capture processing, calibration and threshold.

## What is needed for human-verified performance

Collect recordings independent of training, manually annotate speech boundaries under a documented labeling policy, and evaluate the model against those labels. Report speech precision, recall and F1, false triggers per hour during music/noise, onset and offset errors, and sample sizes separately for each language and condition. Use separate validation recordings to choose thresholds. Until then, no human-verified accuracy or F1 is available.
