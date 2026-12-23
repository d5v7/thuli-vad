# Training data and teacher attribution

Thuli VAD was trained from randomly initialized weights using speech frames prepared from the datasets below. Audio was converted to 16 kHz mono where necessary, segmented into 512-sample frames, and labeled using the Silero teacher. Approximately one hour per language was used. The repository contains the resulting ONNX model and metadata; it does not contain the source audio, teacher weights or generated audio shards.

## LibriSpeech

- **Source:** Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books*, ICASSP 2015.
- **Dataset:** [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr), revision [`71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1), configuration `all`, split `train.clean.100`.
- **License stated on the dataset card:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). See the original dataset card and source notices for full attribution and applicable terms.
- **Changes:** selected a subset, converted audio to mono 16 kHz where necessary, framed it, and generated speech labels using Silero VAD.

## IndicVoices

- **Source:** Tahir Javed et al., *IndicVoices: Towards Building an Inclusive Multilingual Speech Dataset for Indian Languages*, Findings of ACL 2024, pp. 10740–10782. [Paper](https://aclanthology.org/2024.findings-acl.639/).
- **Dataset:** [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), revision `c96f9088f138cf89d419da7e8e643e1f05c00a87`, training splits for Hindi, Bengali, Telugu, Marathi, Tamil, Urdu, Gujarati, Kannada, Malayalam and Punjabi. The source dataset requires accepting its Hugging Face access conditions.
- **License stated on the dataset card:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). See the original dataset card and source notices for full attribution and applicable terms.
- **Changes:** selected subsets, converted audio to mono 16 kHz where necessary, framed it, and generated speech labels using Silero VAD. The source's speaker ID was used as a proxy for original recording ID; recording-level split independence is unverified.

## Teacher model

- **Source:** [Silero VAD](https://github.com/snakers4/silero-vad), version 6.2.3, by the Silero team.
- **License:** [MIT License, version 6.2.3](https://github.com/snakers4/silero-vad/blob/v6.2.3/LICENSE).
- **Use:** generated provisional training and diagnostic speech/non-speech labels. Thuli was trained from random initialization and did not load Silero's model weights as its own starting weights.

The stated source licenses apply to those sources, not automatically to every output or to other third-party material. The Apache 2.0 license in this model repository applies to the Thuli ONNX weights as selected by their owner; the project's original code is also released under Apache 2.0 as recorded in the repository root. No legal conclusion about all source rights or commercial use is implied by this attribution file.
