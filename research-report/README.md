# CTC and Transformer decoding for Welsh ASR

This repository contains the draft paper, experiment scripts and selected
aggregate Welsh results for a comparison of CTC and Transformer speech
recognition. The English LibriSpeech experiments are ongoing.

The paper source is in [paper/main.tex](paper/main.tex). See
[paper/README.md](paper/README.md) for PDF build instructions.

The Welsh training entry points are `train_welsh_conformer.py` for CTC and
`train_welsh_end_to_end.py` for attention and joint training.
`train_librispeech_comparison.py` runs the three English experiments.
Parameters are visible near the top of each file. Runs use W&B online and
expect credentials via the environment or a local, ignored `.env` file.

## Data and checkpoints

Datasets, checkpoints, tokenizers, language models, prediction files and W&B
logs are deliberately excluded. The code expects the original workspace
layout under `data/LibriSpeech`, `cv_data` and `experiments`. Existing
evaluation scripts need the corresponding trained checkpoint and tokenizer.
Bangor KenLM evaluation additionally needs its separately obtained model and
decoder packages. Consult each script for its paths and parameters.

The pinned upstream Conformer implementation is included under
`external/stt-from-scratch` with its license. It is based on revision
`74abd882d57060b1a0cb338096c778787aa2ad6f` and includes local changes for
ROCm, DataLoader workers and checkpoint continuation.

Install dependencies into a virtual environment using `requirements.txt`.
Choose matching PyTorch and torchaudio builds for the target CPU or GPU.
The local experiments used AMD ROCm. Verify dataset licenses and the paper's
preliminary metrics before publication.
