# Reproducing the ASR experiments

The [paper](paper/main.pdf) reports Welsh Common Voice results. The
[aggregate metrics](results/) and [figure sources](paper/) are versioned.
English experiments are available for follow-up comparisons.

Run the commands below from the repository root with Python 3.12. Install a
matching PyTorch and torchaudio pair for the machine in a virtual environment,
then install the experiment dependencies with
`python -m pip install -r requirements-experiments.txt`. KenLM and pyctcdecode
are needed for language model evaluation. Set `WANDB_API_KEY` in the environment
or a local `.env` for online tracking. Training commands are intended for an
allocated GPU worker unless marked CPU. Check the Python parameter dictionaries
before launching. The original YAML baseline uses its own requirements and
training scripts.

Run a small CPU forward and backward test without data or credentials with
`python -m unittest discover -s tests -p test_paper_experiments.py`.

## Welsh Common Voice 27

Extract scripted Welsh under `cv_data/` with the split TSVs and clips together.
The CTC recipe checks for ROCm. Both training scripts use a character
tokenizer fitted to the training transcripts and write under
`experiments/welsh-conformer-char/`.

```sh
python -m scripts.train_welsh_conformer
python -m scripts.train_welsh_end_to_end
```

The first command trains CTC. The second trains attention and joint models.
See [CTC settings](src/training/welsh_ctc.py), [training and losses](src/training/conformer.py)
and [Transformer settings](src/models/character_decoder.py). The shared
Conformer recipe is vendored in [external/stt-from-scratch](external/stt-from-scratch/)
at upstream revision `74abd882d57060b1a0cb338096c778787aa2ad6f` with local
changes for ROCm, worker processes, checkpoint continuation and scheduler
device selection.

For beam evaluation, supply the Bangor model files `lm.bin`, `unigrams.txt`
and `attrs.json` under `experiments/bangor/`. Run in this order so the final
plot can read the prior results.

```sh
python -m scripts.evaluate_bangor
python -m scripts.evaluate_joint
python -m scripts.evaluate_missing_beams
```

The joint result in the paper uses two-pass rescoring. The additional
`python -m scripts.evaluate_joint_beam` runs joint beam search without KenLM.

## LibriSpeech

```sh
python -m scripts.prepare_librispeech
python -m scripts.train_librispeech_comparison
```

The downloader extracts train-clean-100, dev-clean, dev-other, test-clean
and test-other under `data/LibriSpeech/` and skips completed splits.
[LibriSpeech processing](src/data/librispeech.py) pairs transcripts with FLAC
files, lowercases text and fits an English character tokenizer on train-clean-100.
No Welsh data or checkpoint is required. The training script runs CTC,
attention and joint training sequentially for 40 epochs each. It resumes
from matching latest checkpoints under `experiments/librispeech-char-100/`.
Use a separate output directory for independent runs.

The earlier subword CTC reproduction is available via
`python -m scripts.reproduce_conformer` after the same preparation step.
It stops after epoch 10 of a 40-epoch schedule.

## Earlier English Common Voice experiments

Extract English under `cv_data_en/`. Run `python -m scripts.train_english`
for the three CPU baselines or `python -m scripts.train_ctc_rocm` for the
AMD CTC run. Use `python -m scripts.evaluate_english_ctc` to evaluate that
ROCm checkpoint on CPU. These use the earlier
[shared encoder](src/training/common_voice.py).

Datasets, credentials, tokenizers, checkpoints, model binaries, predictions
and W&B logs stay local. Check dataset licenses before redistribution.
