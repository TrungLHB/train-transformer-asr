"""CPU checks for the paper recipe. No datasets, W&B login or GPU required."""
import unittest
from unittest.mock import patch

import torch

from src.training import conformer


class PaperExperiments(unittest.TestCase):
    def test_training_objectives(self):
        mel = conformer.recipe.torchaudio.transforms.MelSpectrogram(
            16000, n_fft=400, hop_length=160, n_mels=80
        )
        batch = conformer.recipe.collate([(torch.randn(8000), torch.tensor([1, 2]))])
        with patch.dict(conformer.PARAMS, layers=1):
            for weight in (1., 0., 0.5):
                with self.subTest(ctc_weight=weight):
                    model = conformer.new_model("cpu", blank=5, weight=weight)
                    loss, stats = conformer.training_loss(model, mel, batch, weight, None)
                    self.assertTrue(torch.isfinite(loss))
                    self.assertEqual("train/ctc_loss" in stats, weight > 0)
                    self.assertEqual("train/attention_loss" in stats, weight < 1)
                    loss.backward()
                    self.assertIsNotNone(next(model.encoder.parameters()).grad)
