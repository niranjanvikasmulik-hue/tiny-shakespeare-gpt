import tempfile
import unittest
from pathlib import Path

import torch

from tinygpt.data import TextData, Vocabulary
from tinygpt.evaluate import evaluate_split
from tinygpt.model import ModelConfig, build_model
from tinygpt.runtime import load_checkpoint, save_checkpoint
from tinygpt.sampling import generate


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_vocabulary_and_next_character_batches(self):
        text = "abc\n" * 100
        data = TextData(text, 4)
        self.assertEqual(data.vocab.decode(data.vocab.encode(text)), text)
        with self.assertRaises(ValueError):
            data.vocab.encode("z")
        x, y = data.batch("train", 3, torch.Generator().manual_seed(1), "cpu")
        self.assertEqual(x.shape, (3, 4))
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
        with self.assertRaises(ValueError):
            TextData("short", 4)

    def test_all_stages_are_causal_and_return_loss(self):
        a = torch.tensor([[0, 1, 2, 3, 4]])
        b = torch.tensor([[0, 1, 2, 5, 6]])
        for kind in ("bigram", "single", "multi", "gpt"):
            with self.subTest(kind=kind):
                config = ModelConfig(kind, 8, 8, 16, 4, 2, 0.0)
                model = build_model(config).eval()
                logits, loss = model(a, a)
                other, _ = model(b)
                self.assertEqual(logits.shape, (1, 5, 8))
                self.assertTrue(torch.allclose(logits[:, :3], other[:, :3], atol=1e-6))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()

    def test_sampling_and_checkpoint_round_trip(self):
        config = ModelConfig("gpt", 4, 8, 16, 4, 1, 0.1)
        model = build_model(config)
        vocab = Vocabulary(list("abcd"))
        prompt = torch.tensor([[0, 1]])
        first = generate(model, prompt, 8, 12, temperature=0.8, top_k=2, seed=9)
        second = generate(model, prompt, 8, 12, temperature=0.8, top_k=2, seed=9)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.shape, (1, 14))
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            generate(model, prompt, 8, 1, top_k=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, config, vocab, 3, 1.25)
            restored, restored_config, restored_vocab, metadata = load_checkpoint(path, "cpu")
            self.assertEqual(restored_config, config)
            self.assertEqual(restored_vocab.chars, vocab.chars)
            self.assertEqual(metadata["step"], 3)
            model.eval()
            self.assertTrue(torch.allclose(model(prompt)[0], restored(prompt)[0]))

    def test_full_evaluation_includes_tail(self):
        model = build_model(ModelConfig("bigram", 5, 4, 8, 2, 1, 0.0)).eval()
        tokens = torch.arange(20) % 5
        loss, count = evaluate_split(model, tokens, 4, 2, "cpu")
        _, reference = model(tokens[:-1][None, :], tokens[1:][None, :])
        self.assertEqual(count, 19)
        self.assertAlmostEqual(loss, reference.item(), places=6)


if __name__ == "__main__":
    unittest.main()
