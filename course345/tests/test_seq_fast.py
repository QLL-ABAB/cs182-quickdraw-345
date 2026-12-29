"""CPU tests: python -m unittest discover -s tests -p test_seq_fast.py -v"""
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from study.seq_fast import build_seq, point_features


@unittest.skipIf(torch is None, 'sequence tests require PyTorch')
class PointModels(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[1, 0, 0], [5, 0, 1], [5, 4, 1], [0, 0, 0]],
                               [[3, 4, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]],
                              dtype=torch.float32)
        self.length = torch.tensor([3, 1])

    def test_features(self):
        f, keep = point_features(self.x, self.length)
        self.assertEqual(f.shape, (2, 4, 12))
        self.assertEqual(keep.sum(1).tolist(), [3, 1])
        self.assertTrue(f.isfinite().all())
        self.assertTrue(f[~keep].eq(0).all())
        self.assertEqual(f[0, 1, 2:6].tolist(), [2, 0, 0, 0])  # drawn segment
        self.assertEqual(f[0, 2, 2:6].tolist(), [0, 0, 0, 2])  # pen-up move
        self.assertEqual(f[0, :, 11].tolist(), [0.5, 0.5, 1, 0])
        shifted = self.x.clone()
        shifted[..., :2] = 2 * shifted[..., :2] + 17
        torch.testing.assert_close(point_features(shifted, self.length)[0], f)

    def test_no_future_and_no_padding_effect(self):
        for name in ('gru', 'transformer'):
            with self.subTest(model=name), torch.no_grad():
                model = build_seq(name).eval()
                logits = model(self.x, self.length)
                self.assertEqual(logits.shape, (2, 345))
                self.assertTrue(logits.isfinite().all())
                altered = self.x.clone()
                altered[0, 3:] = 255
                altered[1, 1:] = float('nan')
                torch.testing.assert_close(model(altered, self.length), logits)
                for i, n in enumerate(self.length.tolist()):
                    cropped = model(self.x[i:i + 1, :n], self.length[i:i + 1])
                    torch.testing.assert_close(cropped[0], logits[i], atol=2e-5, rtol=1e-4)

    def test_training(self):
        for name in ('gru', 'transformer'):
            with self.subTest(model=name):
                model = build_seq(name)
                logits = model(self.x, self.length)
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 344]))
                loss.backward()
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(p.grad.isfinite().all())

    def test_bad_model(self):
        with self.assertRaises(ValueError):
            build_seq('foo')


if __name__ == '__main__':
    unittest.main()
