import unittest
from types import SimpleNamespace

import numpy as np
import torch

from unified.codec import MotionVQ
from unified.model import Unified
from unified.events import InteractionMetrics
from unified.data import reference, features, world_positions
from unified.masking import geometry, training_mask, contact_error


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        self.x = torch.randn(3, 2, 16, 262)
        self.lengths = torch.tensor([15, 11, 4])
        self.vq = MotionVQ(codes=32)
        loss, _ = self.vq.loss(self.x, self.lengths)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.vq.eval()
        self.model = Unified(32, {'yes': 3, 'no': 4}, dim=32, layers=1, contact=True)

    def test_single_encoding_and_groups(self):
        self.assertTrue(torch.equal(self.vq.order.sort().values, torch.arange(262)))
        ids, _ = self.vq.encode(self.x, self.lengths)
        a, _ = self.vq.encode(self.x[:, :1], self.lengths)
        self.assertTrue(torch.equal(a, ids[:, :1]))
        self.assertEqual(self.vq.decode(a).shape, self.x[:, :1].shape)

    def test_reference(self):
        self.model.eval()
        for texts in (None, ['yes']*3):
            y = self.model.sample(self.vq, self.lengths, texts, self.x[:, 0], steps=4, weight=.5)
            for i, t in enumerate(self.lengths):
                self.assertTrue(torch.equal(y[i, 0, :t], self.x[i, 0, :t]))
        null = torch.tensor([True])
        for a, b in zip(self.model.condition(['yes'], null), self.model.condition(['no'], null)):
            self.assertTrue(torch.equal(a, b))

    def test_masks(self):
        _, valid = self.vq.encode(self.x, self.lengths)
        scores, _ = geometry(self.x, self.lengths)
        reaction = torch.tensor([True, True, False])
        counts = []
        for mode in ['uniform', 'time', 'part']:
            torch.manual_seed(52)
            mask = training_mask(valid, scores, reaction, mode)
            self.assertFalse((mask & ~valid).any())
            self.assertFalse(mask[:2, 0].any())
            counts.append(mask.flatten(1).sum(1).tolist())
        self.assertEqual(counts[1:], counts[:1]*2)

    def test_training(self):
        for mode in ['uniform', 'time', 'part', 'shuffle']:
            loss, _ = self.model.loss(self.vq, self.x, self.lengths, ['yes']*3, mode,
                                      torch.ones(3), .8, 4.)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(self.model.motion.weight.grad).all())

    def test_geometry(self):
        x = torch.zeros_like(self.x)
        x[:, 1, :, :66] = 4
        x[:, 1, 5, 63:66] = .01  # B's right wrist comes close to A.
        scores, d = geometry(x, self.lengths)
        self.assertEqual(scores[0, 1, 1].argmax(), 2)
        self.assertFalse(scores[2, :, 1:].any())
        far = torch.ones_like(d)
        self.assertFalse(contact_error(far, -far).any())
        self.assertTrue((contact_error(far, far) > 0).all())

    def test_onset(self):
        d = torch.ones(3, 4, 5, 5)
        truth, pred = d.clone(), d.clone()
        truth[0, :2, 2, 2] = 0.
        pred[0, 1:3, 2, 2] = 0.
        metrics = InteractionMetrics()
        metrics.add(self.x, self.x, self.lengths, truth, pred, True)
        report = metrics.report()
        self.assertEqual(report['contact_event_f1'], 1.)
        self.assertAlmostEqual(report['onset_mae_ms'], 4000/30)
        self.assertEqual(report['relative_root_m'], 0.)

    def test_coordinate_roundtrip(self):
        p = np.random.default_rng(1).normal(size=(32, 22, 3)).astype('f')
        frame = reference(p)
        x = features((p, np.zeros((32, 126))), frame)
        raw = world_positions(x, frame)
        np.testing.assert_allclose(raw, p[:-1, :, [0, 2, 1]] * [1, -1, 1], atol=2e-6)

    def test_interdist_reference_encoding(self):
        from models.vq.vqvae import HumanVQVAE
        opts = SimpleNamespace(dataname='InterHuman', nb_joints=22, motion_dim=524,
                               dim_joint=16, nb_code=32, code_dim=8, down_t=2,
                               stride_t=2, width=32, depth=1, dilation_growth_rate=3,
                               vq_act='relu', vq_norm=None, n_heads=4, ff_size=64, mu=.99,
                               num_quantizers=1, shared_codebook=False, quantize_dropout_prob=0.)
        net = HumanVQVAE(opts).eval()
        net.vqvae.quantizer.layers[0].codebook.normal_()
        a = self.x[:1, 0]
        b = self.x[:1, 1]
        pair = net.encode(torch.cat([a, b], -1), torch.randn(1, 16, 484))
        self.assertTrue(torch.equal(pair[0], net.encode_single(a)))


if __name__ == '__main__':
    unittest.main()
