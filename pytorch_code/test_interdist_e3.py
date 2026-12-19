"""CPU checks independent of CLIP downloads and VQ checkpoint availability."""
import unittest

import torch

from models.mask_transformer.e3 import InteractionHead, interaction_mask
from models.mask_transformer.t2m_trans import MaskTransformer


class InterDistE3Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        self.lengths = torch.tensor([6, 3, 4])
        self.valid = torch.arange(6) < self.lengths[:, None]
        self.codes = [torch.randint(64, (3, 30)) for _ in range(3)]
        self.kwargs = dict(embed_dim=64, device='cpu', num_tokens=64, cond_mode='uncond',
                           latent_dim=192, ff_size=96, num_layers=1, num_heads=4)

    def test_contact_orientation_and_spatial_projection(self):
        head = InteractionHead(64)
        distances = torch.full((3, 24, 22, 22), 2.)
        distances[0, 7, 21, 7] = .05  # A right arm to B left leg
        (a, b), target = head.supervision(distances.flatten(2), self.valid)
        self.assertEqual(target.sum(), 1)
        self.assertEqual(target[0, 1, 2*5+3], 1)
        self.assertEqual(a[0, :, 1].argmax(), 4)
        self.assertEqual(b[0, :, 1].argmax(), 1)
        logits = torch.randn_like(target)
        before = head.loss(logits, target, self.valid)
        target[~self.valid] = 1
        torch.testing.assert_close(before, head.loss(logits, target, self.valid))

    def test_budget_padding_and_bias(self):
        valid = self.valid[:, None, :].expand(-1, 5, -1)
        initial = valid & (torch.arange(6) < 2)
        mask = interaction_mask(initial, valid, torch.rand(valid.shape))
        self.assertFalse((mask & ~valid).any())
        self.assertTrue(torch.equal(initial.sum((1, 2)), mask.sum((1, 2))))
        high = torch.zeros(512, 5, 6, dtype=torch.bool)
        high[:, 2, 4] = True
        masked = interaction_mask(high, torch.ones_like(high), high.float())
        self.assertGreater(masked[:, 2, 4].float().mean(), .35)

    def test_three_stream_backward_and_generation(self):
        main = MaskTransformer(**self.kwargs)
        e3 = MaskTransformer(**self.kwargs, e3=True)
        missing, extra = e3.load_state_dict(main.state_dict(), strict=False)
        self.assertEqual(extra, [])
        self.assertEqual(set(missing), {'contact_head.projection.weight', 'contact_head.projection.bias'})
        loss, _, logits = e3(*self.codes, None, self.lengths, distances=torch.rand(3, 24, 484))
        self.assertEqual([z.shape for z in logits], [(3, 5, 6, 64)] * 3)
        loss.backward()
        for p in (e3.contact_head.projection.weight, e3.token_emb.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm(), 0)
        # With identical shared parameters, the auxiliary head cannot affect sampling.
        torch.manual_seed(71)
        reference = main.generate(None, self.lengths, 3, 1.)
        torch.manual_seed(71)
        actual = e3.generate(None, self.lengths, 3, 1.)
        for a, b in zip(reference, actual):
            self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
