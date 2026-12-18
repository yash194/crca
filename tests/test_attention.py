import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Phase 5 tests require PyTorch") from error

from crca.relation import MaskedSelfAttention, RelationModel, active_pairs, relational_loss


class AttentionTests(unittest.TestCase):
    def test_masks_for_zero_one_two_and_five_living_slots(self):
        attention = MaskedSelfAttention()
        active = torch.tensor([[False] * 5, [False, True, False, False, False],
                               [True, False, False, True, False], [True] * 5])
        contributions = torch.randn(4, 5, 32)
        contributions[~active] = torch.nan
        context, weights = attention(contributions, active)
        eligible = active_pairs(active)
        self.assertEqual(weights.shape, (4, 5, 5))
        self.assertTrue(torch.isfinite(context).all() and torch.isfinite(weights).all())
        torch.testing.assert_close(weights.sum(-1), eligible.any(-1).float())
        self.assertTrue((weights[~eligible] == 0).all())
        self.assertTrue((context[~active] == 0).all())
        torch.testing.assert_close(context[1, 1], contributions[1, 1])
        self.assertEqual(weights[2, 0, 3].item(), 1)
        self.assertEqual(weights[2, 3, 0].item(), 1)
        # Independent direct computation of the residual attention equation.
        expected = contributions[3] + weights[3] @ attention.value(contributions[3])
        torch.testing.assert_close(context[3], expected)

    def test_permutation_equivariance_and_signed_symmetric_head(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = RelationModel()
            contributions = torch.randn(2, 5, 32)
        active = torch.tensor([[True, False, True, True, True], [True] * 5])
        context, weights, predicted = model(contributions, active)
        order = torch.tensor([3, 2, 1, 4, 0])
        reordered = model(contributions[:, order], active[:, order])
        torch.testing.assert_close(reordered[0], context[:, order])
        torch.testing.assert_close(reordered[1], weights[:, order][:, :, order])
        torch.testing.assert_close(reordered[2], predicted[:, order][:, :, order])
        torch.testing.assert_close(predicted, predicted.transpose(-2, -1))
        self.assertGreater((weights - weights.transpose(-2, -1)).abs().max().item(), 1e-3)
        with torch.no_grad():
            model.pair_head[-1].weight.zero_()
            for sign in (-2.0, 3.0):
                model.pair_head[-1].bias.fill_(sign)
                predictions = model(contributions, active)[2]
                mask = active_pairs(active)
                torch.testing.assert_close(predictions[mask], torch.full_like(predictions[mask], sign))
                self.assertTrue((predictions[~mask] == 0).all())

    def test_pair_loss_unordered_averaging_and_detachment(self):
        active = torch.tensor([[True, True, True], [True, False, False], [True, False, True]])
        labels = torch.full((3, 3, 3), torch.nan)
        masks = active_pairs(active).triu(1)
        labels[masks] = torch.tensor([1., 2., 3., 5.])
        labels.requires_grad_()
        predictions = torch.zeros_like(labels).requires_grad_()
        loss = relational_loss(predictions, labels, active)
        self.assertAlmostEqual(loss.item(), ((1 + 4 + 9) / 3 + 25) / 3, places=5)
        loss.backward()
        self.assertIsNone(labels.grad)
        self.assertTrue((predictions.grad[~masks] == 0).all())
        self.assertEqual(relational_loss(predictions, labels, torch.zeros_like(active)).item(), 0)

    def test_all_relation_modules_receive_gradients_and_fit_signed_targets(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            model = RelationModel(latent_width=4, query_width=4)
            features = torch.randn(8, 4, 4)
        active = torch.ones(8, 4, dtype=torch.bool)
        targets = (features[..., :, None, 0] * features[..., None, :, 0]
                   + features[..., :, None, 1] + features[..., None, :, 1])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = relational_loss(model(features, active)[2], targets, active).item()
        for iteration in range(200):
            optimizer.zero_grad(set_to_none=True)
            loss = relational_loss(model(features, active)[2], targets, active)
            loss.backward()
            if iteration == 0:
                for module in (model.attention.query, model.attention.key, model.attention.value, model.pair_head):
                    self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)
            optimizer.step()
        self.assertLess(loss.item(), initial * 0.05)
