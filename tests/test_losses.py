import math

import torch

from dehallucination_sdpo.losses import log_allowed_mass, sdpo_loss, support_loss


def test_sdpo_k1_equals_pairwise_dpo():
    chosen = torch.tensor([0.2, -0.4])
    rejected = torch.tensor([[0.1], [-0.2]])
    beta = 0.1
    actual = sdpo_loss(chosen, rejected, beta)
    expected = -torch.nn.functional.logsigmoid(
        beta * (chosen - rejected[:, 0])
    )
    assert torch.allclose(actual, expected, atol=1e-6)


def test_sdpo_matches_closed_form_and_is_stable():
    chosen = torch.tensor([0.2, -10000.0])
    rejected = torch.tensor([[0.1, -0.3, 0.4], [-10001.0, -9999.0, -10002.0]])
    beta = 0.1
    actual = sdpo_loss(chosen, rejected, beta)
    expected = torch.log1p(torch.exp(beta * (rejected - chosen[:, None])).sum(1))
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.isfinite(actual).all()


def test_support_loss_mass_and_gradient_direction():
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    loss = support_loss(logits, [[0, 2]]).sum()
    assert math.isclose(loss.item(), -math.log(0.5), rel_tol=1e-6)
    loss.backward()
    assert logits.grad[0, 0] < 0 and logits.grad[0, 2] < 0
    assert logits.grad[0, 1] > 0 and logits.grad[0, 3] > 0


def test_log_allowed_mass_is_zero_when_all_tokens_allowed():
    logits = torch.randn(2, 5)
    result = log_allowed_mass(logits, [range(5), range(5)])
    assert torch.allclose(result, torch.zeros_like(result), atol=1e-6)
