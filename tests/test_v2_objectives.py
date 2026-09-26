import math

import torch

from dehallucination_sdpo.losses import sdpo_loss
from dehallucination_sdpo.losses_v2 import (
    MASS_LOG_TOLERANCE,
    exact_slate_mass_loss,
    pessimistic_positive_rank,
    policy_listwise_loss,
    projected_dual_update,
)


def test_v2_lpr20_matches_closed_form_and_k1_dpo_form():
    scores = torch.linspace(-3.0, 1.0, 20, dtype=torch.float64).unsqueeze(0)
    tau = 0.7
    actual = policy_listwise_loss(scores, tau)
    expected = torch.logsumexp((scores - scores[:, :1]).float() / tau, dim=1)
    assert torch.allclose(actual, expected, atol=1e-6)
    pair = torch.tensor([[-1.2, -0.3]])
    assert torch.allclose(
        policy_listwise_loss(pair, tau),
        torch.nn.functional.softplus((pair[:, 1] - pair[:, 0]) / tau),
        atol=1e-7,
    )


def test_v2_lpr20_equal_scores_loss_and_gradient_are_exact():
    scores = torch.zeros(1, 20, requires_grad=True)
    loss = policy_listwise_loss(scores, temperature=2.0).sum()
    loss.backward()
    assert math.isclose(loss.item(), math.log(20), rel_tol=0.0, abs_tol=1e-6)
    assert torch.allclose(scores.grad[:, 0], torch.tensor([-0.475]), atol=1e-7)
    assert torch.allclose(scores.grad[:, 1:], torch.full((1, 19), 0.025), atol=1e-7)
    assert math.isclose(scores.grad.sum().item(), 0.0, abs_tol=1e-7)


def test_v2_lpr_is_shift_invariant_stable_and_hard_negative_aware():
    values = torch.tensor(
        [[0.0, -0.1, -1.0, -3.0] + [-8.0] * 16],
        dtype=torch.float64,
        requires_grad=True,
    )
    loss = policy_listwise_loss(values).sum()
    loss.backward()
    gradient = values.grad.detach().clone()
    shifted = (values.detach() + 10000.0).requires_grad_()
    shifted_loss = policy_listwise_loss(shifted).sum()
    shifted_loss.backward()
    assert torch.allclose(loss.detach(), shifted_loss.detach(), atol=1e-5)
    assert torch.allclose(gradient, shifted.grad, atol=1e-5)
    assert gradient[0, 0] < 0
    assert torch.all(gradient[0, 1:] > 0)
    assert gradient[0, 1] > gradient[0, 2] > gradient[0, 3]
    extreme = torch.tensor([[0.0] + [-10000.0] * 19])
    assert torch.isfinite(policy_listwise_loss(extreme)).all()
    assert policy_listwise_loss(extreme).item() < 1e-6
    reversed_extreme = torch.tensor([[-10000.0, 0.0] + [-10000.0] * 18])
    assert math.isclose(
        policy_listwise_loss(reversed_extreme).item(), 10000.0, abs_tol=1e-3
    )


def test_v2_lpr_upper_bounds_pessimistic_rank_indicators():
    batches = torch.tensor(
        [
            [0.0] * 20,
            [0.0, 1.0, 0.5] + [-1.0] * 17,
            [2.0] + [1.0] * 19,
        ]
    )
    losses = policy_listwise_loss(batches)
    ranks = pessimistic_positive_rank(batches).float()
    assert torch.all(torch.log(ranks) <= losses + 1e-6)
    for k in (1, 3, 5, 10):
        violation = (ranks > k).float()
        bound = losses / math.log(k + 1)
        assert torch.all(violation <= bound + 1e-6)
    assert ranks[0].item() == 20
    assert math.isclose(losses[0].item(), math.log(20), abs_tol=1e-6)


def test_v2_exact_mass_closed_form_gradient_risk_and_jensen_bound():
    probabilities = torch.tensor(
        [[0.8 / 20] * 20, [0.5 / 20] * 20], dtype=torch.float64
    )
    scores = probabilities.log().requires_grad_()
    mass_loss, log_mass = exact_slate_mass_loss(scores)
    risk = -torch.expm1(log_mass)
    assert torch.allclose(log_mass, torch.tensor([math.log(0.8), math.log(0.5)]), atol=1e-6)
    assert torch.allclose(risk, torch.tensor([0.2, 0.5]), atol=1e-6)
    assert math.isclose(risk.mean().item(), 0.35, abs_tol=1e-6)
    mean_loss = mass_loss.mean()
    jensen = -torch.expm1(-mean_loss)
    assert math.isclose(mean_loss.item(), 0.4581453659370775, abs_tol=1e-6)
    assert math.isclose(jensen.item(), 0.3675444679663241, abs_tol=1e-6)
    mean_loss.backward()
    assert torch.allclose(
        scores.grad, torch.full((2, 20), -0.025, dtype=scores.grad.dtype), atol=1e-6
    )


def test_v2_rank_mass_identity_and_absolute_anchor():
    scores = torch.tensor(
        [[-3.0, -4.0, -5.0] + [-10.0] * 17], requires_grad=True
    )
    rank = policy_listwise_loss(scores)
    mass, _ = exact_slate_mass_loss(scores)
    assert torch.allclose(rank + mass, -scores[:, 0], atol=1e-6)
    total = (rank + mass).sum()
    total.backward()
    assert torch.allclose(scores.grad[:, 0], torch.tensor([-1.0]), atol=1e-6)
    assert torch.allclose(scores.grad[:, 1:], torch.zeros(1, 19), atol=1e-6)
    shifted = scores.detach() - 5.0
    shifted_rank = policy_listwise_loss(shifted)
    shifted_mass, _ = exact_slate_mass_loss(shifted)
    assert torch.allclose(rank.detach(), shifted_rank, atol=1e-6)
    assert torch.allclose(shifted_mass, mass.detach() + 5.0, atol=1e-6)


def test_v2_masked_19_item_slate_excludes_padding_from_every_objective():
    scores = torch.tensor(
        [[-3.0, -4.0, -5.0] + [-10.0] * 16 + [1000.0]],
        requires_grad=True,
    )
    mask = torch.tensor([[True] * 19 + [False]])
    rank = policy_listwise_loss(scores, mask=mask)
    mass, log_mass = exact_slate_mass_loss(scores, mask=mask)
    positive_rank = pessimistic_positive_rank(scores, mask=mask)
    expected_scores = scores[:, :19]
    assert torch.allclose(rank, policy_listwise_loss(expected_scores), atol=1e-7)
    expected_mass, expected_log_mass = exact_slate_mass_loss(expected_scores)
    assert torch.allclose(mass, expected_mass, atol=1e-7)
    assert torch.allclose(log_mass, expected_log_mass, atol=1e-7)
    assert torch.equal(positive_rank, pessimistic_positive_rank(expected_scores))
    assert torch.allclose(rank + mass, -scores[:, 0], atol=1e-6)
    (rank + mass).sum().backward()
    assert scores.grad[0, 19].item() == 0.0


def test_v2_mass_roundoff_clamp_preserves_gradient_and_rejects_real_overflow():
    # Twenty equal sequence scores whose logsumexp is tiny-positive but within
    # tolerance.  The reported mass is one, yet the straight-through gradient
    # remains the exact -softmax gradient.
    score_value = -math.log(20) + MASS_LOG_TOLERANCE / 2
    scores = torch.full((1, 20), score_value, requires_grad=True)
    mass, log_mass = exact_slate_mass_loss(scores)
    assert log_mass.item() == 0.0
    mass.sum().backward()
    assert torch.allclose(scores.grad, torch.full((1, 20), -0.05), atol=1e-6)
    broken = torch.full((1, 20), -math.log(20) + 1e-3)
    try:
        exact_slate_mass_loss(broken)
    except ValueError as error:
        assert "exceeded zero" in str(error)
    else:
        raise AssertionError("Material probability-mass overflow was accepted")


def test_v2_dual_update_direction_projection_and_validation():
    assert math.isclose(projected_dual_update(0.0, 0.2, 0.1, 0.5, 10.0), 0.05)
    assert projected_dual_update(0.01, 0.0, 0.1, 0.5, 10.0) == 0.0
    assert projected_dual_update(9.9, 1.0, 0.0, 1.0, 10.0) == 10.0
    for invalid in (0.0, -1.0, float("nan"), float("inf")):
        try:
            policy_listwise_loss(torch.zeros(1, 20), invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid rank temperature was accepted: {invalid}")


def test_v2_k3_preference_is_isolated_from_rank_only_negatives():
    policy = torch.tensor(
        [[-5.0, -5.2, -5.4, -5.6] + [-6.0] * 16], requires_grad=True
    )
    reference = torch.tensor([[-5.1, -5.0, -5.0, -5.0]])
    chosen_ratio = policy[:, 0] - reference[:, 0]
    first_three_ratios = policy[:, 1:4] - reference[:, 1:4]
    preference = sdpo_loss(chosen_ratio, first_three_ratios, beta=0.1).mean()
    baseline_preference = preference.detach().clone()
    baseline_rank = policy_listwise_loss(policy).detach().clone()
    baseline_mass = exact_slate_mass_loss(policy)[0].detach().clone()
    changed = policy.detach().clone()
    changed[:, 19] = -4.9
    changed_chosen_ratio = changed[:, 0] - reference[:, 0]
    changed_first_three = changed[:, 1:4] - reference[:, 1:4]
    assert torch.equal(
        sdpo_loss(changed_chosen_ratio, changed_first_three, beta=0.1).mean(),
        baseline_preference,
    )
    assert not torch.equal(policy_listwise_loss(changed), baseline_rank)
    assert not torch.equal(exact_slate_mass_loss(changed)[0], baseline_mass)
    preference.backward()
    assert torch.all(policy.grad[:, :4] != 0)
    assert torch.equal(policy.grad[:, 4:], torch.zeros_like(policy.grad[:, 4:]))
