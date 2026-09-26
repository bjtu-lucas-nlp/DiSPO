from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from dehallucination_sdpo.models_v2 import (
    assert_training_dropout_zero,
    zero_training_dropout,
)


class ToyDropoutPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.4)
        self.dropout_2d = nn.Dropout2d(0.3)
        self.linear = nn.Linear(4, 4, bias=False)
        self.config = SimpleNamespace(attention_dropout=0.2, hidden_dropout=0.0)

    def forward(self, values):
        values = self.dropout(values)
        values = F.dropout(
            values, p=float(self.config.attention_dropout), training=self.training
        )
        return self.linear(values)


def test_v2_zero_dropout_override_is_auditable_and_deterministic():
    torch.manual_seed(7)
    model = ToyDropoutPolicy().train()
    values = torch.ones(8, 4)
    before_a = model(values)
    before_b = model(values)
    assert not torch.equal(before_a, before_b)
    record = zero_training_dropout(model)
    assert record["mode"] == "zero_all_torch_dropout"
    assert record["n_modules_changed"] == 2
    assert {item["module"] for item in record["modules_changed"]} == {
        "dropout",
        "dropout_2d",
    }
    assert record["config_fields_changed"][0]["field"] == "attention_dropout"
    assert_training_dropout_zero(model)
    after_a = model(values)
    after_b = model(values)
    assert torch.equal(after_a, after_b)
    after_a.sum().backward()
    assert model.linear.weight.grad is not None


def test_v2_dropout_assertion_fails_before_override():
    model = ToyDropoutPolicy().train()
    try:
        assert_training_dropout_zero(model)
    except ValueError as error:
        assert "dropout" in str(error).casefold()
    else:
        raise AssertionError("Non-zero training dropout was accepted")
