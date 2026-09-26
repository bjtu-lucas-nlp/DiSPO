import os
from pathlib import Path
import shlex
import subprocess


def _option(arguments, name):
    return arguments[arguments.index(name) + 1]


def test_v2_wrapper_emits_each_objective_flag_once_for_every_arm():
    project = Path(__file__).resolve().parent.parent
    script = project / "commands" / "20_train_v2.sh"
    expected = {
        "sdpo_v2_compute_matched": ("3", "0", "none", "0"),
        "sdpo_v2_lpr20": ("3", "0.1", "none", "0"),
        "sdpo_v2_lpr_full_slate": ("3", "0.1", "none", "0"),
        "sdpo_v2_dual_mass20": ("3", "0", "dual", "0"),
        "sdpo_v2_dual_mass_full_slate": ("3", "0", "dual", "0"),
        "sdpo_v2_lpr20_dual_mass20": ("3", "0.1", "dual", "0"),
        "sdpo_v2_lpr_full_slate_dual_mass_full_slate": (
            "3", "0.1", "dual", "0"
        ),
        "sdpo_v2_k19_compute_matched": ("19", "0", "none", "0"),
        "dehall_v2_compute_matched": ("3", "0", "none", "0.03"),
        "dehall_v2_lpr20": ("3", "0.1", "none", "0.03"),
        "dehall_v2_lpr_full_slate": ("3", "0.1", "none", "0.03"),
        "dehall_v2_dual_mass20": ("3", "0", "dual", "0.03"),
        "dehall_v2_dual_mass_full_slate": ("3", "0", "dual", "0.03"),
        "dehall_v2_lpr20_dual_mass20": ("3", "0.1", "dual", "0.03"),
        "dehall_v2_lpr_full_slate_dual_mass_full_slate": (
            "3", "0.1", "dual", "0.03"
        ),
        "sdpo_v2_sequence_nll": ("3", "0", "none", "0"),
    }
    environment = {
        **os.environ,
        "PYTHON_BIN": "/bin/echo",
        "MASS_BUDGET": "0.25",
        "MASS_CALIBRATION_JSON": "/tmp/calibration.json",
        "ALLOW_OBSERVED_UNION_DIAGNOSTIC": "1",
    }
    for arm, values in expected.items():
        completed = subprocess.run(
            ["bash", str(script), arm, "1958"],
            cwd=project,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        arguments = shlex.split(completed.stdout)
        flags = [value for value in arguments if value.startswith("--")]
        assert len(flags) == len(set(flags))
        preference_k, rank_weight, mass_mode, support_weight = values
        assert _option(arguments, "--preference_neg_num") == preference_k
        assert _option(arguments, "--lambda_rank") == rank_weight
        assert _option(arguments, "--slate_mass_mode") == mass_mode
        assert _option(arguments, "--slate_mass_budget_rule") == (
            "fixed_nats" if mass_mode == "dual" else "not_applicable"
        )
        assert _option(arguments, "--lambda_support") == support_weight
        assert _option(arguments, "--batch_size") == "1"
        assert _option(arguments, "--gradient_accumulation_steps") == "16"
        assert _option(arguments, "--preference_micro_batch_size") == "20"

    rejected = subprocess.run(
        ["bash", str(script), "sdpo_v2_k19_compute_matched", "1958"],
        cwd=project,
        env={**environment, "EXPERIMENT_DATASET": "amazon_movie"},
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 2
    assert "frozen negative_pool has K=3" in rejected.stderr


def test_ranking_wrapper_explicitly_forwards_batching_protocol():
    project = Path(__file__).resolve().parent.parent
    script = project / "commands" / "05_evaluate_ranking.sh"
    source = script.read_text(encoding="utf-8")
    assert '--score_batching "${SCORE_BATCHING:-flat}"' in source
    assert '--score_batch_size "${SCORE_BATCH_SIZE:-4}"' in source
