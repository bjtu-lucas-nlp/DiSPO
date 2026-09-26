from argparse import Namespace
import json
from pathlib import Path
import sys

from inference import (
    expand_tasks,
    generation_commands,
    main,
    ranking_command,
    validate_inputs,
)


def _option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_unified_inference_builds_all_protocols(tmp_path: Path):
    model = tmp_path / "model"
    adapter = tmp_path / "policy"
    reference = tmp_path / "sft"
    artifact = tmp_path / "artifact"
    output = tmp_path / "results"
    for directory in (model, adapter, reference, artifact):
        directory.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (reference / "adapter_config.json").write_text("{}", encoding="utf-8")
    manifest = {"policy_manifest_schema_version": 3}
    (adapter / "policy_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (reference / "policy_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    for name in (
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
        "catalog.json",
        "manifest.json",
    ):
        (artifact / name).write_text("{}\n", encoding="utf-8")

    args = Namespace(
        model_name=str(model),
        adapter_path=str(adapter),
        reference_adapter_path=str(reference),
        policy_run_config="",
        artifact_dir=str(artifact),
        output_dir=str(output),
        split="validation",
        tasks=["all"],
        ks=[1, 3, 5, 10],
        beta=0.1,
        cutoff_len=2048,
        max_prompt_length=1536,
        max_response_length=256,
        max_new_tokens=256,
        generation_return_batch_size=0,
        score_batch_size=4,
        score_batching="flat",
        diagnostic_micro_batch_size=1,
        temperature=1.0,
        top_p=0.9,
        top_k=None,
        bootstrap_samples=10000,
        seed=1958,
        max_samples=8,
        catalog="",
        catalog_scope="",
        adjudications="",
        load_in_4bit=True,
        dry_run=True,
    )
    tasks = expand_tasks(args.tasks)
    assert tasks == ["ranking", "greedy", "sample10", "beam10"]
    assert expand_tasks(["main"]) == ["ranking", "greedy", "sample10"]
    paths = validate_inputs(args, tasks)

    ranking, ranking_dir = ranking_command(args, paths)
    assert "scripts.evaluate_ranking" in ranking
    assert _option(ranking, "--max_samples") == "8"
    assert "--allow_smoke_subset" in ranking
    assert "--load_in_4bit" in ranking
    assert _option(ranking, "--score_batching") == "flat"
    assert _option(ranking, "--reference_adapter_path") == str(reference.resolve())
    assert ranking_dir.name == "validation_candidate_ranking"

    expected = {
        "greedy": ("free", "1", "1", "free_greedy"),
        "sample10": ("sample", "1", "10", "nucleus_sample10"),
        "beam10": ("free", "10", "10", "free_beam10"),
    }
    for task, values in expected.items():
        generate, evaluate, result_dir = generation_commands(task, args, paths)
        decode, beams, returns, protocol = values
        assert "scripts.generate" in generate
        assert _option(generate, "--decode_mode") == decode
        assert _option(generate, "--num_beams") == beams
        assert _option(generate, "--num_return_sequences") == returns
        assert "--allow_smoke_subset" in generate
        assert "--load_in_4bit" in generate
        assert "scripts.evaluate" in evaluate
        assert _option(evaluate, "--top_k") == returns
        assert _option(evaluate, "--expected_protocol") == protocol
        assert result_dir.name == f"validation_{task}"

    args.top_p = 1.0
    args.top_k = 0
    args.generation_return_batch_size = 10
    sample100_tasks = expand_tasks(["sample100"])
    sample100_paths = validate_inputs(args, sample100_tasks)
    generate, evaluate, result_dir = generation_commands(
        "sample100", args, sample100_paths
    )
    assert _option(generate, "--num_return_sequences") == "100"
    assert _option(generate, "--top_p") == "1.0"
    assert _option(generate, "--top_k") == "0"
    assert _option(generate, "--generation_return_batch_size") == "10"
    assert "--ancestral_sampling" in generate
    assert _option(evaluate, "--expected_protocol") == "ancestral_sample100"
    assert result_dir.name == "validation_sample100"

    failed_output = tmp_path / "failed_run"
    failed_output.mkdir()
    (failed_output / "inference_status.json").write_text(
        json.dumps({"completed": True, "status": "completed"}), encoding="utf-8"
    )
    previous_argv = sys.argv
    sys.argv = [
        "inference.py",
        "--model_name",
        str(tmp_path / "missing_model"),
        "--adapter_path",
        str(adapter),
        "--artifact_dir",
        str(artifact),
        "--output_dir",
        str(failed_output),
        "--tasks",
        "ranking",
    ]
    try:
        main()
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Invalid inference inputs unexpectedly succeeded")
    finally:
        sys.argv = previous_argv
    failed_status = json.loads(
        (failed_output / "inference_status.json").read_text(encoding="utf-8")
    )
    assert failed_status["completed"] is False
    assert failed_status["status"] == "failed"
    assert failed_status["invocation_id"]
