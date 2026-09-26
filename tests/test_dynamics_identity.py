"""Metadata/byte fixtures only: no models and no scientific measurements."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from paper_figures import dynamics_identity as m
from paper_figures.evidence import EvidenceError


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.args = SimpleNamespace(dataset="movielens", seed=1958)

    def fixture(self, live=False):
        origin = self.root / "original_server"
        run, sft = origin / "DPO" / "seed1958_k1", origin / "SFT" / "final_model"
        artifact = origin / "legacy_noise1_movielens_prompt1958_neg1958"
        config = dict(seed=1958, objective_schema_version=1, neg_num=1, beta=.1,
                      support_source="none", batch_size=2, gradient_accumulation_steps=4,
                      num_train_epochs=3., model_name=str(origin / "mistral"),
                      sft_adapter=str(sft), artifact_dir=str(artifact))
        hashes = {name: "a" * 64 for name in ("train.jsonl", "validation.jsonl", "catalog.json", "manifest.json")}
        if live:
            write_json(run / "run_config.json", config)
            for name in hashes:
                write_json(artifact / name, {"dataset": "movielens", "fixture": True})
            hashes = {name: m.file_hash(artifact / name) for name in hashes}
        run_sha = m.file_hash(run / "run_config.json") if live else "b" * 64
        points, measured, groups = [], [], []
        for step in (0, 10, 20):
            adapter = sft if not step else run / f"checkpoint-{step}"
            adapter_sha, state_sha = str(step % 10 + 1) * 64, "e" * 64 if step else None
            if live:
                write_json(adapter / "adapter_config.json", {"peft_type": "LORA"})
                (adapter / "adapter_model.safetensors").write_bytes(f"unit-fixture-{step}".encode())
                adapter_sha = m.adapter_hash(adapter)
                if step:
                    write_json(adapter / "trainer_state.json", {"global_step": step})
                    state_sha = m.file_hash(adapter / "trainer_state.json")
            points.append(dict(step=step, adapter_path=str(adapter), adapter_sha256=adapter_sha,
                               trainer_state_sha256=state_sha, status="completed", eval_dir=str(origin / f"eval{step}")))
            measured.append(dict(step=step, policy_adapter_sha256=adapter_sha))
            common = dict(adapter_path=str(adapter), policy_adapter_sha256=adapter_sha,
                          split_sha256=hashes["validation.jsonl"], catalog_sha256=hashes["catalog.json"],
                          manifest_sha256=hashes["manifest.json"], training_family="preference" if step else "sft",
                          training_neg_num=1,
                          policy_training_run_provenance=dict(checkpoint_binding_verified=True,
                              path=str(run / "run_config.json"), sha256=run_sha if step else "f" * 64,
                              policy_manifest_sha256="c" * 64, training_config=deepcopy(config)))
            groups.append({"ranking": deepcopy(common), "greedy": deepcopy(common)})
        for group in groups:
            for meta in group.values():
                meta["sft_initialization_adapter_sha256"] = points[0]["adapter_sha256"]
        plan = dict(run_dir=str(run), sft_adapter=str(sft), run_config_sha256=run_sha, training_neg_num=1,
                    settings=dict(sft_adapter=str(sft), artifact_dir=str(artifact), beta=.1,
                                  artifact_file_sha256=hashes), points=points,
                    training_metadata={k: config[k] for k in ("batch_size", "gradient_accumulation_steps", "num_train_epochs")})
        return {"curves": [dict(training_k=1, manifest=plan, points=measured, metadata=groups)]}

    def logs(self):
        config = self.fixture()["curves"][0]["metadata"][1]["ranking"]["policy_training_run_provenance"]["training_config"]
        return [dict(training_k=k, run_config={**config, "neg_num": k}) for k in (1, 3)]

    def test_offline_archive_is_allowed_with_explicit_warning(self):
        warnings = m.validate_trajectory_identity(self.fixture(), self.args)
        self.assertTrue(any("offline" in warning and "weights" in warning for warning in warnings))

    def test_live_originals_use_existing_runner_validation(self):
        with patch.object(m, "validate_plan_inputs", wraps=m.validate_plan_inputs) as check:
            self.assertEqual(m.validate_trajectory_identity(self.fixture(live=True), self.args), [])
        check.assert_called_once()

    def test_live_state_mutation_is_not_downgraded_to_offline(self):
        data = self.fixture(live=True)
        point = data["curves"][0]["manifest"]["points"][1]
        write_json(Path(point["adapter_path"]) / "trainer_state.json", {"global_step": 99})
        with self.assertRaisesRegex(EvidenceError, "trainer_state hash"):
            m.validate_trajectory_identity(data, self.args)

    def test_final_or_other_run_checkpoint_cannot_be_relabelled(self):
        for name in ("final_adapter", "checkpoint-999", "../other/checkpoint-10"):
            with self.subTest(name=name):
                data = self.fixture()
                plan = data["curves"][0]["manifest"]
                plan["points"][1]["adapter_path"] = str(Path(plan["run_dir"]) / name)
                with self.assertRaisesRegex(EvidenceError, "checkpoint-N"):
                    m.validate_trajectory_identity(data, self.args)

    def test_wrong_run_config_provenance_is_rejected_offline(self):
        data = self.fixture()
        data["curves"][0]["metadata"][2]["ranking"]["policy_training_run_provenance"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(EvidenceError, "run_config hash"):
            m.validate_trajectory_identity(data, self.args)

    def test_each_checkpoint_must_be_legacy_and_same_k(self):
        for field, value in (("objective_schema_version", 2), ("neg_num", 3), ("lambda_support", .1)):
            with self.subTest(field=field):
                data = self.fixture()
                data["curves"][0]["metadata"][2]["ranking"]["policy_training_run_provenance"]["training_config"][field] = value
                with self.assertRaises(EvidenceError):
                    m.validate_trajectory_identity(data, self.args)

    def test_changed_configuration_or_manifest_is_rejected(self):
        for field, value in (("policy_manifest_sha256", "d" * 64), ("training_config", {"neg_num": 1})):
            with self.subTest(field=field):
                data = self.fixture()
                data["curves"][0]["metadata"][2]["greedy"]["policy_training_run_provenance"][field] = value
                with self.assertRaises(EvidenceError):
                    m.validate_trajectory_identity(data, self.args)

    def test_unverified_metrics_are_rejected(self):
        data = self.fixture()
        data["curves"][0]["metadata"][1]["ranking"]["policy_training_run_provenance"]["checkpoint_binding_verified"] = False
        with self.assertRaisesRegex(EvidenceError, "verified training provenance"):
            m.validate_trajectory_identity(data, self.args)

    def test_batch_metadata_cannot_override_archive(self):
        data = self.fixture()
        data["curves"][0]["manifest"]["training_metadata"]["batch_size"] = 7
        with self.assertRaisesRegex(EvidenceError, "batch_size"):
            m.validate_trajectory_identity(data, self.args)

    def test_readable_manifest_hash_is_checked_even_without_weights(self):
        data = self.fixture()
        point = data["curves"][0]["manifest"]["points"][1]
        write_json(Path(point["adapter_path"]) / "policy_manifest.json", {"changed": True})
        with self.assertRaisesRegex(EvidenceError, "policy_manifest hash"):
            m.validate_trajectory_identity(data, self.args)

    def test_repeated_measurement_is_not_two_saved_steps(self):
        data = self.fixture()
        curve = data["curves"][0]
        curve["points"][2] = deepcopy(curve["points"][1])
        curve["metadata"][2] = deepcopy(curve["metadata"][1])
        with self.assertRaisesRegex(EvidenceError, "unique"):
            m.validate_trajectory_identity(data, self.args)

    def test_logs_exact_legacy_dataset_fallback_warns(self):
        warnings = m.validate_log_identity(self.logs(), self.args)
        self.assertTrue(any("artifact manifest unavailable" in w for w in warnings))

    def test_logs_explicit_dataset_fallback(self):
        curves = self.logs()
        for curve in curves:
            curve["run_config"].update(dataset="movielens", artifact_dir=str(self.root / "unavailable_archive"))
        self.assertTrue(m.validate_log_identity(curves, self.args))

    def test_logs_dataset_name_is_exact_not_substring(self):
        for name in ("anything_movielens", "legacy_noise1_movielens_extra_prompt1958_neg1958",
                     "legacy_noise1_yelp_prompt1958_neg1958"):
            with self.subTest(name=name):
                curves = self.logs()
                for curve in curves:
                    curve["run_config"]["artifact_dir"] = str(self.root / name)
                with self.assertRaisesRegex(EvidenceError, "dataset"):
                    m.validate_log_identity(curves, self.args)

    def test_accessible_artifact_manifest_takes_priority(self):
        curves = self.logs()
        path = Path(curves[0]["run_config"]["artifact_dir"]) / "manifest.json"
        write_json(path, {"dataset": "yelp"})
        with self.assertRaisesRegex(EvidenceError, "artifact dataset"):
            m.validate_log_identity(curves, self.args)

    def test_logs_require_same_reward_scale_batch_and_input_paths(self):
        for key, value in (("beta", .5), ("batch_size", 9), ("gradient_accumulation_steps", 9),
                           ("model_name", "/different/base"), ("sft_adapter", "/different/sft"),
                           ("artifact_dir", "/different/legacy_noise1_movielens_prompt1958_neg1958")):
            with self.subTest(key=key):
                curves = self.logs()
                curves[1]["run_config"][key] = value
                with self.assertRaisesRegex(EvidenceError, key):
                    m.validate_log_identity(curves, self.args)

    def test_logs_detect_different_content_at_same_archived_path(self):
        curves = self.logs()
        for i, curve in enumerate(curves):
            curve["run_config"]["training_input_snapshot"] = {
                "base_model_provenance": {"identity_sha256": str(i) * 64},
                "artifact_content_sha256": {"train": "a" * 64},
                "input_adapters": {"sft_adapter": {"adapter_content_sha256": "b" * 64}}}
        with self.assertRaisesRegex(EvidenceError, "process-start base model"):
            m.validate_log_identity(curves, self.args)


if __name__ == "__main__":
    unittest.main()
