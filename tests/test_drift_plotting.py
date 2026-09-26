"""Scientific contract tests; fixtures are not experimental evidence."""
import unittest
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from paper_figures.drift import complement, checkpoints, _trajectory_identity, metric, _requested
from paper_figures.evidence import EvidenceError


class DriftPlottingTests(unittest.TestCase):
    def test_validity_complement_inverts_ci(self):
        x = complement({'mean': .75, 'ci95_low': .7, 'ci95_high': .8})
        self.assertAlmostEqual(x['mean'], .25)
        self.assertAlmostEqual(x['ci95_low'], .2)
        self.assertAlmostEqual(x['ci95_high'], .3)

    def test_wrong_fraction_is_not_plotted(self):
        with self.assertRaises(EvidenceError):
            metric({'metrics': {'m': {'mean': 75}}}, 'm')

    def test_no_trajectory_is_not_synthesized(self):
        with self.assertRaises(EvidenceError):
            checkpoints(SimpleNamespace(trajectory=None))

    def test_reference_change_is_rejected(self):
        meta = [{'ranking': {}, 'greedy': {}}, {'ranking': {'reference_adapter_provenance':
                {'content_sha256': 'different'}, 'reward_diagnostic_protocol': {'beta': .1}}, 'greedy': {}}]
        with self.assertRaises(EvidenceError):
            _trajectory_identity(meta, 'original-sft')

    def test_beta_change_is_rejected(self):
        meta = [{'ranking': {}, 'greedy': {}}] + [{'ranking': {
            'reference_adapter_provenance': {'content_sha256': 'sft'},
            'reward_diagnostic_protocol': {'beta': b}}, 'greedy': {}} for b in [.1, .3]]
        with self.assertRaises(EvidenceError):
            _trajectory_identity(meta, 'sft')

    def test_header_seed_and_cluster_protocol_checked(self):
        m = {'dataset': 'movielens', 'split': 'validation', 'training_seed': 7, 'evaluation_seed': 7,
             'bootstrap': {'method': 'nonparametric cluster bootstrap', 'cluster_key': 'user_id'}}
        args = SimpleNamespace(dataset='movielens', split='validation', seed=7)
        _requested(m, args)
        with self.assertRaises(EvidenceError):
            _requested({**m, 'evaluation_seed': 9}, args)
        with self.assertRaises(EvidenceError):
            _requested({**m, 'bootstrap': {'method': 'example bootstrap'}}, args)


class TrajectoryAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.meta = {}

    def fixture(self, name='a', beta=.1, n=3, initial_family='sft'):
        points = []
        for i in range(n):
            p = self.root / name / f'step_{i*100:08d}'
            (p/'validation_candidate_ranking').mkdir(parents=True)
            (p/'validation_greedy').mkdir()
            (p/'inference_status.json').write_text(json.dumps({'completed': True}))
            for f in ['validation_candidate_ranking/metrics.json', 'validation_candidate_ranking/candidate_scores.jsonl',
                      'validation_greedy/metrics.json']:
                (p/f).write_text('synthetic assembly fixture, not experimental evidence')
            identity = 'sft' if i == 0 else f'{name}-{i}'
            common = dict(dataset='movielens', split='validation', training_seed=7, evaluation_seed=7,
                          n_examples=4, policy_adapter_sha256=identity, catalog_scope='observed_union',
                          training_family=initial_family if i == 0 else 'preference',
                          training_neg_num=1, sft_initialization_adapter_sha256='sft',
                          bootstrap={'method': 'nonparametric cluster bootstrap', 'cluster_key': 'user_id'})
            ranking = {**common, 'result_family': 'candidate_ranking',
                       'reference_adapter_provenance': {'content_sha256': 'sft'},
                       'reward_diagnostic_protocol': {'beta': beta}}
            greedy = {**common, 'result_family': 'free_generation', 'decoding_parameters': {}}
            self.meta[str(p)] = (ranking, greedy)
            points.append(dict(step=i*100, eval_dir=str(p), status='completed', adapter_sha256=identity))
        path = self.root/name/'checkpoint_trajectory.json'
        path.write_text(json.dumps(dict(schema_version=1, subset=False, settings=dict(seed=7, split='validation', beta=beta), points=points)))
        return path

    def run_fixture(self, paths, **overrides):
        args = SimpleNamespace(trajectory=paths, dataset='movielens', split='validation', seed=7,
                               labels=None, bootstrap_samples=100, allow_partial=False)
        for k,v in overrides.items():
            setattr(args,k,v)
        stat = {'mean': .4, 'ci95_low': .2, 'ci95_high': .6}
        def ranking(p, **kwargs):
            return dict(accuracy=stat, margin=stat, slate_mass=stat), self.meta[str(Path(p).parent)][0]
        def greedy(p, mode):
            return stat, self.meta[str(Path(p).parent)][1]
        with patch('paper_figures.drift._summary', side_effect=ranking), patch('paper_figures.drift._generation', side_effect=greedy):
            return checkpoints(args)

    def test_real_point_index_and_reference_identity(self):
        result = self.run_fixture([self.fixture()])
        self.assertEqual([p['step'] for p in result['curves'][0]['points']], [0,100,200])
        self.assertEqual(result['curves'][0]['points'][0]['margin']['source'], 'reference identity')

    def test_two_endpoints_are_not_a_training_curve(self):
        with self.assertRaises(EvidenceError):
            self.run_fixture([self.fixture(n=2)])

    def test_arbitrary_reference_is_not_sft(self):
        with self.assertRaises(EvidenceError):
            self.run_fixture([self.fixture(initial_family='preference')])

    def test_cross_curve_reward_scale(self):
        with self.assertRaises(EvidenceError):
            self.run_fixture([self.fixture('a', beta=.1), self.fixture('b', beta=.3)])

    def test_requested_dataset_must_match(self):
        with self.assertRaises(EvidenceError):
            self.run_fixture([self.fixture()], dataset='yelp')


if __name__ == '__main__':
    unittest.main()
