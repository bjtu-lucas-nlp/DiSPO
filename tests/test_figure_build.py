"""Guard the meaning of the module-ablation labels, not just plotting syntax."""
import unittest
from paper_figures.build import _validate_factorial
from paper_figures.evidence import EvidenceError


def config(rank=False, mass=False, prefix=False):
    return dict(neg_num=3, rank_temperature=1., lambda_rank=.1 if rank else 0.,
                rank_loss='policy_listnet' if rank else 'none',
                slate_mass_mode='dual' if mass else 'none',
                slate_mass_scope='current_slate' if mass else 'none', slate_mass_budget=.01 if mass else 0.,
                lambda_support=.03 if prefix else 0., support_source='on_policy' if prefix else 'none',
                lambda_nll=0., lambda_floor=0., lambda_sequence_nll=0.)


class FigureBuildTests(unittest.TestCase):
    def test_partial_is_allowed_not_filled(self):
        c = {'dehall_v2_compute_matched': config(prefix=True)}
        x = _validate_factorial(c, .01, [])
        self.assertEqual(x['lambda_support'], .03)
        self.assertIsNone(x['lambda_rank'])

    def test_wrong_module_label(self):
        with self.assertRaises(EvidenceError):
            _validate_factorial({'dehall_v2_lpr_full_slate': config(prefix=True)}, .01, [])

    def test_wrong_budget(self):
        with self.assertRaises(EvidenceError):
            _validate_factorial({'sdpo_v2_dual_mass_full_slate': config(mass=True)}, .03, [])

    def test_extra_loss_not_called_same_ablation(self):
        c = config(prefix=True)
        c['lambda_sequence_nll'] = .1
        with self.assertRaises(EvidenceError):
            _validate_factorial({'dehall_v2_compute_matched': c}, .01, [])

    def test_different_rank_weights_not_pooled(self):
        a, b = config(rank=True), config(rank=True, prefix=True)
        b['lambda_rank'] = .03
        with self.assertRaises(EvidenceError):
            _validate_factorial({'sdpo_v2_lpr_full_slate': a, 'dehall_v2_lpr_full_slate': b}, .01, [])

    def test_different_support_catalog_not_pooled(self):
        a, b = config(prefix=True), config(rank=True, prefix=True)
        a['support_catalog_provenance'] = {'sha256': 'a'}
        b['support_catalog_provenance'] = {'sha256': 'b'}
        with self.assertRaises(EvidenceError):
            _validate_factorial({'dehall_v2_compute_matched': a, 'dehall_v2_lpr_full_slate': b}, .01, [])


if __name__ == '__main__':
    unittest.main()
