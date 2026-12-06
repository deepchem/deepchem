"""
Test topological fingerprints.
"""
import pickle
import unittest
from deepchem.feat import CircularFingerprint
import numpy as np

# Molecules covering aromatic and aliphatic structures, heteroatoms,
# stereochemistry and repeated fragments.
TEST_SMILES = [
    'C1=CC=CC=C1',
    'CCCCCC',
    'CCO',
    'C[C@H](N)C(=O)O',
    'O=C(O)c1ccccc1O',
    'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
    'c1ccc2[nH]ccc2c1',
    'ClC(Cl)(Cl)Cl',
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
]


def _legacy_morgan_api_available(*function_names):
    """Check whether the deprecated RDKit Morgan functions are still present."""
    try:
        from rdkit.Chem import rdMolDescriptors
    except ImportError:  # pragma: no cover - DeepChem requires RDKit
        return False
    return all(hasattr(rdMolDescriptors, name) for name in function_names)


# The deprecated functions used by the helpers below are kept only as an
# independent reference for the previous behaviour. RDKit may remove them at
# any time, so tests using them are skipped when they disappear while the
# golden-value tests keep covering the same behaviour.
_HAS_LEGACY_BINARY_FP = _legacy_morgan_api_available(
    'GetMorganFingerprintAsBitVect')
_HAS_LEGACY_COUNT_FP = _legacy_morgan_api_available(
    'GetHashedMorganFingerprint')
_HAS_LEGACY_SPARSE_FP = _legacy_morgan_api_available('GetMorganFingerprint')
_LEGACY_SKIP_REASON = ('requires deprecated RDKit Morgan functions that are no '
                       'longer available')

# Golden values for aspirin (`CC(=O)OC1=CC=CC=C1C(=O)O`) with radius 2 and
# 2048 bits, taken from RDKit's legacy Morgan implementation and confirmed
# unchanged in RDKit 2023.09.5 and RDKit 2026.09.3. Storing them as fixed data
# keeps these tests independent of both the deprecated API and the
# implementation under test.
ASPIRIN_BINARY_ON_BITS = [
    389, 456, 650, 695, 807, 909, 1017, 1035, 1047, 1057, 1088, 1199, 1380,
    1410, 1447, 1468, 1616, 1729, 1750, 1775, 1873, 1917, 1970, 1991
]
ASPIRIN_NONZERO_COUNTS = {
    389: 1,
    456: 1,
    650: 2,
    695: 1,
    807: 3,
    909: 1,
    1017: 1,
    1035: 1,
    1047: 1,
    1057: 1,
    1088: 2,
    1199: 2,
    1380: 2,
    1410: 1,
    1447: 1,
    1468: 1,
    1616: 1,
    1729: 1,
    1750: 2,
    1775: 1,
    1873: 4,
    1917: 2,
    1970: 1,
    1991: 1
}
ASPIRIN_SPARSE_FRAGMENTS = {
    # Acetate fragment.
    2664995851: {
        'smiles': 'CC(=O)O',
        'count': 1
    },
    3999906991: {
        'smiles': 'ccccc',
        'count': 2
    },
    132611095: {
        'smiles': 'cc(c)C(=O)O',
        'count': 1
    },
}


def _legacy_binary_fingerprint(mol,
                               radius=2,
                               size=2048,
                               chiral=False,
                               bonds=True,
                               features=False):
    """Compute a binary Morgan fingerprint using the legacy RDKit API."""
    from rdkit.Chem import rdMolDescriptors
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol,
                                                        radius,
                                                        nBits=size,
                                                        useChirality=chiral,
                                                        useBondTypes=bonds,
                                                        useFeatures=features)
    return np.asarray(fp, dtype=float)


def _legacy_count_fingerprint(mol,
                              radius=2,
                              size=2048,
                              chiral=False,
                              bonds=True,
                              features=False):
    """Compute a counts-based Morgan fingerprint using the legacy RDKit API."""
    from rdkit import DataStructs
    from rdkit.Chem import rdMolDescriptors
    fp = rdMolDescriptors.GetHashedMorganFingerprint(mol,
                                                     radius,
                                                     nBits=size,
                                                     useChirality=chiral,
                                                     useBondTypes=bonds,
                                                     useFeatures=features)
    fp_np = np.zeros((size,), dtype=float)
    DataStructs.ConvertToNumpyArray(fp, fp_np)
    return fp_np


def _legacy_sparse_fingerprint(mol,
                               radius=2,
                               chiral=False,
                               bonds=True,
                               features=False):
    """Compute a sparse Morgan fingerprint using the legacy RDKit API."""
    from rdkit.Chem import rdMolDescriptors
    info = {}
    fp = rdMolDescriptors.GetMorganFingerprint(mol,
                                               radius,
                                               useChirality=chiral,
                                               useBondTypes=bonds,
                                               useFeatures=features,
                                               bitInfo=info)
    return fp.GetNonzeroElements(), info


def _legacy_sparse_smiles_fingerprint(mol,
                                      radius=2,
                                      chiral=False,
                                      bonds=True,
                                      features=False):
    """Reconstruct sparse fragment SMILES with the legacy RDKit API."""
    from rdkit import Chem
    counts, info = _legacy_sparse_fingerprint(mol, radius, chiral, bonds,
                                              features)
    fragments = {}
    for fragment_id, count in counts.items():
        root, env_radius = info[fragment_id][0]
        env = Chem.FindAtomEnvironmentOfRadiusN(mol, env_radius, root)
        frag = Chem.PathToSubmol(mol, env)
        fragments[fragment_id] = {
            'smiles': Chem.MolToSmiles(frag),
            'count': count
        }
    return fragments


class TestCircularFingerprint(unittest.TestCase):
    """
    Tests for CircularFingerprint.
    """

    def setUp(self):
        """
        Set up tests.
        """
        from rdkit import Chem
        smiles = 'CC(=O)OC1=CC=CC=C1C(=O)O'
        self.mol = Chem.MolFromSmiles(smiles)
        self.molecules = [Chem.MolFromSmiles(smiles) for smiles in TEST_SMILES]

    def test_circular_fingerprints(self):
        """
        Test CircularFingerprint.
        """
        featurizer = CircularFingerprint()
        rval = featurizer([self.mol])
        assert rval.shape == (1, 2048)

        # number of indices, where feature count is more than 1, should be 0
        assert len(np.where(rval[0] > 1.0)[0]) == 0

    def test_count_based_circular_fingerprints(self):
        """
        Test CircularFingerprint with counts-based encoding
        """
        featurizer = CircularFingerprint(is_counts_based=True)
        rval = featurizer([self.mol])
        assert rval.shape == (1, 2048)

        # number of indices where feature count is more than 1
        assert len(np.where(rval[0] > 1.0)[0]) == 8

    def test_circular_fingerprints_with_1024(self):
        """
        Test CircularFingerprint with 1024 size.
        """
        featurizer = CircularFingerprint(size=1024)
        rval = featurizer([self.mol])
        assert rval.shape == (1, 1024)

    def test_sparse_circular_fingerprints(self):
        """
        Test CircularFingerprint with sparse encoding.
        """
        featurizer = CircularFingerprint(sparse=True)
        rval = featurizer([self.mol])
        assert rval.shape == (1,)
        assert isinstance(rval[0], dict)
        assert len(rval[0])

    def test_sparse_circular_fingerprints_with_smiles(self):
        """
        Test CircularFingerprint with sparse encoding and SMILES for each
        fragment.
        """
        featurizer = CircularFingerprint(sparse=True, smiles=True)
        rval = featurizer([self.mol])
        assert rval.shape == (1,)
        assert isinstance(rval[0], dict)
        assert len(rval[0])

        # check for separate count and SMILES entries for each fragment
        for fragment_id, value in rval[0].items():
            assert 'count' in value
            assert 'smiles' in value

    def test_binary_fingerprint_matches_golden_values(self):
        """Test default binary fingerprints against fixed known bit indices."""
        fp = CircularFingerprint()([self.mol])[0]
        assert fp.shape == (2048,)
        assert fp.dtype == np.float64
        assert list(np.nonzero(fp)[0]) == ASPIRIN_BINARY_ON_BITS
        # Binary fingerprints must only contain zeros and ones.
        assert set(np.unique(fp)) == {0.0, 1.0}

    def test_count_fingerprint_matches_golden_values(self):
        """Test counts-based fingerprints against fixed known count values."""
        fp = CircularFingerprint(is_counts_based=True)([self.mol])[0]
        assert fp.shape == (2048,)
        assert fp.dtype == np.float64
        nonzero = {
            int(index): int(count) for index, count in enumerate(fp) if count
        }
        assert nonzero == ASPIRIN_NONZERO_COUNTS

    def test_sparse_fingerprints_with_smiles_match_golden_values(self):
        """Test sparse fragment SMILES against fixed known fragment values."""
        fp = CircularFingerprint(sparse=True, smiles=True)([self.mol])[0]
        assert len(fp) == 25
        for fragment_id, expected in ASPIRIN_SPARSE_FRAGMENTS.items():
            assert fp[fragment_id] == expected

        # Every carbon of benzene is equivalent, so each fragment radius must
        # appear exactly six times. These counts follow from the symmetry of
        # the molecule rather than from any fingerprint implementation.
        from rdkit import Chem
        benzene = Chem.MolFromSmiles('c1ccccc1')
        benzene_fp = CircularFingerprint(sparse=True, smiles=True)([benzene])[0]
        assert sorted(
            value['count'] for value in benzene_fp.values()) == [6, 6, 6]
        assert sorted(value['smiles'] for value in benzene_fp.values()) == [
            '', 'ccc', 'ccccc'
        ]

    def test_chiral_fingerprints_differ_from_achiral(self):
        """Test that chirality changes the fingerprint of a chiral molecule."""
        chiral_mol = self.molecules[TEST_SMILES.index('C[C@H](N)C(=O)O')]
        achiral_fp = CircularFingerprint()([chiral_mol])[0]
        chiral_fp = CircularFingerprint(chiral=True)([chiral_mol])[0]
        assert achiral_fp.shape == chiral_fp.shape == (2048,)
        assert not np.array_equal(achiral_fp, chiral_fp)

    def test_atom_invariant_options_change_fingerprints(self):
        """Test feature-based and bond-less fingerprints differ from default."""
        default = CircularFingerprint()(self.molecules)
        features = CircularFingerprint(features=True)(self.molecules)
        no_bonds = CircularFingerprint(bonds=False)(self.molecules)
        assert features.shape == no_bonds.shape == default.shape
        assert features.dtype == no_bonds.dtype == default.dtype
        assert not np.array_equal(features, default)
        assert not np.array_equal(no_bonds, default)

    def test_counts_based_feature_fingerprints(self):
        """Test counts-based fingerprints with feature atom invariants."""
        featurizer = CircularFingerprint(is_counts_based=True, features=True)
        rval = featurizer(self.molecules)
        assert rval.shape == (len(self.molecules), 2048)
        assert rval.dtype == np.float64
        assert np.any(rval > 1.0)
        plain = CircularFingerprint(is_counts_based=True)(self.molecules)
        assert not np.array_equal(rval, plain)

    def test_counts_based_chiral_fingerprints(self):
        """Test counts-based fingerprints with chirality enabled."""
        chiral_mol = self.molecules[TEST_SMILES.index('C[C@H](N)C(=O)O')]
        featurizer = CircularFingerprint(is_counts_based=True, chiral=True)
        chiral_fp = featurizer([chiral_mol])[0]
        assert chiral_fp.shape == (2048,)
        assert chiral_fp.dtype == np.float64
        assert np.any(chiral_fp > 1.0)
        achiral_fp = CircularFingerprint(is_counts_based=True)([chiral_mol])[0]
        assert not np.array_equal(chiral_fp, achiral_fp)

    @unittest.skipUnless(_HAS_LEGACY_BINARY_FP, _LEGACY_SKIP_REASON)
    def test_default_fingerprints_match_legacy_api(self):
        """Test binary fingerprints match the legacy RDKit implementation."""
        featurizer = CircularFingerprint()
        rval = featurizer(self.molecules)
        assert rval.shape == (len(self.molecules), 2048)
        assert rval.dtype == np.float64
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(fp, _legacy_binary_fingerprint(mol))

    @unittest.skipUnless(_HAS_LEGACY_COUNT_FP, _LEGACY_SKIP_REASON)
    def test_count_fingerprints_match_legacy_api(self):
        """Test counts-based fingerprints match the legacy RDKit implementation."""
        featurizer = CircularFingerprint(is_counts_based=True)
        rval = featurizer(self.molecules)
        assert rval.shape == (len(self.molecules), 2048)
        assert rval.dtype == np.float64
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(fp, _legacy_count_fingerprint(mol))

        # Molecules with repeated fragments must produce counts above one.
        assert np.any(rval > 1.0)

    @unittest.skipUnless(_HAS_LEGACY_BINARY_FP, _LEGACY_SKIP_REASON)
    def test_chiral_fingerprints_match_legacy_api(self):
        """Test chiral fingerprints match the legacy RDKit implementation."""
        featurizer = CircularFingerprint(chiral=True)
        rval = featurizer(self.molecules)
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(
                fp, _legacy_binary_fingerprint(mol, chiral=True))

    @unittest.skipUnless(_HAS_LEGACY_COUNT_FP, _LEGACY_SKIP_REASON)
    def test_counts_based_feature_fingerprints_match_legacy_api(self):
        """Test counts-based feature fingerprints match the legacy API."""
        featurizer = CircularFingerprint(is_counts_based=True, features=True)
        rval = featurizer(self.molecules)
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(
                fp, _legacy_count_fingerprint(mol, features=True))

    @unittest.skipUnless(_HAS_LEGACY_COUNT_FP, _LEGACY_SKIP_REASON)
    def test_counts_based_chiral_fingerprints_match_legacy_api(self):
        """Test counts-based chiral fingerprints match the legacy API."""
        featurizer = CircularFingerprint(is_counts_based=True, chiral=True)
        rval = featurizer(self.molecules)
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(
                fp, _legacy_count_fingerprint(mol, chiral=True))

    @unittest.skipUnless(_HAS_LEGACY_BINARY_FP, _LEGACY_SKIP_REASON)
    def test_feature_fingerprints_match_legacy_api(self):
        """Test feature-based fingerprints match the legacy RDKit implementation."""
        featurizer = CircularFingerprint(features=True)
        rval = featurizer(self.molecules)
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(
                fp, _legacy_binary_fingerprint(mol, features=True))

    @unittest.skipUnless(_HAS_LEGACY_BINARY_FP, _LEGACY_SKIP_REASON)
    def test_bond_types_disabled_matches_legacy_api(self):
        """Test that disabling bond types matches the legacy implementation."""
        featurizer = CircularFingerprint(bonds=False)
        rval = featurizer(self.molecules)
        for mol, fp in zip(self.molecules, rval):
            np.testing.assert_array_equal(
                fp, _legacy_binary_fingerprint(mol, bonds=False))

    @unittest.skipUnless(_HAS_LEGACY_SPARSE_FP, _LEGACY_SKIP_REASON)
    def test_sparse_fingerprints_match_legacy_api(self):
        """Test sparse fingerprints match the legacy RDKit implementation."""
        featurizer = CircularFingerprint(sparse=True)
        rval = featurizer(self.molecules)
        assert rval.shape == (len(self.molecules),)
        for mol, fp in zip(self.molecules, rval):
            expected, _ = _legacy_sparse_fingerprint(mol)
            assert fp == expected
            assert all(isinstance(fragment_id, int) for fragment_id in fp)

    @unittest.skipUnless(_HAS_LEGACY_SPARSE_FP, _LEGACY_SKIP_REASON)
    def test_sparse_fingerprints_with_smiles_match_legacy_api(self):
        """Test sparse fragment SMILES match the legacy RDKit implementation."""
        featurizer = CircularFingerprint(sparse=True, smiles=True)
        rval = featurizer(self.molecules)
        for mol, fp in zip(self.molecules, rval):
            expected = _legacy_sparse_smiles_fingerprint(mol)
            assert fp == expected
            for value in fp.values():
                assert isinstance(value['smiles'], str)
                assert isinstance(value['count'], int)

    @unittest.skipUnless(_HAS_LEGACY_SPARSE_FP, _LEGACY_SKIP_REASON)
    def test_sparse_fingerprints_with_options_match_legacy_api(self):
        """Test sparse fingerprints with chirality and features match legacy."""
        option_sets = [{
            'chiral': True
        }, {
            'features': True
        }, {
            'chiral': True,
            'features': True
        }, {
            'bonds': False
        }]
        for options in option_sets:
            featurizer = CircularFingerprint(sparse=True, **options)
            rval = featurizer(self.molecules)
            for mol, fp in zip(self.molecules, rval):
                expected, _ = _legacy_sparse_fingerprint(mol, **options)
                assert fp == expected

            # Fragment SMILES must also match with these options enabled.
            featurizer = CircularFingerprint(sparse=True,
                                             smiles=True,
                                             **options)
            rval = featurizer(self.molecules)
            for mol, fp in zip(self.molecules, rval):
                expected = _legacy_sparse_smiles_fingerprint(mol, **options)
                assert fp == expected

    def test_sparse_fingerprints_ignore_counts_flag(self):
        """Test that `is_counts_based` does not change sparse fingerprints."""
        fp = CircularFingerprint(sparse=True)([self.mol])[0]
        counts_fp = CircularFingerprint(sparse=True,
                                        is_counts_based=True)([self.mol])[0]
        assert fp == counts_fp

    @unittest.skipUnless(_HAS_LEGACY_BINARY_FP, _LEGACY_SKIP_REASON)
    def test_multiple_radii_match_legacy_api(self):
        """Test fingerprints generated with several radii match legacy RDKit."""
        for radius in [1, 3]:
            featurizer = CircularFingerprint(radius=radius)
            rval = featurizer(self.molecules)
            for mol, fp in zip(self.molecules, rval):
                np.testing.assert_array_equal(
                    fp, _legacy_binary_fingerprint(mol, radius=radius))

    @unittest.skipUnless(_HAS_LEGACY_BINARY_FP, _LEGACY_SKIP_REASON)
    def test_multiple_sizes_match_legacy_api(self):
        """Test fingerprints generated with several sizes match legacy RDKit."""
        for size in [64, 512, 4096]:
            featurizer = CircularFingerprint(size=size)
            rval = featurizer(self.molecules)
            assert rval.shape == (len(self.molecules), size)
            for mol, fp in zip(self.molecules, rval):
                np.testing.assert_array_equal(
                    fp, _legacy_binary_fingerprint(mol, size=size))

    def test_counts_based_featurizers_are_not_equal(self):
        """Test that `is_counts_based` is part of equality and hashing."""
        binary = CircularFingerprint()
        counts = CircularFingerprint(is_counts_based=True)
        assert binary == CircularFingerprint()
        assert binary != counts
        assert counts != binary
        assert hash(counts) == hash(CircularFingerprint(is_counts_based=True))

    def test_featurizer_can_be_pickled(self):
        """Test that a featurizer survives a pickle round trip."""
        featurizer = CircularFingerprint(radius=3,
                                         size=512,
                                         chiral=True,
                                         features=True,
                                         sparse=True,
                                         smiles=True,
                                         is_counts_based=True)
        restored = pickle.loads(pickle.dumps(featurizer))
        assert restored == featurizer
        assert restored([self.mol])[0] == featurizer([self.mol])[0]
