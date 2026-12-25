import deepchem as dc
import numpy as np
import os
import unittest


class TestAtomicConformation(unittest.TestCase):

    def test_featurize(self):
        current_dir = os.path.dirname(os.path.realpath(__file__))
        sdf_file = os.path.join(current_dir, 'data', 'water.sdf')
        pdb_file = os.path.join(current_dir, 'data', '3zso_ligand_hyd.pdb')
        smiles = 'CCC'
        featurizer = dc.feat.AtomicConformationFeaturizer()
        features = featurizer.featurize([sdf_file, pdb_file, smiles])
        assert len(features) == 3

        # Check the SDF file.

        assert features[0].num_atoms == 60
        assert features[0].atomic_number[0] == 8
        assert features[0].atomic_number[1] == 1
        assert np.all(features[0].formal_charge == 0)
        for i in range(60):
            assert (features[0].partial_charge[i] < 0) == (i % 3 == 0)

        # Check the PDB file.

        assert features[1].num_atoms == 47
        assert features[1].atomic_number[0] == 6
        assert features[1].atomic_number[35] == 7
        assert features[1].atomic_number[46] == 1
        for i in range(47):
            if i == 36:
                assert features[1].formal_charge[i] == 1
            else:
                assert features[1].formal_charge[i] == 0
            if features[1].atomic_number[i] in (
                    7, 8):  # N and O should be negative
                assert features[1].partial_charge[i] < 0
            elif features[1].atomic_number[i] == 1:  # H should be positive
                assert features[1].partial_charge[i] > 0

        # Check the SMILES string.

        assert features[2].num_atoms == 11
        assert sum(features[2].atomic_number == 6) == 3
        assert sum(features[2].atomic_number == 1) == 8
        assert np.all(features[2].formal_charge == 0)
        for i in range(11):
            assert (features[2].partial_charge[i]
                    < 0) == (features[2].atomic_number[i] == 6)

    def test_random_seed_validation(self):
        # Default and valid seeds.
        assert dc.feat.AtomicConformationFeaturizer().random_seed == -1
        assert dc.feat.AtomicConformationFeaturizer(
            random_seed=-1).random_seed == -1
        assert dc.feat.AtomicConformationFeaturizer(
            random_seed=0).random_seed == 0
        assert dc.feat.AtomicConformationFeaturizer(
            random_seed=42).random_seed == 42
        assert dc.feat.AtomicConformationFeaturizer(random_seed=2**31 -
                                                    1).random_seed == 2**31 - 1

        # Values below -1.
        for seed in (-2, -100):
            with self.assertRaises(ValueError):
                dc.feat.AtomicConformationFeaturizer(random_seed=seed)

        # Values above RDKit's maximum supported seed.
        with self.assertRaises(ValueError):
            dc.feat.AtomicConformationFeaturizer(random_seed=2**31)

        # Floats.
        for seed in (1.0, 1.5):
            with self.assertRaises(TypeError):
                dc.feat.AtomicConformationFeaturizer(random_seed=seed)

        # Strings.
        for seed in ('42', ''):
            with self.assertRaises(TypeError):
                dc.feat.AtomicConformationFeaturizer(random_seed=seed)

        # Booleans (bool is a subclass of int).
        for seed in (True, False):
            with self.assertRaises(TypeError):
                dc.feat.AtomicConformationFeaturizer(random_seed=seed)

    def test_file_inputs_unaffected(self):
        """Test that PDB and SDF files are unaffected by random_seed.

        This test loads a PDB file, an SDF file, and a SMILES string. There is
        no MOL2 fixture in the repository, so MOL2 input is not tested.
        """
        current_dir = os.path.dirname(os.path.realpath(__file__))
        sdf_file = os.path.join(current_dir, 'data', 'water.sdf')
        pdb_file = os.path.join(current_dir, 'data', '3zso_ligand_hyd.pdb')
        smiles = 'CCC'
        default_features = dc.feat.AtomicConformationFeaturizer().featurize(
            [sdf_file, pdb_file, smiles])
        seeded_features = dc.feat.AtomicConformationFeaturizer(
            random_seed=42).featurize([sdf_file, pdb_file, smiles])
        assert len(default_features) == len(seeded_features) == 3

        # File inputs keep their coordinates and properties for any seed.
        for i in range(2):
            assert np.allclose(default_features[i].positions,
                               seeded_features[i].positions)
            assert np.array_equal(default_features[i].atomic_number,
                                  seeded_features[i].atomic_number)
            assert np.allclose(default_features[i].properties,
                               seeded_features[i].properties)

        # The SMILES input still yields the expected atoms.
        assert seeded_features[2].num_atoms == 11
        assert sum(seeded_features[2].atomic_number == 6) == 3
        assert sum(seeded_features[2].atomic_number == 1) == 8

    def test_same_seed_reproducible(self):
        smiles = ['CCCCCCCC']
        features1 = dc.feat.AtomicConformationFeaturizer(
            random_seed=42).featurize(smiles)[0]
        features2 = dc.feat.AtomicConformationFeaturizer(
            random_seed=42).featurize(smiles)[0]
        assert np.allclose(features1.positions, features2.positions)

    def test_same_instance_reproducible(self):
        smiles = ['CCCCCCCC']
        featurizer = dc.feat.AtomicConformationFeaturizer(random_seed=42)
        features1 = featurizer.featurize(smiles)[0]
        features2 = featurizer.featurize(smiles)[0]
        assert np.allclose(features1.positions, features2.positions)

    def test_different_seeds_produce_different_conformations(self):
        # Octane is flexible and has many plausible conformations, so this
        # seed pair gives distinct coordinates for this molecule. Different
        # seeds are not guaranteed to differ for every molecule.
        smiles = ['CCCCCCCC']
        features1 = dc.feat.AtomicConformationFeaturizer(
            random_seed=42).featurize(smiles)[0]
        features2 = dc.feat.AtomicConformationFeaturizer(
            random_seed=123).featurize(smiles)[0]
        assert not np.allclose(features1.positions, features2.positions)
