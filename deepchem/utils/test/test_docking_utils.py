"""
Test Autodock Vina Utility Functions.
"""
import os
import tempfile
import numpy as np
import unittest
from deepchem.utils import docking_utils
from deepchem.utils import rdkit_utils

SAMPLE_PDB_WITH_HET_AND_WATER = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00  0.00           C
HETATM    6  ZN   ZN A   2       5.000   5.000   5.000  1.00  0.00          ZN
HETATM    7  O   HOH A   3       8.000   8.000   8.000  1.00  0.00           O
END
"""


class TestVinaUtils(unittest.TestCase):

    def setUp(self):
        # TODO test more formats for ligand
        self.current_dir = os.path.dirname(os.path.realpath(__file__))
        self.docked_ligands = os.path.join(self.current_dir, 'assets',
                                           '1jld_ligand_docked.pdbqt')

    def test_load_docked_ligand(self):
        docked_ligands, scores = docking_utils.load_docked_ligands(
            self.docked_ligands)
        assert len(docked_ligands) == 9
        assert len(scores) == 9

        for ligand, score in zip(docked_ligands, scores):
            xyz = rdkit_utils.get_xyz_from_mol(ligand)
            assert score < 0  # This is a binding free energy
            assert np.count_nonzero(xyz) > 0

    def test_write_gnina_conf(self):
        docking_utils.write_gnina_conf(
            'protein.pdb',
            'ligand.sdf',
            'conf.txt',
        )
        assert os.path.exists('conf.txt')
        os.remove('conf.txt')

    def test_read_gnina_log(self):
        log_file = os.path.join(self.current_dir, 'assets', 'gnina_log.txt')
        scores = docking_utils.read_gnina_log(log_file)
        assert np.array_equal(
            scores, np.array([[-4.37, 0.6392, 4.336], [-3.56, 0.6202, 4.162]]))

    def test_prepare_inputs(self):
        pdbid = '3cyx'
        ligand_smiles = 'CC(C)(C)NC(O)C1CC2CCCCC2C[NH+]1CC(O)C(CC1CCCCC1)NC(O)C(CC(N)O)NC(O)C1CCC2CCCCC2N1'

        protein, ligand = docking_utils.prepare_inputs(pdbid,
                                                       ligand_smiles,
                                                       pdb_name=pdbid)

        assert np.isclose(protein.GetNumAtoms(), 1510, atol=3)
        assert np.isclose(ligand.GetNumAtoms(), 124, atol=3)

        protein, ligand = docking_utils.prepare_inputs(
            pdbid + '.pdb', 'ligand_' + pdbid + '.pdb')

        assert np.isclose(protein.GetNumAtoms(), 1510, atol=3)
        assert np.isclose(ligand.GetNumAtoms(), 124, atol=3)

        os.remove(pdbid + '.pdb')
        os.remove('ligand_' + pdbid + '.pdb')

    def test_prepare_inputs_invalid_pdb_id(self):
        with self.assertRaises(ValueError):
            docking_utils.prepare_inputs('../../etc/passwd', 'CCC')
        with self.assertRaises(ValueError):
            docking_utils.prepare_inputs('invalid_id', 'CCC')

    def test_prepare_inputs_no_cwd_tmp_pdb(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb_path = os.path.join(tmpdir, 'sample.pdb')
            with open(pdb_path, 'w') as f:
                f.write(SAMPLE_PDB_WITH_HET_AND_WATER)
            cwd_tmp = os.path.join(tmpdir, 'tmp.pdb')
            with open(cwd_tmp, 'w') as f:
                f.write('sentinel')

            prev_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                docking_utils.prepare_inputs(
                    pdb_path,
                    'CCC',
                    replace_nonstandard_residues=False,
                    add_hydrogens=False,
                    optimize_ligand=False,
                )
            finally:
                os.chdir(prev_cwd)

            with open(cwd_tmp, 'r') as f:
                assert f.read() == 'sentinel'

    def test_prepare_inputs_remove_water_keeps_heterogens(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb_path = os.path.join(tmpdir, 'sample.pdb')
            with open(pdb_path, 'w') as f:
                f.write(SAMPLE_PDB_WITH_HET_AND_WATER)

            p_water_kept, _ = docking_utils.prepare_inputs(
                pdb_path,
                'CCC',
                replace_nonstandard_residues=False,
                remove_heterogens=False,
                remove_water=False,
                add_hydrogens=False,
                optimize_ligand=False,
            )
            p_water_removed, _ = docking_utils.prepare_inputs(
                pdb_path,
                'CCC',
                replace_nonstandard_residues=False,
                remove_heterogens=False,
                remove_water=True,
                add_hydrogens=False,
                optimize_ligand=False,
            )
            # ALA (5) + ZN (1) + HOH (1) = 7 vs ALA (5) + ZN (1) = 6
            assert p_water_kept.GetNumAtoms() == 7
            assert p_water_removed.GetNumAtoms() == 6

    def test_prepare_inputs_pdb_name_with_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb_path = os.path.join(tmpdir, 'sample.pdb')
            with open(pdb_path, 'w') as f:
                f.write(SAMPLE_PDB_WITH_HET_AND_WATER)

            out_prefix = os.path.join(tmpdir, 'out_complex')
            docking_utils.prepare_inputs(
                pdb_path,
                'CCC',
                replace_nonstandard_residues=False,
                add_hydrogens=False,
                optimize_ligand=False,
                pdb_name=out_prefix,
            )
            assert os.path.exists(os.path.join(tmpdir, 'out_complex.pdb'))
            assert os.path.exists(os.path.join(tmpdir,
                                               'ligand_out_complex.pdb'))
