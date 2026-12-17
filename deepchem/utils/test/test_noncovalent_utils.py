import os
import unittest
import numpy as np
from deepchem.utils.rdkit_utils import load_molecule
from deepchem.utils.rdkit_utils import compute_ring_center
from deepchem.utils.rdkit_utils import compute_ring_normal
from deepchem.utils.noncovalent_utils import is_pi_parallel
from deepchem.utils.noncovalent_utils import is_pi_t
from deepchem.utils.noncovalent_utils import compute_pi_stack
from deepchem.utils.noncovalent_utils import is_cation_pi
from deepchem.utils.noncovalent_utils import compute_cation_pi
from deepchem.utils.noncovalent_utils import compute_binding_pocket_cation_pi
from deepchem.utils.noncovalent_utils import is_hydrogen_bond
from deepchem.utils.noncovalent_utils import compute_hbonds_in_range


class TestPiInteractions(unittest.TestCase):

    def setUp(self):
        current_dir = os.path.dirname(os.path.realpath(__file__))

        # simple flat ring
        from rdkit.Chem import MolFromSmiles
        from rdkit.Chem.rdDepictor import Compute2DCoords
        self.cycle4 = MolFromSmiles('C1CCC1')
        # self.cycle4.Compute2DCoords()
        Compute2DCoords(self.cycle4)

        # load and sanitize two real molecules
        _, self.prot = load_molecule(os.path.join(
            current_dir, '../../feat/tests/data/3ws9_protein_fixer_rdkit.pdb'),
                                     add_hydrogens=False,
                                     calc_charges=False,
                                     sanitize=True)

        _, self.lig = load_molecule(os.path.join(
            current_dir, '../../feat//tests/data/3ws9_ligand.sdf'),
                                    add_hydrogens=False,
                                    calc_charges=False,
                                    sanitize=True)

    def test_compute_ring_center(self):
        self.assertTrue(
            np.allclose(compute_ring_center(self.cycle4, range(4)), 0))

    def test_compute_ring_normal(self):
        normal = compute_ring_normal(self.cycle4, range(4))
        self.assertTrue(
            np.allclose(np.abs(normal / np.linalg.norm(normal)), [0, 0, 1]))

    def test_is_pi_parallel(self):
        ring1_center = np.array([0.0, 0.0, 0.0])
        ring2_center_true = np.array([4.0, 0.0, 0.0])
        ring2_center_false = np.array([10.0, 0.0, 0.0])
        ring1_normal_true = np.array([1.0, 0.0, 0.0])
        ring1_normal_false = np.array([0.0, 1.0, 0.0])

        for ring2_normal in (np.array([2.0, 0, 0]), np.array([-3.0, 0, 0])):
            # parallel normals
            self.assertTrue(
                is_pi_parallel(ring1_center, ring1_normal_true,
                               ring2_center_true, ring2_normal))
            # perpendicular normals
            self.assertFalse(
                is_pi_parallel(ring1_center, ring1_normal_false,
                               ring2_center_true, ring2_normal))
            # too far away
            self.assertFalse(
                is_pi_parallel(ring1_center, ring1_normal_true,
                               ring2_center_false, ring2_normal))

    def test_is_pi_t(self):
        ring1_center = np.array([0.0, 0.0, 0.0])
        ring2_center_true = np.array([4.0, 0.0, 0.0])
        ring2_center_false = np.array([10.0, 0.0, 0.0])
        ring1_normal_true = np.array([0.0, 1.0, 0.0])
        ring1_normal_false = np.array([1.0, 0.0, 0.0])

        for ring2_normal in (np.array([2.0, 0, 0]), np.array([-3.0, 0, 0])):
            # perpendicular normals
            self.assertTrue(
                is_pi_t(ring1_center, ring1_normal_true, ring2_center_true,
                        ring2_normal))
            # parallel normals
            self.assertFalse(
                is_pi_t(ring1_center, ring1_normal_false, ring2_center_true,
                        ring2_normal))
            # too far away
            self.assertFalse(
                is_pi_t(ring1_center, ring1_normal_true, ring2_center_false,
                        ring2_normal))

    def test_compute_pi_stack(self):
        # order of the molecules shouldn't matter
        dicts1 = compute_pi_stack(self.prot, self.lig)
        dicts2 = compute_pi_stack(self.lig, self.prot)
        for i, j in ((0, 2), (1, 3)):
            self.assertEqual(dicts1[i], dicts2[j])
            self.assertEqual(dicts1[j], dicts2[i])

        # with this criteria we should find both types of stacking
        for d in compute_pi_stack(self.lig,
                                  self.prot,
                                  dist_cutoff=7,
                                  angle_cutoff=40.):
            self.assertGreater(len(d), 0)

    def test_is_cation_pi(self):
        cation_position = np.array([[2.0, 0.0, 0.0]])
        ring_center_true = np.array([4.0, 0.0, 0.0])
        ring_center_false = np.array([10.0, 0.0, 0.0])
        ring_normal_true = np.array([1.0, 0.0, 0.0])
        ring_normal_false = np.array([0.0, 1.0, 0.0])

        # parallel normals
        self.assertTrue(
            is_cation_pi(cation_position, ring_center_true, ring_normal_true))
        # perpendicular normals
        self.assertFalse(
            is_cation_pi(cation_position, ring_center_true, ring_normal_false))
        # too far away
        self.assertFalse(
            is_cation_pi(cation_position, ring_center_false, ring_normal_true))

    # def test_compute_cation_pi(self):
    #   # TODO(rbharath): find better example, currently dicts are empty
    #   dicts1 = compute_cation_pi(self.prot, self.lig)
    #   dicts2 = compute_cation_pi(self.lig, self.prot)

    def test_compute_binding_pocket_cation_pi(self):
        # TODO find better example, currently dicts are empty
        prot_dict, lig_dict = compute_binding_pocket_cation_pi(
            self.prot, self.lig)

        exp_prot_dict, exp_lig_dict = compute_cation_pi(self.prot, self.lig)
        add_lig, add_prot = compute_cation_pi(self.lig, self.prot)
        for exp_dict, to_add in ((exp_prot_dict, add_prot), (exp_lig_dict,
                                                             add_lig)):
            for atom_idx, count in to_add.items():
                if atom_idx not in exp_dict:
                    exp_dict[atom_idx] = count
                else:
                    exp_dict[atom_idx] += count

        self.assertEqual(prot_dict, exp_prot_dict)
        self.assertEqual(lig_dict, exp_lig_dict)

    def test_compute_hydrogen_bonds(self):
        pass


def _make_frag(coords_list):
    """Build a (coords, mol) fragment with explicit coordinates.

    coords_list: list of (symbol, (x, y, z)) tuples.
    Returns (numpy array of coords, rdkit Mol).
    """
    from rdkit import Chem
    mol = Chem.RWMol()
    for symbol, _ in coords_list:
        mol.AddAtom(Chem.Atom(symbol))
    conf = Chem.Conformer(len(coords_list))
    coords = np.zeros((len(coords_list), 3))
    for i, (_, (x, y, z)) in enumerate(coords_list):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        coords[i] = [x, y, z]
    mol.AddConformer(conf, assignId=True)
    return (coords, mol)


class TestHydrogenBondBugs(unittest.TestCase):
    """Regression tests for three hydrogen-bond detection bugs."""

    def test_bug1_coordinate_indexing(self):
        """Bug 1: frag1_xyz[i] should be frag1_xyz[j].

        Single H at index 2 in frag1, distant heavy atom at index 1.
        Two-atom heavy-only frag2.
        Test fails when only Bug 1 is reverted, passes when Bug 2 or Bug 3 is reverted.
        """
        frag1 = _make_frag([
            ('N', (0.0, 0.0, 0.0)),   # index 0: contact atom (N)
            ('N', (10.0, 0.0, 0.0)),  # index 1: distant heavy atom
            ('H', (0.0, 0.0, 1.0)),   # index 2: single hydrogen
        ])
        # frag2: two-atom heavy-only (no hydrogens)
        frag2 = _make_frag([
            ('O', (0.0, 0.0, 3.0)),   # index 0: contact atom (O)
            ('O', (0.0, 0.0, 4.0)),   # index 1: distant heavy atom
        ])
        # Contact: frag1 atom 0 (N) with frag2 atom 0 (O)
        # With Bug 1 fix: uses j=2 -> correct H coord -> finds H bond -> True
        # With Bug 1 revert: uses i (from frag2 loop, last idx=1) ->
        #   frag1_xyz[1] = (10,0,0), dist=10 > 1.3 -> H not found -> False
        result = is_hydrogen_bond(frag1, frag2, (0, 0), hbond_angle_cutoff=40.0)
        self.assertTrue(result,
                        "Bug 1: coordinate indexing should find the valid "
                        "hydrogen bond using correct index j")

    def test_bug2_positional_argument(self):
        """Bug 2: hbond_angle_cutoff passed positionally maps to wrong param.

        In compute_hbonds_in_range, the call was:
            is_hydrogen_bond(frag1, frag2, contact, hbond_angle_cutoff)
        This passes hbond_angle_cutoff as the 4th positional arg, which maps
        to hbond_distance_cutoff (unused, default 4.0). The actual
        hbond_angle_cutoff parameter gets its default value of 40.0.
        With the fix (keyword arg), the caller's cutoff is used.

        Geometry: H at (-0.45, 0, 1.79) gives ~145.5 deg angle (30 deg from 180).
        - With cutoff=5.0: 145.5 is not within 5 deg of 180 -> False
        - With cutoff=40.0: 145.5 is within 40 deg of 180 -> True
        """
        # frag1: O at (0,0,0) with no H (so only frag2 H is checked)
        frag1 = _make_frag([
            ('O', (0.0, 0.0, 0.0)),
        ])
        # frag2: N at (0,0,3), H at (-0.45, 0, 1.79) -> 145.5 deg angle
        frag2 = _make_frag([
            ('N', (0.0, 0.0, 3.0)),
            ('H', (-0.45, 0.0, 1.79)),
        ])
        # Test with tight cutoff of 5.0 degrees
        result_tight = is_hydrogen_bond(frag1, frag2, (0, 0), hbond_angle_cutoff=5.0)
        # Test with default cutoff of 40.0 degrees
        result_default = is_hydrogen_bond(frag1, frag2, (0, 0), hbond_angle_cutoff=40.0)
        self.assertFalse(result_tight,
                         "Bug 2: tight angle cutoff (5 deg) should reject this bond "
                         "when correctly passed as keyword argument")
        self.assertTrue(result_default,
                        "Bug 2: default angle cutoff (40 deg) should accept this bond")
        # Also verify compute_hbonds_in_range uses the cutoff correctly
        import numpy as np
        dists = np.array([[3.0]])
        result = compute_hbonds_in_range(frag1, frag2, dists, (2.0, 4.0), 5.0)
        self.assertEqual(len(result), 0,
                         "Bug 2: compute_hbonds_in_range should use the tight cutoff")

    def test_bug3_early_return(self):
        """Bug 3: is_hydrogen_bond returns too early.

        When multiple hydrogens are associated with an atom, the buggy code
        returns after checking only the first hydrogen. If the first hydrogen
        does not form a valid angle but a later one does, the bond is missed.
        """
        # frag2: N at (0,0,3) with two hydrogens:
        #   H1 at (1,0,3) - gives ~71 deg deviation from 180 (invalid with 40 cutoff)
        #   H2 at (0,0,2) - gives 180 deg (valid)
        # frag1: O at (0,0,0) with one hydrogen at (0,0,1)
        frag1 = _make_frag([
            ('O', (0.0, 0.0, 0.0)),   # index 0: contact atom (O)
            ('H', (0.0, 0.0, 1.0)),    # index 1: hydrogen
            ('N', (10.0, 0.0, 0.0)),   # index 2: distant heavy atom
        ])
        frag2 = _make_frag([
            ('N', (0.0, 0.0, 3.0)),
            ('H', (1.0, 0.0, 3.0)),  # first H: invalid angle (~71 deg from 180)
            ('H', (0.0, 0.0, 2.0)),  # second H: valid angle (180 deg)
        ])
        # With fix: checks all hydrogens, finds H2 valid -> True
        # With bug: returns after H1 (invalid) -> False
        result = is_hydrogen_bond(frag1, frag2, (0, 0), hbond_angle_cutoff=40.0)
        self.assertTrue(result,
                        "Bug 3: should find valid bond with second hydrogen "
                        "when all hydrogens are checked")
