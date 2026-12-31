import os
import unittest
import numpy as np
import pandas as pd
import deepchem as dc
from rdkit import Chem
from deepchem.feat import MolGraphConvFeaturizer
from deepchem.feat import PagtnMolGraphFeaturizer


class TestMolGraphConvFeaturizer(unittest.TestCase):

    def test_default_featurizer(self):
        smiles = ["C1=CC=CN=C1", "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"]
        featurizer = MolGraphConvFeaturizer()
        graph_feat = featurizer.featurize(smiles)
        assert len(graph_feat) == 2

        # assert "C1=CC=CN=C1"
        assert graph_feat[0].num_nodes == 6
        assert graph_feat[0].num_node_features == 30
        assert graph_feat[0].num_edges == 12

        # assert "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"
        assert graph_feat[1].num_nodes == 22
        assert graph_feat[1].num_node_features == 30
        assert graph_feat[1].num_edges == 44

    def test_featurizer_with_use_edge(self):
        smiles = ["C1=CC=CN=C1", "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"]
        featurizer = MolGraphConvFeaturizer(use_edges=True)
        graph_feat = featurizer.featurize(smiles)
        assert len(graph_feat) == 2

        # assert "C1=CC=CN=C1"
        assert graph_feat[0].num_nodes == 6
        assert graph_feat[0].num_node_features == 30
        assert graph_feat[0].num_edges == 12
        assert graph_feat[0].num_edge_features == 11

        # assert "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"
        assert graph_feat[1].num_nodes == 22
        assert graph_feat[1].num_node_features == 30
        assert graph_feat[1].num_edges == 44
        assert graph_feat[1].num_edge_features == 11

    def test_featurizer_with_use_chirality(self):
        smiles = ["C1=CC=CN=C1", "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"]
        featurizer = MolGraphConvFeaturizer(use_chirality=True)
        graph_feat = featurizer.featurize(smiles)
        assert len(graph_feat) == 2

        # assert "C1=CC=CN=C1"
        assert graph_feat[0].num_nodes == 6
        assert graph_feat[0].num_node_features == 32
        assert graph_feat[0].num_edges == 12

        # assert "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"
        assert graph_feat[1].num_nodes == 22
        assert graph_feat[1].num_node_features == 32
        assert graph_feat[1].num_edges == 44

    def test_chirality_features_distinguish_enantiomers(self):
        smiles = ["C[C@H](O)Cl", "C[C@@H](O)Cl"]
        molecules = [Chem.MolFromSmiles(s) for s in smiles]
        chiral_centers = [
            Chem.FindMolChiralCenters(mol, includeUnassigned=True)
            for mol in molecules
        ]
        self.assertEqual([len(centers) for centers in chiral_centers], [1, 1])
        self.assertEqual({centers[0][1] for centers in chiral_centers}, {"R", "S"})
        center_indices = [centers[0][0] for centers in chiral_centers]
        self.assertEqual(center_indices[0], center_indices[1])

        graph_features = MolGraphConvFeaturizer().featurize(molecules)
        chiral_graph_features = MolGraphConvFeaturizer(
            use_chirality=True).featurize(molecules)

        for graph, chiral_graph in zip(graph_features, chiral_graph_features):
            self.assertEqual(graph.num_node_features, 30)
            self.assertEqual(chiral_graph.num_node_features, 32)
            np.testing.assert_array_equal(graph.node_features,
                                          chiral_graph.node_features[:, :30])

        np.testing.assert_array_equal(graph_features[0].node_features,
                                      graph_features[1].node_features)
        self.assertFalse(
            np.array_equal(chiral_graph_features[0].node_features,
                           chiral_graph_features[1].node_features))
        first_chirality = chiral_graph_features[0].node_features[
            center_indices[0], -2:]
        second_chirality = chiral_graph_features[1].node_features[
            center_indices[1], -2:]
        self.assertEqual({tuple(first_chirality), tuple(second_chirality)},
                         {(1.0, 0.0), (0.0, 1.0)})

    def test_featurizer_with_use_partial_charge(self):
        smiles = ["C1=CC=CN=C1", "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"]
        featurizer = MolGraphConvFeaturizer(use_partial_charge=True)
        graph_feat = featurizer.featurize(smiles)
        assert len(graph_feat) == 2

        # assert "C1=CC=CN=C1"
        assert graph_feat[0].num_nodes == 6
        assert graph_feat[0].num_node_features == 31
        assert graph_feat[0].num_edges == 12

        # assert "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"
        assert graph_feat[1].num_nodes == 22
        assert graph_feat[1].num_node_features == 31
        assert graph_feat[1].num_edges == 44

    def test_featurizer_with_pos_kwargs(self):
        # Test featurizer with atom 3-D coordinates as kwargs
        smiles = ["C1=CC=CN=C1", "CC"]
        pos_x = [np.random.randn(6), np.random.randn(2)]
        pos_y, pos_z = pos_x, pos_x
        featurizer = MolGraphConvFeaturizer()
        graph_feat = featurizer.featurize(smiles,
                                          pos_x=pos_x,
                                          pos_y=pos_y,
                                          pos_z=pos_z)

        assert len(graph_feat) == 2
        assert graph_feat[0].num_nodes == 6
        assert graph_feat[0].node_pos_features.shape == (6, 3)
        assert graph_feat[1].num_nodes == 2
        assert graph_feat[1].node_pos_features.shape == (2, 3)

    def test_featurizer_freesolv(self):
        """
        Test freesolv sample dataset on MolGraphConvFeaturizer.
        It contains 5 molecule smiles, out of which 3 can be featurized and 2 cannot be featurized.
        """

        # load sample dataset
        dir = os.path.dirname(os.path.abspath(__file__))
        input_file = os.path.join(dir, 'data/freesolv_imperfect_sample.csv')
        loader = dc.data.CSVLoader(tasks=["y"],
                                   feature_field="smiles",
                                   featurizer=MolGraphConvFeaturizer())
        dataset = loader.create_dataset(input_file)
        assert len(pd.read_csv(input_file)) == 5
        assert len(dataset) == 3
        assert isinstance(dataset.X[0], dc.feat.GraphData)


class TestPagtnMolGraphConvFeaturizer(unittest.TestCase):

    def test_default_featurizer(self):
        smiles = ["C1=CC=CN=C1", "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"]
        featurizer = PagtnMolGraphFeaturizer(max_length=5)
        graph_feat = featurizer.featurize(smiles)
        assert len(graph_feat) == 2

        # assert "C1=CC=CN=C1"
        assert graph_feat[0].num_nodes == 6
        assert graph_feat[0].num_node_features == 94
        assert graph_feat[0].num_edges == 36
        assert graph_feat[0].num_edge_features == 42

        # assert "O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C"
        assert graph_feat[1].num_nodes == 22
        assert graph_feat[1].num_node_features == 94
        assert graph_feat[1].num_edges == 484
        assert graph_feat[0].num_edge_features == 42
