import os
import tempfile

import numpy as np
import pytest

from deepchem.data import NumpyDataset
from deepchem.feat import ConvMolFeaturizer
from deepchem.metrics import Metric, mean_absolute_error, roc_auc_score
from deepchem.trans import DAGTransformer

try:
    import torch
    from deepchem.models.torch_models import DAGModel
    has_torch = True
except ModuleNotFoundError:
    has_torch = False

SMILES = [
    "CCO", "CC(=O)O", "c1ccccc1", "CCN", "CCCC", "OCCO", "CC(C)O", "c1ccncc1",
    "CC(=O)N", "CCOC", "C1CCCCC1", "CCCl", "CC=O", "OC(=O)CC(=O)O", "c1ccoc1",
    "CCS", "CN(C)C", "C#N", "CC(C)(C)O", "c1ccc(O)cc1"
]


def get_dataset(mode='classification', n_tasks=1):
    """Small featurized dataset with random labels, transformed for DAGModel."""
    X = ConvMolFeaturizer().featurize(SMILES)
    n = len(SMILES)
    if mode == 'classification':
        y = np.random.randint(0, 2, size=(n, n_tasks))
        # Make sure both classes are present for every task.
        y[0], y[1] = 0, 1
    else:
        y = np.random.normal(size=(n, n_tasks))
    max_atoms = max(mol.get_num_atoms() for mol in X)
    dataset = NumpyDataset(X, y, np.ones((n, n_tasks)), np.array(SMILES))
    dataset = DAGTransformer(max_atoms=max_atoms).transform(dataset)
    return dataset, max_atoms


@pytest.mark.torch
def test_dag_model_shapes():
    """Output shapes match the TF DAGModel for each mode."""
    dataset, max_atoms = get_dataset('classification', n_tasks=2)
    model = DAGModel(2,
                     max_atoms=max_atoms,
                     mode='classification',
                     n_classes=2,
                     batch_size=10)
    assert model.predict(dataset).shape == (len(dataset), 2, 2)

    dataset, max_atoms = get_dataset('regression', n_tasks=2)
    model = DAGModel(2, max_atoms=max_atoms, mode='regression', batch_size=10)
    assert model.predict(dataset).shape == (len(dataset), 2)


@pytest.mark.torch
def test_dag_model_invalid_args():
    """Invalid arguments raise the same errors as the TF DAGModel."""
    with pytest.raises(ValueError):
        DAGModel(1, mode='other')
    with pytest.raises(ValueError):
        DAGModel(1, mode='classification', uncertainty=True, dropout=0.1)
    with pytest.raises(ValueError):
        DAGModel(1, mode='regression', uncertainty=True)


@pytest.mark.torch
def test_dag_model_classification_overfit():
    """DAGModel can overfit a small classification dataset."""
    np.random.seed(123)
    torch.manual_seed(123)
    dataset, max_atoms = get_dataset('classification')
    model = DAGModel(1,
                     max_atoms=max_atoms,
                     mode='classification',
                     batch_size=10,
                     learning_rate=0.003)
    model.fit(dataset, nb_epoch=50)
    metric = Metric(roc_auc_score, np.mean, mode="classification")
    scores = model.evaluate(dataset, [metric], [])
    assert scores['mean-roc_auc_score'] >= 0.9


@pytest.mark.torch
def test_dag_model_regression_overfit():
    """DAGModel can overfit a small regression dataset."""
    np.random.seed(123)
    torch.manual_seed(123)
    dataset, max_atoms = get_dataset('regression')
    model = DAGModel(1,
                     max_atoms=max_atoms,
                     mode='regression',
                     batch_size=10,
                     learning_rate=0.003)
    model.fit(dataset, nb_epoch=100)
    metric = Metric(mean_absolute_error, mode="regression")
    scores = model.evaluate(dataset, [metric], [])
    assert scores['mean_absolute_error'] < 0.15


@pytest.mark.torch
def test_dag_model_regression_uncertainty():
    """DAGModel predicts uncertainties that track its errors."""
    np.random.seed(123)
    torch.manual_seed(123)
    dataset, max_atoms = get_dataset('regression')
    model = DAGModel(1,
                     max_atoms=max_atoms,
                     mode='regression',
                     batch_size=10,
                     learning_rate=0.003,
                     dropout=0.05,
                     uncertainty=True)
    model.fit(dataset, nb_epoch=300)
    pred, std = model.predict_uncertainty(dataset)
    mean_error = np.mean(np.abs(dataset.y - pred))
    mean_value = np.mean(np.abs(dataset.y))
    mean_std = np.mean(std)
    assert pred.shape == std.shape == dataset.y.shape
    assert mean_error < 0.5 * mean_value
    assert mean_std > 0.5 * mean_error
    assert mean_std < mean_value


@pytest.mark.torch
def test_dag_model_reload():
    """A saved DAGModel can be restored and gives the same predictions."""
    np.random.seed(123)
    torch.manual_seed(123)
    dataset, max_atoms = get_dataset('classification')
    model_dir = tempfile.mkdtemp()
    model = DAGModel(1,
                     max_atoms=max_atoms,
                     mode='classification',
                     batch_size=10,
                     model_dir=model_dir)
    model.fit(dataset, nb_epoch=5)
    pred = model.predict(dataset)

    reloaded = DAGModel(1,
                        max_atoms=max_atoms,
                        mode='classification',
                        batch_size=10,
                        model_dir=model_dir)
    reloaded.restore()
    assert os.path.exists(model_dir)
    assert np.allclose(pred, reloaded.predict(dataset), atol=1e-6)


@pytest.mark.torch
def test_dag_model_matches_tf():
    """With the same weights, the PyTorch and TF DAGModels agree."""
    tf = pytest.importorskip("tensorflow")
    from deepchem.models.graph_models import DAGModel as TFDAGModel
    from deepchem.models.layers import DAGGather as TFDAGGather
    from deepchem.models.layers import DAGLayer as TFDAGLayer

    np.random.seed(123)
    dataset, max_atoms = get_dataset('regression', n_tasks=2)
    tf_model = TFDAGModel(2,
                          max_atoms=max_atoms,
                          mode='regression',
                          batch_size=10)
    tf_pred = tf_model.predict(dataset)

    torch_model = DAGModel(2,
                           max_atoms=max_atoms,
                           mode='regression',
                           batch_size=10)
    tf_layers = {type(layer): layer for layer in tf_model.model.layers}
    tf_dense = [
        layer for layer in tf_model.model.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ][0]
    with torch.no_grad():
        for tf_layer, torch_layer in [
            (tf_layers[TFDAGLayer], torch_model.model.dag_layer),
            (tf_layers[TFDAGGather], torch_model.model.dag_gather)
        ]:
            for w_tf, w_torch in zip(tf_layer.W_list, torch_layer.W_layers):
                w_torch.copy_(torch.from_numpy(w_tf.numpy()))
            for b_tf, b_torch in zip(tf_layer.b_list, torch_layer.b_layers):
                b_torch.copy_(torch.from_numpy(b_tf.numpy()))
        kernel, bias = tf_dense.get_weights()
        torch_model.model.output_dense.weight.copy_(torch.from_numpy(kernel.T))
        torch_model.model.output_dense.bias.copy_(torch.from_numpy(bias))

    torch_pred = torch_model.predict(dataset)
    assert np.allclose(tf_pred, torch_pred, atol=1e-4)
