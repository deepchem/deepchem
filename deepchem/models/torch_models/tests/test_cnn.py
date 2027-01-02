import numpy as np
import pytest

from deepchem.data import NumpyDataset
from deepchem.models.losses import L2Loss, SoftmaxCrossEntropy


@pytest.mark.torch
def test_cnn_classification_uses_softmax_cross_entropy():
    """Verify CNN uses SoftmaxCrossEntropy in classification mode and L2Loss in regression mode."""
    from deepchem.models.torch_models import CNN

    cls_model = CNN(n_tasks=1,
                    n_features=3,
                    dims=1,
                    kernel_size=3,
                    mode='classification')
    assert isinstance(cls_model.loss, SoftmaxCrossEntropy)

    reg_model = CNN(n_tasks=1,
                    n_features=3,
                    dims=1,
                    kernel_size=3,
                    mode='regression')
    assert isinstance(reg_model.loss, L2Loss)

    np.random.seed(123)
    X = np.random.rand(10, 10, 3).astype(np.float32)
    y = np.random.randint(2, size=(10, 1)).astype(np.float32)
    dataset = NumpyDataset(X, y)
    loss = cls_model.fit(dataset, nb_epoch=1)
    assert np.isfinite(loss)
