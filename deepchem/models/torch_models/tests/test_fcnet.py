import numpy as np
import pytest

torch = pytest.importorskip("torch")

import deepchem as dc
from deepchem.models.fcnet import MultitaskClassifier, MultitaskRegressor


@pytest.mark.torch
@pytest.mark.parametrize("model_cls", [MultitaskClassifier, MultitaskRegressor])
def test_integer_features_fit_and_predict(model_cls):
    x = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int64)
    y = np.array([[0], [1]], dtype=np.float32)
    dataset = dc.data.NumpyDataset(x, y)
    float_dataset = dc.data.NumpyDataset(x.astype(np.float32), y)
    model = model_cls(n_tasks=1,
                      n_features=4,
                      layer_sizes=[8],
                      dropouts=0.0,
                      batch_size=2,
                      device="cpu")
    model.fit(dataset, nb_epoch=1)
    np.testing.assert_allclose(model.predict(dataset),
                               model.predict(float_dataset),
                               rtol=1e-6,
                               atol=1e-6)


@pytest.mark.torch
@pytest.mark.parametrize("model_cls", [MultitaskClassifier, MultitaskRegressor])
@pytest.mark.parametrize("model_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("input_dtype", [torch.int64, torch.float64])
def test_forward_uses_model_dtype(model_cls, model_dtype, input_dtype):
    model = model_cls(n_tasks=1,
                      n_features=4,
                      layer_sizes=[8],
                      dropouts=0.0,
                      device="cpu")
    module = model.model.to(dtype=model_dtype)
    module.eval()
    x = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=input_dtype)
    reference = x.to(dtype=model_dtype)
    inputs = (x, False) if model_cls is MultitaskRegressor else x
    ref_inputs = (reference,
                  False) if model_cls is MultitaskRegressor else reference
    outputs = module(inputs)
    expected = module(ref_inputs)
    for actual, target in zip(outputs, expected):
        assert actual.dtype == model_dtype
        assert torch.allclose(actual, target)


@pytest.mark.torch
@pytest.mark.parametrize("featurizer_name",
                         ["MACCSKeysFingerprint", "CircularFingerprint"])
def test_regressor_fingerprint_features(featurizer_name):
    pytest.importorskip("rdkit")
    features = getattr(dc.feat, featurizer_name)().featurize(["CCO", "CC"])
    labels = np.array([[1.0], [2.0]], dtype=np.float32)
    dataset = dc.data.NumpyDataset(features, labels)
    float_dataset = dc.data.NumpyDataset(features.astype(np.float32), labels)
    model = MultitaskRegressor(n_tasks=1,
                               n_features=features.shape[1],
                               layer_sizes=[8],
                               dropouts=0.0,
                               batch_size=2,
                               device="cpu")
    model.fit(dataset, nb_epoch=1)
    np.testing.assert_allclose(model.predict(dataset),
                               model.predict(float_dataset),
                               rtol=1e-6,
                               atol=1e-6)
