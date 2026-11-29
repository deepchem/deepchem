import deepchem as dc
import numpy as np


def test_IRV_transformer():
    n_features = 128
    n_samples = 20
    test_samples = 5
    n_tasks = 2
    X = np.random.randint(2, size=(n_samples, n_features))
    y = np.zeros((n_samples, n_tasks))
    w = np.ones((n_samples, n_tasks))
    dataset = dc.data.NumpyDataset(X, y, w, ids=None)
    X_test = np.random.randint(2, size=(test_samples, n_features))
    y_test = np.zeros((test_samples, n_tasks))
    w_test = np.ones((test_samples, n_tasks))
    test_dataset = dc.data.NumpyDataset(X_test, y_test, w_test, ids=None)
    sims = np.sum(X_test[0, :] * X, axis=1, dtype=float) / np.sum(
        np.sign(X_test[0, :] + X), axis=1, dtype=float)
    sims = sorted(sims, reverse=True)
    IRV_transformer = dc.trans.IRVTransformer(10, n_tasks, dataset)
    test_dataset_trans = IRV_transformer.transform(test_dataset)
    dataset_trans = IRV_transformer.transform(dataset)
    assert test_dataset_trans.X.shape == (test_samples, 20 * n_tasks)
    assert np.allclose(test_dataset_trans.X[0, :10], sims[:10])
    assert np.allclose(test_dataset_trans.X[0, 10:20], [0] * 10)
    assert not np.isclose(dataset_trans.X[0, 0], 1.)
    assert test_dataset_trans.X.dtype == np.float64
    assert dataset_trans.X.dtype == np.float64


def test_IRV_matrix_mul_sharding_and_dtype():
    """Verify matrix_mul produces np.float64 output and handles sharding."""
    X1 = np.arange(28).reshape(7, 4)
    X2 = np.arange(24).reshape(4, 6)

    result = dc.trans.IRVTransformer.matrix_mul(X1, X2, shard_size=3)

    expected = np.matmul(X1, X2)

    assert result.dtype == np.float64
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected)
