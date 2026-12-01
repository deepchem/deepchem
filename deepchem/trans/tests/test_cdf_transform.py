import os
import numpy as np

import deepchem as dc


def load_gaussian_cdf_data():
    """Load example with numbers sampled from Gaussian normal distribution.
    Each feature and task is a column of values that is sampled
    from a normal distribution of mean 0, stdev 1."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    features = ["feat0", "feat1"]
    featurizer = dc.feat.UserDefinedFeaturizer(features)
    tasks = ["task0", "task1"]
    input_file = os.path.join(current_dir, "assets/gaussian_cdf_example.csv")
    loader = dc.data.UserCSVLoader(tasks=tasks,
                                   featurizer=featurizer,
                                   id_field="id")
    return loader.create_dataset(input_file)


def test_cdf_X_transformer():
    """Test CDF transformer on Gaussian normal dataset."""
    target = np.array(np.transpose(np.linspace(0., 1., 1001)))
    target = np.transpose(np.array(np.append([target], [target], axis=0)))
    gaussian_dataset = load_gaussian_cdf_data()
    bins = 1001
    cdf_transformer = dc.trans.CDFTransformer(transform_X=True,
                                              dataset=gaussian_dataset,
                                              bins=bins)
    _, y, w, ids = (gaussian_dataset.X, gaussian_dataset.y, gaussian_dataset.w,
                    gaussian_dataset.ids)
    gaussian_dataset = cdf_transformer.transform(gaussian_dataset)
    X_t, y_t, w_t, ids_t = (gaussian_dataset.X, gaussian_dataset.y,
                            gaussian_dataset.w, gaussian_dataset.ids)

    # Check ids are unchanged.
    for id_elt, id_t_elt in zip(ids, ids_t):
        assert id_elt == id_t_elt
    # Check y is unchanged since this is an X transformer
    np.testing.assert_allclose(y, y_t)
    # Check w is unchanged since this is an X transformer
    np.testing.assert_allclose(w, w_t)
    # Check X is now holding the proper values when sorted.
    sorted = np.sort(X_t, axis=0)
    np.testing.assert_allclose(sorted, target)


def test_cdf_1d_y_transformer():
    """Test on a synthetic dataset we sample with 1d y."""
    N = 10
    n_feat = 5
    n_bins = 100
    X = np.random.normal(size=(N, n_feat))
    y = np.random.normal(size=(N,))
    dataset = dc.data.NumpyDataset(X, y)
    cdftrans = dc.trans.CDFTransformer(transform_y=True,
                                       dataset=dataset,
                                       bins=n_bins)
    dataset = cdftrans.transform(dataset)


def test_cdf_y_transformer():
    """Test CDF transformer on Gaussian normal dataset."""
    target = np.array(np.transpose(np.linspace(0., 1., 1001)))
    target = np.transpose(np.array(np.append([target], [target], axis=0)))
    gaussian_dataset = load_gaussian_cdf_data()
    bins = 1001
    cdf_transformer = dc.trans.CDFTransformer(transform_y=True,
                                              dataset=gaussian_dataset,
                                              bins=bins)
    X, y, w, ids = (gaussian_dataset.X, gaussian_dataset.y, gaussian_dataset.w,
                    gaussian_dataset.ids)
    gaussian_dataset = cdf_transformer.transform(gaussian_dataset, bins=bins)
    X_t, y_t, w_t, ids_t = (gaussian_dataset.X, gaussian_dataset.y,
                            gaussian_dataset.w, gaussian_dataset.ids)

    # Check ids are unchanged.
    for id_elt, id_t_elt in zip(ids, ids_t):
        assert id_elt == id_t_elt
    # Check X is unchanged since this is an y transformer
    np.testing.assert_allclose(X, X_t)
    # Check w is unchanged since this is an y transformer
    np.testing.assert_allclose(w, w_t)
    # Check y is now holding the proper values when sorted.
    sorted = np.sort(y_t, axis=0)
    np.testing.assert_allclose(sorted, target)

    # Check that untransform does the right thing.
    y_restored = cdf_transformer.untransform(y_t)
    assert np.max(y_restored - y) < 1e-5


def test_get_cdf_values_monotonic():
    """CDF values must be monotonically non-decreasing with input values."""
    from deepchem.trans.transformers import get_cdf_values
    x = np.array([10.0, 20.0, 5.0])
    cdf = get_cdf_values(x, bins=3)
    np.testing.assert_allclose(cdf, np.array([0.5, 1.0, 0.0]))

    rng = np.random.default_rng(0)
    arr = rng.normal(size=(25, 3))
    arr_cdf = get_cdf_values(arr, bins=5)
    for col in range(arr.shape[1]):
        order = np.argsort(arr[:, col])
        assert np.all(np.diff(arr_cdf[order, col]) >= 0)


def test_get_cdf_values_preserves_1d_shape():
    """A 1D input should give a 1D output across helper and transformer."""
    from deepchem.trans.transformers import get_cdf_values
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7,))
    assert get_cdf_values(x, bins=3).shape == (7,)
    x2 = rng.normal(size=(7, 2))
    assert get_cdf_values(x2, bins=3).shape == (7, 2)

    X = rng.normal(size=(7, 3))
    dataset = dc.data.NumpyDataset(X, x)
    cdftrans = dc.trans.CDFTransformer(transform_y=True,
                                       dataset=dataset,
                                       bins=5)
    transformed = cdftrans.transform(dataset)
    assert transformed.y.shape == (7,)


def test_cdf_transform_X_and_y():
    """Both X and y are transformed when transform_X and transform_y are set."""
    rng = np.random.default_rng(0)
    N = 10
    X = rng.normal(size=(N, 2))
    y = rng.normal(size=(N, 1))
    dataset = dc.data.NumpyDataset(X, y)
    cdftrans = dc.trans.CDFTransformer(transform_X=True,
                                       transform_y=True,
                                       dataset=dataset,
                                       bins=5)
    transformed = cdftrans.transform(dataset)
    assert not np.allclose(transformed.X, X)
    assert not np.allclose(transformed.y, y)
    for col in range(X.shape[1]):
        order = np.argsort(X[:, col])
        assert np.all(np.diff(transformed.X[order, col]) >= 0)
    y_order = np.argsort(y[:, 0])
    assert np.all(np.diff(transformed.y[y_order, 0]) >= 0)
