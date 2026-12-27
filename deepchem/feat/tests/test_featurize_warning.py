import deepchem as dc


class BadFeaturizer(dc.feat.Featurizer):

    def _featurize(self, datapoint, **kwargs):
        raise ValueError("boom")


def test_featurize_failure_logs_index_and_error(caplog):
    with caplog.at_level("WARNING"):
        BadFeaturizer().featurize(["x"])
    assert "datapoint 0" in caplog.text
    assert "boom" in caplog.text
