import pytest
import deepchem as dc
import numpy as np
try:
    from deepchem.models.torch_models.modular import ModularTorchModel
    import torch
    import torch.nn as nn

    class ExampleTorchModel(ModularTorchModel):
        """Example TorchModel for testing pretraining."""

        def __init__(self, input_dim, d_hidden, n_layers, d_output, **kwargs):
            self.input_dim = input_dim
            self.d_hidden = d_hidden
            self.n_layers = n_layers
            self.d_output = d_output
            self.components = self.build_components()
            self.model = self.build_model()
            super().__init__(self.model, self.components, **kwargs)

        def build_components(self):
            return {
                'encoder': self.encoder(),
                'FF1': self.FF1(),
                'FF2': self.FF2()
            }

        def loss_func(self, inputs, labels, weights):
            preds1 = self.components['FF2'](self.components['encoder'](inputs))
            labels = labels[0]
            loss1 = torch.nn.functional.mse_loss(preds1, labels)

            preds2 = self.components['FF1'](inputs)
            loss2 = torch.nn.functional.smooth_l1_loss(preds2, labels)
            total_loss = loss1 + loss2
            return (total_loss * weights[0]).mean()

        def encoder(self):
            embedding = []
            for i in range(self.n_layers):
                if i == 0:
                    embedding.append(nn.Linear(self.input_dim, self.d_hidden))
                    embedding.append(nn.ReLU())
                else:
                    embedding.append(nn.Linear(self.d_hidden, self.d_hidden))
                    embedding.append(nn.ReLU())
            return nn.Sequential(*embedding)

        def FF1(self):
            linear = nn.Linear(self.input_dim, self.d_output)
            af = nn.Sigmoid()
            return nn.Sequential(linear, af)

        def FF2(self):
            linear = nn.Linear(self.d_hidden, self.d_output)
            af = nn.ReLU()
            return nn.Sequential(linear, af)

        def build_model(self):
            return nn.Sequential(self.components['encoder'],
                                 self.components['FF2'])

    class ExamplePretrainer(ModularTorchModel):

        def __init__(self, model, pt_tasks, **kwargs):
            self.source_model = model  # the pretrainer takes the original model as input in order to modify it
            self.pt_tasks = pt_tasks
            self.components = self.build_components()
            self.model = self.build_model()
            super().__init__(self.model, self.components, **kwargs)

        def FF_pt(self):
            linear = nn.Linear(self.source_model.d_hidden, self.pt_tasks)
            af = nn.ReLU()
            return nn.Sequential(linear, af)

        def loss_func(self, inputs, labels, weights):
            inputs = inputs[0]
            labels = labels[0]
            weights = weights[0]
            preds = self.components['FF_pt'](self.components['encoder'](inputs))
            loss = torch.nn.functional.mse_loss(preds, labels)
            loss = loss * weights
            loss = loss.mean()
            return loss

        def build_components(self):
            pt_components = self.source_model.build_components()
            pt_components.update({'FF_pt': self.FF_pt()})
            return pt_components

        def build_model(self):
            return nn.Sequential(self.components['encoder'],
                                 self.components['FF_pt'])
except:
    pass


@pytest.mark.torch
def test_overfit_modular():
    """Overfit test the pretrainer to ensure it can learn a simple task."""
    np.random.seed(123)
    torch.manual_seed(10)
    n_samples = 6
    n_feat = 3
    d_hidden = 3
    n_layers = 1
    n_tasks = 6

    X = np.random.rand(n_samples, n_feat)
    y = np.zeros((n_samples, n_tasks)).astype(np.float32)
    dataset = dc.data.NumpyDataset(X, y)

    example_model = ExampleTorchModel(n_feat, d_hidden, n_layers, n_tasks)

    example_model.fit(dataset, nb_epoch=1000)
    prediction = np.round(np.squeeze(example_model.predict_on_batch(X)))
    assert np.array_equal(y, prediction)


@pytest.mark.torch
def test_fit_restore():
    """Test that the pretrainer can be restored and continue training."""
    np.random.seed(123)
    torch.manual_seed(10)
    n_samples = 6
    n_feat = 3
    d_hidden = 3
    n_layers = 1
    n_tasks = 6

    X = np.random.rand(n_samples, n_feat)
    y = np.zeros((n_samples, n_tasks)).astype(np.float32)
    dataset = dc.data.NumpyDataset(X, y)

    example_model = ExampleTorchModel(n_feat, d_hidden, n_layers, n_tasks)
    example_model.fit(dataset, nb_epoch=1000)

    # Create an identical model, do a single step of fitting with restore=True and make sure it got restored correctly.
    example_model2 = ExampleTorchModel(n_feat,
                                       d_hidden,
                                       n_layers,
                                       n_tasks,
                                       model_dir=example_model.model_dir)
    example_model2.fit(dataset, nb_epoch=1, restore=True)

    prediction = np.squeeze(example_model2.predict_on_batch(X))
    assert np.array_equal(y, np.round(prediction))


@pytest.mark.torch
def test_load_freeze_unfreeze():
    np.random.seed(123)
    torch.manual_seed(10)
    n_samples = 60
    n_feat = 3
    d_hidden = 3
    n_layers = 1
    ft_tasks = 6
    pt_tasks = 6

    X_ft = np.random.rand(n_samples, n_feat)
    y_ft = np.random.rand(n_samples, ft_tasks).astype(np.float32)
    dataset_ft = dc.data.NumpyDataset(X_ft, y_ft)

    X_ft2 = np.random.rand(n_samples, n_feat)
    y_ft2 = np.zeros((n_samples, ft_tasks)).astype(np.float32)
    dataset_ft2 = dc.data.NumpyDataset(X_ft2, y_ft2)

    X_pt = np.random.rand(n_samples, n_feat)
    y_pt = np.random.rand(n_samples, pt_tasks).astype(np.float32)
    dataset_pt = dc.data.NumpyDataset(X_pt, y_pt)

    example_model = ExampleTorchModel(n_feat, d_hidden, n_layers, ft_tasks)
    example_pretrainer = ExamplePretrainer(example_model, pt_tasks)

    example_pretrainer.fit(dataset_pt, nb_epoch=1000)

    example_model.load_from_pretrained(model_dir=example_pretrainer.model_dir,
                                       components=['encoder'])

    example_model.freeze_components(['encoder'])

    example_model.fit(dataset_ft, nb_epoch=100)

    # check that the first layer is still the same between the two models
    assert np.array_equal(
        example_pretrainer.components['encoder'][0].weight.data.cpu().numpy(),
        example_model.components['encoder'][0].weight.data.cpu().numpy())

    # check that the predictions are different because of the fine tuning
    assert not np.array_equal(
        np.round(np.squeeze(example_pretrainer.predict_on_batch(X_ft))),
        np.round(np.squeeze(example_model.predict_on_batch(X_ft))))

    example_model.unfreeze_components(['encoder'])

    example_model.fit(dataset_ft2, nb_epoch=100)

    # check that the first layer is different between the two models
    assert not np.array_equal(
        example_pretrainer.components['encoder'][0].weight.data.cpu().numpy(),
        example_model.components['encoder'][0].weight.data.cpu().numpy())


@pytest.mark.torch
def test_restore_components_different_architecture(tmpdir):
    """Test restoring a subset of components into a model with a different head/optimizer."""
    np.random.seed(123)
    torch.manual_seed(10)
    n_samples = 6
    n_feat = 4
    d_hidden = 3
    pt_tasks = 2
    ft_tasks = 5

    class PretrainModel(ModularTorchModel):

        def __init__(self, **kwargs):
            self.components = self.build_components()
            self.model = self.build_model()
            super().__init__(self.model, self.components, **kwargs)

        def build_components(self):
            return {
                'encoder':
                    nn.Linear(n_feat, d_hidden),
                'head_pt':
                    nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.ReLU(),
                                  nn.Linear(d_hidden, pt_tasks))
            }

        def build_model(self):
            return nn.Sequential(self.components['encoder'],
                                 self.components['head_pt'])

        def loss_func(self, inputs, labels, weights):
            preds = self.model(inputs)
            return torch.nn.functional.mse_loss(preds, labels[0])

    class FinetuneModel(ModularTorchModel):

        def __init__(self, **kwargs):
            self.components = self.build_components()
            self.model = self.build_model()
            super().__init__(self.model, self.components, **kwargs)

        def build_components(self):
            return {
                'encoder': nn.Linear(n_feat, d_hidden),
                'head_ft': nn.Linear(d_hidden, ft_tasks)
            }

        def build_model(self):
            return nn.Sequential(self.components['encoder'],
                                 self.components['head_ft'])

        def loss_func(self, inputs, labels, weights):
            preds = self.model(inputs)
            return torch.nn.functional.mse_loss(preds, labels[0])

    X = np.random.rand(n_samples, n_feat).astype(np.float32)
    y_pt = np.random.rand(n_samples, pt_tasks).astype(np.float32)
    y_ft = np.random.rand(n_samples, ft_tasks).astype(np.float32)
    dataset_pt = dc.data.NumpyDataset(X, y_pt)
    dataset_ft = dc.data.NumpyDataset(X, y_ft)

    pretrain_dir = str(tmpdir.mkdir('pretrain'))
    finetune_dir = str(tmpdir.mkdir('finetune'))

    pretrain_model = PretrainModel(model_dir=pretrain_dir)
    pretrain_model.fit(dataset_pt, nb_epoch=2)
    pretrain_model.save_checkpoint()

    finetune_model = FinetuneModel(model_dir=finetune_dir)
    finetune_model._ensure_built()
    initial_head_weight = finetune_model.components['head_ft'].weight.detach(
    ).clone()

    finetune_model.restore(components=['encoder'], model_dir=pretrain_dir)

    assert torch.allclose(finetune_model.components['encoder'].weight,
                          pretrain_model.components['encoder'].weight)
    assert torch.allclose(finetune_model.components['encoder'].bias,
                          pretrain_model.components['encoder'].bias)
    assert torch.allclose(finetune_model.components['head_ft'].weight,
                          initial_head_weight)
    assert finetune_model.get_global_step() == 0

    loss = finetune_model.fit(dataset_ft, nb_epoch=2)
    assert np.isfinite(loss)
    assert finetune_model.get_global_step() == 2


@pytest.mark.torch
def test_load_from_pretrained_checkpoint_different_architecture(tmpdir):
    """Test load_from_pretrained from a checkpoint into a different architecture."""
    np.random.seed(42)
    torch.manual_seed(42)
    n_samples = 6
    n_feat = 3
    d_hidden = 4

    X = np.random.rand(n_samples, n_feat).astype(np.float32)
    y_pt = np.random.rand(n_samples, 6).astype(np.float32)
    y_ft = np.random.rand(n_samples, 2).astype(np.float32)
    dataset_pt = dc.data.NumpyDataset(X, y_pt)
    dataset_ft = dc.data.NumpyDataset(X, y_ft)

    pt_dir = str(tmpdir.mkdir('pt'))
    ft_dir = str(tmpdir.mkdir('ft'))

    base = ExampleTorchModel(n_feat, d_hidden, n_layers=2, d_output=6)
    pretrainer = ExamplePretrainer(base, pt_tasks=6, model_dir=pt_dir)
    pretrainer.fit(dataset_pt, nb_epoch=2)
    pretrainer.save_checkpoint()

    # Use matching encoder dimensions while changing FF1/FF2 output dimensions
    # so the finetuner's optimizer parameter shapes differ from the pretrainer's.
    finetuner = ExampleTorchModel(n_feat,
                                  d_hidden,
                                  n_layers=2,
                                  d_output=2,
                                  model_dir=ft_dir)
    finetuner._ensure_built()
    finetuner.load_from_pretrained(model_dir=pt_dir, components=['encoder'])

    assert torch.allclose(finetuner.components['encoder'][0].weight,
                          pretrainer.components['encoder'][0].weight)
    assert finetuner.get_global_step() == 0

    loss = finetuner.fit(dataset_ft, nb_epoch=1)
    assert np.isfinite(loss)


@pytest.mark.torch
def test_restore_full_vs_partial_preserves_state(tmpdir):
    """Test full restore restores optimizer/global_step while partial restore does not."""
    np.random.seed(7)
    torch.manual_seed(7)
    n_samples = 6
    n_feat = 3
    d_hidden = 3
    n_tasks = 6

    X = np.random.rand(n_samples, n_feat).astype(np.float32)
    y = np.random.rand(n_samples, n_tasks).astype(np.float32)
    dataset = dc.data.NumpyDataset(X, y)

    ckpt_dir = str(tmpdir.mkdir('ckpt'))
    model1 = ExampleTorchModel(n_feat,
                               d_hidden,
                               n_layers=1,
                               d_output=n_tasks,
                               model_dir=ckpt_dir)
    model1.fit(dataset, nb_epoch=3)
    model1.save_checkpoint()
    saved_step = model1.get_global_step()
    assert saved_step > 0

    # Partial restore should keep global_step at 0 and only restore requested component
    model_partial = ExampleTorchModel(n_feat,
                                      d_hidden,
                                      n_layers=1,
                                      d_output=n_tasks)
    initial_ff2 = model_partial.components['FF2'][0].weight.detach().clone()
    model_partial.restore(components=['encoder'], model_dir=ckpt_dir)
    assert torch.allclose(model_partial.components['encoder'][0].weight,
                          model1.components['encoder'][0].weight)
    assert torch.allclose(model_partial.components['FF2'][0].weight,
                          initial_ff2)
    assert model_partial.get_global_step() == 0

    # Full restore (components=None) should restore all components and global_step
    model_full = ExampleTorchModel(n_feat,
                                   d_hidden,
                                   n_layers=1,
                                   d_output=n_tasks,
                                   model_dir=ckpt_dir)
    model_full.restore()
    assert torch.allclose(model_full.components['encoder'][0].weight,
                          model1.components['encoder'][0].weight)
    assert torch.allclose(model_full.components['FF2'][0].weight,
                          model1.components['FF2'][0].weight)
    assert model_full.get_global_step() == saved_step


@pytest.mark.torch
def test_restore_no_checkpoint_raises(tmpdir):
    """Test restore raises ValueError when no checkpoint exists."""
    model = ExampleTorchModel(3, 3, 1, 6, model_dir=str(tmpdir))
    with pytest.raises(ValueError, match='No checkpoint found'):
        model.restore(components=['encoder'])
