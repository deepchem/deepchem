Model Contribution Guide
========================

This guide explains how to implement, test, and document a new machine learning
model in DeepChem. Before starting a large model PR, open or comment on a GitHub
issue (or join DeepChem Office Hours) to align on design and avoid duplicate
work.

Choosing a Base Class
---------------------

DeepChem prefers **PyTorch** for new neural network models. Most new deep
learning models should subclass :code:`TorchModel` (defined in
:code:`deepchem/models/torch_models/torch_model.py`), which inherits from the
abstract :code:`Model` class (:code:`deepchem/models/models.py`).

- **PyTorch models**: Subclass :code:`deepchem.models.TorchModel` and wrap a
  :code:`torch.nn.Module` (and optional custom layers under
  :code:`deepchem/models/torch_models/layers.py`).
- **Scikit-learn / classical ML models**: Subclass
  :code:`deepchem.models.SklearnModel` or :code:`deepchem.models.Model`.

Where to Place Files
--------------------

Place new files following DeepChem's existing module layout:

- **Model implementation**: :code:`deepchem/models/torch_models/<model_name>.py`
- **Public exports**: Export the model class in
  :code:`deepchem/models/torch_models/__init__.py` and
  :code:`deepchem/models/__init__.py` (wrapped in the existing :code:`try/except`
  import guard when optional dependencies are required).
- **Unit tests**: :code:`deepchem/models/tests/test_<model_name>.py`
- **API documentation**: Add the new class to
  :code:`docs/source/api_reference/models.rst`.

Implementing a TorchModel Subclass
----------------------------------

A typical :code:`TorchModel` contribution separates the underlying PyTorch
architecture (:code:`torch.nn.Module`) from the DeepChem wrapper class:

.. code-block:: python

  import torch
  import torch.nn as nn
  from deepchem.models.torch_models import TorchModel
  from deepchem.models.losses import L2Loss


  class MyCustomNet(nn.Module):
      def __init__(self, n_features: int, n_tasks: int):
          super().__init__()
          self.net = nn.Sequential(
              nn.Linear(n_features, 128),
              nn.ReLU(),
              nn.Linear(128, n_tasks),
          )

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          return self.net(x)


  class MyCustomModel(TorchModel):
      def __init__(self, n_features: int, n_tasks: int = 1, **kwargs):
          model = MyCustomNet(n_features=n_features, n_tasks=n_tasks)
          super().__init__(model=model, loss=L2Loss(), **kwargs)

Key :code:`TorchModel` hooks to be aware of:

- :code:`loss`: Pass a :code:`deepchem.models.losses.Loss` instance for standard
  losses, or a custom callable :code:`f(outputs, labels, weights)` returning a
  scalar batch loss.
- :code:`output_types`: Specify a list of strings (such as
  :code:`['prediction', 'loss']`, :code:`'variance'`, or :code:`'embedding'`)
  when your module returns multiple tensors.
- :code:`default_generator(...)` and :code:`_prepare_batch(...)`: Override these
  only if your model needs custom batching or non-standard input tensors (for
  example, graph objects or ragged sequences).
- :code:`save_checkpoint(...)` and :code:`restore(...)`: Inherited from
  :code:`TorchModel` automatically when all learnable parameters live on
  :code:`self.model`.

Writing Unit Tests
------------------

Every new model PR must include unit tests in
:code:`deepchem/models/tests/test_<model_name>.py` marked with
:code:`@pytest.mark.torch` (and :code:`@pytest.mark.slow` if a test takes more
than a few seconds):

1. **Overfitting test**: Train on a small synthetic :code:`NumpyDataset` (or
   tiny MoleculeNet slice) and verify that the model learns the data with low
   error or high accuracy.
2. **Reloading test**: Save the trained model to a temporary :code:`model_dir`,
   instantiate a fresh model pointing to the same directory, call
   :code:`restore()`, and assert that predictions match the original model.
3. **Edge-case / mode tests**: Cover both regression and classification modes if
   your model supports multiple task types.

Run your test file locally with:

.. code-block:: bash

  pytest -v -m 'torch' deepchem/models/tests/test_<model_name>.py

Documentation, Typing, and CI Checks
------------------------------------

Before opening a pull request, ensure your changes follow the conventions in
:doc:`coding`:

- **Docstrings**: Write NumPy-style docstrings explaining the model's purpose,
  parameters, paper citations, and a minimal runnable example verified with
  :code:`python -m doctest <file>`.
- **Type annotations**: Annotate public method parameters and return types, and
  check with :code:`mypy -p deepchem --ignore-missing-imports`.
- **Formatting and linting**: Run :code:`yapf -i <file>` and
  :code:`flake8 <file> --count`.
- **Benchmarks**: Include benchmark metrics on a standard dataset (such as a
  MoleculeNet task) in your pull request description to demonstrate expected
  performance.
