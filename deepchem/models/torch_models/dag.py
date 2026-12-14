from typing import Any, Callable, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import deepchem as dc
from deepchem.data import Dataset
from deepchem.metrics import to_one_hot
from deepchem.models.losses import L2Loss, SoftmaxCrossEntropy
from deepchem.models.torch_models.layers import DAGGather, DAGLayer
from deepchem.models.torch_models.torch_model import TorchModel


class DAG(nn.Module):
    """Directed Acyclic Graph network for molecular property prediction.

    This is the PyTorch module used by `DAGModel`. It runs a `DAGLayer`
    over the directed acyclic graphs built for every atom of each molecule,
    sums the resulting atom features per molecule with `DAGGather`, and
    applies a final dense layer to produce the predictions.

    The model is based on the following paper:

    Lusci, Alessandro, Gianluca Pollastri, and Pierre Baldi. "Deep
    architectures and deep learning in chemoinformatics: the prediction of
    aqueous solubility for drug-like molecules." Journal of chemical
    information and modeling 53.7 (2013): 1563-1575.

    Examples
    --------
    >>> import deepchem as dc
    >>> import numpy as np
    >>> from deepchem.models.torch_models.dag import DAG
    >>> smiles = ["CCO", "CC(=O)O"]
    >>> X = dc.feat.ConvMolFeaturizer().featurize(smiles)
    >>> dataset = dc.data.NumpyDataset(X, np.zeros((2, 1)))
    >>> dataset = dc.trans.DAGTransformer(max_atoms=10).transform(dataset)
    >>> model = dc.models.torch_models.DAGModel(1, max_atoms=10,
    ...                                         mode='regression', batch_size=2)
    >>> inputs, _, _ = next(model.default_generator(dataset, pad_batches=False))
    >>> inputs = [torch.as_tensor(x) for x in inputs]
    >>> output = model.model(inputs)[0]
    >>> output.shape
    torch.Size([2, 1])
    """

    def __init__(self,
                 n_tasks: int,
                 max_atoms: int = 50,
                 n_atom_feat: int = 75,
                 n_graph_feat: int = 30,
                 n_outputs: int = 30,
                 layer_sizes: List[int] = [100],
                 layer_sizes_gather: List[int] = [100],
                 dropout: Optional[float] = None,
                 mode: str = "classification",
                 n_classes: int = 2,
                 uncertainty: bool = False,
                 batch_size: int = 100,
                 device: Optional[torch.device] = None) -> None:
        """
        Parameters
        ----------
        n_tasks: int
            Number of tasks.
        max_atoms: int, optional (default 50)
            Maximum number of atoms in a molecule, should be defined based on
            dataset.
        n_atom_feat: int, optional (default 75)
            Number of features per atom.
        n_graph_feat: int, optional (default 30)
            Number of features for atom in the graph.
        n_outputs: int, optional (default 30)
            Number of features for each molecule.
        layer_sizes: list of int, optional (default [100])
            List of hidden layer size(s) in the propagation step.
        layer_sizes_gather: list of int, optional (default [100])
            List of hidden layer size(s) in the gather step.
        dropout: float, optional (default None)
            Dropout probability, applied after each propagation step and
            gather step.
        mode: str, optional (default "classification")
            Either "classification" or "regression".
        n_classes: int, optional (default 2)
            Number of classes to predict (only used in classification mode).
        uncertainty: bool, optional (default False)
            If True, include extra outputs to predict the uncertainty in the
            outputs. Only supported in regression mode.
        batch_size: int, optional (default 100)
            Batch size used to size the internal buffers of `DAGLayer`.
        device: torch.device, optional (default None)
            Device the layer buffers are created on. If None, CPU is used.
        """
        super(DAG, self).__init__()
        if mode not in ['classification', 'regression']:
            raise ValueError(
                "mode must be either 'classification' or 'regression'")
        if device is None:
            device = torch.device('cpu')
        self.n_tasks = n_tasks
        self.n_classes = n_classes
        self.mode = mode
        self.uncertainty = uncertainty

        self.dag_layer = DAGLayer(n_graph_feat=n_graph_feat,
                                  n_atom_feat=n_atom_feat,
                                  max_atoms=max_atoms,
                                  layer_sizes=layer_sizes,
                                  dropout=dropout,
                                  batch_size=batch_size,
                                  device=device)
        self.dag_gather = DAGGather(n_graph_feat=n_graph_feat,
                                    n_outputs=n_outputs,
                                    max_atoms=max_atoms,
                                    layer_sizes=layer_sizes_gather,
                                    dropout=dropout,
                                    device=device)
        if mode == 'classification':
            self.output_dense = nn.Linear(n_outputs, n_tasks * n_classes)
        else:
            self.output_dense = nn.Linear(n_outputs, n_tasks)
            if uncertainty:
                self.log_var_dense = nn.Linear(n_outputs, n_tasks)

    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Parameters
        ----------
        inputs: list of torch.Tensor
            `[atom_features, parents, calculation_orders, calculation_masks,
            membership, n_atoms]`, as produced by
            `DAGModel.default_generator`.

        Returns
        -------
        list of torch.Tensor
            In classification mode `[probabilities, logits]`. In regression
            mode `[predictions]`, or `[predictions, variance, predictions,
            log_variance]` if `uncertainty` is True.
        """
        atom_features = inputs[0].to(torch.float32)
        parents = inputs[1].to(torch.int64)
        calculation_orders = inputs[2].to(torch.int64)
        calculation_masks = inputs[3].to(torch.bool)
        membership = inputs[4].to(torch.int64)
        n_atoms = inputs[5].to(torch.int64)

        atom_outputs = self.dag_layer([
            atom_features, parents, calculation_orders, calculation_masks,
            n_atoms
        ],
                                      training=self.training)
        mol_features = self.dag_gather([atom_outputs, membership],
                                       training=self.training)

        if self.mode == 'classification':
            logits = self.output_dense(mol_features).view(
                -1, self.n_tasks, self.n_classes)
            return [F.softmax(logits, dim=2), logits]
        output = self.output_dense(mol_features)
        if self.uncertainty:
            log_var = self.log_var_dense(mol_features)
            return [output, torch.exp(log_var), output, log_var]
        return [output]


class DAGModel(TorchModel):
    """Directed Acyclic Graph models for molecular property prediction.

    This model is based on the following paper:

    Lusci, Alessandro, Gianluca Pollastri, and Pierre Baldi. "Deep
    architectures and deep learning in chemoinformatics: the prediction of
    aqueous solubility for drug-like molecules." Journal of chemical
    information and modeling 53.7 (2013): 1563-1575.

    The basic idea for this paper is that a molecule is usually viewed as an
    undirected graph. However, you can convert it to a series of directed
    graphs. The idea is that for each atom, you make a DAG using that atom as
    the vertex of the DAG and edges pointing "inwards" to it. This
    transformation is implemented in
    `dc.trans.transformers.DAGTransformer.UG_to_DAG`.

    This model accepts ConvMols as input, just as GraphConvModel does, but
    these ConvMol objects must be transformed by `dc.trans.DAGTransformer`.

    As a note, performance of this model can be a little sensitive to
    initialization. It might be worth training a few different instantiations
    to get a stable set of parameters.

    This is the PyTorch implementation of `dc.models.DAGModel`.

    Examples
    --------
    >>> import deepchem as dc
    >>> import numpy as np
    >>> smiles = ["CCO", "CC(=O)O", "c1ccccc1", "CCN"]
    >>> X = dc.feat.ConvMolFeaturizer().featurize(smiles)
    >>> y = np.array([[0], [1], [1], [0]])
    >>> dataset = dc.data.NumpyDataset(X, y)
    >>> dataset = dc.trans.DAGTransformer(max_atoms=10).transform(dataset)
    >>> model = dc.models.torch_models.DAGModel(1, max_atoms=10,
    ...                                         mode='classification',
    ...                                         batch_size=4)
    >>> loss = model.fit(dataset, nb_epoch=1)
    >>> model.predict(dataset).shape
    (4, 1, 2)
    """

    def __init__(self,
                 n_tasks: int,
                 max_atoms: int = 50,
                 n_atom_feat: int = 75,
                 n_graph_feat: int = 30,
                 n_outputs: int = 30,
                 layer_sizes: List[int] = [100],
                 layer_sizes_gather: List[int] = [100],
                 dropout: Optional[float] = None,
                 mode: str = "classification",
                 n_classes: int = 2,
                 uncertainty: bool = False,
                 batch_size: int = 100,
                 **kwargs: Any) -> None:
        """
        Parameters
        ----------
        n_tasks: int
            Number of tasks.
        max_atoms: int, optional (default 50)
            Maximum number of atoms in a molecule, should be defined based on
            dataset.
        n_atom_feat: int, optional (default 75)
            Number of features per atom.
        n_graph_feat: int, optional (default 30)
            Number of features for atom in the graph.
        n_outputs: int, optional (default 30)
            Number of features for each molecule.
        layer_sizes: list of int, optional (default [100])
            List of hidden layer size(s) in the propagation step: length of
            this list represents the number of hidden layers, and each element
            is the width of corresponding hidden layer.
        layer_sizes_gather: list of int, optional (default [100])
            List of hidden layer size(s) in the gather step.
        dropout: float, optional (default None)
            Dropout probability, applied after each propagation step and
            gather step.
        mode: str, optional (default "classification")
            Either "classification" or "regression" for type of model.
        n_classes: int, optional (default 2)
            The number of classes to predict (only used in classification
            mode).
        uncertainty: bool, optional (default False)
            If True, include extra outputs and loss terms to enable the
            uncertainty in outputs to be predicted.
        batch_size: int, optional (default 100)
            Batch size for training and evaluating.
        """
        if mode not in ['classification', 'regression']:
            raise ValueError(
                "mode must be either 'classification' or 'regression'")
        if uncertainty:
            if mode != "regression":
                raise ValueError(
                    "Uncertainty is only supported in regression mode")
            if dropout is None or dropout == 0.0:
                raise ValueError(
                    'Dropout must be included to predict uncertainty')
        self.n_tasks = n_tasks
        self.max_atoms = max_atoms
        self.mode = mode
        self.n_classes = n_classes
        self.uncertainty = uncertainty

        model = DAG(n_tasks=n_tasks,
                    max_atoms=max_atoms,
                    n_atom_feat=n_atom_feat,
                    n_graph_feat=n_graph_feat,
                    n_outputs=n_outputs,
                    layer_sizes=layer_sizes,
                    layer_sizes_gather=layer_sizes_gather,
                    dropout=dropout,
                    mode=mode,
                    n_classes=n_classes,
                    uncertainty=uncertainty,
                    batch_size=batch_size)

        loss: Union[SoftmaxCrossEntropy, L2Loss, Callable[[Any, Any, Any], Any]]
        if mode == 'classification':
            output_types = ['prediction', 'loss']
            loss = SoftmaxCrossEntropy()
        elif uncertainty:
            output_types = ['prediction', 'variance', 'loss', 'loss']

            def loss(outputs, labels, weights):
                output, labels = dc.models.losses._make_pytorch_shapes_consistent(
                    outputs[0], labels[0])
                losses = torch.square(output - labels) / torch.exp(
                    outputs[1]) + outputs[1]
                w = weights[0]
                if len(w.shape) < len(losses.shape):
                    shape = tuple(w.shape)
                    w = torch.reshape(
                        w, shape + (1,) * (len(losses.shape) - len(w.shape)))
                return torch.mean(losses * w)
        else:
            output_types = ['prediction']
            loss = L2Loss()

        super(DAGModel, self).__init__(model,
                                       loss,
                                       output_types=output_types,
                                       batch_size=batch_size,
                                       **kwargs)
        # The DAG layers allocate internal buffers on `device`, so keep them
        # on the same device as the rest of the model.
        self.model.dag_layer.device = self.device
        self.model.dag_gather.device = self.device

    def default_generator(self,
                          dataset: Dataset,
                          epochs: int = 1,
                          mode: str = 'fit',
                          deterministic: bool = True,
                          pad_batches: bool = True):
        """Convert a dataset into the tensors needed for learning.

        Parameters
        ----------
        dataset: dc.data.Dataset
            Dataset of `ConvMol` objects transformed by
            `dc.trans.DAGTransformer`.
        epochs: int, optional (default 1)
            Number of times to walk over `dataset`.
        mode: str, optional (default 'fit')
            Ignored in this implementation.
        deterministic: bool, optional (default True)
            Whether the dataset should be walked in a deterministic fashion.
        pad_batches: bool, optional (default True)
            If true, each returned batch will have size `self.batch_size`.

        Returns
        -------
        Iterator which walks over the batches
        """
        for epoch in range(epochs):
            for (X_b, y_b, w_b,
                 ids_b) in dataset.iterbatches(batch_size=self.batch_size,
                                               deterministic=deterministic,
                                               pad_batches=pad_batches):
                if y_b is not None and self.mode == 'classification':
                    y_b = to_one_hot(y_b.flatten(), self.n_classes).reshape(
                        -1, self.n_tasks, self.n_classes)

                atoms_per_mol = [mol.get_num_atoms() for mol in X_b]
                n_atoms = sum(atoms_per_mol)
                start_index = [0] + list(np.cumsum(atoms_per_mol)[:-1])

                atoms_all = []
                parents_all = []
                calculation_orders = []
                calculation_masks = []
                membership = []
                for idm, mol in enumerate(X_b):
                    atoms_all.append(mol.get_atom_features())
                    parents = mol.parents
                    parents_all.extend(parents)
                    calculation_index = np.array(parents)[:, :, 0]
                    mask = np.array(calculation_index - self.max_atoms,
                                    dtype=bool)
                    calculation_orders.append(calculation_index +
                                              start_index[idm])
                    calculation_masks.append(mask)
                    membership.extend([idm] * atoms_per_mol[idm])

                yield ([
                    np.concatenate(atoms_all, axis=0),
                    np.stack(parents_all, axis=0),
                    np.concatenate(calculation_orders, axis=0),
                    np.concatenate(calculation_masks, axis=0),
                    np.array(membership),
                    np.array(n_atoms)
                ], [y_b], [w_b])
