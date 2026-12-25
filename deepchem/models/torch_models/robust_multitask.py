import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import List, Tuple, Literal, Union
from typing import Sequence as SequenceCollection
from deepchem.utils.typing import OneOrMany, ActivationFn
from deepchem.models.torch_models.torch_model import TorchModel
from deepchem.models import losses
from deepchem.metrics import to_one_hot
import datetime

logger = logging.getLogger(__name__)


class RobustMultitask(nn.Module):
    """Implements a neural network for robust multitasking.

    The key idea of this model is to have bypass layers that feed
    directly from features to task output. This might provide some
    flexibility to route around challenges in multitasking with
    destructive interference.

    References
    ----------
    This technique was introduced in [1]_

    .. [1] Ramsundar, Bharath, et al. "Is multitask deep learning practical for pharma?." Journal of chemical information and modeling 57.8 (2017): 2068-2076.

    """

    def __init__(self,
                 n_tasks: int,
                 n_features: int,
                 layer_sizes: SequenceCollection[int] = [1000],
                 mode: Literal['regression', 'classification'] = 'regression',
                 weight_init_stddevs: OneOrMany[float] = 0.02,
                 bias_init_consts: OneOrMany[float] = 1.0,
                 weight_decay_penalty=0.0,
                 weight_decay_penalty_type="l2",
                 activation_fns: OneOrMany[ActivationFn] = nn.ReLU(),
                 dropouts: OneOrMany[float] = 0.5,
                 n_classes: int = 2,
                 bypass_layer_sizes: OneOrMany[int] = [100],
                 bypass_weight_init_stddevs: OneOrMany[float] = [.02],
                 bypass_bias_init_consts: OneOrMany[float] = [1.0],
                 bypass_dropouts: OneOrMany[float] = [0.5],
                 **kwargs):

        self.n_tasks: int = n_tasks
        self.n_features: int = n_features
        self.n_classes: int = n_classes
        self.mode: Literal['regression', 'classification'] = mode
        self.layer_sizes: SequenceCollection[int] = layer_sizes
        self.bypass_layer_sizes: SequenceCollection[int] = ([
            bypass_layer_sizes
        ] if isinstance(bypass_layer_sizes, int) else bypass_layer_sizes)
        self.weight_decay_penalty: float = weight_decay_penalty
        self.weight_decay_penalty_type: Literal[
            'l1', 'l2'] = weight_decay_penalty_type
        n_layers: int = len(layer_sizes)
        n_bypass_layers: int = len(self.bypass_layer_sizes)

        if not isinstance(weight_init_stddevs, SequenceCollection):
            weight_init_stddevs = [weight_init_stddevs] * n_layers
        if not isinstance(bias_init_consts, SequenceCollection):
            bias_init_consts = [bias_init_consts] * n_layers
        if not isinstance(dropouts, SequenceCollection):
            dropouts = [dropouts] * n_layers
        if not isinstance(bypass_weight_init_stddevs, SequenceCollection):
            bypass_weight_init_stddevs = [bypass_weight_init_stddevs
                                         ] * n_bypass_layers
        if not isinstance(bypass_bias_init_consts, SequenceCollection):
            bypass_bias_init_consts = [bypass_bias_init_consts
                                      ] * n_bypass_layers
        if not isinstance(bypass_dropouts, SequenceCollection):
            bypass_dropouts = [bypass_dropouts] * n_bypass_layers
        if isinstance(
                activation_fns,
                str) or not isinstance(activation_fns, SequenceCollection):
            activation_fns = [activation_fns] * n_layers

        self.activation_fns: SequenceCollection[nn.Module] = [
            self._get_activation(f) for f in activation_fns
        ]
        self.weight_init_stddevs: SequenceCollection[
            float] = weight_init_stddevs
        self.bias_init_consts: SequenceCollection[float] = bias_init_consts
        self.dropouts: SequenceCollection[float] = dropouts
        self.bypass_activation_fns: SequenceCollection[
            nn.Module] = [self.activation_fns[0]] * n_bypass_layers
        self.bypass_weight_init_stddevs: SequenceCollection[
            float] = bypass_weight_init_stddevs
        self.bypass_bias_init_consts: SequenceCollection[
            float] = bypass_bias_init_consts

        super(RobustMultitask, self).__init__()

        # Add shared layers
        self.shared_layers: nn.Sequential = self._build_layers(
            n_features, layer_sizes, self.activation_fns, dropouts,
            self.weight_init_stddevs, self.bias_init_consts)

        # Add task-specific bypass layers
        self.bypass_layers: nn.ModuleList = nn.ModuleList([
            self._build_layers(n_features, self.bypass_layer_sizes,
                               self.bypass_activation_fns, bypass_dropouts,
                               self.bypass_weight_init_stddevs,
                               self.bypass_bias_init_consts)
            for _ in range(n_tasks)
        ])

        # Output layers for each task
        self.output_layers: nn.ModuleList = nn.ModuleList([
            nn.Linear(layer_sizes[-1] + self.bypass_layer_sizes[-1], n_classes)
            for _ in range(n_tasks)
        ])

    def _build_layers(self, input_size, layer_sizes, activation_fns, dropouts,
                      weight_init_stddevs, bias_init_consts):
        """Helper function to build layers with activations and dropout"""

        prev_size = input_size
        layers = []

        for i, size in enumerate(layer_sizes):
            layer = nn.Linear(prev_size, size)
            try:
                nn.init.trunc_normal_(layer.weight, std=weight_init_stddevs[i])
            except IndexError:
                logger.warning(
                    "Warning: Wrong number of weight_init_stddevs specified. When passing weight_init_stddevs as a list, the length of the list should be equal to the number of layers."
                )
                logger.warning(
                    "Using default weight initialization: truncated normal with std=0.02"
                )
                nn.init.trunc_normal_(layer.weight, std=0.02)
            try:
                nn.init.constant_(layer.bias, bias_init_consts[i])
            except IndexError:
                logger.warning(
                    "Warning: Wrong number of bias_init_consts specified. When passing bias_init_consts as a list, the length of the list should be equal to the number of layers."
                )
                logger.warning(
                    "Using default bias initialization: constant=1.0")
                nn.init.constant_(layer.bias, 1.0)

            layers.append(layer)

            try:
                layers.append(activation_fns[i])
            except IndexError:
                logger.warning(
                    "Warning: Mismatch in number of activation functions and layers detected."
                )
                pass
            try:
                layers.append(nn.Dropout(dropouts[i]))
            except IndexError:
                logger.warning(
                    "Warning: Mismatch in number of dropouts and layers detected."
                )
                pass

            prev_size = size

        sequential = nn.Sequential(*layers)
        return sequential

    def forward(
        self, x: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass through the network.

        Parameters
        ----------
        x: torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            The Model output tensor of shape (batch_size, n_tasks, n_outputs).

        * When self.mode = `regression`,
            It consists of the output of each task.
        * When self.mode = `classification`,
            It consists of the probability of each class for each task.

        torch.Tensor, optional
            This is only returned when self.mode = `classification`, the output consists of the
            logits for classes before softmax.
        """
        task_outputs: List[torch.Tensor] = []

        # Shared layers
        shared_output = self.shared_layers(x)

        # Bypass layers
        for task in range(self.n_tasks):
            bypass_output = self.bypass_layers[task](x)

            # Concatenating outputs of shared layers and each task's bypass layers
            combined_output = torch.cat([shared_output, bypass_output], dim=1)

            # Task specific output layer
            task_output = self.output_layers[task](combined_output)
            task_outputs.append(task_output)

        output = torch.stack(task_outputs, dim=1)

        if self.mode == 'classification':
            if self.n_tasks == 1:
                logits = output.view(-1, self.n_classes)
                softmax_dim = 1
            else:
                logits = output.view(-1, self.n_tasks, self.n_classes)
                softmax_dim = 2
            proba = F.softmax(logits, dim=softmax_dim)
            return proba, logits
        else:
            return output.squeeze(-2)

    def regularization_loss(self):
        """Compute the regularization loss for the model."""
        reg_loss = 0.0

        for param in self.parameters():
            if self.weight_decay_penalty_type == "l1":
                reg_loss += torch.sum(torch.abs(param))
            elif self.weight_decay_penalty_type == "l2":
                reg_loss += torch.sum(torch.pow(param, 2))

        return self.weight_decay_penalty * reg_loss

    def _get_activation(self, activation: ActivationFn) -> nn.Module:
        """Resolve an activation for use in a PyTorch sequential layer.

        Parameters
        ----------
        activation: str or torch.nn.Module
            An activation module or the case-insensitive name of an activation
            that can be constructed without arguments.

        Returns
        -------
        torch.nn.Module
            The supplied module or a new instance of the named activation.
        """
        if isinstance(activation, nn.Module):
            return activation
        if isinstance(activation, str):
            for name in nn.modules.activation.__all__:
                if name.lower() == activation.lower():
                    return getattr(nn, name)()
        raise ValueError(
            f"Invalid activation function: {activation}. Expected a torch.nn.Module or an activation name."
        )


class RobustMultitaskClassifier(TorchModel):
    """
    Implements a neural network for robust multitasking.
    The key idea of this model is to have bypass layers that feed
    directly from features to task output. This might provide some
    flexibility to route around challenges in multitasking with
    destructive interference.
    References
    ----------
    This technique was introduced in [1]_
    .. [1] Ramsundar, Bharath, et al. "Is multitask deep learning practical for pharma?." Journal of chemical information and modeling 57.8 (2017): 2068-2076.
    """

    def __init__(self,
                 n_tasks: int,
                 n_features: int,
                 layer_sizes: SequenceCollection[int] = [1000],
                 weight_init_stddevs: OneOrMany[float] = 0.02,
                 bias_init_consts: OneOrMany[float] = 1.0,
                 weight_decay_penalty: float = 0.0,
                 weight_decay_penalty_type: Literal['l1', 'l2'] = "l2",
                 dropouts: OneOrMany[float] = 0.5,
                 activation_fns: OneOrMany[ActivationFn] = nn.ReLU(),
                 n_classes: int = 2,
                 bypass_layer_sizes: OneOrMany[int] = [100],
                 bypass_weight_init_stddevs: OneOrMany[float] = [0.02],
                 bypass_bias_init_consts: OneOrMany[float] = [1.0],
                 bypass_dropouts: OneOrMany[float] = [0.5],
                 **kwargs):
        """
        Parameters
        ----------
        n_tasks: int
            number of tasks
        n_features: int
            number of features
        layer_sizes: list
            the size of each dense layer in the network.  The length of this list determines the number of layers.
        weight_init_stddevs: list or float
            the standard deviation of the distribution to use for weight initialization of each layer.  The length
            of this list should equal len(layer_sizes).  Alternatively this may be a single value instead of a list,
            in which case the same value is used for every layer.
        bias_init_consts: list or float
            the value to initialize the biases in each layer to.  The length of this list should equal len(layer_sizes).
            Alternatively this may be a single value instead of a list, in which case the same value is used for every layer.
        weight_decay_penalty: float
            the magnitude of the weight decay penalty to use
        weight_decay_penalty_type: str
            the type of penalty to use for weight decay, either 'l1' or 'l2'
        dropouts: list or float
            the dropout probability to use for each layer.  The length of this list should equal len(layer_sizes).
            Alternatively this may be a single value instead of a list, in which case the same value is used for every layer.
        activation_fns: str, torch.nn.Module or sequence
            A PyTorch activation module or case-insensitive name (e.g. "ReLU")
            for all shared layers, or one per layer in layer_sizes. Pass a
            module instance for activations that require constructor arguments.
            Bypass layers use the first activation.
        n_classes: int
            the number of classes
        bypass_layer_sizes: int or sequence of int
            The width of a single bypass layer or the widths of successive bypass layers.
        bypass_weight_init_stddevs: list or float
            the standard deviation of the distribution to use for weight initialization of bypass layers.
            same requirements as weight_init_stddevs
        bypass_bias_init_consts: list or float
            the value to initialize the biases in bypass layers
            same requirements as bias_init_consts
        bypass_dropouts: list or float
            the dropout probability to use for bypass layers.
            same requirements as dropouts
        """
        # Only the classifier historically falls back to ReLU for unsupported callables.
        valid_activations = isinstance(activation_fns, (nn.Module, str))
        if not valid_activations and isinstance(activation_fns,
                                                SequenceCollection):
            valid_activations = bool(activation_fns) and all(
                isinstance(fn, (nn.Module, str)) for fn in activation_fns)
        if not valid_activations:
            logger.warning(
                "Expected activation modules or names. Using default activation function: ReLU."
            )
            activation_fns = nn.ReLU()

        # The labels are one-hot encoded.
        loss = losses.SoftmaxCrossEntropy()
        output_types = ['prediction', 'loss']
        self.n_classes = n_classes
        self.n_tasks = n_tasks

        model = RobustMultitask(
            n_tasks=self.n_tasks,
            n_features=n_features,
            layer_sizes=layer_sizes,
            mode='classification',
            weight_init_stddevs=weight_init_stddevs,
            bias_init_consts=bias_init_consts,
            weight_decay_penalty=weight_decay_penalty,
            weight_decay_penalty_type=weight_decay_penalty_type,
            activation_fns=activation_fns,
            dropouts=dropouts,
            n_classes=self.n_classes,
            bypass_layer_sizes=bypass_layer_sizes,
            bypass_weight_init_stddevs=bypass_weight_init_stddevs,
            bypass_bias_init_consts=bypass_bias_init_consts,
            bypass_dropouts=bypass_dropouts)
        self.activation_fns = model.activation_fns
        self.dropouts = model.dropouts
        self.shared_layers = model.shared_layers
        self.bypass_layers = model.bypass_layers
        self.output_layers = model.output_layers

        super(RobustMultitaskClassifier,
              self).__init__(model,
                             loss,
                             output_types=output_types,
                             regularization_loss=model.regularization_loss,
                             **kwargs)

    def default_generator(self,
                          dataset,
                          epochs=1,
                          mode='fit',
                          deterministic=True,
                          pad_batches=True):
        """Create a generator that iterates batches for a dataset.

        Subclasses may override this method to customize how model inputs are
        generated from the data.

        Parameters
        ----------
        dataset: Dataset
            the data to iterate
        epochs: int
            the number of times to iterate over the full dataset
        mode: str
            allowed values are 'fit' (called during training), 'predict' (called
            during prediction), and 'uncertainty' (called during uncertainty
            prediction)
        deterministic: bool
            whether to iterate over the dataset in order, or randomly shuffle the
            data for each epoch
        pad_batches: bool
            whether to pad each batch up to this model's preferred batch size

        Returns
        -------
        a generator that iterates batches, each represented as a tuple of lists:
        ([inputs], [outputs], [weights])
        """
        for epoch in range(epochs):
            logger.info("Starting training for epoch %d at %s" %
                        (epoch, datetime.datetime.now().ctime()))
            for (X_b, y_b, w_b,
                 ids_b) in dataset.iterbatches(batch_size=self.batch_size,
                                               deterministic=deterministic,
                                               pad_batches=pad_batches):
                if y_b is not None:
                    y_b = to_one_hot(y_b.flatten(), self.n_classes).reshape(
                        -1, self.n_tasks, self.n_classes)
                yield ([X_b], [y_b], [w_b])


class RobustMultitaskRegressor(TorchModel):
    """Implements a neural network for robust multitasking.

    The key idea of this model is to have bypass layers that feed
    directly from features to task output. This might provide some
    flexibility to route around challenges in multitasking with
    destructive interference.

    References
    ----------
    This technique was introduced in [1]_

    .. [1] Ramsundar, Bharath, et al. "Is multitask deep learning practical for pharma?." Journal of chemical information and modeling 57.8 (2017): 2068-2076.

    """

    def __init__(self,
                 n_tasks,
                 n_features,
                 layer_sizes=[1000],
                 weight_init_stddevs: OneOrMany[float] = 0.02,
                 bias_init_consts: OneOrMany[float] = 1.0,
                 weight_decay_penalty: float = 0.0,
                 weight_decay_penalty_type: str = "l2",
                 dropouts: OneOrMany[float] = 0.5,
                 activation_fns: OneOrMany[ActivationFn] = nn.ReLU(),
                 bypass_layer_sizes: OneOrMany[int] = [100],
                 bypass_weight_init_stddevs=[.02],
                 bypass_bias_init_consts=[1.0],
                 bypass_dropouts=[0.5],
                 **kwargs):

        loss = losses.L2Loss()
        output_types = ['prediction']
        n_classes = 1

        model = RobustMultitask(
            n_tasks=n_tasks,
            n_features=n_features,
            layer_sizes=layer_sizes,
            mode='regression',
            weight_init_stddevs=weight_init_stddevs,
            bias_init_consts=bias_init_consts,
            weight_decay_penalty=weight_decay_penalty,
            weight_decay_penalty_type=weight_decay_penalty_type,
            activation_fns=activation_fns,
            dropouts=dropouts,
            n_classes=n_classes,
            bypass_layer_sizes=bypass_layer_sizes,
            bypass_weight_init_stddevs=bypass_weight_init_stddevs,
            bypass_bias_init_consts=bypass_bias_init_consts,
            bypass_dropouts=bypass_dropouts)

        self.shared_layers = model.shared_layers
        self.bypass_layers = model.bypass_layers
        self.output_layers = model.output_layers

        super(RobustMultitaskRegressor,
              self).__init__(model,
                             loss,
                             output_types=output_types,
                             regularization_loss=model.regularization_loss,
                             **kwargs)
