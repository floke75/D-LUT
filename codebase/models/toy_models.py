# Ref https://github.com/Ending2015a/toy_gradlogp
import torch
from torch import nn
import os

# --- primitives ---
class Swish(nn.Module):
    """
    Swish activation function.

    This class implements the Swish activation function, which is a self-gated
    activation function defined as `x * sigmoid(beta * x)`. The `beta` parameter
    is learnable and can be adjusted during training when a per-feature vector is
    requested.

    Args:
        dim (int, optional): The dimension of the input tensor. If `dim` is greater
            than 0, a learnable `beta` parameter of that dimension is created.
            Otherwise, a single constant `beta` value is used. Defaults to -1.
    """
    def __init__(self, dim=-1):
        """
        Initializes the Swish activation function.

        This method sets up the learnable `beta` parameter based on the provided
        dimension. If `dim` is positive, `beta` is a `nn.Parameter` of that size,
        allowing it to be trained. Otherwise, a fixed (non-trainable) `beta` of
        1.0 is used.

        Args:
            dim (int, optional): The dimension for the learnable `beta` parameter.
                If `dim` is -1, a scalar `beta` is used. Defaults to -1.
        """
        super().__init__()
        if dim > 0:
            self.beta = nn.Parameter(torch.ones((dim,)))
        else:
            self.beta = torch.ones((1,))

    def forward(self, x):
        """
        Applies the Swish activation function to the input tensor.

        This method computes the Swish activation, defined as `x * sigmoid(beta * x)`.
        It handles both 2D and 4D input tensors, applying the learnable `beta`
        parameter accordingly.

        Args:
            x (torch.Tensor): The input tensor to the activation function. Can be
                2D (batch_size, features) or 4D (batch_size, channels, height, width).

        Returns:
            torch.Tensor: The output tensor after applying the Swish activation,
            with the same shape as the input.
        """
        if len(x.size()) == 2:
            return x * torch.sigmoid(self.beta[None, :] * x)
        else:
            return x * torch.sigmoid(self.beta[None, :, None, None] * x)

class ToyMLP(nn.Module):
    """
    A simple multilayer perceptron (MLP) for toy problems.

    This class defines a basic MLP with a configurable number of hidden layers and
    units. It can use either Swish or Softplus as the activation function and
    optionally include dropout for regularization.

    Args:
        input_dim (int, optional): The number of input dimensions. Defaults to 2.
        output_dim (int, optional): The number of output dimensions. Defaults to 1.
        units (list of int, optional): A list containing the number of units in
            each hidden layer. Defaults to [300, 300].
        swish (bool, optional): If `True`, the Swish activation function is used.
            Otherwise, Softplus is used. Defaults to `True`.
        dropout (bool, optional): If `True`, a dropout layer with a rate of 0.5
            is added after each activation function. Defaults to `False`.
    """
    def __init__(
        self, 
        input_dim=2,
        output_dim=1,
        units=[300, 300],
        swish=True,
        dropout=False
    ):
        """
        Initializes the ToyMLP model.

        This method constructs the MLP by creating a sequence of linear layers,
        activation functions, and optional dropout layers. The architecture is
        determined by the `input_dim`, `output_dim`, and `units` parameters.

        Args:
            input_dim (int, optional): The dimensionality of the input features.
                Defaults to 2.
            output_dim (int, optional): The dimensionality of the output.
                Defaults to 1.
            units (list of int, optional): The number of neurons in each hidden
                layer. Defaults to [300, 300].
            swish (bool, optional): Whether to use Swish (True) or Softplus (False)
                as the activation function. Defaults to True.
            dropout (bool, optional): Whether to include dropout layers after
                each activation. Defaults to False.
        """
        super().__init__()
        layers = []
        in_dim = input_dim
        for out_dim in units:
            layers.extend([
                nn.Linear(in_dim, out_dim),
                Swish(out_dim) if swish else nn.Softplus(),
                nn.Dropout(.5) if dropout else nn.Identity()
            ])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Performs the forward pass of the MLP.

        This method processes the input tensor through the sequential network. It
        first reshapes the input to be 2D, passes it through the MLP, and then
        reshapes the output to match the original batch shape.

        Args:
            x (torch.Tensor): The input tensor of shape `(..., input_dim)`.

        Returns:
            torch.Tensor: The output tensor of shape `(..., output_dim)`.
        """
        shape = x.shape
        x= x.reshape(-1,shape[-1])
        return self.net(x).reshape(*shape)
    
# --- energy model ---
class EnergyScore(nn.Module):
    """
    An energy-based model that computes scores from an energy function.

    This class wraps a neural network, which represents an energy function `E(x)`.
    The score of the model is calculated as the negative gradient of the energy
    with respect to the input, i.e., `-∇_x E(x)`.

    Args:
        net (nn.Module): The neural network that defines the energy function.
            The network should output a scalar energy value for each input.
    """
    def __init__(self, net):
        """
        Initializes the EnergyScore model.

        This method sets up the energy-based model with the provided neural network.

        Args:
            net (nn.Module): A PyTorch module that computes the energy of the input.
                The output of `net` should be a tensor of shape `(batch_size, 1)`.
        """
        super().__init__()
        self.net = net # energy net

    def forward(self, x):
        """
        Computes the score of the input tensor.

        This method calculates the score by reshaping the input, computing the score
        using the `score` method, and then reshaping the result to the original
        input shape.

        Args:
            x (torch.Tensor): The input tensor of shape `(..., dim)`.

        Returns:
            torch.Tensor: The computed score, with the same shape as the input `x`.
        """
        shape = x.shape
        x= x.reshape(-1,shape[-1]) # This reshaping is a workaround for a require_grad issue.
        return self.score(x).reshape(*shape)
    
    def energy(self,x):
        """
        Computes the energy of the input tensor.

        This method returns the energy value `E(x)` by passing the input `x`
        through the underlying neural network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The energy of the input, typically of shape `(batch_size, 1)`.
        """
        return self.net(x)

    def score(self, x, sigma=None):
        """
        Calculates the score, which is the negative gradient of the energy.

        This method enables gradient computation for the input tensor `x`,
        computes the total energy, and then calculates the gradient of the
        negative energy with respect to `x`. Higher-order gradients are preserved
        (`create_graph=True`) so the score can be differentiated again during
        optimization.

        Args:
            x (torch.Tensor): The input tensor for which to compute the score.
            sigma (float, optional): A parameter that is not used in this
                implementation but may be included for compatibility. Defaults to `None`.

        Returns:
            torch.Tensor: The score of the input, which is the same shape as `x`.
        """
        x = x.requires_grad_()
        logp = -self.net(x).sum()
        return torch.autograd.grad(logp, x, create_graph=True)[0]
        # return torch.autograd.grad(logp, x, create_graph=False)[0] # only need gradient that not work because Need hessian for optim
    

    def save(self, path):
        """
        Saves the model's state dictionary to a file.

        This method creates the necessary directories and saves the model's
        parameters to the specified path.

        Args:
            path (str): The file path where the model's state dictionary will be saved.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path):
        """
        Loads the model's state dictionary from a file.

        This method loads the model's parameters from the given path and updates
        the model's state.

        Args:
            path (str): The file path from which to load the model's state dictionary.

        Returns:
            EnergyScore: The model with the loaded weights.
        """
        self.load_state_dict(torch.load(path))
        return self