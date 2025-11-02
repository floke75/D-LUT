# --- built in ---
import os

# --- 3rd party ---
import numpy as np
import torch
from torch import nn

# --- my module ---


def langevin_dynamics(
    score_fn,
    x,
    eps=0.1,
    n_steps=1000,
    vis_callback= None,
    vis_steps = 10
):
    """
    Performs Langevin dynamics to sample from a distribution.

    This function simulates a stochastic process that iteratively refines an
    initial sample `x` to draw a new sample from a probability distribution,
    which is implicitly defined by its score function.

    Args:
        score_fn (callable): A function that computes the score of the
            distribution at a given point. It should take a `torch.Tensor` and
            return a `torch.Tensor` of the same shape.
        x (torch.Tensor): The initial sample or batch of samples to start the
            dynamics from.
        eps (float, optional): The step size or noise scale for the dynamics.
            A smaller value leads to a more accurate simulation but may require
            more steps. Defaults to 0.1.
        n_steps (int, optional): The number of steps to run the dynamics.
            Defaults to 1000.
        vis_callback (callable, optional): A function to be called at regular
            intervals for visualization. It should accept the current sample `x`
            and the step number `i`. Defaults to `None`.
        vis_steps (int, optional): The number of steps between calls to the
            `vis_callback`. Defaults to 10.

    Returns:
        torch.Tensor: The final sample(s) after running the Langevin dynamics
        for the specified number of steps. The input tensor ``x`` is updated in
        place during the procedure.
    """
    for i in range(n_steps):
        x = x + eps/2. * score_fn(x).detach()
        x = x + torch.randn_like(x) * np.sqrt(eps)

        if i % vis_steps ==0  and vis_callback is not None:
            vis_callback(x,i)
    return x
