# D-LUT Agent Guide

This document provides a guide for an AI agent working with the D-LUT codebase. It outlines the project's architecture, key components, and common development tasks.

## Project Overview

D-LUT is a PyTorch-based framework for controllable color enhancement using score-based models and 3D Lookup Tables (LUTs). The core idea is to learn the color distribution of a style image and then use Langevin dynamics to transform a 3D LUT to match that distribution. The transformed LUT can then be applied to any image for color grading.

### Key Concepts

-   **Score-Based Model**: A neural network (typically an MLP) that learns the score function (gradient of the log-probability density) of a color distribution.
-   **3D LUT**: A 3D array that maps an input RGB color to an output RGB color. In this project, it's represented as a `(3, dim, dim, dim)` tensor.
-   **Langevin Dynamics**: An iterative sampling method used to generate samples from a probability distribution using its score function. Here, it is used to modify the LUT.

## Codebase Architecture

The codebase is organized into several key modules:

-   `codebase/models/toy_models.py`: Contains the definitions for the neural network models used, including `ToyMLP` and the `EnergyScore` wrapper.
-   `codebase/runner.py`: Provides the `BasicRunner` and `AnnealRunner` classes, which handle the core training and sampling loops.
-   `codebase/Exp2Runner.py`: A high-level runner class that orchestrates experiments, including data loading, model training, visualization, and evaluation.
-   `codebase/LUT.py`: Includes a suite of utility functions for working with 3D LUTs, such as creating identity LUTs, reading and writing `.cube` files, and visualization.
-   `codebase/dynamics.py`: Implements the `langevin_dynamics` function, the core of the sampling process.
-   `codebase/utils.py`: Contains miscellaneous helper functions.
-   `Demo.ipynb`: A Jupyter Notebook that serves as the primary entry point for users to experiment with the D-LUT framework.

## Development Tasks

### Adding a New Model

1.  **Define the Model**: Create a new `nn.Module` in `codebase/models/`. The model should take a color (a 3-dimensional tensor) as input and produce a score (a 3-dimensional tensor) as output.
2.  **Integrate with `model_setup`**: In `codebase/Exp2Runner.py`, update the `model_setup` method to include an option for your new model.
3.  **Update Argument Parsing**: If necessary, add new command-line arguments to `Demo.ipynb` or any other scripts to allow for the selection and configuration of your new model.

### Modifying the Training Process

1.  **Locate the Training Loop**: The main training logic is in the `train` method of the `BasicRunner` class in `codebase/runner.py`.
2.  **Adjust the Loss Function**: The loss function is the Denoising Score Matching (DSM) loss, calculated within the training loop. You can modify this to experiment with other score matching objectives.
3.  **Change the Optimizer**: The optimizer is a standard `torch.optim.Adam`. This can be swapped out for other optimizers as needed.

### Implementing a New Sampling Method

1.  **Create a New Dynamics Function**: In `codebase/dynamics.py`, you can add a new function that implements your desired sampling algorithm. It should take a score function and an initial sample as input.
2.  **Integrate with Runners**: Update the runner classes in `codebase/runner.py` and `codebase/Exp2Runner.py` to use your new sampling function.

## Best Practices

-   **Follow Existing Style**: Adhere to the existing coding style (Google Style Python Docstrings, etc.) for consistency.
-   **Document Your Code**: Add clear and concise docstrings to all new functions, classes, and methods.
-   **Use the Jupyter Notebook for Testing**: The `Demo.ipynb` notebook is an excellent tool for interactively testing new features and debugging issues.
-   **Keep Dependencies Updated**: If you add new libraries, be sure to update the `requirements.txt` file.
-   **Maintain Modularity**: Strive to keep the different components of the codebase (models, runners, utilities) loosely coupled to make the system easier to maintain and extend.
