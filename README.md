# D-LUT: A Framework for Controllable Color Enhancement

This repository contains the official PyTorch implementation of the D-LUT method, a novel framework for precise and controllable color enhancement in images. D-LUT leverages score-based models and Langevin dynamics to manipulate 3D Lookup Tables (LUTs), enabling a wide range of artistic and corrective color transformations.

## Key Features

- **Controllable Color Enhancement**: Go beyond one-size-fits-all filters. D-LUT allows for fine-grained control over color adjustments, enabling targeted and artistic enhancements.
- **Score-Based Modeling**: At its core, D-LUT uses a score-based model to learn the color distribution of a style image. This allows for robust and flexible color transformations.
- **Langevin Dynamics**: The color transformation is achieved by applying Langevin dynamics to a 3D LUT, guided by the learned score function. This process gradually shifts the colors of an image to match the desired style.
- **Versatile Applications**: D-LUT is not limited to style transfer. It can be used for a variety of tasks, including color correction, harmonization, and creative filtering.

## How It Works

The D-LUT framework operates in two main stages:

1.  **Score Model Training**: A score-based model, typically an MLP, is trained on the color distribution of a target style image. The model learns to predict the score, or the gradient of the log-probability density, of the color distribution.

2.  **LUT Transformation**: An identity 3D LUT is iteratively modified using Langevin dynamics. In each step, the score function guides the transformation, "pulling" the LUT's colors toward the learned color distribution of the style image.

The resulting transformed LUT can then be applied to any content image to achieve the desired color enhancement.

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch and torchvision
- NumPy
- Pillow
- Matplotlib
- Plotly
- PyYAML (listed as ``yaml`` in ``requirements.txt``)
- TensorBoard (for ``SummaryWriter`` logging)

### Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/<your-account>/D-LUT.git
    cd D-LUT
    ```

2.  **Install the required packages:**

    ```bash
    pip install -r requirements.txt
    ```

### Basic Usage

The primary way to use this codebase is through the `Demo.ipynb` notebook. This interactive notebook provides a step-by-step guide to:

1.  **Training a Score Model**: Learn how to train a score-based model on a style image of your choice.
2.  **Transforming a LUT**: See how Langevin dynamics are used to create a stylized 3D LUT.
3.  **Applying the LUT**: Apply the transformed LUT to a content image to see the final result.

For more advanced usage, the `codebase/Exp2Runner.py` script provides a command-line interface for running experiments and can be customized for batch processing and different model configurations.

## The Codebase

The repository is organized as follows:

-   `codebase/`: Contains the core source code.
    -   `models/toy_models.py`: Defines the neural network models, including `ToyMLP` and the `EnergyScore` wrapper used for energy-based training.
    -   `runner.py`: Includes classes for running training and inference, such as `BasicRunner`, `AnnealRunner`, and `BasicEnergyRunner`.
    -   `Exp2Runner.py`: A comprehensive runner for managing experiments end to end (dataset creation, training, evaluation, visualization, and export).
    -   `LUT.py`: Provides utilities for creating, reading, saving, and visualizing 3D LUTs as well as applying them via trilinear interpolation.
    -   `dynamics.py`: Implements the plain Langevin dynamics update used by the runners.
    -   `utils.py`: Contains helper functions for working with images and configuration namespaces.
-   `Imgs/`: A directory for sample style and content images.
-   `LUT/`: A directory for saving and loading `.cube` files.
-   `Log/`: The default directory for logs and experiment outputs.
-   `Demo.ipynb`: An interactive Jupyter Notebook for demonstrating the D-LUT framework.

### Module cheat sheet

To make navigation easier, the most commonly used entry points are summarised below:

- `Exp2Runner.Exp2Runner`
  - `train`: launches score-model training and optionally persists checkpoints.
  - `visualization`: runs Langevin sampling on both images and LUTs while populating `self.image_list`/`self.lut_list` and logging everything to TensorBoard.
  - `save_for_eval` and `vis_and_save`: export stylised content along with run metadata for later inspection.
- `runner.BasicRunner`
  - `train`: shared DSM training loop for score networks.
  - `langevin_dynamics`: core sampler used by both image and LUT pipelines.
- `LUT.trilinear`: applies a LUT to a batch of images represented in the `[-1, 1]` range.

Each function and method in these modules carries a detailed docstring with tensor shape expectations and side effects to aid code navigation.

## Citation

If you find this work useful in your research, please consider citing our paper:

```
@inproceedings{d-lut2025,
  title={D-LUT: A Framework for Controllable Color Enhancement},
  author={Your Name(s)},
  booktitle={Winter Conference on Applications of Computer Vision (WACV)},
  year={2025}
}
```

## License

This project is licensed under the MIT License. See the `LICENSE.md` file for more details.
