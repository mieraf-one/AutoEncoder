# Autoencoders

## 1. Project Overview

This project investigates how much information a fully connected autoencoder can preserve when compressing handwritten digit images into smaller latent representations.

Three autoencoders are trained and compared using different bottleneck dimensions: **2, 8, and 16**.

The objective is to understand how the size of the latent representation affects image reconstruction quality and how much information is lost during compression.

## 2. Dataset

The project uses `digits_autoencoder.csv`, containing 1,797 handwritten digit images.

Each image has:
- 8 × 8 pixels.
- 64 pixel values.
- Pixel intensities ranging from 0 to 16.

The dataset is divided into fixed partitions:

| Split | Number of Images |
|---|---:|
| Training | 1,257 |
| Validation | 270 |
| Testing | 270 |
| **Total** | **1,797** |

Pixel values are normalized to the range [0, 1] by dividing each value by 16.

The `sample_id` and `split` columns are used as metadata and are excluded from model inputs.

## 3. Model Architecture

A fully connected autoencoder is implemented using PyTorch.

The model consists of two main components:

- **Encoder:** Compresses the original 64-dimensional input into a smaller latent representation.
- **Decoder:** Reconstructs the original 64-dimensional image from the latent representation.

The architecture is:

```text
Input (64)
    |
Linear (64 → 32)
    |
ReLU
    |
Linear (32 → Latent Dimension)
    |
Latent Representation
    |
Linear (Latent Dimension → 32)
    |
ReLU
    |
Linear (32 → 64)
    |
Sigmoid
    |
Reconstructed Output (64)
```

Three models are evaluated using different latent dimensions:

- 2-dimensional latent representation
- 8-dimensional latent representation
- 16-dimensional latent representation

ReLU is used as the hidden activation function, while Sigmoid is used at the output to keep reconstructed pixel values within the range [0, 1].

## 4. Experimental Setup

All three models are trained under the same experimental conditions to ensure a fair comparison.

| Configuration | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error (MSE) |
| Batch size | 64 |
| Number of epochs | 30 |
| Random seed | 42 |
| Latent dimensions | 2, 8, 16 |

Each model is initialized and trained independently from scratch.

The training set is used to update model parameters, while the validation set is used to monitor reconstruction performance and select the best checkpoint.

After training, the checkpoint with the lowest validation MSE is restored for each model.

The test set is reserved for final evaluation and is not used during training or checkpoint selection.

## 5. Results

The three autoencoders were evaluated using their best validation checkpoints.

### Quantitative Comparison

| Latent Dimension | Parameters | Best Epoch | Validation MSE | Test MSE |
|---:|---:|---:|---:|---:|
| 2 | 4,354 | 30 | 0.056460 | 0.053107 |
| 8 | 4,744 | 30 | 0.035463 | 0.032514 |
| 16 | 5,264 | 30 | 0.036584 | 0.033670 |

### Results Interpretation

- **2D:** Produced the highest reconstruction error. The small latent representation limits the information the model can preserve.
- **8D:** Achieved the lowest validation and test MSE among the three models.
- **16D:** Had more parameters and a larger latent representation than the 8D model, but achieved slightly higher reconstruction error in this experiment.

The 8D model achieved approximately **38.8% lower test MSE** than the 2D model.

Overall, the 8D representation provided the best reconstruction performance among the three tested configurations.

However, all three models selected epoch 30 as their best checkpoint. This suggests that validation loss was still improving at the end of the prescribed training period, so convergence was not established.

## 6. Visualizations

The project includes visualizations to help analyze the training process and reconstruction quality.

### 6.1 Training and Validation Loss

Learning curves show how training and validation MSE change over the 30 training epochs.

They help evaluate model learning progress and identify potential overfitting.

### 6.2 Reference Image Reconstructions

Two test images, identified by sample IDs 5 and 13, are reconstructed using all three models.

The original images are compared with their reconstructed versions to observe how different latent dimensions affect image quality.

### 6.3 Difficult Image Reconstructions

The two test images with the highest individual reconstruction errors from the 2D model are selected.

These same images are reconstructed using all three models to compare how increasing the latent dimension affects difficult reconstruction cases.
## 7. Installation

### Requirements

- Python 3.10 or later
- Jupyter Notebook or Google Colab
- PyTorch
- NumPy
- Pandas
- Matplotlib

### Install Dependencies

Clone the repository:

```bash
git clone https://github.com/mieraf-one/AutoEncoder
cd learning-without-labels
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 8. How to Run

### Option 1: Google Colab

1. Open the repository on GitHub.
2. Open `main.ipynb`.
3. Select **Open in Colab** if available, or upload the notebook to Google Colab.
4. Connect to a runtime.
5. Run the notebook cells in order.

### Option 2: Local Environment

1. Clone the repository.
2. Install the dependencies.
3. Open `main.ipynb` using Jupyter Notebook or VS Code.
4. Select your Python environment.
5. Run all notebook cells.

Make sure `digits_autoencoder.csv` is available at `dataset/digits_autoencoder.csv` relative to the notebook's working directory before execution.

## 9. Project Structure

```text
learning-without-labels/
│
├── main.ipynb
├── README.md
├── requirements.txt
│
├── dataset/
│   └── digits_autoencoder.csv
│
└── results/
    ├── loss_curves.png
    ├── reference_reconstructions.png
    └── difficult_reconstructions.png
```

## 10. Technologies Used

- **Python:** Main programming language.
- **PyTorch:** Building, training, and evaluating autoencoders.
- **NumPy:** Numerical operations.
- **Pandas:** Dataset loading and preprocessing.
- **Matplotlib:** Visualizing training curves and reconstructed images.

## 11. Conclusion

This project compares fully connected autoencoders with three different latent dimensions to investigate the relationship between representation size and reconstruction quality.

Among the tested configurations, the 8-dimensional model achieved the lowest test MSE, demonstrating that a larger latent representation does not necessarily guarantee better reconstruction performance under a fixed training setup.