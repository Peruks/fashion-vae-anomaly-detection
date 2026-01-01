"""
Project Title:
Anomaly Detection using Variational Autoencoder (VAE) on Fashion-MNIST

Purpose:
This project implements a Variational Autoencoder (VAE) to perform
unsupervised anomaly detection. The model is trained only on normal
data and uses reconstruction error to identify anomalies.

Dataset:
Fashion-MNIST (28x28 grayscale images of clothing items)

Framework:
PyTorch
"""

# -----------------------------
# Basic imports
# -----------------------------
import torch
import torch.nn as nn
import torch.optim as optim

# Dataset utilities
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Numerical utilities
import numpy as np

# -----------------------------
# Device configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# -----------------------------
# Reproducibility
# -----------------------------
torch.manual_seed(42)
np.random.seed(42)
# -----------------------------
# Data transformation
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor()  # converts image to tensor and scales pixels to [0, 1]
])
# -----------------------------
# Load Fashion-MNIST dataset
# -----------------------------
train_dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    transform=transform,
    download=True
)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")
# -----------------------------
# Define normal class
# -----------------------------
NORMAL_CLASS = 0  # T-shirt/top is treated as normal
# -----------------------------
# Filter normal data for training
# -----------------------------
train_data_normal = [
    img for img, label in train_dataset if label == NORMAL_CLASS
]

print(f"Normal training samples (class {NORMAL_CLASS}): {len(train_data_normal)}")
# -----------------------------
# DataLoader for training
# -----------------------------
BATCH_SIZE = 64

train_loader = DataLoader(
    train_data_normal,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print(f"Number of training batches: {len(train_loader)}")
# -----------------------------
# Variational Autoencoder (VAE)
# -----------------------------
class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super(VAE, self).__init__()

        # Encoder: 784 -> 400
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 400),
            nn.ReLU()
        )

        # Latent space parameters
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)

        # Decoder: latent_dim -> 784
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 28 * 28),
            nn.Sigmoid()
        )
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick:
        z = mu + std * epsilon
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    def forward(self, x):
        # Flatten image: [batch, 1, 28, 28] -> [batch, 784]
        x = x.view(-1, 28 * 28)

        # Encode
        hidden = self.encoder(x)

        # Latent distribution
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        # Sample latent vector
        z = self.reparameterize(mu, logvar)

        # Decode
        recon_x = self.decoder(z)

        return recon_x, mu, logvar
# -----------------------------
# Initialize model
# -----------------------------
model = VAE(latent_dim=20).to(device)
# -----------------------------
# Reconstruction loss
# -----------------------------
def reconstruction_loss(recon_x, x):
    """
    Measures how well the reconstructed image matches the input image.
    Binary Cross-Entropy is used because pixel values are in [0, 1].
    """
    x = x.view(-1, 28 * 28)
    return nn.functional.binary_cross_entropy(
        recon_x, x, reduction="sum"
    )
# -----------------------------
# KL divergence loss
# -----------------------------
def kl_divergence(mu, logvar):
    """
    Encourages the latent space distribution to be close to N(0, 1).
    This prevents overfitting and improves generalization.
    """
    return -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )
# -----------------------------
# ELBO loss (total VAE loss)
# -----------------------------
def elbo_loss(recon_x, x, mu, logvar):
    recon = reconstruction_loss(recon_x, x)
    kl = kl_divergence(mu, logvar)
    return recon + kl
# -----------------------------
# Training configuration
# -----------------------------
EPOCHS = 10
LEARNING_RATE = 1e-3

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
# -----------------------------
# Training loop
# -----------------------------
model.train()

epoch_losses = []

for epoch in range(EPOCHS):
    total_loss = 0

    for data in train_loader:
        data = data.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        recon_batch, mu, logvar = model(data)

        # Compute ELBO loss
        loss = elbo_loss(recon_batch, data, mu, logvar)

        # Backpropagation
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_epoch_loss = total_loss / len(train_loader.dataset)
    epoch_losses.append(avg_epoch_loss)

    print(f"Epoch [{epoch+1}/{EPOCHS}] - ELBO Loss: {avg_epoch_loss:.4f}")
# -----------------------------
# Evaluation mode
# -----------------------------
model.eval()
# -----------------------------
# Reconstruction error function
# -----------------------------
def reconstruction_error(recon_x, x):
    x = x.view(-1, 28 * 28)
    return torch.mean((recon_x - x) ** 2, dim=1)
# -----------------------------
# Reconstruction error on normal training data
# -----------------------------
normal_errors = []

with torch.no_grad():
    for data in train_loader:
        data = data.to(device)
        recon, _, _ = model(data)
        errors = reconstruction_error(recon, data)
        normal_errors.extend(errors.cpu().numpy())
# -----------------------------
# Anomaly threshold definition
# -----------------------------
normal_errors = np.array(normal_errors)

threshold = normal_errors.mean() + 2 * normal_errors.std()

print(f"Anomaly threshold: {threshold:.6f}")
# -----------------------------
# Anomaly detection on test dataset
# -----------------------------
test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False
)

anomaly_count = 0
normal_count = 0

with torch.no_grad():
    for img, label in test_loader:
        img = img.to(device)

        recon, _, _ = model(img)
        err = reconstruction_error(recon, img).item()

        if err > threshold:
            anomaly_count += 1
        else:
            normal_count += 1

total_test_samples = anomaly_count + normal_count

print(f"Total test samples: {total_test_samples}")
print(f"Detected anomalies: {anomaly_count}")
print(f"Detected normal samples: {normal_count}")
