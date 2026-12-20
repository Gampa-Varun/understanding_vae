import math
from copy import deepcopy
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from dataset import generate_synthetic_benchmark


device = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_float32_matmul_precision("high")


class VectorQuantizer(nn.Module):
	"""Map each encoder vector to its nearest learned codebook vector."""

	def __init__(
		self,
		num_codes: int,
		code_dim: int,
	) -> None:
		super().__init__()
		if num_codes <= 0 or code_dim <= 0:
			raise ValueError("num_codes and code_dim must be positive")

		self.num_codes = num_codes
		self.code_dim = code_dim

		# Each row is one learnable code vector: shape [num_codes, code_dim].
		self.embedding = nn.Embedding(num_codes, code_dim)
		nn.init.uniform_(self.embedding.weight, -1.0 / num_codes, 1.0 / num_codes)

	def forward(
		self, encoder_vectors: torch.Tensor
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		if encoder_vectors.ndim != 2 or encoder_vectors.shape[1] != self.code_dim:
			raise ValueError(
				f"Expected encoder vectors shaped [batch, {self.code_dim}], "
				f"got {tuple(encoder_vectors.shape)}"
			)

		# Compute every encoder-vector/code-vector squared Euclidean distance.
		# Result shape is [batch_size, num_codes].
		encoder_squared = encoder_vectors.square().sum(dim=1, keepdim=True)
		codebook_squared = self.embedding.weight.square().sum(dim=1).unsqueeze(0)
		distances = encoder_squared - 2 * encoder_vectors @ self.embedding.weight.T
		distances = distances + codebook_squared

		# Hard assignment: each encoder vector selects exactly one nearest code.
		code_indices = distances.argmin(dim=1)
		quantized_vectors = self.embedding(code_indices)

		# Codebook loss moves the selected embeddings toward detached encoder outputs.
		codebook_loss = F.mse_loss(quantized_vectors, encoder_vectors.detach())

		# Commitment loss encourages encoder outputs to stay near their selected codes.
		commitment_loss = F.mse_loss(encoder_vectors, quantized_vectors.detach())

		# Straight-through estimator: forward uses quantized vectors, while the
		# reconstruction gradient is copied directly back to the encoder vectors.
		quantized_for_decoder = encoder_vectors + (
			quantized_vectors - encoder_vectors
		).detach()

		return (
			quantized_for_decoder,
			code_indices,
			codebook_loss,
			commitment_loss,
		)


class VQVAE(nn.Module):
	"""MLP VQ-VAE with a deterministic encoder and a learned vector codebook."""

	def __init__(
		self,
		input_dim: int = 32,
		latent_dim: int = 2,
		num_codes: int = 5,
		hidden_dims: Sequence[int] = (128, 64),
	) -> None:
		super().__init__()
		hidden_dims = tuple(hidden_dims)
		if input_dim <= 0 or latent_dim <= 0 or not hidden_dims:
			raise ValueError("input_dim, latent_dim, and hidden_dims must be positive")
		if any(width <= 0 for width in hidden_dims):
			raise ValueError("All hidden layer widths must be positive")

		encoder_layers = []
		previous_dim = input_dim
		for width in hidden_dims:
			encoder_layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
			previous_dim = width
		self.encoder = nn.Sequential(*encoder_layers)
		self.encoder_output = nn.Linear(previous_dim, latent_dim)

		# The codebook turns the continuous encoder output into a discrete code.
		self.codebook = VectorQuantizer(num_codes=num_codes, code_dim=latent_dim)

		decoder_layers = []
		previous_dim = latent_dim
		for width in reversed(hidden_dims):
			decoder_layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
			previous_dim = width
		decoder_layers.append(nn.Linear(previous_dim, input_dim))
		self.decoder = nn.Sequential(*decoder_layers)

		self.input_dim = input_dim
		self.latent_dim = latent_dim
		self.num_codes = num_codes

	def encode(self, x: torch.Tensor) -> torch.Tensor:
		if x.shape[-1] != self.input_dim:
			raise ValueError(
				f"Expected input with {self.input_dim} features, got {x.shape[-1]}"
			)
		hidden = self.encoder(x)
		return self.encoder_output(hidden)

	def decode(self, z: torch.Tensor) -> torch.Tensor:
		return self.decoder(z)

	def forward(
		self, x: torch.Tensor
	) -> tuple[
		torch.Tensor,
		torch.Tensor,
		torch.Tensor,
		torch.Tensor,
		torch.Tensor,
		torch.Tensor,
	]:
		encoder_vectors = self.encode(x)
		(
			quantized_for_decoder,
			code_indices,
			codebook_loss,
			commitment_loss,
		) = self.codebook(encoder_vectors)
		reconstruction = self.decode(quantized_for_decoder)
		return (
			reconstruction,
			encoder_vectors,
			quantized_for_decoder,
			code_indices,
			codebook_loss,
			commitment_loss,
		)


def vq_vae_loss(
	reconstruction: torch.Tensor,
	target: torch.Tensor,
	codebook_loss: torch.Tensor,
	commitment_loss: torch.Tensor,
	commitment_beta: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Combine reconstruction, codebook, and commitment losses.

	Total = reconstruction MSE + codebook loss + beta * commitment loss.
	"""
	if commitment_beta < 0:
		raise ValueError("commitment_beta must be non-negative")

	# These are continuous feature vectors, so use MSE rather than binary
	# cross-entropy. Mean reduction keeps the reconstruction and VQ penalties
	# on a comparable scale for this initial baseline.
	reconstruction_loss = F.mse_loss(reconstruction, target, reduction="mean")

	# The codebook loss updates selected code vectors toward encoder outputs.
	# The commitment term (weighted by beta) keeps encoder outputs near those codes.
	total_loss = (
		reconstruction_loss + codebook_loss + commitment_beta * commitment_loss
	)

	return total_loss, reconstruction_loss, codebook_loss, commitment_loss


def run_epoch(
	model: VQVAE,
	data_loader: DataLoader,
	device: str,
	commitment_beta: float,
	optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
	"""Run one epoch and return sample-weighted VQ-VAE loss components."""
	training = optimizer is not None
	model.train(training)
	totals = {
		"loss": 0.0,
		"reconstruction_loss": 0.0,
		"codebook_loss": 0.0,
		"commitment_loss": 0.0,
	}
	sample_count = 0

	for batch in data_loader:
		x = batch["x"].to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)

		with torch.set_grad_enabled(training):
			(
				reconstruction,
				_encoder_vectors,
				_quantized_vectors,
				_code_indices,
				codebook_loss,
				commitment_loss,
			) = model(x)
			loss, reconstruction_loss, codebook_loss, commitment_loss = vq_vae_loss(
				reconstruction,
				x,
				codebook_loss,
				commitment_loss,
				commitment_beta,
			)
			if training:
				loss.backward()
				optimizer.step()

		batch_size = x.shape[0]
		sample_count += batch_size
		totals["loss"] += loss.item() * batch_size
		totals["reconstruction_loss"] += reconstruction_loss.item() * batch_size
		totals["codebook_loss"] += codebook_loss.item() * batch_size
		totals["commitment_loss"] += commitment_loss.item() * batch_size

	if sample_count == 0:
		raise ValueError("data_loader produced no batches")
	return {name: value / sample_count for name, value in totals.items()}


def fit_vqvae(
	model: VQVAE,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	test_loader: DataLoader,
	*,
	device: str,
	learning_rate: float = 1e-3,
	commitment_beta: float = 0.25,
	epochs: int = 100,
	patience: int = 15,
) -> tuple[list[dict[str, dict[str, float]]], int, dict[str, float]]:
	"""Train with AdamW, select by validation loss, and evaluate test once."""
	if learning_rate <= 0 or epochs <= 0 or patience <= 0:
		raise ValueError("learning_rate, epochs, and patience must be positive")

	optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
	history = []
	best_validation_loss = float("inf")
	best_state = None
	best_epoch = 0
	stale_epochs = 0

	for epoch in range(1, epochs + 1):
		train_metrics = run_epoch(
			model,
			train_loader,
			device,
			commitment_beta,
			optimizer,
		)
		validation_metrics = run_epoch(
			model,
			validation_loader,
			device,
			commitment_beta,
		)
		history.append({"train": train_metrics, "validation": validation_metrics})

		if validation_metrics["loss"] < best_validation_loss:
			best_validation_loss = validation_metrics["loss"]
			best_state = deepcopy(model.state_dict())
			best_epoch = epoch
			stale_epochs = 0
		else:
			stale_epochs += 1

		if epoch == 1 or epoch % 10 == 0:
			print(
				f"Epoch {epoch:03d} | "
				f"train loss {train_metrics['loss']:.3f} | "
				f"validation loss {validation_metrics['loss']:.3f} | "
				f"train codebook {train_metrics['codebook_loss']:.4f} | "
				f"train commitment {train_metrics['commitment_loss']:.4f}"
			)
		if stale_epochs >= patience:
			print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
			break

	if best_state is None:
		raise RuntimeError("Training did not produce a validation checkpoint")
	model.load_state_dict(best_state)
	test_metrics = run_epoch(
		model, test_loader, device, commitment_beta
	)
	return history, best_epoch, test_metrics


@torch.no_grad()
def generate_vqvae_samples(
	model: VQVAE,
	num_samples: int,
	*,
	device: str,
	observation_std: float,
) -> torch.Tensor:
	"""Sample code indices uniformly, decode their vectors, and add output noise.

	This uses a simple uniform categorical prior as a first demonstration. A
	full VQ-VAE generation pipeline would learn a prior over code indices.
	"""
	if num_samples <= 0 or observation_std <= 0:
		raise ValueError("num_samples and observation_std must be positive")
	model.eval()
	code_indices = torch.randint(model.num_codes, (num_samples,), device=device)
	code_vectors = model.codebook.embedding(code_indices)
	x_mean = model.decode(code_vectors)
	return x_mean + observation_std * torch.randn_like(x_mean)


def save_2d_generation_plot(
	real_data: torch.Tensor,
	real_labels: torch.Tensor,
	generated_data: torch.Tensor,
	output_path: Path,
	real_title: str = "Held-out real data",
	generated_title: str = "VQ-VAE codebook samples",
) -> None:
	"""Save a visual comparison of held-out 2D data and prior-generated points."""
	real_data = real_data.detach().cpu()
	real_labels = real_labels.detach().cpu()
	generated_data = generated_data.detach().cpu()
	combined = torch.cat((real_data, generated_data), dim=0)
	axis_min = combined.min(dim=0).values
	axis_max = combined.max(dim=0).values
	padding = 0.05 * (axis_max - axis_min).clamp_min(1e-6)

	fig, axes = plt.subplots(1, 2, figsize=(11, 5))
	real_scatter = axes[0].scatter(
		real_data[:, 0],
		real_data[:, 1],
		c=real_labels,
		cmap="tab10",
		s=9,
		alpha=0.65,
	)
	axes[0].set_title(real_title)
	fig.colorbar(real_scatter, ax=axes[0], label="Ground-truth category")

	axes[1].scatter(
		generated_data[:, 0],
		generated_data[:, 1],
		color="tab:blue",
		s=9,
		alpha=0.5,
	)
	axes[1].set_title(generated_title)

	for axis in axes:
		axis.set_xlabel("Feature 1")
		axis.set_ylabel("Feature 2")
		axis.set_xlim(axis_min[0] - padding[0], axis_max[0] + padding[0])
		axis.set_ylim(axis_min[1] - padding[1], axis_max[1] + padding[1])
		axis.set_aspect("equal", adjustable="box")

	fig.tight_layout()
	fig.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close(fig)


def fit_pca_2d(reference_data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
	"""Fit a two-component PCA basis, returning mean, components, and variance ratio."""
	reference_data = reference_data.detach().cpu().to(torch.float64)
	if reference_data.ndim != 2 or reference_data.shape[1] < 2:
		raise ValueError("reference_data must have shape (n_samples, n_features>=2)")
	if reference_data.shape[0] < 2:
		raise ValueError("PCA requires at least two reference samples")

	mean = reference_data.mean(dim=0)
	centered = reference_data - mean
	_, singular_values, right_vectors = torch.linalg.svd(centered, full_matrices=False)
	components = right_vectors[:2].T.contiguous()
	variance_ratio = (
		singular_values[:2].square().sum() / singular_values.square().sum()
	).item()
	return mean, components, variance_ratio


def apply_pca_2d(
	data: torch.Tensor, mean: torch.Tensor, components: torch.Tensor
) -> torch.Tensor:
	"""Project data using a PCA mean and basis fitted on reference data."""
	return (data.detach().cpu().to(mean.dtype) - mean) @ components


def make_loaders(
	benchmark: dict,
	view: str,
	alpha_key: str,
	batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
	return (
		DataLoader(
			benchmark[view][alpha_key]["train"],
			batch_size=batch_size,
			shuffle=True,
		),
		DataLoader(
			benchmark[view][alpha_key]["validation"],
			batch_size=batch_size,
			shuffle=False,
		),
		DataLoader(
			benchmark[view][alpha_key]["test"],
			batch_size=batch_size,
			shuffle=False,
		),
	)


def main() -> None:
	torch.manual_seed(0)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(0)

	# Start with one medium-variability condition and the nonlinear 32D view.
	benchmark = generate_synthetic_benchmark(seed=0)
	alpha_key = "alpha_0.5"
	batch_size = 128
	train_loader, validation_loader, test_loader = make_loaders(
		benchmark, "nonlinear", alpha_key, batch_size
	)

	model = VQVAE(input_dim=32, latent_dim=2, num_codes=5).to(device)
	_, best_epoch, test_metrics = fit_vqvae(
		model,
		train_loader,
		validation_loader,
		test_loader,
		device=device,
		learning_rate=1e-3,
		commitment_beta=0.25,
	)
	print(f"Best validation epoch: {best_epoch}")
	print(f"Test loss: {test_metrics['loss']:.3f}")
	print(f"Test reconstruction MSE: {test_metrics['reconstruction_loss']:.5f}")
	print(f"Test codebook loss: {test_metrics['codebook_loss']:.4f}")
	print(f"Test commitment loss: {test_metrics['commitment_loss']:.4f}")

	# For a first generation demo, choose code indices from a uniform categorical
	# prior and decode their codebook vectors. A learned prior can replace this later.
	generated_32d = generate_vqvae_samples(
		model,
		5_000,
		device=device,
		observation_std=0.1,
	)
	real_32d_train = benchmark["nonlinear"][alpha_key]["train"]
	real_32d_test = benchmark["nonlinear"][alpha_key]["test"]
	pca_mean, pca_components, explained_ratio = fit_pca_2d(real_32d_train.x)
	real_32d_projected = apply_pca_2d(
		real_32d_test.x, pca_mean, pca_components
	)
	generated_32d_projected = apply_pca_2d(
		generated_32d, pca_mean, pca_components
	)
	pca_plot_path = Path(__file__).with_name("vq_vae_32d_pca_generation.png")
	save_2d_generation_plot(
		real_32d_projected,
		real_32d_test.k_true,
		generated_32d_projected,
		pca_plot_path,
		real_title="Held-out real 32D data (PCA)",
		generated_title="VQ-VAE-generated 32D data (PCA)",
	)
	print(f"PCA first-two-component variance ratio: {explained_ratio:.3f}")
	print(f"Saved 32D PCA comparison plot to: {pca_plot_path}")

	# Train the same VQ-VAE on the direct 2D diagnostic view as well.
	print("\nTraining the VQ-VAE on direct 2D observations...")
	train_loader_2d, validation_loader_2d, test_loader_2d = make_loaders(
		benchmark, "direct", alpha_key, batch_size
	)
	model_2d = VQVAE(input_dim=2, latent_dim=2, num_codes=5).to(device)
	_, best_epoch_2d, test_metrics_2d = fit_vqvae(
		model_2d,
		train_loader_2d,
		validation_loader_2d,
		test_loader_2d,
		device=device,
		learning_rate=1e-3,
		commitment_beta=0.25,
	)
	print(f"Best 2D validation epoch: {best_epoch_2d}")
	print(f"2D test loss: {test_metrics_2d['loss']:.3f}")

	generated_2d = generate_vqvae_samples(
		model_2d,
		5_000,
		device=device,
		observation_std=0.1,
	)
	real_2d_test = benchmark["direct"][alpha_key]["test"]
	plot_path = Path(__file__).with_name("vq_vae_2d_generation.png")
	save_2d_generation_plot(
		real_2d_test.x,
		real_2d_test.k_true,
		generated_2d,
		plot_path,
	)
	print(f"Saved real-versus-generated 2D plot to: {plot_path}")


if __name__ == "__main__":
	main()


