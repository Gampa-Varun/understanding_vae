import math
from copy import deepcopy
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from dataset import generate_synthetic_benchmark


device = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_float32_matmul_precision("high")


class VAE(nn.Module):
	"""Basic MLP VAE with a diagonal Gaussian approximate posterior."""

	def __init__(
		self,
		input_dim: int = 32,
		latent_dim: int = 2,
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
		self.mu_layer = nn.Linear(previous_dim, latent_dim)
		self.logvar_layer = nn.Linear(previous_dim, latent_dim)

		decoder_layers = []
		previous_dim = latent_dim
		for width in reversed(hidden_dims):
			decoder_layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
			previous_dim = width
		decoder_layers.append(nn.Linear(previous_dim, input_dim))
		self.decoder = nn.Sequential(*decoder_layers)

		self.input_dim = input_dim
		self.latent_dim = latent_dim

	def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		if x.shape[-1] != self.input_dim:
			raise ValueError(
				f"Expected input with {self.input_dim} features, got {x.shape[-1]}"
			)
		hidden = self.encoder(x)
		return self.mu_layer(hidden), self.logvar_layer(hidden)

	@staticmethod
	def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
		std = torch.exp(0.5 * logvar)
		return mu + std * torch.randn_like(std)

	def decode(self, z: torch.Tensor) -> torch.Tensor:
		return self.decoder(z)

	def forward(
		self, x: torch.Tensor
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		mu, logvar = self.encode(x)
		z = self.reparameterize(mu, logvar)
		reconstruction = self.decode(z)
		return reconstruction, mu, logvar


def vae_loss(
	reconstruction: torch.Tensor,
	target: torch.Tensor,
	mu: torch.Tensor,
	logvar: torch.Tensor,
	observation_std: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Return mean negative ELBO, Gaussian reconstruction NLL, and KL(q || N(0,I))."""
	if observation_std <= 0:
		raise ValueError("observation_std must be positive")

	# The data generator adds independent Gaussian noise with std=0.1 to x.
	# Include the Gaussian likelihood's normalization constant for comparable NLLs.
	residual = (target - reconstruction) / observation_std
	constant = math.log(observation_std) + 0.5 * math.log(2.0 * math.pi)
	reconstruction_nll = (
		0.5 * residual.square() + constant
	).sum(dim=-1).mean()

	# Analytic KL from the diagonal encoder posterior to a standard Normal prior.
	kl = -0.5 * (
		1.0 + logvar - mu.square() - logvar.exp()
	).sum(dim=-1).mean()

	return reconstruction_nll + kl, reconstruction_nll, kl


def run_epoch(
	model: VAE,
	data_loader: DataLoader,
	device: str,
	observation_std: float,
	optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
	"""Run one training or evaluation epoch and return example-weighted losses."""
	training = optimizer is not None
	model.train(training)
	totals = {"loss": 0.0, "reconstruction_nll": 0.0, "kl": 0.0}
	sample_count = 0

	for batch in data_loader:
		x = batch["x"].to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)

		with torch.set_grad_enabled(training):
			reconstruction, mu, logvar = model(x)
			loss, reconstruction_nll, kl = vae_loss(
				reconstruction, x, mu, logvar, observation_std
			)
			if training:
				loss.backward()
				optimizer.step()

		batch_size = x.shape[0]
		sample_count += batch_size
		totals["loss"] += loss.item() * batch_size
		totals["reconstruction_nll"] += reconstruction_nll.item() * batch_size
		totals["kl"] += kl.item() * batch_size

	if sample_count == 0:
		raise ValueError("data_loader produced no batches")
	return {name: value / sample_count for name, value in totals.items()}


def fit_vae(
	model: VAE,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	test_loader: DataLoader,
	*,
	device: str,
	learning_rate: float = 1e-3,
	observation_std: float = 0.1,
	epochs: int = 100,
	patience: int = 15,
) -> tuple[list[dict[str, dict[str, float]]], int, dict[str, float]]:
	"""Train with AdamW, select by validation ELBO, and evaluate test once."""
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
			model, train_loader, device, observation_std, optimizer
		)
		validation_metrics = run_epoch(
			model, validation_loader, device, observation_std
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
				f"validation loss {validation_metrics['loss']:.3f}"
			)
		if stale_epochs >= patience:
			print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
			break

	if best_state is None:
		raise RuntimeError("Training did not produce a validation checkpoint")
	model.load_state_dict(best_state)
	test_metrics = run_epoch(model, test_loader, device, observation_std)
	return history, best_epoch, test_metrics


@torch.no_grad()
def generate_vae_samples(
	model: VAE,
	num_samples: int,
	*,
	device: str,
	observation_std: float,
) -> torch.Tensor:
	"""Draw z ~ N(0,I), decode it, then sample the Gaussian observation likelihood."""
	if num_samples <= 0 or observation_std <= 0:
		raise ValueError("num_samples and observation_std must be positive")
	model.eval()
	z = torch.randn(num_samples, model.latent_dim, device=device)
	x_mean = model.decode(z)
	return x_mean + observation_std * torch.randn_like(x_mean)


def save_2d_generation_plot(
	real_data: torch.Tensor,
	real_labels: torch.Tensor,
	generated_data: torch.Tensor,
	output_path: Path,
	real_title: str = "Held-out real data",
	generated_title: str = "VAE prior samples",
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

	model = VAE(input_dim=32, latent_dim=2).to(device)
	_, best_epoch, test_metrics = fit_vae(
		model,
		train_loader,
		validation_loader,
		test_loader,
		device=device,
		learning_rate=1e-3,
		observation_std=0.1,
	)
	print(f"Best validation epoch: {best_epoch}")
	print(f"Test loss: {test_metrics['loss']:.3f}")
	print(f"Test reconstruction NLL: {test_metrics['reconstruction_nll']:.3f}")
	print(f"Test KL: {test_metrics['kl']:.3f}")

	# Generate 32D observations from the trained VAE prior and compare them in
	# the PCA basis fitted only on the real 32D training observations.
	generated_32d = generate_vae_samples(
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
	pca_plot_path = Path(__file__).with_name("vae_32d_pca_generation.png")
	save_2d_generation_plot(
		real_32d_projected,
		real_32d_test.k_true,
		generated_32d_projected,
		pca_plot_path,
		real_title="Held-out real 32D data (PCA)",
		generated_title="VAE-generated 32D data (PCA)",
	)
	print(f"PCA first-two-component variance ratio: {explained_ratio:.3f}")
	print(f"Saved 32D PCA comparison plot to: {pca_plot_path}")

	# Train the same architecture on the direct 2D diagnostic view.
	print("\nTraining the VAE on direct 2D observations...")
	train_loader_2d, validation_loader_2d, test_loader_2d = make_loaders(
		benchmark, "direct", alpha_key, batch_size
	)
	model_2d = VAE(input_dim=2, latent_dim=2).to(device)
	_, best_epoch_2d, test_metrics_2d = fit_vae(
		model_2d,
		train_loader_2d,
		validation_loader_2d,
		test_loader_2d,
		device=device,
		learning_rate=1e-3,
		# The direct view has no added data noise; 0.1 is the decoder likelihood
		# standard deviation used to smooth its reconstruction distribution.
		observation_std=0.1,
	)
	print(f"Best 2D validation epoch: {best_epoch_2d}")
	print(f"2D test loss: {test_metrics_2d['loss']:.3f}")

	generated_2d = generate_vae_samples(
		model_2d,
		5_000,
		device=device,
		observation_std=0.1,
	)
	real_2d_test = benchmark["direct"][alpha_key]["test"]
	plot_path = Path(__file__).with_name("vae_2d_generation.png")
	save_2d_generation_plot(
		real_2d_test.x,
		real_2d_test.k_true,
		generated_2d,
		plot_path,
	)
	print(f"Saved real-versus-generated 2D plot to: {plot_path}")


if __name__ == "__main__":
	main()




# # Temporary dataset inspection before implementing the VAE.
# benchmark = generate_synthetic_benchmark(seed=0)
# alpha_key = "alpha_0.5"

# direct_train = benchmark["direct"][alpha_key]["train"]
# nonlinear_train = benchmark["nonlinear"][alpha_key]["train"]

# train_loader = DataLoader(nonlinear_train, batch_size=64, shuffle=False)
# batch = next(iter(train_loader))

# # The nonlinear observation is the primary input for the first VAE: one sample
# # has 32 features, so the encoder input dimension is 32.
# encoder_input_dim = batch["x"].shape[-1]
# direct_input_dim = direct_train.x.shape[-1]

# print(f"Direct training observations: {tuple(direct_train.x.shape)}")
# print(f"Nonlinear training observations: {tuple(nonlinear_train.x.shape)}")
# print(f"One nonlinear batch: {tuple(batch['x'].shape)}")
# print(f"Encoder input dimension (nonlinear): {encoder_input_dim}")
# print(f"Encoder input dimension (direct diagnostic): {direct_input_dim}")
# print(f"Example batch fields: {list(batch.keys())}")
# print(f"Example category labels: {batch['k_true'][:10].tolist()}")

# vae = VAE(input_dim=encoder_input_dim, latent_dim=2).to(device)
# reconstruction, mu, logvar = vae(batch["x"].to(device))
# print(f"VAE reconstruction batch: {tuple(reconstruction.shape)}")
# print(f"VAE posterior mean/log-variance: {tuple(mu.shape)} / {tuple(logvar.shape)}")

# # Left: inspect the known 2D latent structure. Right: inspect one actual 32D
# # observation that will be passed to the encoder.
# fig, axes = plt.subplots(1, 2, figsize=(12, 5))
# latent = direct_train.z_true[:2_000]
# labels = direct_train.k_true[:2_000]
# scatter = axes[0].scatter(
# 	latent[:, 0], latent[:, 1], c=labels, cmap="tab10", s=8, alpha=0.6
# )
# axes[0].set_title(f"Ground-truth 2D latents ({alpha_key})")
# axes[0].set_xlabel("$z_1$")
# axes[0].set_ylabel("$z_2$")
# axes[0].axis("equal")
# fig.colorbar(scatter, ax=axes[0], label="Ground-truth category")

# axes[1].bar(range(encoder_input_dim), batch["x"][0].numpy())
# axes[1].set_title("One nonlinear observation (32 features)")
# axes[1].set_xlabel("Feature index")
# axes[1].set_ylabel("Feature value")

# fig.tight_layout()
# preview_path = Path(__file__).with_name("dataset_preview.png")
# fig.savefig(preview_path, dpi=150, bbox_inches="tight")
# plt.close(fig)
# print(f"Saved dataset preview to: {preview_path}")


