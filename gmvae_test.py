"""Gaussian-mixture-prior VAE (GMVAE) for the synthetic benchmark.

This is the full-mixture baseline: it uses the probability of every mixture
component, rather than assigning each observation to one component.
"""

import argparse
import math
from copy import deepcopy
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans

from dataset import generate_synthetic_benchmark


device = "cuda" if torch.cuda.is_available() else "cpu"
LOG_2PI = math.log(2.0 * math.pi)


class GMVAE(nn.Module):
	"""VAE whose latent prior is a uniform mixture of trainable diagonal Gaussians."""

	def __init__(
		self,
		input_dim: int = 32,
		latent_dim: int = 2,
		num_components: int = 5,
		hidden_dims: Sequence[int] = (128, 64),
	) -> None:
		super().__init__()
		hidden_dims = tuple(hidden_dims)
		if input_dim <= 0 or latent_dim <= 0 or num_components <= 0:
			raise ValueError("input_dim, latent_dim, and num_components must be positive")
		if not hidden_dims or any(width <= 0 for width in hidden_dims):
			raise ValueError("hidden_dims must contain positive layer widths")

		# Encoder body: x -> feature vector h.
		encoder_layers = []
		previous_dim = input_dim
		for width in hidden_dims:
			encoder_layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
			previous_dim = width
		self.encoder = nn.Sequential(*encoder_layers)

		# The encoder outputs q_phi(z|x) = Normal(mu, diag(exp(logvar))).
		self.posterior_mu = nn.Linear(previous_dim, latent_dim)
		self.posterior_logvar = nn.Linear(previous_dim, latent_dim)

		# Decoder maps a sampled latent vector back to the observation space.
		decoder_layers = []
		previous_dim = latent_dim
		for width in reversed(hidden_dims):
			decoder_layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
			previous_dim = width
		decoder_layers.append(nn.Linear(previous_dim, input_dim))
		self.decoder = nn.Sequential(*decoder_layers)

		# Mixture prior parameters. Row k contains component k's diagonal Gaussian.
		self.prior_means = nn.Parameter(0.05 * torch.randn(num_components, latent_dim))
		self.prior_logvars = nn.Parameter(torch.zeros(num_components, latent_dim))
		self.input_dim = input_dim
		self.latent_dim = latent_dim
		self.num_components = num_components

	def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		"""Return the encoder posterior's mean and log-variance."""
		if x.shape[-1] != self.input_dim:
			raise ValueError(
				f"Expected input with {self.input_dim} features, got {x.shape[-1]}"
			)
		hidden = self.encoder(x)
		mu = self.posterior_mu(hidden)
		# Clamping prevents exp(logvar) from overflowing early in training.
		logvar = self.posterior_logvar(hidden).clamp(min=-12.0, max=12.0)
		return mu, logvar

	@staticmethod
	def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
		"""Sample z while keeping gradients flowing through mu and log-variance."""
		std = torch.exp(0.5 * logvar)
		epsilon = torch.randn_like(std)
		return mu + std * epsilon

	def decode(self, z: torch.Tensor) -> torch.Tensor:
		return self.decoder(z)

	def log_prob_under_mixture(self, z: torch.Tensor) -> torch.Tensor:
		"""Compute log p(z) = log sum_k (1/K) Normal(z; mean_k, cov_k)."""
		# Add a component axis: z [B,D] -> [B,1,D], prior params [K,D] -> [1,K,D].
		z_by_component = z.unsqueeze(1)
		means = self.prior_means.unsqueeze(0)
		logvars = self.prior_logvars.clamp(min=-12.0, max=12.0).unsqueeze(0)

		# Diagonal-Gaussian log probability for every sample/component pair: [B,K].
		component_log_probs = -0.5 * (
			LOG_2PI
			+ logvars
			+ (z_by_component - means).square() * torch.exp(-logvars)
		).sum(dim=-1)

		# Fixed uniform mixture weights: log pi_k = -log(K).
		log_uniform_weight = -math.log(self.num_components)
		return torch.logsumexp(component_log_probs + log_uniform_weight, dim=1)

	def monte_carlo_kl(
		self,
		z: torch.Tensor,
		posterior_mu: torch.Tensor,
		posterior_logvar: torch.Tensor,
	) -> torch.Tensor:
		"""Estimate KL(q_phi(z|x) || p(z)) with the sampled z."""
		# log q_phi(z|x), using the diagonal Gaussian encoder posterior.
		log_q = -0.5 * (
			LOG_2PI
			+ posterior_logvar
			+ (z - posterior_mu).square() * torch.exp(-posterior_logvar)
		).sum(dim=-1)

		# The full mixture density uses all components via log-sum-exp.
		log_p = self.log_prob_under_mixture(z)

		# E_q[log q - log p] is the KL; this is a one-sample Monte Carlo estimate.
		return (log_q - log_p).mean()

	def forward(
		self, x: torch.Tensor
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		posterior_mu, posterior_logvar = self.encode(x)
		z = self.reparameterize(posterior_mu, posterior_logvar)
		reconstruction = self.decode(z)
		return reconstruction, posterior_mu, posterior_logvar, z


def gmvae_loss(
	model: GMVAE,
	target: torch.Tensor,
	reconstruction: torch.Tensor,
	posterior_mu: torch.Tensor,
	posterior_logvar: torch.Tensor,
	z: torch.Tensor,
	*,
	observation_std: float = 0.1,
	beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Return total VAE loss, Gaussian reconstruction NLL, and mixture KL estimate."""
	if observation_std <= 0 or beta < 0:
		raise ValueError("observation_std must be positive and beta non-negative")

	# Continuous 32D observations use a fixed-variance Gaussian likelihood.
	# Summing over features gives one NLL per sample; then average the batch.
	residual = (target - reconstruction) / observation_std
	gaussian_constant = math.log(observation_std) + 0.5 * LOG_2PI
	reconstruction_nll = (
		0.5 * residual.square() + gaussian_constant
	).sum(dim=-1).mean()

	# Unlike the standard VAE's analytic KL, the mixture KL has no simple
	# closed form, so estimate it using z sampled in the forward pass.
	kl_to_mixture = model.monte_carlo_kl(z, posterior_mu, posterior_logvar)
	total_loss = reconstruction_nll + beta * kl_to_mixture
	return total_loss, reconstruction_nll, kl_to_mixture


def standard_vae_pretrain_loss(
	target: torch.Tensor,
	reconstruction: torch.Tensor,
	posterior_mu: torch.Tensor,
	posterior_logvar: torch.Tensor,
	*,
	observation_std: float = 0.1,
	beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Standard-Normal VAE objective used only for GMVAE warm-starting."""
	if observation_std <= 0 or beta < 0:
		raise ValueError("observation_std must be positive and beta non-negative")
	residual = (target - reconstruction) / observation_std
	gaussian_constant = math.log(observation_std) + 0.5 * LOG_2PI
	reconstruction_nll = (
		0.5 * residual.square() + gaussian_constant
	).sum(dim=-1).mean()
	standard_kl = -0.5 * (
		1.0 + posterior_logvar - posterior_mu.square() - posterior_logvar.exp()
	).sum(dim=-1).mean()
	return reconstruction_nll + beta * standard_kl, reconstruction_nll, standard_kl


def run_standard_vae_pretrain_epoch(
	model: GMVAE,
	data_loader: DataLoader,
	*,
	device: str,
	observation_std: float,
	beta: float,
	optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
	"""Run one standard-Normal VAE epoch without updating mixture parameters."""
	training = optimizer is not None
	model.train(training)
	totals = {"loss": 0.0, "reconstruction_nll": 0.0, "standard_kl": 0.0}
	sample_count = 0

	for batch in data_loader:
		x = batch["x"].to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)
		with torch.set_grad_enabled(training):
			posterior_mu, posterior_logvar = model.encode(x)
			z = model.reparameterize(posterior_mu, posterior_logvar)
			reconstruction = model.decode(z)
			loss, reconstruction_nll, standard_kl = standard_vae_pretrain_loss(
				x,
				reconstruction,
				posterior_mu,
				posterior_logvar,
				observation_std=observation_std,
				beta=beta,
			)
			if training:
				loss.backward()
				optimizer.step()

		batch_size = x.shape[0]
		sample_count += batch_size
		totals["loss"] += loss.item() * batch_size
		totals["reconstruction_nll"] += reconstruction_nll.item() * batch_size
		totals["standard_kl"] += standard_kl.item() * batch_size

	if sample_count == 0:
		raise ValueError("data_loader produced no batches")
	return {name: value / sample_count for name, value in totals.items()}


def pretrain_gmvae_encoder_decoder(
	model: GMVAE,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	*,
	device: str,
	learning_rate: float = 1e-3,
	observation_std: float = 0.1,
	beta: float = 1.0,
	epochs: int = 20,
) -> list[dict[str, dict[str, float]]]:
	"""Pretrain and restore the best encoder/decoder; leave mixture params alone."""
	if learning_rate <= 0 or epochs <= 0:
		raise ValueError("learning_rate and epochs must be positive")
	vae_modules = (model.encoder, model.posterior_mu, model.posterior_logvar, model.decoder)
	optimizer = torch.optim.AdamW(
		[parameter for module in vae_modules for parameter in module.parameters()],
		lr=learning_rate,
	)
	history = []
	best_validation_loss = float("inf")
	best_state = None
	best_epoch = 0

	for epoch in range(1, epochs + 1):
		train_metrics = run_standard_vae_pretrain_epoch(
			model,
			train_loader,
			device=device,
			observation_std=observation_std,
			beta=beta,
			optimizer=optimizer,
		)
		validation_metrics = run_standard_vae_pretrain_epoch(
			model,
			validation_loader,
			device=device,
			observation_std=observation_std,
			beta=beta,
		)
		history.append({"train": train_metrics, "validation": validation_metrics})
		if validation_metrics["loss"] < best_validation_loss:
			best_validation_loss = validation_metrics["loss"]
			best_state = [deepcopy(module.state_dict()) for module in vae_modules]
			best_epoch = epoch

		if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
			print(
				f"VAE pretrain {epoch:03d}/{epochs} | "
				f"train loss {train_metrics['loss']:.3f} | "
				f"validation loss {validation_metrics['loss']:.3f} | "
				f"standard KL {train_metrics['standard_kl']:.3f}"
			)

	if best_state is None:
		raise RuntimeError("VAE pretraining did not produce a validation checkpoint")
	for module, state in zip(vae_modules, best_state):
		module.load_state_dict(state)
	print(f"Restored best VAE pretraining checkpoint from epoch {best_epoch}.")
	return history


@torch.no_grad()
def initialize_gmvae_mixture_from_posterior(
	model: GMVAE,
	train_loader: DataLoader,
	device: str,
) -> list[int]:
	"""K-means posterior means and moment-match each mixture Gaussian."""
	model.eval()
	all_mu = []
	all_var = []
	for batch in train_loader:
		posterior_mu, posterior_logvar = model.encode(batch["x"].to(device))
		all_mu.append(posterior_mu)
		all_var.append(posterior_logvar.exp())
	if not all_mu:
		raise ValueError("train_loader produced no batches for mixture initialization")

	posterior_means = torch.cat(all_mu, dim=0)
	posterior_variances = torch.cat(all_var, dim=0)
	if posterior_means.shape[0] < model.num_components:
		raise ValueError("Need at least one training sample per mixture component")

	kmeans = KMeans(n_clusters=model.num_components, n_init=10, random_state=0)
	labels = kmeans.fit_predict(posterior_means.cpu().numpy())
	labels = torch.as_tensor(labels, dtype=torch.long, device=posterior_means.device)
	counts = []
	for component_id in range(model.num_components):
		mask = labels == component_id
		cluster_mu = posterior_means[mask]
		cluster_var = posterior_variances[mask]
		if cluster_mu.shape[0] == 0:
			raise RuntimeError(f"K-means returned an empty component {component_id}")

		center = cluster_mu.mean(dim=0)
		variance = (
			cluster_var + (cluster_mu - center).square()
		).mean(dim=0).clamp_min(1e-6)
		model.prior_means[component_id].copy_(center)
		model.prior_logvars[component_id].copy_(variance.log().clamp(-12.0, 12.0))
		counts.append(int(mask.sum().item()))

	print(f"Initialized GMVAE mixture with K-means counts: {counts}")
	return counts


def run_epoch(
	model: GMVAE,
	data_loader: DataLoader,
	*,
	device: str,
	observation_std: float,
	beta: float,
	optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
	"""Train or evaluate for one epoch and return example-weighted loss terms."""
	training = optimizer is not None
	model.train(training)
	totals = {"loss": 0.0, "reconstruction_nll": 0.0, "kl_mixture": 0.0}
	sample_count = 0

	for batch in data_loader:
		x = batch["x"].to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)

		with torch.set_grad_enabled(training):
			reconstruction, mu, logvar, z = model(x)
			loss, reconstruction_nll, kl_mixture = gmvae_loss(
				model,
				x,
				reconstruction,
				mu,
				logvar,
				z,
				observation_std=observation_std,
				beta=beta,
			)
			if training:
				loss.backward()
				optimizer.step()

		batch_size = x.shape[0]
		sample_count += batch_size
		totals["loss"] += loss.item() * batch_size
		totals["reconstruction_nll"] += reconstruction_nll.item() * batch_size
		totals["kl_mixture"] += kl_mixture.item() * batch_size

	if sample_count == 0:
		raise ValueError("data_loader produced no batches")
	return {name: value / sample_count for name, value in totals.items()}


def fit_gmvae(
	model: GMVAE,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	test_loader: DataLoader,
	*,
	device: str,
	learning_rate: float = 1e-3,
	observation_std: float = 0.1,
	beta: float = 1.0,
	epochs: int = 100,
	patience: int = 15,
) -> tuple[list[dict[str, dict[str, float]]], int, dict[str, float]]:
	"""Train with AdamW, select on validation loss, and evaluate test once."""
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
			device=device,
			observation_std=observation_std,
			beta=beta,
			optimizer=optimizer,
		)
		validation_metrics = run_epoch(
			model,
			validation_loader,
			device=device,
			observation_std=observation_std,
			beta=beta,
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
				f"train mixture KL {train_metrics['kl_mixture']:.3f}"
			)
		if stale_epochs >= patience:
			print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
			break

	if best_state is None:
		raise RuntimeError("Training did not produce a validation checkpoint")
	model.load_state_dict(best_state)
	test_metrics = run_epoch(
		model,
		test_loader,
		device=device,
		observation_std=observation_std,
		beta=beta,
	)
	return history, best_epoch, test_metrics


@torch.no_grad()
def generate_gmvae_samples(
	model: GMVAE,
	num_samples: int,
	*,
	device: str,
	observation_std: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Generate x by sampling a component, sampling z from it, then decoding."""
	if num_samples <= 0 or observation_std <= 0:
		raise ValueError("num_samples and observation_std must be positive")
	model.eval()

	# First choose component IDs from the fixed uniform mixture weights.
	component_ids = torch.randint(model.num_components, (num_samples,), device=device)

	# Then sample from each chosen diagonal Gaussian prior component.
	means = model.prior_means[component_ids]
	logvars = model.prior_logvars[component_ids].clamp(min=-12.0, max=12.0)
	z = means + torch.exp(0.5 * logvars) * torch.randn_like(means)

	# Decode each z to the mean of p_theta(x|z), then sample observation noise.
	x_mean = model.decode(z)
	x = x_mean + observation_std * torch.randn_like(x_mean)
	return x, component_ids


def fit_pca_2d(
	reference_data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
	"""Fit a two-component PCA basis, returning mean, basis, and variance ratio."""
	reference_data = reference_data.detach().cpu().to(torch.float64)
	if reference_data.ndim != 2 or reference_data.shape[1] < 2:
		raise ValueError("reference_data must have shape [N, features>=2]")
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


def project_with_pca(
	data: torch.Tensor,
	mean: torch.Tensor,
	components: torch.Tensor,
) -> torch.Tensor:
	"""Project observations using PCA parameters fitted on reference data."""
	return (data.detach().cpu().to(mean.dtype) - mean) @ components


def save_gmvae_pca_plot(
	real_data_2d: torch.Tensor,
	real_labels: torch.Tensor,
	generated_data_2d: torch.Tensor,
	generated_component_ids: torch.Tensor,
	output_path: Path,
) -> None:
	"""Save side-by-side PCA views of real test and GMVAE-generated observations."""
	real_data_2d = real_data_2d.detach().cpu()
	real_labels = real_labels.detach().cpu()
	generated_data_2d = generated_data_2d.detach().cpu()
	generated_component_ids = generated_component_ids.detach().cpu()
	all_points = torch.cat((real_data_2d, generated_data_2d), dim=0)
	axis_min = all_points.min(dim=0).values
	axis_max = all_points.max(dim=0).values
	padding = 0.05 * (axis_max - axis_min).clamp_min(1e-6)

	fig, axes = plt.subplots(1, 2, figsize=(11, 5))
	real_scatter = axes[0].scatter(
		real_data_2d[:, 0],
		real_data_2d[:, 1],
		c=real_labels,
		cmap="tab10",
		s=9,
		alpha=0.65,
	)
	axes[0].set_title("Held-out real data (PCA)")
	fig.colorbar(real_scatter, ax=axes[0], label="Ground-truth category")

	generated_scatter = axes[1].scatter(
		generated_data_2d[:, 0],
		generated_data_2d[:, 1],
		c=generated_component_ids,
		cmap="tab10",
		s=9,
		alpha=0.65,
	)
	axes[1].set_title("GMVAE prior samples (PCA)")
	fig.colorbar(generated_scatter, ax=axes[1], label="Sampled prior component")

	for axis in axes:
		axis.set_xlabel("Principal component 1")
		axis.set_ylabel("Principal component 2")
		axis.set_xlim(axis_min[0] - padding[0], axis_max[0] + padding[0])
		axis.set_ylim(axis_min[1] - padding[1], axis_max[1] + padding[1])
		axis.set_aspect("equal", adjustable="box")

	fig.tight_layout()
	fig.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close(fig)


def save_gmvae_native_2d_plot(
	real_data: torch.Tensor,
	real_labels: torch.Tensor,
	generated_data: torch.Tensor,
	generated_component_ids: torch.Tensor,
	output_path: Path,
) -> None:
	"""Save real and generated samples from the direct 2D observation view."""
	real_data = real_data.detach().cpu()
	real_labels = real_labels.detach().cpu()
	generated_data = generated_data.detach().cpu()
	generated_component_ids = generated_component_ids.detach().cpu()
	all_points = torch.cat((real_data, generated_data), dim=0)
	axis_min = all_points.min(dim=0).values
	axis_max = all_points.max(dim=0).values
	padding = 0.05 * (axis_max - axis_min).clamp_min(1e-6)

	fig, axes = plt.subplots(1, 2, figsize=(11, 5))
	real_scatter = axes[0].scatter(
		real_data[:, 0], real_data[:, 1], c=real_labels,
		cmap="tab10", s=9, alpha=0.65,
	)
	axes[0].set_title("Held-out real 2D observations")
	fig.colorbar(real_scatter, ax=axes[0], label="Ground-truth category")

	generated_scatter = axes[1].scatter(
		generated_data[:, 0], generated_data[:, 1], c=generated_component_ids,
		cmap="tab10", s=9, alpha=0.65,
	)
	axes[1].set_title("GMVAE prior samples in native 2D")
	fig.colorbar(generated_scatter, ax=axes[1], label="Sampled prior component")

	for axis in axes:
		axis.set_xlabel("Observation dimension 1")
		axis.set_ylabel("Observation dimension 2")
		axis.set_xlim(axis_min[0] - padding[0], axis_max[0] + padding[0])
		axis.set_ylim(axis_min[1] - padding[1], axis_max[1] + padding[1])
		axis.set_aspect("equal", adjustable="box")

	fig.tight_layout()
	fig.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close(fig)


def make_loaders(
	benchmark: dict,
	view: str = "nonlinear",
	alpha_key: str = "alpha_0.5",
	batch_size: int = 128,
) -> tuple[DataLoader, DataLoader, DataLoader]:
	"""Build train, validation, and test loaders for one benchmark condition."""
	return (
		DataLoader(benchmark[view][alpha_key]["train"], batch_size=batch_size, shuffle=True),
		DataLoader(benchmark[view][alpha_key]["validation"], batch_size=batch_size),
		DataLoader(benchmark[view][alpha_key]["test"], batch_size=batch_size),
	)


def main() -> None:
	torch.manual_seed(0)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(0)

	benchmark = generate_synthetic_benchmark(seed=0)
	alpha_key = "alpha_1"
	train_loader, validation_loader, test_loader = make_loaders(
		benchmark, alpha_key=alpha_key
	)
	model = GMVAE(input_dim=32, latent_dim=2, num_components=5).to(device)

	_, best_epoch, test_metrics = fit_gmvae(
		model,
		train_loader,
		validation_loader,
		test_loader,
		device=device,
		learning_rate=1e-3,
		observation_std=0.1,
		beta=1.0,
	)
	print(f"Best validation epoch: {best_epoch}")
	print(f"Test loss: {test_metrics['loss']:.3f}")
	print(f"Test reconstruction NLL: {test_metrics['reconstruction_nll']:.3f}")
	print(f"Test mixture KL estimate: {test_metrics['kl_mixture']:.3f}")

	# Sample from the learned mixture prior and decode the latent samples.
	generated_x, generated_component_ids = generate_gmvae_samples(
		model,
		5_000,
		device=device,
		observation_std=0.1,
	)

	# Fit PCA only on training observations, then use that fixed basis for both
	# held-out real observations and generated observations.
	real_train = benchmark["nonlinear"][alpha_key]["train"]
	real_test = benchmark["nonlinear"][alpha_key]["test"]
	pca_mean, pca_components, explained_ratio = fit_pca_2d(real_train.x)
	real_test_2d = project_with_pca(real_test.x, pca_mean, pca_components)
	generated_x_2d = project_with_pca(generated_x, pca_mean, pca_components)
	plot_path = Path(__file__).with_name("gmvae_generation_pca.png")
	save_gmvae_pca_plot(
		real_test_2d,
		real_test.k_true,
		generated_x_2d,
		generated_component_ids,
		plot_path,
	)
	print(f"PCA first-two-component variance ratio: {explained_ratio:.3f}")
	print(f"Saved GMVAE generation plot to: {plot_path}")

	# Also fit on the direct 2D view, where generated samples can be plotted in
	# their original observation coordinates without applying PCA.
	print("\nTraining a second GMVAE on direct 2D observations...")
	train_loader_2d, validation_loader_2d, test_loader_2d = make_loaders(
		benchmark, view="direct", alpha_key=alpha_key
	)
	model_2d = GMVAE(input_dim=2, latent_dim=2, num_components=5).to(device)
	_, best_epoch_2d, test_metrics_2d = fit_gmvae(
		model_2d,
		train_loader_2d,
		validation_loader_2d,
		test_loader_2d,
		device=device,
		learning_rate=1e-3,
		observation_std=0.1,
		beta=1.0,
	)
	print(f"Best 2D validation epoch: {best_epoch_2d}")
	print(f"2D test loss: {test_metrics_2d['loss']:.3f}")

	generated_2d, generated_component_ids_2d = generate_gmvae_samples(
		model_2d,
		5_000,
		device=device,
		observation_std=0.1,
	)
	real_2d_test = benchmark["direct"][alpha_key]["test"]
	native_2d_plot_path = Path(__file__).with_name("gmvae_generation_2d.png")
	save_gmvae_native_2d_plot(
		real_2d_test.x,
		real_2d_test.k_true,
		generated_2d,
		generated_component_ids_2d,
		native_2d_plot_path,
	)
	print(f"Saved native 2D GMVAE comparison to: {native_2d_plot_path}")


def main_warmstart() -> None:
	"""Run GMVAE with Proposal V2's matched pretraining and initialization."""
	torch.manual_seed(0)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(0)

	benchmark = generate_synthetic_benchmark(seed=0)
	alpha_key = "alpha_1"
	for view, input_dim in (("nonlinear", 32), ("direct", 2)):
		print(f"\nTraining warm-started GMVAE on {view} observations...")
		train_loader, validation_loader, test_loader = make_loaders(
			benchmark, view=view, alpha_key=alpha_key
		)
		model = GMVAE(input_dim=input_dim, latent_dim=2, num_components=5).to(device)

		# Match Proposal V2's pretraining budget before the mixture-prior objective.
		print("Stage 1: conventional VAE pretraining...")
		pretrain_gmvae_encoder_decoder(
			model,
			train_loader,
			validation_loader,
			device=device,
			observation_std=0.1,
			beta=1.0,
			epochs=20,
		)
		print("Stage 2: posterior K-means and Gaussian moment matching...")
		initialize_gmvae_mixture_from_posterior(model, train_loader, device)

		# Keep the GMVAE's original Monte Carlo full-mixture KL training unchanged.
		_, best_epoch, test_metrics = fit_gmvae(
			model,
			train_loader,
			validation_loader,
			test_loader,
			device=device,
			learning_rate=1e-3,
			observation_std=0.1,
			beta=1.0,
		)
		print(f"{view} best validation epoch: {best_epoch}")
		print(f"{view} test loss: {test_metrics['loss']:.3f}")
		print(f"{view} test reconstruction NLL: {test_metrics['reconstruction_nll']:.3f}")
		print(f"{view} test mixture KL estimate: {test_metrics['kl_mixture']:.3f}")

		generated_x, generated_component_ids = generate_gmvae_samples(
			model, 5_000, device=device, observation_std=0.1
		)
		if view == "nonlinear":
			real_train = benchmark[view][alpha_key]["train"]
			real_test = benchmark[view][alpha_key]["test"]
			pca_mean, pca_components, explained_ratio = fit_pca_2d(real_train.x)
			real_test_2d = project_with_pca(
				real_test.x, pca_mean, pca_components
			)
			generated_2d = project_with_pca(
				generated_x, pca_mean, pca_components
			)
			plot_path = Path(__file__).with_name(
				"gmvae_warmstart_generation_pca.png"
			)
			save_gmvae_pca_plot(
				real_test_2d,
				real_test.k_true,
				generated_2d,
				generated_component_ids,
				plot_path,
			)
			print(f"PCA first-two-component variance ratio: {explained_ratio:.3f}")
		else:
			real_test = benchmark[view][alpha_key]["test"]
			plot_path = Path(__file__).with_name(
				"gmvae_warmstart_generation_2d.png"
			)
			save_gmvae_native_2d_plot(
				real_test.x,
				real_test.k_true,
				generated_x,
				generated_component_ids,
				plot_path,
			)
		print(f"Saved warm-start GMVAE comparison to: {plot_path}")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--warm-start",
		action="store_true",
		help="run the matched VAE-pretrained, K-means-initialized GMVAE experiment",
	)
	arguments = parser.parse_args()
	if arguments.warm_start:
		main_warmstart()
	else:
		main()
