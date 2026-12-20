"""Proposed Gaussian-codebook VAE for approximately discrete latents.

Unlike a VQ-VAE, this model does not replace the encoder sample with a code
vector. It selects a Gaussian codebook component for KL regularization while
the decoder still receives a sample from the continuous encoder posterior.
"""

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


class GaussianCodebook(nn.Module):
	"""A trainable codebook containing diagonal Gaussian distributions."""

	def __init__(self, num_codes: int, latent_dim: int) -> None:
		super().__init__()
		if num_codes <= 0 or latent_dim <= 0:
			raise ValueError("num_codes and latent_dim must be positive")

		self.num_codes = num_codes
		self.latent_dim = latent_dim

		# Each row k stores one prior Gaussian's mean and log-variance.
		# The log-variance is exponentiated whenever a positive variance is needed.
		self.means = nn.Parameter(0.1 * torch.randn(num_codes, latent_dim))
		self.logvars = nn.Parameter(torch.zeros(num_codes, latent_dim))

	def all_component_kls(
		self,
		posterior_mu: torch.Tensor,
		posterior_logvar: torch.Tensor,
	) -> torch.Tensor:
		"""Compute KL(q(z|x) || p_k(z)) for every sample and every code k.

		The returned matrix has shape [batch_size, num_codes]. All Gaussians have
		diagonal covariance, so each KL has a closed form.
		"""
		# Add a code axis so each posterior can be compared with every code.
		q_mu = posterior_mu.unsqueeze(1)                  # [B, 1, D]
		q_logvar = posterior_logvar.unsqueeze(1)          # [B, 1, D]
		p_mu = self.means.unsqueeze(0)                    # [1, K, D]
		p_logvar = self.logvars.clamp(-12.0, 12.0).unsqueeze(0)  # [1, K, D]

		# Diagonal Gaussian KL, summed over latent dimensions:
		# 0.5 * sum(log(s_p^2/s_q^2) + (s_q^2 + (mu_q-mu_p)^2)/s_p^2 - 1).
		kl_by_code = 0.5 * (
			p_logvar
			- q_logvar
			+ torch.exp(q_logvar - p_logvar)
			+ (q_mu - p_mu).square() * torch.exp(-p_logvar)
			- 1.0
		).sum(dim=-1)

		return kl_by_code

	def assign(
		self,
		posterior_mu: torch.Tensor,
		posterior_logvar: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		"""Choose the minimum-KL Gaussian, returning IDs and selected KL values."""
		kl_by_code = self.all_component_kls(posterior_mu, posterior_logvar)

		# Hard assignment is discrete and is treated as fixed for backpropagation.
		code_ids = kl_by_code.argmin(dim=1)

		# Gather the selected KL from the original differentiable tensor. Gradients
		# flow through the selected code and posterior, but not through argmin.
		selected_kl_per_sample = kl_by_code.gather(
			1, code_ids.unsqueeze(1)
		).squeeze(1)
		return code_ids, selected_kl_per_sample, kl_by_code


class GaussianCodebookVAE(nn.Module):
	"""VAE with hard minimum-KL assignment to a probabilistic codebook."""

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

		# Encoder body: x -> hidden representation.
		encoder_layers = []
		previous_dim = input_dim
		for width in hidden_dims:
			encoder_layers.extend((nn.Linear(previous_dim, width), nn.ReLU()))
			previous_dim = width
		self.encoder = nn.Sequential(*encoder_layers)

		# Two encoder heads define q_phi(z|x) = Normal(mu, diag(exp(logvar))).
		self.posterior_mu = nn.Linear(previous_dim, latent_dim)
		self.posterior_logvar = nn.Linear(previous_dim, latent_dim)

		# A finite vocabulary of trainable Gaussian distributions, not vectors.
		self.codebook = GaussianCodebook(num_codes, latent_dim)

		# Decoder has the reverse hidden-layer widths and reconstructs input_dim.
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
				f"Expected {self.input_dim} input features, got {x.shape[-1]}"
			)
		hidden = self.encoder(x)
		mu = self.posterior_mu(hidden)
		# Clamping keeps exp(logvar) numerically finite during early optimization.
		logvar = self.posterior_logvar(hidden).clamp(-12.0, 12.0)
		return mu, logvar

	@staticmethod
	def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
		"""Sample z from the continuous posterior and preserve encoder gradients."""
		std = torch.exp(0.5 * logvar)
		epsilon = torch.randn_like(std)
		return mu + std * epsilon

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
		# 1. Encode x into a continuous diagonal-Gaussian posterior.
		posterior_mu, posterior_logvar = self.encode(x)

		# 2. Draw z from that posterior. This continuous sample is what the
		# decoder receives; it is NOT replaced by a codebook mean.
		z = self.reparameterize(posterior_mu, posterior_logvar)

		# 3. Separately select the closest Gaussian prior using KL divergence.
		code_ids, selected_kl_per_sample, kl_by_code = self.codebook.assign(
			posterior_mu, posterior_logvar
		)

		# 4. Reconstruct from the original posterior sample.
		reconstruction = self.decode(z)
		return (
			reconstruction,
			posterior_mu,
			posterior_logvar,
			z,
			code_ids,
			selected_kl_per_sample,
		)


def proposal_loss(
	target: torch.Tensor,
	reconstruction: torch.Tensor,
	selected_kl_per_sample: torch.Tensor,
	*,
	observation_std: float = 0.1,
	beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Compute reconstruction NLL + beta * selected-component KL.

	At beta=1 this is the proposal's selected-component variational bound for a
	uniform mixture prior, up to the constant -log(num_codes). Other beta values
	trade off reconstruction and regularization.
	"""
	if observation_std <= 0 or beta < 0:
		raise ValueError("observation_std must be positive and beta non-negative")

	# Gaussian observation model: p_theta(x|z) = Normal(decoder(z), obs_std^2 I).
	# Sum over features, then average samples in the batch.
	residual = (target - reconstruction) / observation_std
	gaussian_constant = math.log(observation_std) + 0.5 * LOG_2PI
	reconstruction_nll = (
		0.5 * residual.square() + gaussian_constant
	).sum(dim=-1).mean()

	# Hard assignment's selected KL, averaged over the batch.
	selected_component_kl = selected_kl_per_sample.mean()
	total_loss = reconstruction_nll + beta * selected_component_kl
	return total_loss, reconstruction_nll, selected_component_kl


def vae_pretrain_loss(
	target: torch.Tensor,
	reconstruction: torch.Tensor,
	posterior_mu: torch.Tensor,
	posterior_logvar: torch.Tensor,
	*,
	observation_std: float = 0.1,
	beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""Conventional VAE objective used only before codebook initialization."""
	if observation_std <= 0 or beta < 0:
		raise ValueError("observation_std must be positive and beta non-negative")

	residual = (target - reconstruction) / observation_std
	gaussian_constant = math.log(observation_std) + 0.5 * LOG_2PI
	reconstruction_nll = (
		0.5 * residual.square() + gaussian_constant
	).sum(dim=-1).mean()
	standard_normal_kl = -0.5 * (
		1.0 + posterior_logvar - posterior_mu.square() - posterior_logvar.exp()
	).sum(dim=-1).mean()
	return (
		reconstruction_nll + beta * standard_normal_kl,
		reconstruction_nll,
		standard_normal_kl,
	)


def run_pretrain_epoch(
	model: GaussianCodebookVAE,
	data_loader: DataLoader,
	*,
	device: str,
	observation_std: float,
	beta: float,
	optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
	"""Run one standard-Normal VAE pretraining or evaluation epoch."""
	training = optimizer is not None
	model.train(training)
	totals = {"loss": 0.0, "reconstruction_nll": 0.0, "standard_normal_kl": 0.0}
	sample_count = 0

	for batch in data_loader:
		x = batch["x"].to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)
		with torch.set_grad_enabled(training):
			posterior_mu, posterior_logvar = model.encode(x)
			z = model.reparameterize(posterior_mu, posterior_logvar)
			reconstruction = model.decode(z)
			loss, reconstruction_nll, standard_normal_kl = vae_pretrain_loss(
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
		totals["standard_normal_kl"] += standard_normal_kl.item() * batch_size

	if sample_count == 0:
		raise ValueError("data_loader produced no batches")
	return {name: value / sample_count for name, value in totals.items()}


def pretrain_vae(
	model: GaussianCodebookVAE,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	*,
	device: str,
	learning_rate: float = 1e-3,
	observation_std: float = 0.1,
	beta: float = 1.0,
	epochs: int = 20,
) -> list[dict[str, dict[str, float]]]:
	"""Pretrain only the encoder/decoder; the codebook is excluded from AdamW."""
	if learning_rate <= 0 or epochs <= 0:
		raise ValueError("learning_rate and epochs must be positive")
	vae_modules = (model.encoder, model.posterior_mu, model.posterior_logvar, model.decoder)
	vae_parameters = [parameter for module in vae_modules for parameter in module.parameters()]
	optimizer = torch.optim.AdamW(vae_parameters, lr=learning_rate)
	history = []
	best_validation_loss = float("inf")
	best_state = None
	best_epoch = 0

	for epoch in range(1, epochs + 1):
		train_metrics = run_pretrain_epoch(
			model,
			train_loader,
			device=device,
			observation_std=observation_std,
			beta=beta,
			optimizer=optimizer,
		)
		validation_metrics = run_pretrain_epoch(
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
				f"standard KL {train_metrics['standard_normal_kl']:.3f}"
			)

	if best_state is None:
		raise RuntimeError("VAE pretraining did not produce a validation checkpoint")
	for module, state in zip(vae_modules, best_state):
		module.load_state_dict(state)
	print(f"Restored best VAE pretraining checkpoint from epoch {best_epoch}.")
	return history


@torch.no_grad()
def initialize_codebook(
	model: GaussianCodebookVAE,
	train_loader: DataLoader,
	device: str,
) -> list[int]:
	"""K-means posterior means, then moment-match each cluster's Gaussian."""
	model.eval()
	all_mu = []
	all_var = []
	for batch in train_loader:
		posterior_mu, posterior_logvar = model.encode(batch["x"].to(device))
		all_mu.append(posterior_mu)
		all_var.append(posterior_logvar.exp())
	if not all_mu:
		raise ValueError("train_loader produced no batches for codebook initialization")

	posterior_means = torch.cat(all_mu, dim=0)
	posterior_variances = torch.cat(all_var, dim=0)
	code_count = model.codebook.num_codes
	if posterior_means.shape[0] < code_count:
		raise ValueError("Need at least one training sample per codebook component")

	kmeans = KMeans(n_clusters=code_count, n_init=10, random_state=0)
	labels = kmeans.fit_predict(posterior_means.cpu().numpy())
	labels = torch.as_tensor(labels, dtype=torch.long, device=posterior_means.device)
	counts = []

	for code_id in range(code_count):
		mask = labels == code_id
		cluster_mu = posterior_means[mask]
		cluster_var = posterior_variances[mask]
		if cluster_mu.shape[0] == 0:
			raise RuntimeError(f"K-means returned an empty cluster for code {code_id}")

		center = cluster_mu.mean(dim=0)
		# Total variance = average posterior variance + variance of posterior means.
		variance = (
			cluster_var + (cluster_mu - center).square()
		).mean(dim=0).clamp_min(1e-6)
		model.codebook.means[code_id].copy_(center)
		model.codebook.logvars[code_id].copy_(variance.log().clamp(-12.0, 12.0))
		counts.append(int(mask.sum().item()))

	print(f"Initialized Gaussian codebook with K-means counts: {counts}")
	return counts


def run_epoch(
	model: GaussianCodebookVAE,
	data_loader: DataLoader,
	*,
	device: str,
	observation_std: float,
	beta: float,
	optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
	"""Run one training/evaluation epoch and report sample-weighted losses."""
	training = optimizer is not None
	model.train(training)
	totals = {"loss": 0.0, "reconstruction_nll": 0.0, "selected_kl": 0.0}
	code_counts = torch.zeros(model.codebook.num_codes, dtype=torch.long)
	sample_count = 0

	for batch in data_loader:
		x = batch["x"].to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)

		with torch.set_grad_enabled(training):
			(
				reconstruction,
				posterior_mu,
				posterior_logvar,
				z,
				code_ids,
				selected_kl_per_sample,
			) = model(x)
			loss, reconstruction_nll, selected_kl = proposal_loss(
				x,
				reconstruction,
				selected_kl_per_sample,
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
		totals["selected_kl"] += selected_kl.item() * batch_size
		code_counts += torch.bincount(
			code_ids.detach().cpu(), minlength=model.codebook.num_codes
		)

	if sample_count == 0:
		raise ValueError("data_loader produced no batches")
	metrics = {name: value / sample_count for name, value in totals.items()}
	metrics["code_counts"] = code_counts.tolist()
	return metrics


def fit_proposal_model(
	model: GaussianCodebookVAE,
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
				f"train selected KL {train_metrics['selected_kl']:.3f} | "
				f"code counts {train_metrics['code_counts']}"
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
def generate_from_codebook(
	model: GaussianCodebookVAE,
	num_samples: int,
	*,
	device: str,
	observation_std: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Sample a code uniformly, draw z from its Gaussian, then decode."""
	if num_samples <= 0 or observation_std <= 0:
		raise ValueError("num_samples and observation_std must be positive")
	model.eval()
	code_ids = torch.randint(model.codebook.num_codes, (num_samples,), device=device)
	means = model.codebook.means[code_ids]
	logvars = model.codebook.logvars[code_ids].clamp(-12.0, 12.0)
	z = means + torch.exp(0.5 * logvars) * torch.randn_like(means)
	x_mean = model.decode(z)
	x = x_mean + observation_std * torch.randn_like(x_mean)
	return x, code_ids


def fit_pca_2d(
	reference_data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
	"""Fit PCA on reference rows and return the first two components."""
	reference_data = reference_data.detach().cpu().to(torch.float64)
	if reference_data.ndim != 2 or reference_data.shape[1] < 2:
		raise ValueError("reference_data must have shape [N, features>=2]")
	mean = reference_data.mean(dim=0)
	_, singular_values, right_vectors = torch.linalg.svd(
		reference_data - mean, full_matrices=False
	)
	components = right_vectors[:2].T.contiguous()
	variance_ratio = (
		singular_values[:2].square().sum() / singular_values.square().sum()
	).item()
	return mean, components, variance_ratio


def save_pca_plot(
	real_projected: torch.Tensor,
	real_labels: torch.Tensor,
	generated_projected: torch.Tensor,
	generated_code_ids: torch.Tensor,
	output_path: Path,
) -> None:
	"""Save a PCA comparison of held-out observations and generated samples."""
	real_projected = real_projected.cpu()
	real_labels = real_labels.cpu()
	generated_projected = generated_projected.cpu()
	generated_code_ids = generated_code_ids.cpu()
	fig, axes = plt.subplots(1, 2, figsize=(11, 5))

	real_plot = axes[0].scatter(
		real_projected[:, 0], real_projected[:, 1],
		c=real_labels, cmap="tab10", s=9, alpha=0.65,
	)
	axes[0].set_title("Held-out real data (PCA)")
	fig.colorbar(real_plot, ax=axes[0], label="Ground-truth category")

	generated_plot = axes[1].scatter(
		generated_projected[:, 0], generated_projected[:, 1],
		c=generated_code_ids, cmap="tab10", s=9, alpha=0.65,
	)
	axes[1].set_title("Gaussian-codebook samples (PCA)")
	fig.colorbar(generated_plot, ax=axes[1], label="Selected code")

	for axis in axes:
		axis.set_xlabel("Principal component 1")
		axis.set_ylabel("Principal component 2")
		axis.set_aspect("equal", adjustable="datalim")
	fig.tight_layout()
	fig.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close(fig)


def save_native_2d_plot(
	real_data: torch.Tensor,
	real_labels: torch.Tensor,
	generated_data: torch.Tensor,
	generated_code_ids: torch.Tensor,
	output_path: Path,
) -> None:
	"""Save held-out and generated samples in the direct view's native space."""
	real_data = real_data.detach().cpu()
	real_labels = real_labels.detach().cpu()
	generated_data = generated_data.detach().cpu()
	generated_code_ids = generated_code_ids.detach().cpu()
	all_points = torch.cat((real_data, generated_data), dim=0)
	axis_min = all_points.min(dim=0).values
	axis_max = all_points.max(dim=0).values
	padding = 0.05 * (axis_max - axis_min).clamp_min(1e-6)

	fig, axes = plt.subplots(1, 2, figsize=(11, 5))
	real_plot = axes[0].scatter(
		real_data[:, 0], real_data[:, 1],
		c=real_labels, cmap="tab10", s=9, alpha=0.65,
	)
	axes[0].set_title("Held-out real 2D observations")
	fig.colorbar(real_plot, ax=axes[0], label="Ground-truth category")

	generated_plot = axes[1].scatter(
		generated_data[:, 0], generated_data[:, 1],
		c=generated_code_ids, cmap="tab10", s=9, alpha=0.65,
	)
	axes[1].set_title("Gaussian-codebook samples in native 2D")
	fig.colorbar(generated_plot, ax=axes[1], label="Selected code")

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
	*,
	view: str,
	alpha_key: str,
	batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
	"""Build the three data loaders for one benchmark view and alpha setting."""
	if view not in benchmark:
		raise ValueError(f"Unknown benchmark view: {view}")
	if alpha_key not in benchmark[view]:
		raise ValueError(f"Unknown alpha condition {alpha_key!r} for {view} view")
	datasets = benchmark[view][alpha_key]
	return (
		DataLoader(datasets["train"], batch_size=batch_size, shuffle=True),
		DataLoader(datasets["validation"], batch_size=batch_size),
		DataLoader(datasets["test"], batch_size=batch_size),
	)


def report_test_metrics(
	view_name: str,
	best_epoch: int,
	test_metrics: dict[str, float],
) -> None:
	"""Print the same held-out metrics for each independently trained view."""
	print(f"{view_name} best validation epoch: {best_epoch}")
	print(f"{view_name} test loss: {test_metrics['loss']:.3f}")
	print(f"{view_name} test reconstruction NLL: {test_metrics['reconstruction_nll']:.3f}")
	print(f"{view_name} test selected-component KL: {test_metrics['selected_kl']:.3f}")
	print(f"{view_name} test code assignment counts: {test_metrics['code_counts']}")


def main() -> None:
	torch.manual_seed(0)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(0)

	benchmark = generate_synthetic_benchmark(seed=0)
	alpha_key = "alpha_1"
	batch_size = 128

	# Train and visualize the nonlinear 32D observation view, matching the GMVAE
	# baseline's PCA-space generation comparison.
	print("Training proposal model on nonlinear 32D observations...")
	train_loader, validation_loader, test_loader = make_loaders(
		benchmark, view="nonlinear", alpha_key=alpha_key, batch_size=batch_size
	)
	model = GaussianCodebookVAE(input_dim=32, latent_dim=2, num_codes=5).to(device)
	print("Stage 1: conventional VAE pretraining (nonlinear view)...")
	pretrain_vae(
		model,
		train_loader,
		validation_loader,
		device=device,
		observation_std=0.1,
		beta=1.0,
		epochs=20,
	)
	print("Stage 2: posterior K-means and Gaussian moment matching...")
	initialize_codebook(model, train_loader, device)
	_, best_epoch, test_metrics = fit_proposal_model(
		model,
		train_loader,
		validation_loader,
		test_loader,
		device=device,
		learning_rate=1e-3,
		observation_std=0.1,
		beta=1.0,
	)
	report_test_metrics("Nonlinear 32D", best_epoch, test_metrics)

	generated_x, generated_code_ids = generate_from_codebook(
		model, 5_000, device=device, observation_std=0.1
	)
	nonlinear_train = benchmark["nonlinear"][alpha_key]["train"]
	nonlinear_test = benchmark["nonlinear"][alpha_key]["test"]
	pca_mean, pca_components, explained_ratio = fit_pca_2d(nonlinear_train.x)
	real_projected = (
		nonlinear_test.x.to(pca_mean.dtype) - pca_mean
	) @ pca_components
	generated_projected = (
		generated_x.cpu().to(pca_mean.dtype) - pca_mean
	) @ pca_components
	nonlinear_plot_path = Path(__file__).with_name("proposal_generation_pca.png")
	save_pca_plot(
		real_projected,
		nonlinear_test.k_true,
		generated_projected,
		generated_code_ids,
		nonlinear_plot_path,
	)
	print(f"First two nonlinear PCA components explain {explained_ratio:.3f} of training variance")
	print(f"Saved nonlinear proposal comparison to: {nonlinear_plot_path}")

	# Train an independent model on the paired direct 2D view and plot samples in
	# native observation coordinates, matching the second GMVAE baseline figure.
	print("\nTraining a second proposal model on direct 2D observations...")
	train_loader_2d, validation_loader_2d, test_loader_2d = make_loaders(
		benchmark, view="direct", alpha_key=alpha_key, batch_size=batch_size
	)
	model_2d = GaussianCodebookVAE(input_dim=2, latent_dim=2, num_codes=5).to(device)
	print("Stage 1: conventional VAE pretraining (direct 2D view)...")
	pretrain_vae(
		model_2d,
		train_loader_2d,
		validation_loader_2d,
		device=device,
		observation_std=0.1,
		beta=1.0,
		epochs=20,
	)
	print("Stage 2: posterior K-means and Gaussian moment matching...")
	initialize_codebook(model_2d, train_loader_2d, device)
	_, best_epoch_2d, test_metrics_2d = fit_proposal_model(
		model_2d,
		train_loader_2d,
		validation_loader_2d,
		test_loader_2d,
		device=device,
		learning_rate=1e-3,
		observation_std=0.1,
		beta=1.0,
	)
	report_test_metrics("Direct 2D", best_epoch_2d, test_metrics_2d)

	generated_2d, generated_code_ids_2d = generate_from_codebook(
		model_2d, 5_000, device=device, observation_std=0.1
	)
	direct_test = benchmark["direct"][alpha_key]["test"]
	direct_plot_path = Path(__file__).with_name("proposal_generation_2d.png")
	save_native_2d_plot(
		direct_test.x,
		direct_test.k_true,
		generated_2d,
		generated_code_ids_2d,
		direct_plot_path,
	)
	print(f"Saved direct 2D proposal comparison to: {direct_plot_path}")


if __name__ == "__main__":
	main()
