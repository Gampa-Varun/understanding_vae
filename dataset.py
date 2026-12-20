"""Synthetic benchmark for approximately discrete latent representations.

Each condition contains five equally likely 2D Gaussian categories. The
``direct`` and ``nonlinear`` observations are paired: they are made from the
same latent samples, with the nonlinear version passing through one shared,
fixed MLP and receiving observation noise.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

import torch
from torch.utils.data import Dataset


CATEGORY_CENTERS = torch.tensor(
	[(-3.0, -3.0), (-3.0, 3.0), (0.0, 0.0), (3.0, -3.0), (3.0, 3.0)],
	dtype=torch.float32,
)

# These are the diagonal entries of the base covariance matrices. The actual
# covariance at variability level alpha is alpha**2 times this table.
BASE_CATEGORY_VARIANCES = torch.tensor(
	[
		(0.64, 0.04),
		(0.04, 0.64),
		(0.25, 0.25),
		(0.81, 0.09),
		(0.09, 0.81),
	],
	dtype=torch.float32,
)

DEFAULT_ALPHAS = (0.25, 0.5, 1.0)
DEFAULT_SPLIT_SIZES = {"train": 10_000, "validation": 2_000, "test": 2_000}


class SyntheticGaussianCodebookDataset(Dataset):
	"""Tensor-backed dataset retaining ground truth for evaluation.

	Each item is a mapping with ``x``, ``z_true``, ``k_true``, ``covariance``,
	``alpha``, and ``observation_noise``. Covariance is the true covariance of
	``z_true`` for that item's category, including the alpha**2 scale factor.
	"""

	def __init__(
		self,
		*,
		x: torch.Tensor,
		z_true: torch.Tensor,
		k_true: torch.Tensor,
		covariance: torch.Tensor,
		alpha: float,
		observation_noise: float,
	) -> None:
		if x.shape[0] != z_true.shape[0] or x.shape[0] != k_true.shape[0]:
			raise ValueError("x, z_true, and k_true must have the same number of rows")
		if covariance.shape != (x.shape[0], 2, 2):
			raise ValueError("covariance must have shape (number_of_samples, 2, 2)")

		self.x = x
		self.z_true = z_true
		self.k_true = k_true
		self.covariance = covariance
		self.alpha = float(alpha)
		self.observation_noise = float(observation_noise)

	def __len__(self) -> int:
		return self.x.shape[0]

	def __getitem__(self, index: int) -> Mapping[str, torch.Tensor]:
		return {
			"x": self.x[index],
			"z_true": self.z_true[index],
			"k_true": self.k_true[index],
			"covariance": self.covariance[index],
			"alpha": torch.tensor(self.alpha, dtype=torch.float32),
			"observation_noise": torch.tensor(
				self.observation_noise, dtype=torch.float32
			),
		}


class _FrozenObservationMap:
	"""Deterministic 2D -> 32D tanh MLP with fixed random Xavier weights."""

	def __init__(self, seed: int, hidden_dim: int, output_dim: int) -> None:
		generator = _make_generator(seed)
		dimensions = (2, hidden_dim, hidden_dim, output_dim)
		self.weights = []
		self.biases = []
		for fan_in, fan_out in zip(dimensions[:-1], dimensions[1:]):
			# Xavier uniform with tanh gain; parameters are constants, not learned.
			bound = (5.0 / 3.0) * (6.0 / (fan_in + fan_out)) ** 0.5
			weight = torch.empty((fan_out, fan_in), dtype=torch.float32)
			weight.uniform_(-bound, bound, generator=generator)
			bias = 0.05 * torch.randn(fan_out, generator=generator)
			self.weights.append(weight)
			self.biases.append(bias)

	def __call__(self, z: torch.Tensor) -> torch.Tensor:
		hidden = z
		for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
			hidden = torch.tanh(torch.nn.functional.linear(hidden, weight, bias))
		return torch.nn.functional.linear(hidden, self.weights[-1], self.biases[-1])


def _make_generator(seed: int) -> torch.Generator:
	# Keep manual_seed within the supported signed 64-bit range.
	return torch.Generator(device="cpu").manual_seed(seed % (2**63 - 1))


def generate_synthetic_benchmark(
	*,
	n_train: int = DEFAULT_SPLIT_SIZES["train"],
	n_validation: int = DEFAULT_SPLIT_SIZES["validation"],
	n_test: int = DEFAULT_SPLIT_SIZES["test"],
	alphas: Sequence[float] = DEFAULT_ALPHAS,
	observation_noise: float = 0.1,
	seed: int = 0,
	hidden_dim: int = 64,
	observation_dim: int = 32,
) -> Dict[str, Dict[str, Dict[str, SyntheticGaussianCodebookDataset]]]:
	"""Generate paired direct and nonlinear synthetic datasets.

	Sample counts apply independently to each alpha and split. The returned
	structure is ``benchmark[view][alpha_key][split]``, where ``view`` is
	``"direct"`` or ``"nonlinear"`` and ``alpha_key`` is e.g. ``"alpha_0.25"``.
	Labels and latent ground truth are included in each dataset for evaluation,
	but should not be used as model inputs or training targets.

	Direct observations are ``x = z_true`` and have no observation noise.
	Nonlinear observations are ``x = f(z_true) + eta``, where the same frozen
	map is shared across all alphas and splits and eta ~ N(0, noise**2 I).
	"""
	split_sizes = {
		"train": n_train,
		"validation": n_validation,
		"test": n_test,
	}
	if any(not isinstance(size, int) or size <= 0 for size in split_sizes.values()):
		raise ValueError("All split sizes must be positive integers")
	alpha_values = tuple(float(alpha) for alpha in alphas)
	if not alpha_values or any(not math.isfinite(alpha) or alpha < 0 for alpha in alpha_values):
		raise ValueError("alphas must be a non-empty sequence of finite non-negative values")
	if len(set(alpha_values)) != len(alpha_values):
		raise ValueError("alphas must not contain duplicates")
	if not math.isfinite(observation_noise) or observation_noise < 0:
		raise ValueError("observation_noise must be finite and non-negative")
	if hidden_dim <= 0 or observation_dim <= 0:
		raise ValueError("hidden_dim and observation_dim must be positive")

	centers = CATEGORY_CENTERS.clone()
	base_variances = BASE_CATEGORY_VARIANCES.clone()
	observation_map = _FrozenObservationMap(
		seed=seed + 1_000_003,
		hidden_dim=hidden_dim,
		output_dim=observation_dim,
	)
	benchmark: Dict[str, Dict[str, Dict[str, SyntheticGaussianCodebookDataset]]] = {
		"direct": {},
		"nonlinear": {},
	}

	split_offsets = {"train": 0, "validation": 1, "test": 2}
	for alpha in alpha_values:
		alpha_key = f"alpha_{alpha:g}"
		benchmark["direct"][alpha_key] = {}
		benchmark["nonlinear"][alpha_key] = {}

		for split, sample_count in split_sizes.items():
			# Reuse labels, latent noise, and observation noise across alpha
			# values within a split. This makes the sweep paired: alpha is the
			# only changed data-generation factor.
			sample_seed = seed + 1_000 * split_offsets[split]
			sample_generator = _make_generator(sample_seed)
			labels = torch.randint(
				low=0,
				high=centers.shape[0],
				size=(sample_count,),
				generator=sample_generator,
			)
			epsilon = torch.randn((sample_count, 2), generator=sample_generator)
			selected_variances = base_variances[labels]
			z_true = centers[labels] + float(alpha) * selected_variances.sqrt() * epsilon

			covariance = torch.zeros((sample_count, 2, 2), dtype=torch.float32)
			covariance[:, 0, 0] = selected_variances[:, 0] * float(alpha) ** 2
			covariance[:, 1, 1] = selected_variances[:, 1] * float(alpha) ** 2

			# Paired direct observations are noiseless by design.
			benchmark["direct"][alpha_key][split] = SyntheticGaussianCodebookDataset(
				x=z_true.clone(),
				z_true=z_true.clone(),
				k_true=labels.clone(),
				covariance=covariance.clone(),
				alpha=float(alpha),
				observation_noise=0.0,
			)

			mapped_x = observation_map(z_true)
			if observation_noise:
				noise_generator = _make_generator(sample_seed + 500_009)
				mapped_x = mapped_x + observation_noise * torch.randn(
					mapped_x.shape, generator=noise_generator
				)
			benchmark["nonlinear"][alpha_key][split] = SyntheticGaussianCodebookDataset(
				x=mapped_x,
				z_true=z_true.clone(),
				k_true=labels.clone(),
				covariance=covariance.clone(),
				alpha=float(alpha),
				observation_noise=float(observation_noise),
			)

	return benchmark
