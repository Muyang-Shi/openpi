from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transforms = tuple(transforms)
        self._output_transforms = tuple(output_transforms)
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    def _get_action_shape(self) -> tuple[int, int]:
        action_horizon = getattr(self._model, "action_horizon", None)
        action_dim = getattr(self._model, "action_dim", None)
        if action_horizon is not None and action_dim is not None:
            return int(action_horizon), int(action_dim)

        config = getattr(self._model, "config", None)
        if config is not None:
            return int(config.action_horizon), int(config.action_dim)

        raise AttributeError("Could not determine model action_horizon/action_dim.")

    def _find_output_transform(self, transform_cls: type) -> Any | None:
        for transform in self._output_transforms:
            if isinstance(transform, transform_cls):
                return transform
        return None

    def _to_backend_tree(self, value: Any):
        if isinstance(value, dict):
            return {k: self._to_backend_tree(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._to_backend_tree(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self._to_backend_tree(v) for v in value)
        if isinstance(value, np.ndarray):
            if self._is_pytorch_model:
                return torch.from_numpy(value).to(self._pytorch_device)
            return jnp.asarray(value)
        return value

    def encode_delta_actions_for_model(self, delta_actions: np.ndarray) -> np.ndarray:
        delta_actions = np.asarray(delta_actions, dtype=np.float32)
        if delta_actions.ndim == 1:
            delta_actions = delta_actions[None, :]

        unnormalize = self._find_output_transform(_transforms.Unnormalize)
        if unnormalize is not None and getattr(unnormalize, "norm_stats", None) is not None:
            action_stats = unnormalize.norm_stats.get("actions")
            if action_stats is not None:
                if unnormalize.use_quantiles:
                    q01 = np.asarray(action_stats.q01[..., : delta_actions.shape[-1]], dtype=np.float32)
                    q99 = np.asarray(action_stats.q99[..., : delta_actions.shape[-1]], dtype=np.float32)
                    delta_actions = delta_actions * 2.0 / (q99 - q01 + 1e-6)
                else:
                    std = np.asarray(action_stats.std[..., : delta_actions.shape[-1]], dtype=np.float32)
                    delta_actions = delta_actions / (std + 1e-6)

        _, action_dim = self._get_action_shape()
        if delta_actions.shape[-1] < action_dim:
            padded = np.zeros(delta_actions.shape[:-1] + (action_dim,), dtype=np.float32)
            padded[..., : delta_actions.shape[-1]] = delta_actions
            delta_actions = padded
        return delta_actions

    @override
    def infer(
        self,
        obs: dict,
        *,
        noise: np.ndarray | None = None,
        return_used_noise: bool = False,
        steering: dict[str, Any] | None = None,
    ) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        used_noise = None
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise
            used_noise = noise
        elif return_used_noise:
            action_horizon, action_dim = self._get_action_shape()
            batch_size = int(inputs["state"].shape[0])
            if self._is_pytorch_model:
                if hasattr(self._model, "sample_noise"):
                    used_noise = self._model.sample_noise(
                        (batch_size, action_horizon, action_dim),
                        sample_rng_or_pytorch_device,
                    )
                else:
                    used_noise = torch.randn(
                        (batch_size, action_horizon, action_dim),
                        device=sample_rng_or_pytorch_device,
                    )
            else:
                used_noise = jax.random.normal(
                    sample_rng_or_pytorch_device,
                    (batch_size, action_horizon, action_dim),
                )
            sample_kwargs["noise"] = used_noise
        if steering is not None and self._is_pytorch_model:
            sample_kwargs["steering"] = self._to_backend_tree(steering)

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        if return_used_noise and used_noise is not None:
            outputs["used_noise"] = used_noise
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
