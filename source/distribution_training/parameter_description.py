from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from dataclasses import dataclass
from collections import namedtuple
from typing import Any
import string
import numpy as np
import torch
import torch.distributions as D
from einops import rearrange, unpack, parse_shape, repeat

from .masking import (
    mask_tensor,
    mask_tensor_list,
    mask_log_prob_correction_dict,
    mask_entropy_correction_dict,
)
from .postprocessing import postprocessing_dict, normalization_dict


@dataclass
class DistributionParameter:
    """Description of a single distribution parameter.

    Specifies how a parameter is packed, normalized, and postprocessed.
    """

    name: str
    packing: list[int]
    neutral: float
    postprocessing_pre_mask_flat_names: str | Sequence[str] = ()
    postprocessing_pre_mask_shape_names: str | Sequence[str] = ()
    postprocessing_post_mask_flat_names: str | Sequence[str] = ()
    postprocessing_post_mask_shape_names: str | Sequence[str] = ()
    normalization_name: str | None = None

    def denormalize(
        self,
        x: torch.Tensor,
        factor: float | torch.Tensor,
        offset: float | torch.Tensor,
    ) -> torch.Tensor:
        """Denormalize parameter using specified normalization.

        Args:
            x: Normalized parameter tensor.
            factor: Scaling factor.
            offset: Offset value.

        Returns:
            Denormalized parameter tensor.
        """
        return normalization_dict[self.normalization_name](x, factor, offset)

    @staticmethod
    def postprocessing(x: torch.Tensor, names: str | Sequence[str]) -> torch.Tensor:
        """Apply postprocessing operations to tensor.

        Args:
            x: Input tensor.
            names: Name(s) of postprocessing operations to apply.

        Returns:
            Postprocessed tensor.
        """
        postprocessing_list = [names] if isinstance(names, str) else names

        for name in postprocessing_list:
            x = postprocessing_dict[name](x)
        return x

    def postprocessing_pre_mask_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-mask flat postprocessing.

        Args:
            x: Input tensor (flat).

        Returns:
            Postprocessed tensor.
        """
        return self.postprocessing(x, self.postprocessing_pre_mask_flat_names)

    def postprocessing_post_mask_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Apply post-mask flat postprocessing.

        Args:
            x: Input tensor (flat).

        Returns:
            Postprocessed tensor.
        """
        return self.postprocessing(x, self.postprocessing_post_mask_flat_names)

    def postprocessing_pre_mask_shape(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-mask shape postprocessing.

        Args:
            x: Input tensor (with shape).

        Returns:
            Postprocessed tensor.
        """
        return self.postprocessing(x, self.postprocessing_pre_mask_shape_names)

    def postprocessing_post_mask_shape(self, x: torch.Tensor) -> torch.Tensor:
        """Apply post-mask shape postprocessing.

        Args:
            x: Input tensor (with shape).

        Returns:
            Postprocessed tensor.
        """
        return self.postprocessing(x, self.postprocessing_post_mask_shape_names)


@dataclass
class ParametersetDescription:
    """Description of a parameter set for distribution prediction.

    Specifies how parameters are packed, unpacked, masked, and transformed
    for creating distributions from neural network outputs.
    """

    name: str
    parameter_tuple: tuple[DistributionParameter, ...]
    ground_truth_neutral: float
    channels: int
    spatial_dims: int
    meta_sampling: bool = False
    mask_log_prob_correction_name: str = "default_mask_log_prob_correction"
    mask_entropy_correction_name: str = "default_mask_entropy_correction"
    parameter_split_indices: Sequence[int] | None = None
    affine_loc: torch.Tensor | None = None
    affine_scale: torch.Tensor | None = None
    mask: torch.Tensor | None = None

    @property
    def out_channels(self) -> int:
        """Total number of output channels needed for all parameters."""
        return self.channels * sum(
            [
                np.prod(parameter.packing, dtype=np.int32)
                for parameter in self.parameter_tuple
            ]
        )

    @property
    def parameter_names(self) -> Sequence[str]:
        """List of parameter names."""
        return [parameter.name for parameter in self.parameter_tuple]

    @property
    def packing_list(self) -> list[list[int]]:
        """List of packing specifications for each parameter."""
        return [parameter.packing for parameter in self.parameter_tuple]

    @property
    def neutral_list(self) -> list[float]:
        """List of neutral values for each parameter."""
        return [parameter.neutral for parameter in self.parameter_tuple]

    @property
    def expanded_shape(self) -> str:
        """Einops pattern for expanded (unflattened) shape."""
        return f"b {self.sampling_dim_names} ... c {self.spatial_dim_names}"

    @property
    def flat_shape(self) -> str:
        """Einops pattern for flattened shape."""
        return f"b {self.sampling_dim_names} ... (c {self.spatial_dim_names})"

    @cached_property
    def namedtuple(self) -> type:
        """Named tuple class for parameters."""
        return namedtuple("Parameterset", self.parameter_names)

    def detach_indicator_list(
        self, names_or_indices: Sequence[int | str]
    ) -> list[bool]:
        """Get list of boolean indicators for which parameters to detach.

        Args:
            names_or_indices: Sequence of parameter names or indices to detach.

        Returns:
            List of boolean indicators.
        """
        names_or_indices = set(names_or_indices)

        assert names_or_indices.issubset(
            set(range(len(self.parameter_tuple))) | set(self.parameter_names)
        ), "parameter names unknown"

        return [
            i in names_or_indices or name in names_or_indices
            for i, name in enumerate(self.parameter_names)
        ]

    def detach_parameters(
        self,
        parameter_tuple: Sequence[torch.Tensor],
        names_or_indices: Sequence[int | str],
    ) -> tuple[torch.Tensor, ...]:
        """Detach specified parameters from computation graph.

        Args:
            parameter_tuple: Sequence of parameter tensors.
            names_or_indices: Names or indices of parameters to detach.

        Returns:
            Tuple of parameters with specified ones detached.
        """
        assert len(parameter_tuple) == len(
            self.parameter_tuple
        ), "parameter count wrong"

        return tuple(
            (parameter.detach() if detach_indicator else parameter)
            for i, (parameter, detach_indicator) in enumerate(
                zip(
                    parameter_tuple,
                    self.detach_indicator_list(names_or_indices),
                    strict=True,
                )
            )
        )

    def mask_log_prob_correction(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Apply mask log probability correction.

        Args:
            *args: Positional arguments for correction function.
            **kwargs: Keyword arguments for correction function.

        Returns:
            Corrected log probability.
        """
        return mask_log_prob_correction_dict[self.mask_log_prob_correction_name](
            *args, **kwargs
        )

    def mask_entropy_correction(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Apply mask entropy correction.

        Args:
            *args: Positional arguments for correction function.
            **kwargs: Keyword arguments for correction function.

        Returns:
            Corrected entropy.
        """
        return mask_entropy_correction_dict[self.mask_entropy_correction_name](
            *args, **kwargs
        )

    @property
    def affine_transform(self) -> D.AffineTransform:
        """Affine transformation for distribution."""
        affine_loc = 0 if self.affine_loc is None else self.affine_loc
        affine_scale = 1 if self.affine_scale is None else self.affine_scale
        return D.AffineTransform(loc=affine_loc, scale=affine_scale)

    def affine_transformation(
        self, x: D.Distribution
    ) -> D.Distribution | D.TransformedDistribution:
        """Apply affine transformation to distribution if configured.

        Args:
            x: Input distribution.

        Returns:
            Transformed distribution or original if no transformation.
        """
        if self.affine_loc is None and self.affine_scale is None:
            return x
        else:
            return D.TransformedDistribution(x, [self.affine_transform])

    def get_neutral_parameters(
        self, parameters: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """Create neutral (zero) parameters matching input shapes.

        Args:
            parameters: Sequence of parameter tensors.

        Returns:
            Tuple of neutral parameter tensors.
        """
        return tuple(
            torch.full_like(parameter, neutral)
            for parameter, neutral in zip(parameters, self.neutral_list, strict=True)
        )

    @property
    def sampling_dim_names(self) -> str:
        """Einops dimension name for sampling dimension."""
        return "d" if self.meta_sampling else ""

    @property
    def spatial_dim_names(self) -> str:
        """Einops dimension names for spatial dimensions."""
        reversed_asci = string.ascii_lowercase[:3:-1]
        return " ".join(reversed_asci[: self.spatial_dims])

    @property
    def num_parameters(self) -> int:
        """Number of parameters in this parameter set."""
        return len(self.parameter_tuple)

    def flat_event_shape(
        self, parameter: torch.Tensor, **shape_dict: Any
    ) -> torch.Tensor:
        """Flatten spatial dimensions of parameter.

        Args:
            parameter: Parameter tensor with expanded shape.
            **shape_dict: Additional shape information.

        Returns:
            Flattened parameter tensor.
        """
        return rearrange(
            parameter,
            f"{self.expanded_shape} -> {self.flat_shape}",
            **shape_dict,
        )

    def expand_event_shape(
        self, parameter: torch.Tensor, **shape_dict: Any
    ) -> torch.Tensor:
        """Expand spatial dimensions of parameter.

        Args:
            parameter: Parameter tensor with flat shape.
            **shape_dict: Additional shape information.

        Returns:
            Expanded parameter tensor.
        """
        return rearrange(
            parameter,
            f"{self.flat_shape} -> {self.expanded_shape}",
            **shape_dict,
        )

    def parse_shape(self, prediction: torch.Tensor) -> dict[str, Any]:
        """Parse shape of prediction tensor.

        Args:
            prediction: Prediction tensor.

        Returns:
            Dictionary with parsed shape dimensions.
        """
        shape_dict = parse_shape(
            prediction, f"b {self.sampling_dim_names} _ {self.spatial_dim_names}"
        )
        shape_dict["c"] = self.channels
        return shape_dict

    def split_channels(
        self, prediction: torch.Tensor, **shape_dict: Any
    ) -> torch.Tensor:
        """Split channels dimension according to packing.

        Args:
            prediction: Prediction tensor.
            **shape_dict: Additional shape information.

        Returns:
            Tensor with split channels.
        """
        return rearrange(
            prediction,
            f"b {self.sampling_dim_names} (a c) {self.spatial_dim_names} -> "
            f"b {self.sampling_dim_names} a c {self.spatial_dim_names}",
            **shape_dict,
        )

    def denormalize_parameters(
        self, parameters: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Denormalize all parameters.

        Args:
            parameters: Sequence of normalized parameter tensors.

        Returns:
            List of denormalized parameter tensors.
        """
        return [
            description.denormalize(parameter, self.affine_scale, self.affine_loc)
            for description, parameter in zip(
                self.parameter_tuple, parameters, strict=True
            )
        ]

    def unpack_parameter(
        self, parameter: torch.Tensor, packing: list[int]
    ) -> tuple[torch.Tensor, ...]:
        """Unpack parameter according to packing specification.

        Args:
            parameter: Packed parameter tensor.
            packing: Packing specification.

        Returns:
            Tuple of unpacked parameter tensors.
        """
        return unpack(
            parameter,
            packing,
            f"b {self.sampling_dim_names} * c {self.spatial_dim_names}",
        )

    def unpack_parameters(
        self, prediction: torch.Tensor | Sequence[torch.Tensor], **shape_dict: Any
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """Unpack prediction into individual parameters.

        Args:
            prediction: Prediction tensor(s) from network.
            **shape_dict: Additional shape information.

        Returns:
            Tuple of (unpacked_parameters_list, shape_dict).
        """
        if self.parameter_split_indices is None:
            parameter_split_indices = []
            prediction = [prediction]
        else:
            parameter_split_indices = self.parameter_split_indices

        shape_dict = self.parse_shape(prediction[0])

        splitted_packing_list = np.split(
            np.array(self.packing_list, dtype=object), parameter_split_indices
        )

        return [
            parameter
            for packing_list_part, prediction_part in zip(
                splitted_packing_list, prediction, strict=True
            )
            for parameter in self.unpack_parameter(
                self.split_channels(prediction_part, **shape_dict),
                packing_list_part,
            )
        ], shape_dict

    def mask_parameters(
        self,
        parameters: Sequence[torch.Tensor],
        mask: torch.Tensor | None,
        gt: torch.Tensor | None,
        total_count: int,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor]:
        if mask is None:
            masked_parameters = parameters
            masked_gt = gt
            foreground_count = torch.tensor(
                total_count, dtype=torch.int32, device=parameters[0].device
            )
        else:
            masked_parameters, foreground_count = mask_tensor_list(
                mask,
                self.channels,
                parameters,
                self.neutral_list,
                spatial_dims=self.spatial_dim_names,
            )

            if gt is None:
                masked_gt = None
            else:
                masked_gt = mask_tensor(
                    gt,
                    mask,
                    self.ground_truth_neutral,
                    spatial_dims=self.spatial_dim_names,
                )

        return masked_parameters, masked_gt, foreground_count

    def flat_event_shapes(
        self,
        parameters: Sequence[torch.Tensor],
        shape_dict: dict[str, Any] | None = None,
    ) -> list[torch.Tensor]:
        """Flatten spatial dimensions for all parameters.

        Args:
            parameters: Sequence of parameter tensors.
            shape_dict: Optional shape dictionary.

        Returns:
            List of flattened parameter tensors.
        """
        if shape_dict is None:
            shape_dict = self.parse_shape(parameters[0])
        return [
            self.flat_event_shape(parameter, **shape_dict) for parameter in parameters
        ]

    def broadcast_event_shape(
        self, parameter: torch.Tensor, shape_dict: dict[str, Any]
    ) -> torch.Tensor:
        """Broadcast parameter to include channel dimension.

        Args:
            parameter: Parameter tensor.
            shape_dict: Shape dictionary.

        Returns:
            Broadcasted parameter tensor.
        """
        return repeat(
            parameter,
            f"b {self.sampling_dim_names} ... -> "
            f"b {self.sampling_dim_names} ... c {self.spatial_dim_names}",
            **shape_dict,
        )

    def expand_event_shapes(
        self,
        parameters: Sequence[torch.Tensor],
        shape_dict: dict[str, Any] | None = None,
    ) -> list[torch.Tensor]:
        """Expand spatial dimensions for all parameters.

        Args:
            parameters: Sequence of parameter tensors.
            shape_dict: Optional shape dictionary.

        Returns:
            List of expanded parameter tensors.
        """
        if shape_dict is None:
            shape_dict = self.parse_shape(parameters[0])
        return [
            self.expand_event_shape(parameter, **shape_dict) for parameter in parameters
        ]

    def postprocessing_pre_mask(
        self, parameters: Sequence[torch.Tensor], **shape_dict: Any
    ) -> list[torch.Tensor]:
        """Apply pre-mask postprocessing to parameters.

        Args:
            parameters: Sequence of parameter tensors.
            **shape_dict: Additional shape information.

        Returns:
            List of postprocessed parameter tensors.
        """
        parameters = [
            parameter_description.postprocessing_pre_mask_shape(parameter)
            for parameter_description, parameter in zip(
                self.parameter_tuple, parameters, strict=True
            )
        ]
        return [
            self.expand_event_shape(
                parameter_description.postprocessing_pre_mask_flat(
                    self.flat_event_shape(parameter, **shape_dict)
                ),
                **shape_dict,
            )
            for parameter_description, parameter in zip(
                self.parameter_tuple, parameters, strict=True
            )
        ]

    def postprocessing_post_mask(
        self, parameters: Sequence[torch.Tensor], **shape_dict: Any
    ) -> list[torch.Tensor]:
        """Apply post-mask postprocessing to parameters.

        Args:
            parameters: Sequence of parameter tensors.
            **shape_dict: Additional shape information.

        Returns:
            List of postprocessed parameter tensors.
        """
        parameters = [
            parameter_description.postprocessing_post_mask_shape(parameter)
            for parameter_description, parameter in zip(
                self.parameter_tuple, parameters, strict=True
            )
        ]

        return [
            self.expand_event_shape(
                parameter_description.postprocessing_post_mask_flat(
                    self.flat_event_shape(parameter, **shape_dict)
                ),
                **shape_dict,
            )
            for parameter_description, parameter in zip(
                self.parameter_tuple, parameters, strict=True
            )
        ]

    def unpack_prediction(
        self,
        prediction: torch.Tensor | Sequence[torch.Tensor],
        ground_truth: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        denormalize: bool = False,
    ) -> tuple[
        list[torch.Tensor],
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        int,
        tuple[int, ...],
    ]:
        """Unpack and process prediction into distribution parameters.

        Handles unpacking, postprocessing, masking, and denormalization.

        Args:
            prediction: Prediction tensor(s) from network.
            ground_truth: Optional ground truth tensor.
            mask: Optional mask tensor.
            denormalize: Whether to denormalize parameters.

        Returns:
            Tuple of (parameters, masked_gt, mask, foreground_count, total_count, event_shape).
        """
        if mask is None:
            mask = self.mask

        unpacked_parameters, shape_dict = self.unpack_parameters(prediction)

        spatial_shape = (
            unpacked_parameters[0].shape[-self.spatial_dims :]
            if self.spatial_dims
            else ()
        )
        batch_size = unpacked_parameters[0].shape[0]
        event_shape = (self.channels,) + spatial_shape
        total_count = np.prod(event_shape, dtype=np.int32)

        pre_mask_postprocessed_parameters = self.postprocessing_pre_mask(
            unpacked_parameters, **shape_dict
        )

        if denormalize:
            denormalized_parameters = self.denormalize_parameters(
                pre_mask_postprocessed_parameters
            )
        else:
            denormalized_parameters = pre_mask_postprocessed_parameters

        masked_parameters, masked_gt, foreground_count = self.mask_parameters(
            denormalized_parameters, mask, ground_truth, total_count
        )

        post_mask_postprocessed_parameters = self.postprocessing_post_mask(
            masked_parameters, **shape_dict
        )

        return (
            post_mask_postprocessed_parameters,
            masked_gt,
            mask,
            foreground_count,
            total_count,
            event_shape,
        )

    def get_parameter_dict(
        self, parameters: Sequence[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Create dictionary mapping parameter names to tensors.

        Args:
            parameters: Sequence of parameter tensors.

        Returns:
            Dictionary mapping names to parameters.
        """
        return dict(zip(self.parameter_names, parameters, strict=True))

    def get_parameter_of_name(
        self, parameters: Sequence[torch.Tensor], *names: str
    ) -> torch.Tensor | None:
        """Get parameter tensor by name.

        Args:
            parameters: Sequence of parameter tensors.
            *names: Parameter names to search for (first match returned).

        Returns:
            Parameter tensor or None if not found.
        """
        parameter_dict = self.get_parameter_dict(parameters)
        for name in names:
            if name in parameter_dict:
                return parameter_dict[name]
        else:
            return None

    def contains_parameter(self, *names: str) -> bool:
        """Check if any of the given names are in parameter names.

        Args:
            *names: Parameter names to check.

        Returns:
            True if any name is found.
        """
        (index for index, name in enumerate(names) if name in self.parameter_names)
        return any(name in self.parameter_names for name in names)

    def get_parameter_index(self, *names: str) -> int | None:
        """Get index of parameter by name.

        Args:
            *names: Parameter names to search for (first match returned).

        Returns:
            Parameter index or None if not found.
        """
        return self.get_parameter_of_name(range(len(self.parameter_names)), *names)
