"""Compact Selective 3D Eidetic Memory Unit (CS-3D-EMU).

Input:
    x: [batch, channels, time, height, width] (BCTHW) or
       [batch, time, channels, height, width] (BTCHW).

Output:
    hidden feature at the final observed time: [B, C, H, W], or
    all hidden features with return_sequence=True, in the input layout.

The unit is causal: it cannot access unobserved future frames. An optional
external write mask can prevent writing low-confidence observations into
its compact historical-memory buffer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


InputLayout = Literal["BCTHW", "BTCHW"]
WritePolicy = Literal["all", "none", "mask"]


@dataclass
class CS3DEMUState:
    """Recurrent state and bounded episodic memory for a batch of videos.

    Hidden/cell tensors have shape [B, C, H, W].
    Memory: [B, W, D]; valid: [B, W]; write_ptr: [B].
    Temporal cache: [B, C, Kt-1, H, W] (spatially filtered features).
    Steps: number of observed frames per batch element, shape [B].
    """

    hidden: Tensor
    cell: Tensor
    memory: Tensor
    memory_valid: Tensor
    write_ptr: Tensor
    temporal_cache: Tensor
    steps: Tensor

    def detach(self) -> "CS3DEMUState":
        """Detach between chunks for truncated backpropagation through time."""
        return CS3DEMUState(
            hidden=self.hidden.detach(),
            cell=self.cell.detach(),
            memory=self.memory.detach(),
            memory_valid=self.memory_valid.detach(),
            write_ptr=self.write_ptr.detach(),
            temporal_cache=self.temporal_cache.detach(),
            steps=self.steps.detach(),
        )


class CausalFactorized3D(nn.Module):
    """Depthwise spatial -> causal depthwise temporal -> pointwise projection.

    All normalization is frame-local, so using full clips does not introduce
    statistical leakage from future frames via temporal normalization.
    """

    def __init__(
        self,
        channels: int,
        temporal_kernel: int = 3,
        spatial_kernel: int = 3,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if channels < 1 or temporal_kernel < 1 or spatial_kernel < 1:
            raise ValueError("Channels and kernels must be positive.")
        if spatial_kernel % 2 != 1 or temporal_kernel % 2 != 1:
            raise ValueError("Use odd spatial and temporal kernel sizes.")
        if norm_groups < 1:
            raise ValueError("norm_groups must be positive.")
        groups = min(norm_groups, channels)
        while channels % groups:
            groups -= 1

        self.channels = channels
        self.temporal_kernel = temporal_kernel
        self.spatial_dw = nn.Conv3d(
            channels, channels,
            kernel_size=(1, spatial_kernel, spatial_kernel),
            padding=(0, spatial_kernel // 2, spatial_kernel // 2),
            groups=channels, bias=False,
        )
        self.temporal_dw = nn.Conv3d(
            channels, channels,
            kernel_size=(temporal_kernel, 1, 1),
            padding=0, groups=channels, bias=False,
        )
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(groups, channels)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self, x: Tensor, temporal_cache: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        if x.ndim != 5:
            raise ValueError("Expected x: [B, C, T, H, W].")
        b, c, t, h, w = x.shape
        if c != self.channels or t < 1:
            raise ValueError("Input channels mismatch or temporal length is zero.")

        spatial = self.spatial_dw(x)
        cache_len = self.temporal_kernel - 1
        if temporal_cache is None:
            temporal_cache = spatial.new_zeros(b, c, cache_len, h, w)
        elif temporal_cache.shape != (b, c, cache_len, h, w):
            raise ValueError("temporal_cache shape does not match input.")

        if cache_len:
            temporal_input = torch.cat((temporal_cache, spatial), dim=2)
            next_cache = temporal_input[:, :, -cache_len:, :, :].to(dtype=x.dtype)
        else:
            temporal_input = spatial
            next_cache = spatial[:, :, :0, :, :]

        filtered = self.pointwise(self.temporal_dw(temporal_input))
        # GroupNorm over each frame independently, not over the entire clip.
        filtered = filtered.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        filtered = self.norm(filtered)
        filtered = filtered.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        output = x + self.residual_scale * F.silu(filtered)
        return output, next_cache


class CS3DEMU(nn.Module):
    """Compact Selective 3D-Eidetic Memory Unit for a VAD bottleneck.

    Components:
        1. Causal factorized depthwise spatiotemporal filtering.
        2. Single recurrent spatial cell state with shared coupled gates.
        3. Fixed-capacity, low-dimensional FIFO episodic memory.
        4. Top-k cosine-similarity recall with learned spatial readout.
        5. External normality-aware memory write control (optional).

    The module does not generate pixels, use labels, or define anomaly scores.
    The external VAD pipeline supplies only *already available* per-frame
    write decisions when write_policy="mask" is used.

    Calling forward with state=None starts a new video; pass the returned
    state into a subsequent call to continue processing the same video.
    """

    def __init__(
        self,
        channels: int,
        memory_dim: int = 64,
        memory_capacity: int = 16,
        top_k: int = 4,
        temporal_kernel: int = 3,
        spatial_kernel: int = 3,
        temperature: float = 0.1,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if channels < 1 or memory_dim < 1 or memory_capacity < 1:
            raise ValueError("channels, memory_dim, memory_capacity must be positive.")
        if top_k < 1 or top_k > memory_capacity:
            raise ValueError("top_k must be between 1 and memory_capacity.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")

        self.channels = channels
        self.memory_dim = memory_dim
        self.memory_capacity = memory_capacity
        self.top_k = top_k
        self.temperature = temperature

        self.local_filter = CausalFactorized3D(
            channels=channels,
            temporal_kernel=temporal_kernel,
            spatial_kernel=spatial_kernel,
            norm_groups=norm_groups,
        )

        # Four parallel outputs share a single cheap 1x1 convolution.
        # (input gate, output gate, memory fusion gate, cell candidate)
        self.gate_projection = nn.Conv2d(2 * channels, 4 * channels, 1)
        self.cell_norm = nn.GroupNorm(1, channels)

        self.query_projection = nn.Linear(channels, memory_dim, bias=False)
        self.memory_encoder = nn.Linear(channels, memory_dim, bias=False)
        self.memory_to_spatial = nn.Linear(memory_dim, channels, bias=False)
        self._init_gate_bias()

    def _init_gate_bias(self) -> None:
        with torch.no_grad():
            if self.gate_projection.bias is not None:
                self.gate_projection.bias.zero_()
                # Start with a small historical contribution; learn its strength.
                c = self.channels
                self.gate_projection.bias[2 * c : 3 * c].fill_(-2.0)

    def init_state(
        self,
        batch_size: int,
        height: int,
        width: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CS3DEMUState:
        if min(batch_size, height, width) < 1:
            raise ValueError("batch_size, height, width must be positive.")
        parameter = next(self.parameters())
        device = parameter.device if device is None else device
        dtype = parameter.dtype if dtype is None else dtype
        b, c, w, d = batch_size, self.channels, self.memory_capacity, self.memory_dim
        return CS3DEMUState(
            hidden=torch.zeros(b, c, height, width, device=device, dtype=dtype),
            cell=torch.zeros(b, c, height, width, device=device, dtype=dtype),
            memory=torch.zeros(b, w, d, device=device, dtype=dtype),
            memory_valid=torch.zeros(b, w, device=device, dtype=torch.bool),
            write_ptr=torch.zeros(b, device=device, dtype=torch.long),
            temporal_cache=torch.zeros(
                b, c, self.local_filter.temporal_kernel - 1, height, width,
                device=device, dtype=dtype,
            ),
            steps=torch.zeros(b, device=device, dtype=torch.long),
        )

    def reset_state(self, state: CS3DEMUState, reset_mask: Tensor) -> CS3DEMUState:
        """Reset selected batch elements at video boundaries.

        reset_mask: bool tensor [B]; True resets that stream only.
        """
        b, c, h, w = state.hidden.shape
        if reset_mask.shape != (b,):
            raise ValueError("reset_mask must have shape [B].")
        mask = reset_mask.to(device=state.hidden.device, dtype=torch.bool)
        def clear(tensor: Tensor) -> Tensor:
            shaped = mask.view(b, *([1] * (tensor.ndim - 1)))
            return torch.where(shaped, torch.zeros_like(tensor), tensor)

        return CS3DEMUState(
            hidden=clear(state.hidden),
            cell=clear(state.cell),
            memory=clear(state.memory),
            memory_valid=clear(state.memory_valid),
            write_ptr=clear(state.write_ptr),
            temporal_cache=clear(state.temporal_cache),
            steps=clear(state.steps),
        )

    def _check_state(self, state: CS3DEMUState, z: Tensor) -> None:
        b, c, _, h, w = z.shape
        expected = (b, c, h, w)
        if state.hidden.shape != expected or state.cell.shape != expected:
            raise ValueError("Recurrent state has incompatible shape.")
        if state.memory.shape != (b, self.memory_capacity, self.memory_dim):
            raise ValueError("Memory shape is incompatible with configuration.")
        if state.memory_valid.shape != (b, self.memory_capacity):
            raise ValueError("memory_valid has incorrect shape.")
        if state.write_ptr.shape != (b,) or state.steps.shape != (b,):
            raise ValueError("Pointer/step tensors have incorrect shape.")
        if state.temporal_cache.shape != (
            b, c, self.local_filter.temporal_kernel - 1, h, w
        ):
            raise ValueError("Temporal cache shape does not match input.")
        for t in (state.hidden, state.cell, state.memory, state.temporal_cache):
            if t.device != z.device or t.dtype != z.dtype:
                raise ValueError("State and input must have the same device/dtype.")
        for t in (state.write_ptr, state.steps, state.memory_valid):
            if t.device != z.device:
                raise ValueError("All state components must be on the input device.")
        if state.write_ptr.dtype != torch.long or state.steps.dtype != torch.long:
            raise TypeError("write_ptr and steps must be torch.long.")
        if state.memory_valid.dtype != torch.bool:
            raise TypeError("memory_valid must be torch.bool.")

    def _read_memory(self, local: Tensor, state: CS3DEMUState):
        b = local.shape[0]
        pooled = F.adaptive_avg_pool2d(local, 1).flatten(1)
        query = F.normalize(self.query_projection(pooled), p=2, dim=1, eps=1e-6)
        memories = F.normalize(state.memory, p=2, dim=-1, eps=1e-6)
        scores = torch.einsum("bd,bwd->bw", query, memories) / self.temperature
        scores = scores.masked_fill(~state.memory_valid, -torch.finfo(scores.dtype).max)

        values, indices = scores.topk(self.top_k, dim=1)
        selected_valid = state.memory_valid.gather(1, indices)
        weights = torch.softmax(values, dim=1)
        weights = weights * selected_valid.to(weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

        gathered = state.memory.gather(
            dim=1,
            index=indices.unsqueeze(-1).expand(-1, -1, self.memory_dim),
        )
        retrieved = (gathered * weights.unsqueeze(-1)).sum(dim=1)
        spatial_readout = self.memory_to_spatial(retrieved).view(b, self.channels, 1, 1)
        return spatial_readout, indices, weights

    def _update_memory(
        self, cell: Tensor, state: CS3DEMUState, write_mask: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        b = cell.shape[0]
        encoded = self.memory_encoder(F.adaptive_avg_pool2d(cell, 1).flatten(1))
        encoded = F.normalize(encoded, p=2, dim=1, eps=1e-6)

        target_slots = F.one_hot(state.write_ptr, self.memory_capacity).to(torch.bool)
        target_slots = target_slots & write_mask.view(b, 1)
        new_memory = torch.where(
            target_slots.unsqueeze(-1), encoded.unsqueeze(1), state.memory
        )
        new_valid = state.memory_valid | target_slots
        new_ptr = (state.write_ptr + write_mask.long()) % self.memory_capacity
        return new_memory, new_valid, new_ptr

    @staticmethod
    def write_mask_from_errors(
        errors: Tensor,
        threshold: Union[Tensor, float],
    ) -> Tensor:
        """Build an *external* write decision from already observed errors.

        Errors must be computed causally from the previous prediction and the
        current observed frame. Lower error indicates higher confidence.
        Never use future observations or anomaly ground-truth labels here.
        """
        return torch.isfinite(errors) & (errors <= threshold)

    @staticmethod
    def _resolve_mask(
        policy: WritePolicy, given: Optional[Tensor], b: int, t: int,
        device: torch.device,
    ) -> Tensor:
        if policy not in ("all", "none", "mask"):
            raise ValueError("write_policy must be 'all', 'none', or 'mask'.")
        if policy == "mask":
            if given is None or given.shape != (b, t):
                raise ValueError("write_mask must have shape [B,T] for policy='mask'.")
            if given.dtype != torch.bool:
                raise TypeError("write_mask must be boolean.")
            return given.to(device=device)
        if given is not None:
            raise ValueError("write_mask is used only when write_policy='mask'.")
        return torch.full((b, t), policy == "all", device=device, dtype=torch.bool)

    def _recurrent_step(
        self, local: Tensor, state: CS3DEMUState, should_write: Tensor,
        return_aux: bool = False,
    ) -> Tuple[Tensor, CS3DEMUState, Optional[Dict[str, Tensor]]]:
        recalled, indices, weights = self._read_memory(local, state)
        stacked = torch.cat((local, state.hidden), dim=1)
        input_logits, output_logits, fusion_logits, candidate_logits = (
            self.gate_projection(stacked).chunk(4, dim=1)
        )
        input_gate = torch.sigmoid(input_logits)
        output_gate = torch.sigmoid(output_logits)
        fusion_gate = torch.sigmoid(fusion_logits)
        candidate = torch.tanh(candidate_logits)

        cell = (
            (1.0 - input_gate) * state.cell
            + input_gate * candidate
            + fusion_gate * recalled
        )
        hidden = output_gate * torch.tanh(self.cell_norm(cell))
        memory, valid, ptr = self._update_memory(cell, state, should_write)

        updated = CS3DEMUState(
            hidden=hidden,
            cell=cell,
            memory=memory,
            memory_valid=valid,
            write_ptr=ptr,
            temporal_cache=state.temporal_cache,
            steps=state.steps + 1,
        )
        aux = None
        if return_aux:
            aux = {
                "recall_indices": indices,
                "recall_weights": weights,
                "memory_occupancy": valid.sum(dim=1),
                "write_mask": should_write,
            }
        return hidden, updated, aux

    def forward_step(
        self,
        x_t: Tensor,
        state: Optional[CS3DEMUState] = None,
        *,
        write_policy: WritePolicy = "all",
        write_mask: Optional[Tensor] = None,
        detach_state: bool = False,
        return_aux: bool = False,
    ) -> Union[
        Tuple[Tensor, CS3DEMUState],
        Tuple[Tensor, CS3DEMUState, Dict[str, Tensor]],
    ]:
        """Causally process one observed feature frame [B,C,H,W]."""
        if x_t.ndim != 4 or x_t.shape[1] != self.channels:
            raise ValueError("x_t must have shape [B,C,H,W].")
        b, _, h, w = x_t.shape
        if state is None:
            state = self.init_state(b, h, w, device=x_t.device, dtype=x_t.dtype)
        self._check_state(state, x_t.unsqueeze(2))
        mask = None if write_mask is None else write_mask.unsqueeze(1)
        should_write = self._resolve_mask(
            write_policy, mask, b, 1, x_t.device
        )[:, 0]

        local, cache = self.local_filter(x_t.unsqueeze(2), state.temporal_cache)
        state = replace(state, temporal_cache=cache)
        hidden, state, aux = self._recurrent_step(
            local[:, :, 0], state, should_write, return_aux=return_aux
        )
        if detach_state:
            state = state.detach()
        if return_aux:
            return hidden, state, aux
        return hidden, state

    def forward(
        self,
        x: Tensor,
        state: Optional[CS3DEMUState] = None,
        *,
        input_layout: InputLayout = "BCTHW",
        return_sequence: bool = False,
        write_policy: WritePolicy = "all",
        write_mask: Optional[Tensor] = None,
        detach_state: bool = False,
        return_aux: bool = False,
    ) -> Union[
        Tuple[Tensor, CS3DEMUState],
        Tuple[Tensor, CS3DEMUState, Dict[str, Tensor]],
    ]:
        """Process a causal clip and optionally continue an earlier video.

        write_mask [B,T] is used only with write_policy='mask'. It must be
        decided from information already available for each observed frame.
        """
        if input_layout not in ("BCTHW", "BTCHW"):
            raise ValueError("input_layout must be BCTHW or BTCHW.")
        if x.ndim != 5:
            raise ValueError("x must be a 5D tensor.")
        if input_layout == "BTCHW":
            x = x.permute(0, 2, 1, 3, 4)
        b, c, t, h, w = x.shape
        if c != self.channels or t < 1:
            raise ValueError("Input channels mismatch or T=0.")
        if state is None:
            state = self.init_state(b, h, w, device=x.device, dtype=x.dtype)
        self._check_state(state, x)
        decisions = self._resolve_mask(
            write_policy, write_mask, b, t, x.device
        )
        local, next_cache = self.local_filter(x, state.temporal_cache)

        frames = [] if return_sequence else None
        step_aux = [] if return_aux else None
        for time_idx in range(t):
            hidden, state, aux = self._recurrent_step(
                local[:, :, time_idx], state, decisions[:, time_idx],
                return_aux=return_aux,
            )
            if return_sequence:
                frames.append(hidden)
            if return_aux:
                step_aux.append(aux)

        state = replace(state, temporal_cache=next_cache)
        output = torch.stack(frames, dim=2) if return_sequence else hidden
        if return_sequence and input_layout == "BTCHW":
            output = output.permute(0, 2, 1, 3, 4)
        if detach_state:
            state = state.detach()
        if return_aux:
            return output, state, {
                "recall_indices": torch.stack([a["recall_indices"] for a in step_aux], dim=1),
                "recall_weights": torch.stack([a["recall_weights"] for a in step_aux], dim=1),
                "memory_occupancy": torch.stack([a["memory_occupancy"] for a in step_aux], dim=1),
                "write_mask": decisions,
            }
        return output, state


if __name__ == "__main__":
    torch.manual_seed(7)
    model = CS3DEMU(
        channels=32,
        memory_dim=16,
        memory_capacity=8,
        top_k=3,
        temporal_kernel=3,
        spatial_kernel=3,
    )
    model.eval()
    inputs = torch.randn(2, 32, 6, 12, 12)

    # Clip forward, with a full sequence of causally produced bottleneck maps.
    sequence, state_full, info = model(inputs, return_sequence=True, return_aux=True)
    assert sequence.shape == inputs.shape
    assert state_full.memory_valid.sum().item() == 12
    assert info["recall_indices"].shape == (2, 6, 3)

    # Streaming must agree with clip inference (in eval mode).
    stream_state = None
    outputs = []
    for i in range(inputs.shape[2]):
        frame_output, stream_state = model.forward_step(
            inputs[:, :, i], state=stream_state
        )
        outputs.append(frame_output)
    stream_sequence = torch.stack(outputs, dim=2)
    torch.testing.assert_close(sequence, stream_sequence, rtol=1e-5, atol=1e-6)

    # Selective memory writing (simulating externally supplied confidence).
    allow_write = torch.tensor(
        [[True, True, False, False, True, True],
         [True, False, True, False, True, False]], dtype=torch.bool
    )
    _, masked_state = model(
        inputs, write_policy="mask", write_mask=allow_write
    )
    assert masked_state.memory_valid.sum().item() == int(allow_write.sum())

    # Differentiability through local filters, gates, and memory read/write.
    model.train()
    predictions, _ = model(inputs, return_sequence=True)
    loss = predictions.square().mean()
    loss.backward()
    assert model.gate_projection.weight.grad is not None
    assert model.query_projection.weight.grad is not None
    assert model.memory_encoder.weight.grad is not None
    print("CS-3D-EMU self-test passed:", tuple(sequence.shape))
