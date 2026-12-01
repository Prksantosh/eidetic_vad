"""Unified causal next-frame-prediction architecture for video anomaly detection.

Components (these files must be alongside unified_vad.py):
    rhc_encoder.py : RHCEncoderSE, frame-wise deformation-aware SE encoder
    cs_3d_emu.py : CS3DEMU, causal compact/selective temporal bottleneck
    rhc_decoder.py : RHCDecoder, SE-free 2D future-frame decoder

Input:  observed RGB frames x_1..x_T, shape [B, T, 3, H, W]
Output: prediction for the next, *unobserved* frame, shape [B, 3, H, W].

The model does not implement anomaly scoring or training losses. An anomaly
score must compare this prediction with x_{T+1} *after x_{T+1} is observed*.

State policy:
    * state=None: independent clip / start of a new video; returns a new state.
    * state=previous_state: continue from ONLY NEW observed frames, in order.
    * frame_indices: integer [B,T] (or [B] for forward_step) giving absolute
      per-video indices. With strict_temporal_order=True, this is REQUIRED
      whenever carrying an existing state for any non-reset batch element.
    * reset_mask [B]: reset selected streams BEFORE processing a new clip.
    * video_ids: optional tuple/list of B stable IDs, used to detect accidental
      video changes without a reset; they are never fed into the network.
    * detach_state=True: detach all recurrent tensors on return to truncate
      backpropagation through time (recommended for disjoint training chunks).

Avoid passing overlapping frames twice with a retained state. For overlapping
sliding windows, either (a) use state=None independently for each window, or
(b) keep the state and process only the newly arrived frame(s).

No encoder-to-decoder shortcuts are used: this avoids trivially copying the
latest observed frame via spatial skips. Encoder, memory, and decoder must be
trained together against the true next frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from rhc_encoder import RHCEncoderSE
from cs_3d_emu import CS3DEMU, CS3DEMUState
from rhc_decoder import RHCDecoder


VideoIDs = Tuple[Optional[str], ...]


@dataclass
class VADTemporalState:
    """One per-batch recurrent state; aligned with fixed video-to-batch slots.

    temporal: original CS3DEMUState with hidden/cell/episodic memory/cache.
    last_frame_index: [B] long; -1 if no explicit index has been tracked.
    video_ids: per-batch optional identifiers for checking stream identities.

    This is an *external* state, not a trainable parameter or module buffer.
    A state cannot be serialized with model.state_dict(); save separately if
    exact continuation across process restarts is required.
    """

    temporal: CS3DEMUState
    last_frame_index: Tensor
    video_ids: VideoIDs

    def detach(self) -> "VADTemporalState":
        return VADTemporalState(
            temporal=self.temporal.detach(),
            last_frame_index=self.last_frame_index.detach(),
            video_ids=self.video_ids,
        )

    @property
    def batch_size(self) -> int:
        return int(self.temporal.hidden.shape[0])


class UnifiedPredictiveVAD(nn.Module):
    """RHCNet-SE -> CS-3D-EMU -> RHCNet (without SE).

    The last observed bottleneck state is a learned representation used to
    predict x_{T+1} through the decoder. The memory module does not explicitly
    generate x_{T+1} until trained with a next-frame supervision target.

    forward() for clips:
        x: [B,T,C,H,W]; returns (predicted_frame, next_state) or plus aux.
    forward_step() for streaming:
        x_t: [B,C,H,W]; returns (prediction_of_x_{t+1}, next_state).
    """

    def __init__(
        self,
        encoder: RHCEncoderSE,
        temporal: CS3DEMU,
        decoder: RHCDecoder,
        *,
        strict_temporal_order: bool = True,
        verify_shapes: bool = True,
    ) -> None:
        super().__init__()
        if encoder.input_layout != "BTCHW":
            raise ValueError(
                "UnifiedPredictiveVAD expects encoder.input_layout='BTCHW' "
                "so clips are [B,T,C,H,W]."
            )
        if encoder.out_channels != temporal.channels:
            raise ValueError(
                "Encoder.out_channels must equal temporal.channels: "
                f"{encoder.out_channels} != {temporal.channels}"
            )
        if temporal.channels != decoder.bottleneck_channels:
            raise ValueError(
                "Temporal.channels must equal decoder.bottleneck_channels: "
                f"{temporal.channels} != {decoder.bottleneck_channels}"
            )
        if encoder.output_stride != decoder.upsample_factor:
            raise ValueError(
                "Encoder output_stride must match decoder upsample_factor."
            )
        self.encoder = encoder
        self.temporal = temporal
        self.decoder = decoder
        self.strict_temporal_order = bool(strict_temporal_order)
        self.verify_shapes = bool(verify_shapes)
        self.in_channels = encoder.in_channels
        self.out_channels = decoder.out_channels
        self.bottleneck_channels = encoder.out_channels
        self.output_stride = encoder.output_stride

    @classmethod
    def build_default(
        cls,
        *,
        in_channels: int = 3,
        encoder_channels: Sequence[int] = (32, 64, 128, 192),
        encoder_kernels: Sequence[int] = (7, 5, 3, 3),
        encoder_deformable_stages: Sequence[bool] = (True, True, True, True),
        decoder_channels: Sequence[int] = (192, 128, 64, 32),
        decoder_kernels: Sequence[int] = (3, 3, 5, 7),
        decoder_deformable_stages: Sequence[bool] = (True, True, True, True),
        memory_dim: int = 64,
        memory_capacity: int = 64,
        top_k: int = 4,
        temporal_kernel: int = 3,
        spatial_kernel: int = 3,
        temperature: float = 0.1,
        norm: str = "group",
        output_activation: str = "sigmoid",
        spatial_stride: int = 16,
        strict_temporal_order: bool = True,
        verify_shapes: bool = True,
    ) -> "UnifiedPredictiveVAD":
        """Construct the three *existing* models with compatible dimensions."""
        encoder = RHCEncoderSE(
            in_channels=in_channels,
            stage_channels=encoder_channels,
            kernel_sizes=encoder_kernels,
            deformable_stages=encoder_deformable_stages,
            norm=norm,
            input_layout="BTCHW",
            output_stride=spatial_stride,
        )
        temporal = CS3DEMU(
            channels=encoder.out_channels,
            memory_dim=memory_dim,
            memory_capacity=memory_capacity,
            top_k=top_k,
            temporal_kernel=temporal_kernel,
            spatial_kernel=spatial_kernel,
            temperature=temperature,
        )
        decoder = RHCDecoder(
            bottleneck_channels=encoder.out_channels,
            stage_channels=decoder_channels,
            kernel_sizes=decoder_kernels,
            deformable_stages=decoder_deformable_stages,
            out_channels=in_channels,
            norm=norm,
            output_activation=output_activation,
            upsample_factor=spatial_stride,
        )
        return cls(
            encoder=encoder,
            temporal=temporal,
            decoder=decoder,
            strict_temporal_order=strict_temporal_order,
            verify_shapes=verify_shapes,
        )

    @staticmethod
    def _normalize_video_ids(
        video_ids: Optional[Sequence[Optional[str]]], batch_size: int
    ) -> Optional[VideoIDs]:
        if video_ids is None:
            return None
        if len(video_ids) != batch_size:
            raise ValueError(f"video_ids requires {batch_size} entries")
        if any(v is not None and (not isinstance(v, str) or not v) for v in video_ids):
            raise ValueError("video_ids entries must be nonempty strings or None")
        return tuple(video_ids)

    @staticmethod
    def _normalize_reset_mask(
        reset_mask: Optional[Tensor], batch_size: int, device: torch.device
    ) -> Tensor:
        if reset_mask is None:
            return torch.zeros(batch_size, device=device, dtype=torch.bool)
        if reset_mask.shape != (batch_size,) or reset_mask.dtype != torch.bool:
            raise ValueError("reset_mask must have shape [B] and dtype torch.bool")
        return reset_mask.to(device=device)

    def init_state(
        self,
        batch_size: int,
        image_height: int,
        image_width: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        video_ids: Optional[Sequence[Optional[str]]] = None,
    ) -> VADTemporalState:
        """Initialize clean memory for independent videos at frame boundaries."""
        self._check_spatial_dims(image_height, image_width)
        parameter = next(self.parameters())
        device = parameter.device if device is None else torch.device(device)
        dtype = parameter.dtype if dtype is None else dtype
        temporal_state = self.temporal.init_state(
            batch_size,
            image_height // self.output_stride,
            image_width // self.output_stride,
            device=device,
            dtype=dtype,
        )
        ids = self._normalize_video_ids(video_ids, batch_size)
        return VADTemporalState(
            temporal=temporal_state,
            last_frame_index=torch.full(
                (batch_size,), -1, dtype=torch.long, device=device
            ),
            video_ids=ids if ids is not None else (None,) * batch_size,
        )

    def reset_state(
        self,
        state: VADTemporalState,
        reset_mask: Tensor,
        *,
        new_video_ids: Optional[Sequence[Optional[str]]] = None,
    ) -> VADTemporalState:
        """Return fresh state in selected batch slots; preserve other slots.

        Call when a sample ends or a batch slot is assigned to a different
        video. A state reset is not performed automatically on clip overlap.
        """
        batch = state.batch_size
        reset = self._normalize_reset_mask(
            reset_mask, batch, state.temporal.hidden.device
        )
        incoming = self._normalize_video_ids(new_video_ids, batch)
        if incoming is not None:
            for i in range(batch):
                if not bool(reset[i]) and (
                    state.video_ids[i] is not None
                    and incoming[i] is not None
                    and incoming[i] != state.video_ids[i]
                ):
                    raise ValueError(
                        f"Video changed at batch slot {i} without reset_mask=True"
                    )
        ids = list(state.video_ids)
        for i in range(batch):
            if bool(reset[i]):
                ids[i] = incoming[i] if incoming is not None else None
            elif incoming is not None and incoming[i] is not None:
                ids[i] = incoming[i]
        return VADTemporalState(
            temporal=self.temporal.reset_state(state.temporal, reset),
            last_frame_index=torch.where(
                reset,
                torch.full_like(state.last_frame_index, -1),
                state.last_frame_index,
            ),
            video_ids=tuple(ids),
        )

    def _check_spatial_dims(self, h: int, w: int) -> None:
        if h < self.output_stride or w < self.output_stride:
            raise ValueError(
                f"Image spatial dimensions must be >= {self.output_stride}."
            )
        if h % self.output_stride != 0 or w % self.output_stride != 0:
            raise ValueError(
                f"Image height and width must be divisible by {self.output_stride}."
            )

    def _prepare_state(
        self,
        state: Optional[VADTemporalState],
        *,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
        video_ids: Optional[Sequence[Optional[str]]],
        reset_mask: Optional[Tensor],
    ) -> Tuple[VADTemporalState, Tensor]:
        supplied_ids = self._normalize_video_ids(video_ids, batch_size)
        reset = self._normalize_reset_mask(reset_mask, batch_size, device)
        if state is None:
            state = self.init_state(
                batch_size, height, width,
                device=device, dtype=dtype, video_ids=supplied_ids,
            )
            # No old streams to continue when state=None.
            continued = torch.zeros(batch_size, device=device, dtype=torch.bool)
        else:
            if state.batch_size != batch_size:
                raise ValueError("State batch size changed; initialize a new state.")
            if state.temporal.hidden.shape[-2:] != (
                height // self.output_stride, width // self.output_stride
            ):
                raise ValueError("Spatial resolution changed; reset and reinitialize state.")
            if state.temporal.hidden.device != device or state.temporal.hidden.dtype != dtype:
                raise ValueError("State device/dtype mismatch; reinitialize state.")
            if state.last_frame_index.shape != (batch_size,) or (
                state.last_frame_index.dtype != torch.long
                or state.last_frame_index.device != device
            ):
                raise ValueError("Invalid state.last_frame_index.")
            continued = ~reset
            if supplied_ids is not None:
                for i in range(batch_size):
                    if bool(continued[i]) and (
                        state.video_ids[i] is not None
                        and supplied_ids[i] is not None
                        and supplied_ids[i] != state.video_ids[i]
                    ):
                        raise ValueError(
                            f"Video ID changed at batch slot {i}; explicitly reset its state."
                        )
            if bool(reset.any()) or supplied_ids is not None:
                state = self.reset_state(
                    state, reset,
                    new_video_ids=supplied_ids,
                )
        return state, continued

    def _check_frame_indices(
        self,
        frame_indices: Optional[Tensor],
        state: VADTemporalState,
        continued: Tensor,
        batch_size: int,
        temporal_length: int,
        device: torch.device,
    ) -> Tensor:
        """Validate consecutive indices, including continuity with prior state.

        Negative 1 sentinel denotes a state with untracked indices. Such a
        state cannot subsequently be continued in strict mode without reset.
        """
        if frame_indices is None:
            if self.strict_temporal_order and bool(continued.any()):
                raise ValueError(
                    "State carryover requires frame_indices to verify that frames "
                    "are new and consecutive. Supply [B,T] indices, or use "
                    "state=None for independent (possibly overlapping) clips."
                )
            return state.last_frame_index
        if (
            frame_indices.shape != (batch_size, temporal_length)
            or frame_indices.dtype not in (torch.int32, torch.int64)
            or frame_indices.device != device
        ):
            raise ValueError("frame_indices must be integer [B,T] on the input device")
        if bool((frame_indices < 0).any()):
            raise ValueError("frame_indices must be nonnegative")
        if temporal_length > 1 and bool((frame_indices[:, 1:] - frame_indices[:, :-1] != 1).any()):
            raise ValueError("frame_indices must be consecutive within each clip")
        if bool(continued.any()) and self.strict_temporal_order:
            missing_prior = continued & (state.last_frame_index < 0)
            if bool(missing_prior.any()):
                raise ValueError(
                    "Cannot validate carried state: previous clips had no "
                    "frame_indices. Reset the state and restart with indices."
                )
            expected = state.last_frame_index + 1
            mismatch = continued & (frame_indices[:, 0] != expected)
            if bool(mismatch.any()):
                bad = mismatch.nonzero(as_tuple=False).flatten().tolist()
                raise ValueError(
                    f"Non-contiguous/overlapping frames in batch slots {bad}. "
                    "Process only new frames, or reset state for each clip."
                )
        return frame_indices[:, -1].to(torch.long)

    def _verify_encoder_shape(
        self, encoded: Tensor, batch: int, time: int, height: int, width: int
    ) -> None:
        expected = (
            batch, self.bottleneck_channels, time,
            height // self.output_stride, width // self.output_stride
        )
        if tuple(encoded.shape) != expected:
            raise RuntimeError(
                f"Encoder returned {tuple(encoded.shape)}, expected {expected}"
            )

    def _verify_bottleneck_shape(
        self, bottleneck: Tensor, batch: int, height: int, width: int
    ) -> None:
        expected = (
            batch, self.bottleneck_channels,
            height // self.output_stride, width // self.output_stride
        )
        if tuple(bottleneck.shape) != expected:
            raise RuntimeError(
                f"CS-3D-EMU returned {tuple(bottleneck.shape)}, expected {expected}"
            )

    def _verify_output_shape(
        self, predicted: Tensor, batch: int, height: int, width: int
    ) -> None:
        expected = (batch, self.out_channels, height, width)
        if tuple(predicted.shape) != expected:
            raise RuntimeError(
                f"Decoder returned {tuple(predicted.shape)}, expected {expected}"
            )

    def forward(
        self,
        frames: Tensor,
        state: Optional[VADTemporalState] = None,
        *,
        frame_indices: Optional[Tensor] = None,
        video_ids: Optional[Sequence[Optional[str]]] = None,
        reset_mask: Optional[Tensor] = None,
        write_policy: str = "all",
        write_mask: Optional[Tensor] = None,
        detach_state: bool = False,
        return_aux: bool = False,
    ) -> Union[
        Tuple[Tensor, VADTemporalState],
        Tuple[Tensor, VADTemporalState, Dict[str, Any]],
    ]:
        """Predict x_(last_observed+1) from B independent observed clips.

        frames: [B, T, C, H, W], T >= 1.
        state: if supplied, continue the SAME videos from NEW frames only.
        frame_indices: [B,T] absolute indices for checking frame continuity.
        video_ids: optional stable IDs to catch changed video assignments.
        reset_mask: [B] reset selected streams before consuming the clips.
        write_policy: 'all' (default), 'none', or 'mask'.
        write_mask: [B,T] bool, only with policy='mask'. The caller must
            derive this causally from scores already available at each step.
        detach_state: truncate BPTT on returned state (does not detach output).
        return_aux: return diagnostic shapes and memory recall outputs.
        """
        if frames.ndim != 5:
            raise ValueError("frames must have shape [B,T,C,H,W]")
        b, t, c, h, w = frames.shape
        if b < 1 or t < 1 or c != self.in_channels:
            raise ValueError(
                f"Expected [B>=1,T>=1,C={self.in_channels},H,W]; "
                f"got {tuple(frames.shape)}"
            )
        self._check_spatial_dims(h, w)
        state, continued = self._prepare_state(
            state, batch_size=b, height=h, width=w,
            device=frames.device, dtype=frames.dtype,
            video_ids=video_ids, reset_mask=reset_mask,
        )
        new_last_index = self._check_frame_indices(
            frame_indices, state, continued, b, t, frames.device
        )

        encoded = self.encoder(frames)
        if self.verify_shapes:
            self._verify_encoder_shape(encoded, b, t, h, w)
        output = self.temporal(
            encoded,
            state=state.temporal,
            input_layout="BCTHW",
            return_sequence=False,
            write_policy=write_policy,
            write_mask=write_mask,
            detach_state=detach_state,
            return_aux=return_aux,
        )
        if return_aux:
            bottleneck, temporal_state, memory_aux = output
        else:
            bottleneck, temporal_state = output
        if self.verify_shapes:
            self._verify_bottleneck_shape(bottleneck, b, h, w)
        predicted = self.decoder(bottleneck, output_size=(h, w))
        if self.verify_shapes:
            self._verify_output_shape(predicted, b, h, w)
        updated = VADTemporalState(
            temporal=temporal_state,
            last_frame_index=new_last_index,
            video_ids=state.video_ids,
        )
        if return_aux:
            return predicted, updated, {
                "encoder_features_shape": tuple(encoded.shape),
                "bottleneck_shape": tuple(bottleneck.shape),
                "predicted_frame_shape": tuple(predicted.shape),
                "memory": memory_aux,
            }
        return predicted, updated

    def forward_step(
        self,
        frame: Tensor,
        state: Optional[VADTemporalState] = None,
        *,
        frame_index: Optional[Tensor] = None,
        video_ids: Optional[Sequence[Optional[str]]] = None,
        reset_mask: Optional[Tensor] = None,
        write_policy: str = "all",
        write_mask: Optional[Tensor] = None,
        detach_state: bool = False,
        return_aux: bool = False,
    ) -> Union[
        Tuple[Tensor, VADTemporalState],
        Tuple[Tensor, VADTemporalState, Dict[str, Any]],
    ]:
        """Consume newly observed x_t, then predict x_(t+1) with retained state.

        frame: [B,C,H,W]. frame_index: long [B] absolute observed indices.
        If write_policy='mask', write_mask is [B] bool for CURRENT observed
        frame, usually based on the *previous* output's error against x_t.
        """
        if frame.ndim != 4:
            raise ValueError("frame must have shape [B,C,H,W]")
        b, c, h, w = frame.shape
        if b < 1 or c != self.in_channels:
            raise ValueError(f"Expected [B,{self.in_channels},H,W]; got {tuple(frame.shape)}")
        self._check_spatial_dims(h, w)
        state, continued = self._prepare_state(
            state, batch_size=b, height=h, width=w,
            device=frame.device, dtype=frame.dtype,
            video_ids=video_ids, reset_mask=reset_mask,
        )
        idx = None if frame_index is None else frame_index.view(b, 1)
        new_last_index = self._check_frame_indices(
            idx, state, continued, b, 1, frame.device
        )

        encoded = self.encoder(frame)
        if self.verify_shapes:
            expected = (b, self.bottleneck_channels, h // self.output_stride, w // self.output_stride)
            if tuple(encoded.shape) != expected:
                raise RuntimeError(
                    f"Encoder step returned {tuple(encoded.shape)}, expected {expected}"
                )
        output = self.temporal.forward_step(
            encoded, state=state.temporal,
            write_policy=write_policy,
            write_mask=write_mask,
            detach_state=detach_state,
            return_aux=return_aux,
        )
        if return_aux:
            bottleneck, temporal_state, memory_aux = output
        else:
            bottleneck, temporal_state = output
        if self.verify_shapes:
            self._verify_bottleneck_shape(bottleneck, b, h, w)
        predicted = self.decoder(bottleneck, output_size=(h, w))
        if self.verify_shapes:
            self._verify_output_shape(predicted, b, h, w)
        updated = VADTemporalState(
            temporal=temporal_state,
            last_frame_index=new_last_index,
            video_ids=state.video_ids,
        )
        if return_aux:
            return predicted, updated, {
                "encoder_features_shape": tuple(encoded.shape),
                "bottleneck_shape": tuple(bottleneck.shape),
                "predicted_frame_shape": tuple(predicted.shape),
                "memory": memory_aux,
            }
        return predicted, updated


# Simple alias for import convenience.
PredictiveVAD = UnifiedPredictiveVAD


if __name__ == "__main__":
    # Full end-to-end shape test with a lightweight configuration.
    torch.manual_seed(11)
    model = UnifiedPredictiveVAD.build_default(
        encoder_channels=(8, 12, 16, 24),
        encoder_kernels=(3, 3, 3, 3),
        decoder_channels=(16, 12, 8, 8),
        decoder_kernels=(3, 3, 3, 3),
        memory_dim=8, memory_capacity=4, top_k=2,
    ).eval()
    x = torch.rand(1, 3, 3, 32, 32)
    with torch.no_grad():
        predicted, state, aux = model(x, return_aux=True)
    assert predicted.shape == (1, 3, 32, 32)
    assert aux["encoder_features_shape"] == (1, 24, 3, 2, 2)
    print("Unified model self-test OK:", aux)
