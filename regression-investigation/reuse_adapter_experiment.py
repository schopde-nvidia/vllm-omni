# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Default operation adapter used by Flux3 transformer blocks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


QKNormRopeFn = Callable[["Tensor", "Tensor", "Tensor", Any, "Tensor"], tuple["Tensor", "Tensor"]]


@dataclass(frozen=True)
class Flux3BlockKernelPlan:
    """Constant dispatch decisions for one Flux3 transformer block."""

    qkv_linear: bool = False
    qkv_qknorm_rope: bool = False
    attention_output: bool = False
    mlp_swiglu: bool = False
    mlp_output: bool = False

    @property
    def enabled(self) -> bool:
        return any(
            (
                self.qkv_linear,
                self.qkv_qknorm_rope,
                self.attention_output,
                self.mlp_swiglu,
                self.mlp_output,
            )
        )


class Flux3KernelAdapter:
    """Default block operations behind the Flux3 kernel dispatch boundary.

    The adapter is deliberately stateless and is shared by all transformer
    blocks. Specialized implementations override these coarse operations so
    weight preparation and fused execution do not leak into block forwards.
    """

    backend = "vllm"

    def __init__(self, qk_norm_rope: QKNormRopeFn) -> None:
        self._qk_norm_rope = qk_norm_rope

    def configure_block(self, block: Any, prefix: str) -> Flux3BlockKernelPlan:
        # Default setup is intentionally a no-op. Specialized adapters use
        # these arguments to inspect the block and install a fixed kernel plan.
        del block, prefix
        return Flux3BlockKernelPlan()

    def prepare_input(self, block: Any, hidden_states: Tensor) -> Any:
        if os.environ.get("FLUX3_REUSE_QUANT") != "1":
            return hidden_states
        qkv = getattr(block.qkv, "quant_method", None)
        mlp = getattr(block.mlp_in, "quant_method", None)
        qkernel = getattr(qkv, "kernel", None)
        mkernel = getattr(mlp, "kernel", None)
        if not getattr(self, "_research_diagnostic_logged", False):
            print("RESEARCH_DIAG", type(qkernel).__name__, type(mkernel).__name__, getattr(block.qkv, "tp_size", 1), getattr(block.mlp_in, "tp_size", 1), flush=True)
            self._research_diagnostic_logged = True
        allowed = ("FlashInferCutlassMxfp8LinearKernel", "FlashInferCutedslMxfp8LinearKernel")
        if (qkernel is None or mkernel is None or
            type(qkernel).__name__ not in allowed or
            type(mkernel).__name__ not in allowed or
            getattr(block.qkv, "tp_size", 1) != 1 or getattr(block.mlp_in, "tp_size", 1) != 1):
            return hidden_states
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        key = qkernel.input_quant_key()
        if key is None or key != mkernel.input_quant_key():
            return hidden_states
        q, scale = mxfp8_e4m3_quantize(hidden_states.reshape(-1, hidden_states.shape[-1]), is_sf_swizzled_layout=True)
        qa = QuantizedActivation(q, scale, hidden_states.dtype, hidden_states.shape, key)
        if not getattr(self, "_research_reuse_logged", False):
            print("RESEARCH_SHARED_MXFP8_ACTIVE", flush=True)
            self._research_reuse_logged = True
        return qa

    def qkv_qknorm_rope(self, block: Any, prepared_input: Any, rope: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        if isinstance(prepared_input, QuantizedActivation):
            qkv = block.qkv.quant_method.kernel.apply_weights(block.qkv, prepared_input, None)
        else:
            qkv, _ = block.qkv(prepared_input)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.unflatten(-1, (block.num_heads_local, block.head_dim))
        k = k.unflatten(-1, (block.num_kv_heads_local, block.head_dim))
        v = v.unflatten(-1, (block.num_kv_heads_local, block.head_dim))
        q, k = self._qk_norm_rope(q, k, v, block.norm, rope)
        return q, k, v

    def attention_output(self, block: Any, hidden_states: Tensor) -> Tensor:
        return block.attn_out(hidden_states)

    def mlp(self, block: Any, prepared_input: Any) -> Tensor:
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        if isinstance(prepared_input, QuantizedActivation):
            hidden_states = block.mlp_in.quant_method.kernel.apply_weights(block.mlp_in, prepared_input, None)
        else:
            hidden_states = block.mlp_in(prepared_input)
        return block.mlp_out(block.mlp_act(hidden_states))

    def finalize(self) -> None:
        """Validate adapter state after every transformer block is configured."""


__all__ = ["Flux3BlockKernelPlan", "Flux3KernelAdapter"]
