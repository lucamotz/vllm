# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention over compressed KV states for the Transformers modeling backend."""

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v4.attention import DeepseekV4Attention

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

IndexInputs = tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
"""Index queries, their scales (None with an FP8 index cache) and head weights. All None
if there is nothing to score."""


class CompressedAttention(DeepseekV4Attention):
    """Native DeepSeek-V4's caches, compressor, indexer and sparse attention, without
    the projections, norms and RoPE, which the Transformers model applies itself.

    `get_compressed_attn_cls` adds the kernels of a native platform class (CUDA only).
    """

    _index_inputs: IndexInputs = (None, None, None)
    """What `compress` hands to `attend`."""

    def _init_projections(self, vllm_config: VllmConfig, prefix: str) -> None:
        """The Transformers model has them."""

    def compress(
        self, hidden_states: torch.Tensor, qr: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """Cache the compressed entries of the new tokens and score the selectable ones,
        before `attend` selects and reads them.

        Args:
            hidden_states: Input of the layer, [num_tokens, hidden_size].
            qr: Normed low-rank queries, [num_tokens, q_lora_rank].
            positions: Token positions, [num_tokens].

        """
        assert self.compressor is not None
        kv_score = self.compressor.fused_wkv_wgate(hidden_states)
        self.compressor(kv_score, positions, self.rotary_emb)
        if (indexer := self.indexer) is not None:
            kv_score = indexer.compressor.fused_wkv_wgate(hidden_states)
            weights, _ = indexer.weights_proj(hidden_states)
            self._index_inputs = indexer(
                hidden_states, qr, kv_score, weights, positions, self.rotary_emb
            )

    def attend(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """Cache `kv` in the window and attend to the window and compressed history.

        Args:
            q: Queries of shape [num_tokens, n_local_heads, head_dim].
            kv: Shared key and value of shape [num_tokens, head_dim].

        Returns:
            The attention output, in the shape of `q`.

        """
        # The insert applies RoPE, which is the identity at position 0. The attention
        # only reads the length.
        positions = torch.zeros(q.shape[0], dtype=torch.int64, device=q.device)
        attn_metadata = get_forward_context().attn_metadata
        # A profile run has no cache to insert into
        if isinstance(attn_metadata, dict):
            swa_metadata = cast(
                "DeepseekSparseSWAMetadata",
                attn_metadata[self.swa_cache_layer.prefix],
            )
            torch.ops._C.fused_deepseek_v4_kv_rope_insert(
                kv,
                self.swa_cache_layer.kv_cache,
                swa_metadata.slot_mapping,
                positions,
                self.rotary_emb.cos_sin_cache,
                swa_metadata.block_size,
                getattr(self, "_flashinfer_fp8_kv_scale", None),
                False,
            )
        if missing_heads := self.padded_heads - self.n_local_heads:
            q = F.pad(q, (0, 0, 0, missing_heads))
        q = q.contiguous()
        if self.kv_cache_torch_dtype == torch.float8_e4m3fn:
            # The FP8 query scale is 1
            fp8_max = torch.finfo(torch.float8_e4m3fn).max
            q = q.clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        out = kv.new_empty(kv.shape[0], self.padded_heads, self.head_dim)
        # Not kept, a CUDA graph's memory pool owns them
        index_inputs, self._index_inputs = self._index_inputs, (None, None, None)
        # The indexer reads only the length and device of its first input
        self._sparse_indexer_and_attn(kv, *index_inputs, q, kv, positions, out)
        return out[:, : self.n_local_heads]


def get_compressed_attn_cls(vllm_config: VllmConfig) -> type[CompressedAttention]:
    """`CompressedAttention` with the kernels native DeepSeek-V4 selects on CUDA."""
    from vllm.models.deepseek_v4.nvidia.model import _select_dsv4_attn_cls

    native_cls = _select_dsv4_attn_cls(vllm_config)
    return type(
        f"Transformers{native_cls.__name__}", (CompressedAttention, native_cls), {}
    )
