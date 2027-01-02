# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for how the backend makes Transformers' rope updates static."""

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, Phi3Config
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.models.phi3.modeling_phi3 import (
    Phi3RotaryEmbedding,
    apply_rotary_pos_emb,
)

from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.transformers.utils import (
    can_enable_torch_compile,
    maybe_disable_dynamic_rope_update,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

MAX_POSITION_EMBEDDINGS = 128
CONFIG_KWARGS = dict(
    hidden_size=64,
    num_attention_heads=4,
    num_hidden_layers=1,
    max_position_embeddings=MAX_POSITION_EMBEDDINGS,
)
DYNAMIC = {"rope_type": "dynamic", "factor": 4.0, "rope_theta": 1e4}
ORIGINAL = MAX_POSITION_EMBEDDINGS // 2

LLAMA_CONFIG = LlamaConfig(**CONFIG_KWARGS, rope_parameters=DYNAMIC)
PHI3_CONFIG = Phi3Config(
    **CONFIG_KWARGS,
    original_max_position_embeddings=ORIGINAL,
    rope_parameters={
        "rope_type": "longrope",
        "short_factor": [1.0] * 8,
        "long_factor": [4.0] * 8,
        "rope_theta": 1e4,
    },
)


def make_vllm_config(hf_config, max_model_len: int) -> SimpleNamespace:
    model_config = SimpleNamespace(hf_config=hf_config, max_model_len=max_model_len)
    return SimpleNamespace(model_config=model_config)


def forbid_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if `@dynamic_rope_update` still runs, since it syncs on `torch.max`."""

    def fail(*args, **kwargs):
        raise AssertionError("rope update still runs")

    monkeypatch.setattr(torch, "max", fail)


@pytest.mark.parametrize(
    "rope_parameters,max_model_len,compilable",
    [
        (DYNAMIC, MAX_POSITION_EMBEDDINGS, True),
        (DYNAMIC, MAX_POSITION_EMBEDDINGS + 1, False),
        # Longrope is frozen at init, so only dynamic rope matters
        (
            {"full_attention": DYNAMIC, "sliding_attention": {"rope_type": "longrope"}},
            MAX_POSITION_EMBEDDINGS,
            True,
        ),
    ],
)
def test_can_enable_torch_compile(rope_parameters, max_model_len, compilable):
    """Dynamic rope only blocks compilation when it can still rescale."""
    config = SimpleNamespace(
        max_position_embeddings=MAX_POSITION_EMBEDDINGS,
        rope_parameters=rope_parameters,
    )
    config.get_text_config = lambda: config
    vllm_config = make_vllm_config(config, max_model_len)
    assert can_enable_torch_compile(vllm_config) is compilable


@pytest.mark.parametrize(
    "config,rotary_cls,max_model_len,ref_len",
    [
        (LLAMA_CONFIG, LlamaRotaryEmbedding, MAX_POSITION_EMBEDDINGS, 8),
        # Longrope uses the long factors iff `max_model_len` exceeds the original
        (PHI3_CONFIG, Phi3RotaryEmbedding, ORIGINAL, 8),
        (PHI3_CONFIG, Phi3RotaryEmbedding, ORIGINAL + 1, ORIGINAL + 1),
    ],
)
def test_disable_dynamic_rope_update(
    monkeypatch, config, rotary_cls, max_model_len, ref_len
):
    """No sync, and short positions get HF's frequencies for `ref_len` positions."""
    x, short = torch.zeros(1), torch.arange(8)[None]
    expected = rotary_cls(config)(x, torch.arange(ref_len)[None])

    rotary_emb = rotary_cls(config)
    vllm_config = make_vllm_config(config, max_model_len)
    maybe_disable_dynamic_rope_update(rotary_emb, vllm_config)

    forbid_sync(monkeypatch)
    actual = rotary_emb(x, short)
    assert all(torch.equal(e[:, :8], a) for e, a in zip(expected, actual))


@pytest.mark.parametrize("native", [False, True])
def test_long_rope_per_request(native):
    """Each request in a batch gets the factors Transformers uses for its length."""
    lengths = (ORIGINAL - 1, ORIGINAL + 1, ORIGINAL)
    vllm_config = SimpleNamespace(
        long_rope_threshold=ORIGINAL,
        model_config=SimpleNamespace(
            hf_config=PHI3_CONFIG,
            max_model_len=MAX_POSITION_EMBEDDINGS,
            runner_type="generate",
            dtype=torch.float32,
            get_inputs_embeds_size=lambda: 64,
            enable_prompt_embeds=False,
            uses_mrope=False,
            supports_multimodal_inputs=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=len(lengths), max_num_batched_tokens=sum(lengths)
        ),
    )
    if native:
        with set_current_vllm_config(vllm_config):
            rotary_emb = get_rope(
                16, MAX_POSITION_EMBEDDINGS, rope_parameters=PHI3_CONFIG.rope_parameters
            )
    else:
        rotary_emb = Phi3RotaryEmbedding(PHI3_CONFIG)
        maybe_disable_dynamic_rope_update(rotary_emb, vllm_config)
    model_state = DefaultModelState(vllm_config, rotary_emb, None, torch.device("cpu"))

    positions = torch.cat([torch.arange(n) for n in lengths])
    lengths_tensor = torch.tensor(lengths, dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=len(lengths),
        idx_mapping=torch.arange(len(lengths)),
        query_start_loc=torch.nn.functional.pad(lengths_tensor.cumsum(0), (1, 0)).int(),
        positions=positions,
        num_tokens_after_padding=len(positions),
    )
    req_states = SimpleNamespace(prefill_len=SimpleNamespace(gpu=lengths_tensor))
    positions = model_state.prepare_inputs(batch, req_states)["positions"]
    assert positions is not None

    q = torch.randn(len(positions), 16)
    if native:
        actual = rotary_emb(positions, q, q)[0]
    else:
        cos, sin = rotary_emb(q, positions[None])
        actual = apply_rotary_pos_emb(q[None, None], q[None, None], cos, sin)[0][0, 0]
    for part, x, n in zip(actual.split(lengths), q.split(lengths), lengths):
        cos, sin = Phi3RotaryEmbedding(PHI3_CONFIG)(x, torch.arange(n)[None])
        expected = apply_rotary_pos_emb(x[None, None], x[None, None], cos, sin)[0][0, 0]
        torch.testing.assert_close(part, expected)
