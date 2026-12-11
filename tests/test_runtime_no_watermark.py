"""Inference never creates or invokes a watermark backend.

Upstream watermarks generated audio with SilentCipher; this fork dropped it from the
runtime and from the dependencies.
"""

from __future__ import annotations

import importlib.util
import inspect
from types import SimpleNamespace

import torch

from irodori_tts import inference_runtime
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from tests.support import tiny_model


def _runtime() -> InferenceRuntime:
    model = tiny_model()
    return InferenceRuntime(
        key=RuntimeKey(checkpoint="model.safetensors", model_device="cpu"),
        model_cfg=model.cfg,
        train_cfg={"sampling": {"max_clip_frames": 200, "max_prefix_frames": 7}},
        model=model.eval(),
        tokenizer=SimpleNamespace(
            encode=lambda text: torch.full((len(text),), 2, dtype=torch.long), pad_token_id=0
        ),
        codec=SimpleNamespace(
            sample_rate=50,
            model=SimpleNamespace(hop_length=2),
            decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
        ),
    )


def test_runtime_does_not_create_a_watermark_backend() -> None:
    assert not hasattr(_runtime(), "watermarker")


def test_watermark_module_is_gone() -> None:
    assert importlib.util.find_spec("irodori_tts.watermark") is None
    assert importlib.util.find_spec("silentcipher") is None


def test_finishing_has_no_watermark_stage() -> None:
    assert "watermark" not in inspect.getsource(InferenceRuntime).lower()
    assert "watermark" not in inspect.getsource(inference_runtime).lower().replace(
        "this fork does not watermark", ""
    )


def test_synthesis_reports_no_watermark_stage_or_warning() -> None:
    runtime = _runtime()
    result = runtime.synthesize(
        SamplingRequest(text="abc", seconds=1.0, num_steps=2, seed=1, trim_tail=False)
    )
    assert all("watermark" not in name for name, _ in result.stage_timings)
    assert all("watermark" not in message.lower() for message in result.messages)
