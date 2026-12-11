"""The server's multi-speaker path on the v5 runtime, end to end except for the codec.

A tiny v5 model is exported as a base checkpoint (with its tokenizer bundled beside
it, as the released repository lays it out), LoRA adapters are trained-looking
v5 adapters written by the v5 trainer's ``save_checkpoint`` with the settings of
``configs/train_v5_small_lora.yaml``, and each is exported to a single file by
``scripts/lora/export_lora_to_safetensors.py``. The server then discovers them,
loads the base plus adapters through ``InferenceRuntime.from_base_with_adapters``
and synthesizes through the speech path, switching and evicting adapters.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from irodori_tts import inference_runtime
from irodori_tts.checkpoint import build_export_config, build_export_metadata
from irodori_tts.config import TrainConfig
from irodori_tts.duration_units import bracket_token_codes
from irodori_tts.inference_runtime import InferenceRuntime, SamplingRequest
from irodori_tts.lora import apply_lora
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.server.config import load_config
from irodori_tts.server.registry import RuntimeRegistry
from irodori_tts.server.schemas import SpeechRequest
from irodori_tts.server.synthesis import synthesize
from irodori_tts.text_normalization import SCOPED_ANNOTATION_TOKENS
from irodori_tts.training.checkpoints import save_checkpoint
from scripts.lora.export_lora_to_safetensors import export
from tests.support import save_tiny_backbone, tiny_backbone_config, tiny_config

REPO_ROOT = Path(__file__).resolve().parents[1]
WORDS = ["[PAD]", "[UNK]", "hello", "world", "Voice", "Style", ":", "low", "calm", "[", "]"]
SPEAKERS = {
    "alice": "11111111-1111-1111-1111-111111111111",
    "bob": "22222222-2222-2222-2222-222222222222",
    "carol": "33333333-3333-3333-3333-333333333333",
}


def _save_tokenizer(directory: Path) -> None:
    tok = Tokenizer(models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(directory)
    save_tiny_backbone(directory, vocab_size=len(WORDS))


def _release_lora_settings() -> dict[str, Any]:
    train = yaml.safe_load((REPO_ROOT / "configs/train_v5_small_lora.yaml").read_text())["train"]
    return {key: value for key, value in train.items() if key.startswith("lora_")}


class FakeCodec:
    """Stand-in for DACVAE: decodes the first latent channel, two samples per frame."""

    latent_dim = 4
    sample_rate = 50
    model = SimpleNamespace(hop_length=2)

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1)


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("v5-release")
    _save_tokenizer(root / "tokenizer")
    cfg = tiny_config(
        text_tokenizer_repo=str(root / "tokenizer"),
        text_vocab_size=len(WORDS),
        text_add_bos=False,
        text_special_tokens=list(SCOPED_ANNOTATION_TOKENS),
        use_duration_predictor=True,
    )
    torch.manual_seed(0)
    base_model = TextToLatentRFDiT(cfg)
    with torch.no_grad():
        base_model.out_proj.weight.normal_(std=0.1)
    # The Duration Predictor reads its bracket table from the weights, as in a release.
    predictor = base_model.duration_predictor
    predictor.set_bracket_codes(
        bracket_token_codes(
            PreTrainedTokenizerFast.from_pretrained(str(root / "tokenizer")),
            predictor.bracket_codes.shape[0],
        )
    )
    base_state = {key: value.clone() for key, value in base_model.state_dict().items()}
    # Laid out as the HF release is: model.safetensors with tokenizer/ beside it.
    base_path = root / "model.safetensors"
    save_file(
        base_state,
        str(base_path),
        metadata=build_export_metadata(
            build_export_config(cfg, None), tiny_backbone_config(len(WORDS)).to_dict()
        ),
    )

    lora_settings = _release_lora_settings()
    lora_dir = root / "LoRA" / "set"
    for index, (speaker, speaker_uuid) in enumerate(SPEAKERS.items()):
        model = TextToLatentRFDiT(cfg)
        model.load_state_dict(base_state)
        train_cfg = TrainConfig(**lora_settings)
        adapter = apply_lora(model, train_cfg)
        generator = torch.Generator().manual_seed(100 + index)
        with torch.no_grad():
            for parameter in adapter.parameters():
                if parameter.requires_grad:
                    parameter.normal_(std=0.2, generator=generator)
        checkpoint_dir = root / "outputs" / f"{speaker}_lora" / "checkpoint_final"
        save_checkpoint(
            checkpoint_dir,
            adapter,
            torch.optim.AdamW(adapter.parameters()),
            None,
            1,
            cfg,
            train_cfg,
            base_init={"mode": "checkpoint", "checkpoint_path": str(base_path)},
        )
        export(
            checkpoint_dir=checkpoint_dir,
            output=lora_dir / f"{speaker}.safetensors",
            name=speaker.capitalize(),
            defaults={"num_steps": 2, "seconds": 1.0, "seed": 7},
            speaker_uuid=speaker_uuid,
        )
    return {"root": root, "base": base_path, "lora_dir": root / "LoRA"}


@pytest.fixture
def registry(release: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(inference_runtime.DACVAECodec, "load", lambda **_kwargs: FakeCodec())
    monkeypatch.delenv("TTS_MAX_LOADED_ADAPTERS", raising=False)
    monkeypatch.delenv("TTS_PRELOAD_SPEAKER_ID", raising=False)
    config = tmp_path / "runtime.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "base_version": "v5-small",
                "base_checkpoint": str(release["base"]),
                "lora_dir": str(release["lora_dir"]),
                "model_device": "cpu",
                "codec_device": "cpu",
                "model_precision": "fp32",
                "codec_precision": "fp32",
                "lora_slots": 2,
                "preload_speaker": SPEAKERS["alice"],
            }
        ),
        encoding="utf-8",
    )
    reg = RuntimeRegistry(load_config(config))
    reg.load()
    return reg


def _speak(registry: RuntimeRegistry, speaker: str, text: str = "hello world") -> torch.Tensor:
    result = synthesize(
        registry,
        registry.cfg,
        SpeechRequest(model=registry.cfg.model_id, input=text, voice=SPEAKERS[speaker]),
    )
    return torch.from_numpy(result.audio)


def _runtime(registry: RuntimeRegistry) -> InferenceRuntime:
    with registry.acquire(SPEAKERS["alice"]) as (runtime, _):
        return runtime


def _peft_adapters(registry: RuntimeRegistry) -> set[str]:
    return set(_runtime(registry).model.peft_config)


def test_exported_adapters_are_discovered_with_their_metadata(registry: RuntimeRegistry):
    specs = {spec.uuid: spec for spec in registry.list_speakers()}
    assert set(specs) == set(SPEAKERS.values())
    alice = specs[SPEAKERS["alice"]]
    assert alice.name == "Alice"
    assert alice.defaults == {"num_steps": 2, "seconds": 1.0, "seed": 7}
    assert registry.cfg.model_id == "irodori-tts-v5-small"


def test_each_speaker_is_its_own_adapter(registry: RuntimeRegistry):
    alice = _speak(registry, "alice")
    bob = _speak(registry, "bob")
    assert alice.shape == bob.shape
    assert torch.isfinite(alice).all()
    assert not torch.allclose(alice, bob)
    # Same speaker, same seed: the same audio, so switching back restores the voice.
    torch.testing.assert_close(_speak(registry, "alice"), alice)


def test_adapter_differs_from_the_base_model(registry: RuntimeRegistry):
    with registry.acquire(SPEAKERS["alice"]) as (runtime, _):
        request = SamplingRequest(text="hello world", seconds=1.0, num_steps=2, seed=7)
        base = runtime.synthesize(request).audio
        kept = runtime.synthesize(SamplingRequest(**{**request.__dict__, "keep_adapter": True}))
    assert not torch.allclose(base, kept.audio)


def test_lru_residency_evicts_and_reloads(registry: RuntimeRegistry):
    runtime = _runtime(registry)
    assert runtime.resident_adapters == [SPEAKERS["alice"]]
    assert _peft_adapters(registry) == {SPEAKERS["alice"]}

    bob_first = _speak(registry, "bob")
    assert _peft_adapters(registry) == {SPEAKERS["alice"], SPEAKERS["bob"]}

    # Two slots, alice pinned: carol evicts bob.
    _speak(registry, "carol")
    assert _peft_adapters(registry) == {SPEAKERS["alice"], SPEAKERS["carol"]}
    assert set(runtime.resident_adapters) == {SPEAKERS["alice"], SPEAKERS["carol"]}

    # Reloaded from its file, bob sounds as before.
    torch.testing.assert_close(_speak(registry, "bob"), bob_first)
    assert _peft_adapters(registry) == {SPEAKERS["alice"], SPEAKERS["bob"]}


def test_single_file_adapters_leave_no_staging_directories(registry: RuntimeRegistry):
    staging_root = Path(tempfile.gettempdir())
    before = set(staging_root.glob("irodori_lora_*"))
    _speak(registry, "bob")
    _speak(registry, "carol")
    assert set(staging_root.glob("irodori_lora_*")) == before


def test_v5_tags_are_accepted(registry: RuntimeRegistry):
    audio = _speak(registry, "alice", "[calm]<soft>hello world</soft>")
    assert torch.isfinite(audio).all()


def _predicted_frames(result: Any) -> float:
    """The Duration Predictor's raw estimate, before rounding to frames and clamping."""
    match = next(
        re.search(r"predicted duration frames=([0-9.]+)", message)
        for message in result.messages
        if "predicted duration frames=" in message
    )
    return float(match.group(1))


def test_predicted_length_follows_the_active_adapter(registry: RuntimeRegistry):
    """Production requests leave ``seconds`` unset. With ``lora_modules_to_save: auto``
    each adapter carries its own Duration Predictor, which must switch with the adapter
    and come back unchanged after an eviction."""
    request = SamplingRequest(text="hello world", num_steps=2, seed=7, trim_tail=False)

    def predicted(speaker: str, *, keep_adapter: bool = True) -> float:
        with registry.acquire(SPEAKERS[speaker]) as (runtime, _):
            spoken = replace(request, keep_adapter=keep_adapter)
            result = runtime.synthesize(spoken)
            # The length that synthesis used is the one predict_seconds reports.
            seconds = runtime.predict_seconds(spoken)
            assert result.audio.shape[-1] == round(seconds * result.sample_rate)
            return _predicted_frames(result)

    alice, bob = predicted("alice"), predicted("bob")
    assert alice != bob
    assert predicted("alice", keep_adapter=False) not in (alice, bob)  # the base model's
    predicted("carol")  # two slots, alice pinned: bob is evicted
    assert SPEAKERS["bob"] not in _peft_adapters(registry)
    assert predicted("bob") == bob
    assert predicted("alice") == alice
