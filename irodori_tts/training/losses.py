"""Rectified-flow training losses."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from irodori_tts.config import TrainConfig
from irodori_tts.meanflow import (
    EncodedConditions,
    adaptive_meanflow_loss,
    apply_condition_profile,
    compute_teacher_meanflow_target,
    conditions_to_device,
    index_conditions,
    sample_meanflow_interval,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.rf import rf_interpolate, rf_velocity_target


def echo_style_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Echo/JAX-style diffusion loss:
    - take mean squared error over loss_masked tokens
    - divide by mean valid-token ratio (short samples get up-weighted)

    If loss_mask == valid_mask, this reduces to standard masked MSE.
    """
    diff = (pred - target) ** 2
    diff = diff.mean(dim=-1)  # (B, S)
    loss_weight = loss_mask.float()
    valid_weight = valid_mask.float()

    # Keep normalization stable for degenerate samples with no valid target tokens.
    has_valid = (valid_weight.sum(dim=-1) > 0).float()[:, None]
    denom = (loss_weight * valid_weight * has_valid).mean().clamp_min(1e-6)
    # Zero-fill masked positions instead of multiplying by the mask afterwards:
    # NaN * 0.0 is NaN, so a NaN behind the mask would poison the whole loss.
    # Kept positions are untouched, so the unmasked numerics are unchanged.
    masked_diff = torch.where(loss_mask.bool(), diff, torch.zeros_like(diff))
    return masked_diff.mean() / denom


def utterance_mean_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    diff = (pred - target) ** 2
    diff = diff.mean(dim=-1)
    weight = valid_mask.float()
    # Zero-fill masked positions instead of multiplying by the mask afterwards:
    # NaN * 0.0 is NaN, so a NaN behind the mask would poison the whole loss.
    masked_diff = torch.where(valid_mask.bool(), diff, torch.zeros_like(diff))
    per_sample = masked_diff.sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0)
    return per_sample.mean()


def compute_rf_loss(
    *,
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    mode = str(mode).strip().lower()
    if mode == "echo":
        return echo_style_masked_mse(
            pred,
            target,
            loss_mask=loss_mask,
            valid_mask=valid_mask,
        )
    if mode == "utterance_mean":
        return utterance_mean_masked_mse(pred, target, valid_mask=valid_mask)
    raise ValueError(f"Unsupported rf_loss_mode={mode!r}. Expected 'echo' or 'utterance_mean'.")


def freeze_for_meanflow(model: TextToLatentRFDiT) -> tuple[int, int]:
    """Freeze non-DiT modules; MeanFlow updates the complete student DiT only."""
    dit_prefixes = (
        "cond_module.",
        "delta_cond_module.",
        "in_proj.",
        "blocks.",
        "out_norm.",
        "out_proj.",
    )
    trainable = 0
    frozen = 0
    for name, parameter in model.named_parameters():
        should_train = name.startswith(dit_prefixes)
        parameter.requires_grad_(should_train)
        if should_train:
            trainable += parameter.numel()
        else:
            frozen += parameter.numel()
    return trainable, frozen


def set_meanflow_frozen_modules_eval(model: TextToLatentRFDiT) -> None:
    for name in (
        "pretrained_text_backbone",
        "text_encoder",
        "text_norm",
        "speaker_encoder",
        "speaker_norm",
        "caption_encoder",
        "caption_norm",
        "duration_predictor",
    ):
        module = getattr(model, name, None)
        if module is not None:
            module.eval()


def resolve_meanflow_teacher_device(
    *,
    student_device: torch.device,
    local_rank: int,
    local_world_size: int,
    device_offset: int,
    visible_cuda_devices: int | None = None,
) -> torch.device:
    if device_offset < 0:
        raise ValueError("MeanFlow teacher device offset must be non-negative.")
    if device_offset == 0:
        return student_device
    if student_device.type != "cuda":
        raise ValueError("A separate MeanFlow teacher device requires CUDA.")
    if local_world_size <= 0:
        raise ValueError("MeanFlow local world size must be positive.")
    if not 0 <= local_rank < local_world_size:
        raise ValueError(
            f"MeanFlow local_rank={local_rank} is outside local_world_size={local_world_size}."
        )
    if device_offset < local_world_size:
        raise ValueError(
            "Paired MeanFlow teacher GPUs must not overlap student GPUs: "
            f"offset={device_offset} local_world_size={local_world_size}."
        )
    device_count = (
        torch.cuda.device_count() if visible_cuda_devices is None else visible_cuda_devices
    )
    teacher_index = local_rank + device_offset
    if device_offset + local_world_size > device_count or teacher_index >= device_count:
        raise ValueError(
            "Paired MeanFlow teacher GPU is unavailable: "
            f"local_rank={local_rank} offset={device_offset} "
            f"local_world_size={local_world_size} visible_cuda_devices={device_count}."
        )
    return torch.device(f"cuda:{teacher_index}")


def compute_meanflow_distillation_loss(  # noqa: PLR0913
    *,
    model,
    teacher: TextToLatentRFDiT,
    train_cfg: TrainConfig,
    x0: torch.Tensor,
    latent_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    text_ids: torch.Tensor,
    text_mask: torch.Tensor,
    ref_latent: torch.Tensor | None,
    ref_mask: torch.Tensor | None,
    caption_ids: torch.Tensor | None,
    caption_mask: torch.Tensor | None,
    text_drop: torch.Tensor,
    speaker_drop: torch.Tensor | None,
    caption_drop: torch.Tensor | None,
    use_bf16: bool,
) -> torch.Tensor:
    batch_size = x0.shape[0]
    r, t, delta_t, anchor_mask = sample_meanflow_interval(
        batch_size=batch_size,
        device=x0.device,
        logit_mean=train_cfg.meanflow_time_logit_mean,
        logit_std=train_cfg.meanflow_time_logit_std,
        anchor_prob=train_cfg.meanflow_anchor_prob,
    )
    noise = torch.randn_like(x0)
    x_t = rf_interpolate(x0, noise, t)
    teacher_device = next(teacher.parameters()).device
    cross_device_teacher = teacher_device != x0.device

    def to_teacher(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        return value.to(device=teacher_device, non_blocking=not cross_device_teacher)

    with torch.no_grad(), torch.autocast(device_type=teacher_device.type, enabled=False):
        encoded = EncodedConditions(
            *teacher.encode_conditions(
                text_input_ids=to_teacher(text_ids),
                text_mask=to_teacher(text_mask),
                ref_latent=to_teacher(ref_latent),
                ref_mask=to_teacher(ref_mask),
                caption_input_ids=to_teacher(caption_ids),
                caption_mask=to_teacher(caption_mask),
            )
        )
        base_conditions = apply_condition_profile(
            encoded,
            text_drop=to_teacher(text_drop),
            speaker_drop=to_teacher(speaker_drop),
            caption_drop=to_teacher(caption_drop),
        )
        formula = rf_velocity_target(x0, noise).float()
        target = formula.clone()
        non_anchor_index = torch.nonzero(~anchor_mask, as_tuple=False).squeeze(-1)
        if non_anchor_index.numel() > 0:
            teacher_index = non_anchor_index.to(device=teacher_device)
            rollout_target = compute_teacher_meanflow_target(
                teacher=teacher,
                x_t=to_teacher(x_t.index_select(0, non_anchor_index)),
                t=to_teacher(t.index_select(0, non_anchor_index)),
                r=to_teacher(r.index_select(0, non_anchor_index)),
                conditions=index_conditions(base_conditions, teacher_index),
                latent_mask=to_teacher(latent_mask.index_select(0, non_anchor_index)),
                valid_mask=to_teacher(valid_mask.index_select(0, non_anchor_index)),
                teacher_steps=train_cfg.teacher_steps,
                cfg_text_scale=train_cfg.meanflow_cfg_text_scale,
                cfg_speaker_scale=train_cfg.meanflow_cfg_speaker_scale,
                cfg_caption_scale=train_cfg.meanflow_cfg_caption_scale,
                cfg_min_t=train_cfg.meanflow_cfg_min_t,
                cfg_max_t=train_cfg.meanflow_cfg_max_t,
                sample_chunk_size=train_cfg.meanflow_teacher_chunk_size,
                branch_batch_size=train_cfg.meanflow_teacher_branch_batch_size,
                fuse_base_branch=train_cfg.meanflow_teacher_fuse_base_branch,
            )
            target.index_copy_(
                0,
                non_anchor_index,
                rollout_target.to(
                    device=x0.device,
                    non_blocking=not cross_device_teacher,
                ),
            )
        target = target * valid_mask[:, :, None].float()
        student_conditions = conditions_to_device(
            base_conditions,
            x0.device,
            non_blocking=not cross_device_teacher,
        )

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext():
        pred = model(
            x_t=x_t,
            t=t,
            delta_t=delta_t,
            text_input_ids=text_ids,
            text_mask=text_mask,
            ref_latent=ref_latent,
            ref_mask=ref_mask,
            caption_input_ids=caption_ids,
            caption_mask=caption_mask,
            latent_mask=latent_mask,
            encoded_conditions=(
                student_conditions.text_state,
                student_conditions.text_mask,
                student_conditions.speaker_state,
                student_conditions.speaker_mask,
                student_conditions.caption_state,
                student_conditions.caption_mask,
            ),
        )
    if not isinstance(pred, torch.Tensor):
        raise TypeError("MeanFlow student forward must return one velocity tensor.")
    return adaptive_meanflow_loss(
        pred,
        target,
        valid_mask,
        power=train_cfg.meanflow_adaptive_weight_power,
        eps=train_cfg.meanflow_adaptive_weight_eps,
    )
