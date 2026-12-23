import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers.cache_utils import DynamicCache

import openpi.models.gemma as _gemma
from openpi.models_pytorch.foretac_blocks import ForeTacBidirectionalFusion
from openpi.models_pytorch.foretac_blocks import ForeTacDeltaForecaster
from openpi.models_pytorch.ftp1_attention_masks import build_action_denoise_layout
from openpi.models_pytorch.ftp1_attention_masks import build_expert_attention_layout
from openpi.models_pytorch.ftp1_attention_masks import build_prefix_attention_layout
from openpi.models_pytorch.ftp1_attention_masks import build_tactile_attention_layout
from openpi.models_pytorch.ftp1_blocks import FourierStateEncoder
from openpi.models_pytorch.ftp1_blocks import FTP1HptTactileEncoder
from openpi.models_pytorch.ftp1_gemma_pytorch import FTP1PaliGemmaWithExpertModel
from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
from openpi.models_pytorch.model_utils import create_sinusoidal_pos_embedding
from openpi.models_pytorch.model_utils import sample_beta
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing
from openpi.tactile_spatial import mask_values


class FTP1Pytorch(nn.Module):
    """FTP1 policy with vision-language, action, and tactile experts."""

    def __init__(self, config: FTP1ModelConfig):
        super().__init__()
        self.config = config
        self.action_dim = config.action_dim
        # FTP1 uses pi05 mode (always uses adarms for action expert)
        self.pi05 = True

        paligemma_config = _gemma.get_config(config.paligemma_variant)  # default: 2b
        action_expert_config = _gemma.get_config(config.action_expert_variant)  # default: 300m
        tactile_expert_config = _gemma.get_config(config.tactile_expert_variant)

        # Conditionally create tactile encoder and expert branch.
        if config.use_tactile_input:
            self.hpt_tactile_encoder = FTP1HptTactileEncoder(config, token_dim=tactile_expert_config.width)
            model_use_tactile_expert = True
        else:
            self.hpt_tactile_encoder = None
            model_use_tactile_expert = False

        if not model_use_tactile_expert:
            tactile_expert_config = None
        self.use_tactile_expert_branch = model_use_tactile_expert

        self.paligemma_with_expert = FTP1PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            tactile_expert_config=tactile_expert_config,
            use_tactile_input=model_use_tactile_expert,
            use_adarms=[False, True],
            use_state_adarms_cond=(config.state_input_mode == "adarms"),
            precision=config.dtype,
        )

        self.state_input_mode = config.state_input_mode
        if self.state_input_mode == "none":
            pass
        elif self.state_input_mode == "vl_expert":
            self.state_encoder = FourierStateEncoder(config.action_dim, paligemma_config.width)
        elif self.state_input_mode in ["action_expert", "adarms"]:
            self.state_encoder = FourierStateEncoder(config.action_dim, action_expert_config.width)
        else:
            raise ValueError(
                f"Invalid state input mode: {self.state_input_mode}; "
                "expected one of ['none', 'vl_expert', 'action_expert', 'adarms']."
            )

        self.foretac = None
        if config.foretac_enabled:
            self.foretac = ForeTacBidirectionalFusion(paligemma_config.width, tactile_expert_config.width)
            self.foretac_time = nn.Embedding(config.foretac_history, tactile_expert_config.width)
            nn.init.normal_(self.foretac_time.weight, std=0.02)
            self.foretac_delta_proj = nn.Linear(config.foretac_taxels, tactile_expert_config.width)
            self.foretac_predictor = ForeTacDeltaForecaster(
                tactile_expert_config.width,
                paligemma_config.width,
                self.hpt_tactile_encoder.total_num_tactile_tokens * config.foretac_taxels,
                config.foretac_horizon,
            )
            if config.foretac_condition_action_latent:
                self.foretac_latent_to_tactile = nn.Linear(
                    self.foretac_predictor.decoder.layers[0].linear2.out_features,
                    tactile_expert_config.width,
                )

        self.action_in_proj = nn.Linear(self.action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, self.action_dim)

        self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
        self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        torch.set_float32_matmul_precision("high")
        # self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False
        self._flash_attn_infer_fallback_logged = False

        msg = "transformers_replace is not installed correctly. Follow the installation instructions in README.md."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

        self.tactile_history_autoencoder = None
        if config.tactile_history_ae is not None:
            from openpi.models_pytorch.tactile_history_autoencoder import TactileHistoryAutoencoder

            # Preserve the initialization order used by the checkpoint layout.
            # HPT is retained for checkpoint and asset compatibility.
            with torch.random.fork_rng(devices=[]):
                self.tactile_history_autoencoder = TactileHistoryAutoencoder(
                    config.tactile_history_ae, tactile_expert_config.width, config.tactile_tokenizer_config
                )
            self.hpt_tactile_encoder.requires_grad_(requires_grad=False)

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            self.paligemma_with_expert.gemma_tactile_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for FTP1Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            self.paligemma_with_expert.gemma_tactile_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for FTP1Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks, *, dtype: torch.dtype):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        zero = torch.zeros((), dtype=dtype, device=att_2d_masks_4d.device)
        neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=att_2d_masks_4d.device)
        return torch.where(att_2d_masks_4d, zero, neg_inf)

    def _get_action_adarms_dtype(self) -> torch.dtype:
        """Get dtype expected by action expert adaRMS conditioning projection."""
        input_layernorm = self.paligemma_with_expert.gemma_expert.model.layers[0].input_layernorm
        if hasattr(input_layernorm, "dense") and input_layernorm.dense is not None:
            return input_layernorm.dense.weight.dtype
        if hasattr(input_layernorm, "weight"):
            return input_layernorm.weight.dtype
        return torch.float32

    def _cast_action_adarms_cond(self, adarms_cond: Tensor | None) -> Tensor | None:
        if adarms_cond is None:
            return None
        target_dtype = self._get_action_adarms_dtype()
        if adarms_cond.dtype != target_dtype:
            adarms_cond = adarms_cond.to(dtype=target_dtype)
        return adarms_cond

    def _get_vlm_branch_dtype(self) -> torch.dtype:
        return self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype

    def _get_action_branch_dtype(self) -> torch.dtype:
        return self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype

    def _get_tactile_branch_dtype(self) -> torch.dtype:
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            return self.paligemma_with_expert.gemma_tactile_expert.model.layers[0].self_attn.q_proj.weight.dtype
        return self._get_action_branch_dtype()

    def _resolve_attn_implementation(self, *, for_inference: bool) -> str:
        attn_impl = str(getattr(self.config, "attn_implementation", "eager"))
        if for_inference and attn_impl == "flash_attention_2":
            if not self._flash_attn_infer_fallback_logged:
                logging.warning(
                    "FTP1 sample_actions falls back to eager attention when attn_implementation=flash_attention_2."
                )
                self._flash_attn_infer_fallback_logged = True
            return "eager"
        return attn_impl

    def _forward_action_branch_full(
        self,
        prefix_embs: Tensor,
        prefix_pad_masks: Tensor,
        suffix_embs: Tensor,
        suffix_pad_masks: Tensor,
        suffix_att_masks: Tensor,
        adarms_cond: Tensor | None,
        *,
        action_active_tail_tokens: int,
        tactile_embs: Tensor | None = None,
        tactile_pad_masks: Tensor | None = None,
        attn_implementation: str | None = None,
    ) -> Tensor:
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            if tactile_embs is not None:
                tactile_embs = tactile_embs.to(dtype=torch.bfloat16)

        attn_impl = attn_implementation or self._resolve_attn_implementation(for_inference=False)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = attn_impl  # noqa: SLF001
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001
        if self.use_tactile_expert_branch and self.paligemma_with_expert.gemma_tactile_expert is not None:
            self.paligemma_with_expert.gemma_tactile_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

        expert_layout = build_expert_attention_layout(
            prefix_pad_masks,
            suffix_pad_masks,
            suffix_att_masks,
            tactile_pad_masks=tactile_pad_masks,
            action_attends_tactile=not self.config.disable_action_tactile_attention,
        )
        att_2d_masks_4d = self._prepare_attention_masks_4d(
            expert_layout.att_2d_masks,
            dtype=self._get_action_branch_dtype(),
        )

        if tactile_embs is not None:
            outputs, _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=expert_layout.position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, tactile_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, None, adarms_cond],
                adarms_active_tail_tokens=[None, None, action_active_tail_tokens],
            )
            return outputs[2]

        outputs, _ = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=expert_layout.position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
            adarms_active_tail_tokens=[None, action_active_tail_tokens],
        )
        return outputs[1]

    def _preprocess_observation(self, observation, *, train=True):
        """Helper method to preprocess observation."""
        # images, img_masks, lang_tokens, lang_masks, state, tactiles, tactile_function_areas, domain_names
        observation = _preprocessing.preprocess_observation_pytorch(observation, train=train, image_keys=None)
        action_masks = observation.action_masks
        if action_masks is not None and action_masks.dtype != torch.bool:
            action_masks = action_masks > 0
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
            observation.state_masks,
            {
                key: mask_values(value, (getattr(observation, "tactile_spatial_mask", None) or {}).get(key))
                for key, value in observation.tactiles.items()
            }
            if observation.tactiles is not None
            else None,
            observation.tactile_function_areas
            if hasattr(observation, "tactile_function_areas") and observation.tactile_function_areas is not None
            else None,
            observation.tactile_sensors
            if hasattr(observation, "tactile_sensors") and observation.tactile_sensors is not None
            else None,
            observation.domain_names
            if hasattr(observation, "domain_names") and observation.domain_names is not None
            else None,
            action_masks,
        )

    def _encode_state_tokens(self, state: Tensor, state_masks: Tensor | None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        state_embs_raw = self.state_encoder(state)
        if state_masks is None:
            state_pad_masks = torch.ones(state.shape[0], state.shape[1], dtype=torch.bool, device=state.device)
        else:
            state_pad_masks = state_masks.to(dtype=torch.bool, device=state.device)
        state_att_masks = torch.zeros(state_pad_masks.shape, dtype=torch.bool, device=state.device)
        state_embs = state_embs_raw * state_pad_masks.unsqueeze(-1).to(dtype=state_embs_raw.dtype)
        return state_embs_raw, state_embs, state_pad_masks, state_att_masks

    def _build_adarms_cond_from_state(self, state_embs_raw: Tensor, adarms_cond: Tensor) -> Tensor:
        state_emb_mean = state_embs_raw.mean(dim=1)
        state_emb_mean = nn.functional.layer_norm(
            state_emb_mean,
            normalized_shape=(state_emb_mean.shape[-1],),
        )
        adarms_cond_norm = nn.functional.layer_norm(
            adarms_cond,
            normalized_shape=(adarms_cond.shape[-1],),
        )
        return torch.cat([state_emb_mean, adarms_cond_norm], dim=-1)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):  # List[(B, C, H, W)], List[(B, )]

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)  # (B, 16*16, 2048)

            bsize, num_img_embs = img_emb.shape[:2]

            # Cache the number of tokens per image (all images have the same count after resize)
            if not hasattr(self, "_image_tokens_per_image") or self._image_tokens_per_image is None:
                self._image_tokens_per_image = num_img_embs

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))  # (B, ) --> (B, 14x14)

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)  # (N, )

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))  # (B, N)

        return embs, pad_masks, att_masks  # (B, N, D), (B, N), (B, N)

    def embed_suffix(self, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        # self.action_in_proj.in_features = 32, self.action_in_proj.out_features = action_expert_config.width
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )  # (B, 1024)
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)  # (B, T, 32) --> (B, T, 1024)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        # time MLP (for adaRMS)
        def time_mlp_func(time_emb):
            x = self.time_mlp_in(time_emb)  # (B, 1024) --> (B, 1024)
            x = F.silu(x)  # swish == silu
            x = self.time_mlp_out(x)  # (B, 1024) --> (B, 1024)
            return F.silu(x)  # (B, 1024) --> (B, 1024)

        time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
        action_time_emb = action_emb  # (B, T, 1024)
        adarms_cond = time_emb  # (B, 1024)

        # Add to input tokens
        embs.append(action_time_emb)

        # embs = [T action tokens], timestamp is an independent adarms_cond token (timestamps transformed through 1 MLP)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))  # (1, N) --> (B, N)

        return embs, pad_masks, att_masks, adarms_cond  # (B, N, D), (B, N), (B, N), (B, 1024)

    def embed_tactile(
        self,
        tactiles,
        tactile_function_areas,
        tactile_sensors,
        fingertip_wrench=None,
        fingertip_wrench_mask=None,
        fingertip_wrench_function_areas=None,
        tactile_coordinate_grids=None,
        tactile_coordinate_mask=None,
        tactile_spatial_mask=None,
        tactile_history_mask=None,
        tactile_history_time_offsets_s=None,
        tactile_encoder_inputs=None,
        tactile_encoder_spatial_masks=None,
    ):
        """Embed tactile inputs using FTP1HptTactileEncoder."""
        if not self.config.use_tactile_input or self.hpt_tactile_encoder is None:
            return None, None
        if self.config.tactile_tokenizer_config.matrix_tactile_enabled and (
            tactiles is None or tactile_function_areas is None or tactile_sensors is None
        ):
            return None, None
        if not self.config.tactile_tokenizer_config.fingertip_wrench_enabled:
            if tactiles is None or tactile_function_areas is None or tactile_sensors is None:
                return None, None
        elif fingertip_wrench is None:
            raise ValueError("This model requires the configured fingertip wrench input")
        if not self.config.tactile_tokenizer_config.matrix_tactile_enabled:
            tactiles = tactile_function_areas = tactile_sensors = None

        def tactile_embed_func(tactiles, tactile_function_areas, tactile_sensors):
            tactile_embs, tactile_pad_masks = self.hpt_tactile_encoder(
                tactiles,
                tactile_function_areas,
                tactile_sensors,
                fingertip_wrench=fingertip_wrench,
                fingertip_wrench_mask=fingertip_wrench_mask,
                fingertip_wrench_function_areas=fingertip_wrench_function_areas,
                tactile_coordinate_grids=tactile_coordinate_grids,
                tactile_coordinate_mask=tactile_coordinate_mask,
                tactile_spatial_mask=tactile_spatial_mask,
            )
            return tactile_embs, tactile_pad_masks

        tactile_embs, tactile_pad_masks = self._apply_checkpoint(
            tactile_embed_func, tactiles, tactile_function_areas, tactile_sensors
        )

        if tactile_embs is None:
            return None, None
        return tactile_embs, tactile_pad_masks

    def _causal_force_history(self, observation):
        history = observation.foretac_history
        valid = observation.foretac_history_mask
        if not history or valid is None or not valid[:, -1].all():
            raise ValueError("Causal force tokenizers require valid observed history ending at the current frame")
        spatial = getattr(observation, "foretac_history_spatial_mask", None) or {}
        result = {}
        for key, value in history.items():
            if value.shape[:2] != valid.shape:
                raise ValueError("Force history temporal mask shape mismatch")
            if not torch.allclose(value[:, -1:], observation.tactiles[key], atol=1e-6, rtol=1e-5):
                raise ValueError("Force history must end at the current tactile observation")
            mask = valid.reshape(*valid.shape, *((1,) * (value.ndim - 2))).bool()
            result[key] = mask_values(torch.where(mask, value, torch.zeros_like(value)), spatial.get(key))
        return result

    def _embed_action_tactile(self, observation, tactiles, areas, sensors):
        if getattr(self, "tactile_history_autoencoder", None) is not None:
            tokens, mask, _, _ = self.tactile_history_autoencoder(observation, reconstruct=False)
            return tokens, mask
        if not self.config.matrix_history_for_action:
            return self.embed_tactile(
                tactiles,
                areas,
                sensors,
                fingertip_wrench=getattr(observation, "fingertip_wrench", None),
                fingertip_wrench_mask=getattr(observation, "fingertip_wrench_mask", None),
                fingertip_wrench_function_areas=getattr(observation, "fingertip_wrench_function_areas", None),
                tactile_coordinate_grids=getattr(observation, "tactile_coordinate_grids", None),
                tactile_coordinate_mask=getattr(observation, "tactile_coordinate_mask", None),
                tactile_spatial_mask=getattr(observation, "tactile_spatial_mask", None),
                tactile_history_mask=getattr(observation, "tactile_history_mask", None),
                tactile_history_time_offsets_s=getattr(observation, "tactile_history_time_offsets_s", None),
                tactile_encoder_inputs=getattr(observation, "tactile_encoder_inputs", None),
                tactile_encoder_spatial_masks=getattr(observation, "tactile_encoder_spatial_masks", None),
            )
        tokens, valid = self.embed_tactile(
            self._causal_force_history(observation),
            areas,
            sensors,
            tactile_coordinate_grids=getattr(observation, "tactile_coordinate_grids", None),
            tactile_coordinate_mask=getattr(observation, "tactile_coordinate_mask", None),
        )
        count = self.hpt_tactile_encoder.total_num_tactile_tokens
        if self.config.matrix_action_all_history_tokens:
            batch, length = observation.foretac_history_mask.shape
            if length != self.config.foretac_history:
                raise ValueError("Action history length must match foretac_history")
            tokens = tokens.reshape(batch, length, count, -1)
            valid = valid.reshape(batch, length, count)
            # Keep the batch union of configured areas, in stable area-id order.
            # Time padding must not change the slot layout or temporal positions.
            active_areas = valid.any(dim=(0, 1))
            tokens = tokens[:, :, active_areas]
            valid = valid[:, :, active_areas] & observation.foretac_history_mask.bool()[:, :, None]
            # Reuse ForeTac's observed-time embeddings; finger identity is already
            # encoded by HPT's function-area embedding. No future labels enter here.
            tokens = tokens + self.foretac_time.weight[None, :, None, :].to(tokens.dtype)
            tokens = torch.where(valid[..., None], tokens, torch.zeros_like(tokens))
            return tokens.flatten(1, 2), valid.flatten(1, 2)
        return tokens[:, -count:], valid[:, -count:]

    def _foretac_prefix(
        self,
        observation,
        prefix,
        prefix_valid,
        *,
        teacher=False,
        supervise=False,
        return_predictions=False,
        return_latents=False,
    ):
        cfg = self.config
        history = observation.foretac_history
        history_masks = getattr(observation, "foretac_history_spatial_mask", None) or {}
        current_masks = getattr(observation, "tactile_spatial_mask", None) or {}
        target_masks = getattr(observation, "foretac_future_spatial_mask", None) or {}
        if history:
            history = {key: mask_values(value, history_masks.get(key)) for key, value in history.items()}
        if not history or observation.foretac_history_mask is None:
            raise ValueError("ForeTac requires an explicit normalized history and validity mask")
        if observation.foretac_history_mask.shape != (prefix.shape[0], cfg.foretac_history):
            raise ValueError("ForeTac history mask must be [B,K]")
        if not observation.foretac_history_mask[:, -1].all():
            raise ValueError("ForeTac requires a valid current tactile frame")
        areas, sensors = observation.tactile_function_areas, observation.tactile_sensors
        if set(history) != set(observation.tactiles):
            raise ValueError("ForeTac history and current sensor keys must match")
        for key, value in history.items():
            if "UniVTACMarkerForce" in sensors[key] and (
                key not in history_masks or key not in current_masks or (supervise and key not in target_masks)
            ):
                raise ValueError("Marker force requires current/history/target spatial validity masks")
            if (
                value.ndim not in (5, 6)
                or value.shape[1] != cfg.foretac_history
                or not 0 < math.prod(value.shape[3:]) <= cfg.foretac_taxels
            ):
                raise ValueError("ForeTac history length or matrix taxel count exceeds configured capacity")
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite tactile observations require a sensor validity mask")
        encoder_history = self._causal_force_history(observation) if cfg.matrix_history_for_action else history
        tokens, valid = self.embed_tactile(encoder_history, areas, sensors)
        batch = tokens.shape[0]
        count = self.hpt_tactile_encoder.total_num_tactile_tokens
        valid = valid & observation.foretac_history_mask.bool().repeat_interleave(count, 1)
        # ForeTac encodes both absolute tactile history and changes relative to
        # the first valid history frame. Add the delta branch after the shared
        # HPT encoder so the tactile tokenizer remains reusable.
        delta_values = tokens.new_zeros(batch, cfg.foretac_history, count, cfg.foretac_taxels)
        for key, values in history.items():
            area_ids = areas[key].long()
            taxels = math.prod(values.shape[3:])
            flat = values.reshape(batch, cfg.foretac_history, values.shape[2], taxels)
            base = flat[:, :1]
            stream_delta = flat - base
            scatter_ids = area_ids[:, None, :, None].expand(-1, cfg.foretac_history, -1, taxels)
            delta_values[..., :taxels].scatter_(2, scatter_ids, stream_delta)
        delta_tokens = self.foretac_delta_proj(delta_values.to(self.foretac_delta_proj.weight.dtype)).to(tokens.dtype)
        tokens = tokens + delta_tokens.reshape(batch, cfg.foretac_history * count, -1)
        temporal = self.foretac_time.weight.repeat_interleave(count, 0)
        tokens = tokens + temporal[None].to(tokens.dtype)
        prefix, tokens = self.foretac(prefix, tokens, prefix_valid, valid)
        delta, forecast_latent = self.foretac_predictor(tokens, prefix, valid, prefix_valid, return_latent=True)
        delta = delta.reshape(batch, cfg.foretac_horizon, count, cfg.foretac_taxels)
        selected = {}
        predictions = {}
        loss_sum = delta.float().sum() * 0
        valid_count = torch.zeros((), device=delta.device, dtype=torch.float32)
        for key, values in history.items():
            taxels = math.prod(values.shape[3:])
            indices = areas[key].long()[:, None, :, None].expand(-1, cfg.foretac_horizon, -1, cfg.foretac_taxels)
            stream_delta = delta.gather(2, indices)[..., :taxels].reshape(batch, cfg.foretac_horizon, *values.shape[2:])
            current = mask_values(observation.tactiles[key], current_masks.get(key))[:, -1:]
            spatial = current_masks.get(key)
            prediction_mask = (
                None if spatial is None else spatial[:, -1:].expand(batch, cfg.foretac_horizon, *spatial.shape[2:])
            )
            if current.shape != values[:, -1:].shape or not torch.allclose(
                current, values[:, -1:], atol=1e-6, rtol=1e-5
            ):
                raise ValueError("History must end at the same normalized current tactile observation")
            future = mask_values(current + stream_delta, prediction_mask)
            predictions[key] = future
            selected[key] = future
            if supervise:
                if observation.foretac_future is None or observation.foretac_future_mask is None:
                    raise ValueError("Training ForeTac requires future targets and boundary mask")
                target = observation.foretac_future[key]
                if target.shape != future.shape or observation.foretac_future_mask.shape != (
                    batch,
                    cfg.foretac_horizon,
                ):
                    raise ValueError("ForeTac target/mask shape mismatch")
                mask = observation.foretac_future_mask.bool()
                while mask.ndim < target.ndim:
                    mask = mask.unsqueeze(-1)
                mask = mask.expand_as(target) & torch.isfinite(target)
                if prediction_mask is not None:
                    mask = mask & prediction_mask.unsqueeze(-1)
                if key in target_masks:
                    mask = mask & target_masks[key].bool().unsqueeze(-1)
                safe_target = torch.where(mask, target, current.expand_as(target)).detach()
                errors = F.smooth_l1_loss(stream_delta.float(), (safe_target - current).float(), reduction="none")
                loss_sum = loss_sum + (errors * mask).sum()
                valid_count = valid_count + mask.sum()
                if teacher:
                    # Boundary padding is not privileged future information.
                    selected[key] = torch.where(mask, safe_target, future)
        if cfg.foretac_condition_action_latent:
            latent_tokens = self.foretac_latent_to_tactile(
                forecast_latent.to(self.foretac_latent_to_tactile.weight.dtype)
            )
            latent_tokens = latent_tokens.reshape(batch, cfg.foretac_horizon, self.hpt_tactile_encoder.token_dim).to(
                tokens.dtype
            )
            future_tokens = latent_tokens
            future_valid = (
                valid.reshape(batch, cfg.foretac_history, count)
                .any(dim=(1, 2))[:, None]
                .expand(-1, cfg.foretac_horizon)
            )
        else:
            future_tokens, future_valid = self.embed_tactile(selected, areas, sensors)
        result = (prefix, future_tokens, future_valid, loss_sum / valid_count.clamp(min=1))
        if return_latents:
            return (*result, predictions if return_predictions else None, forecast_latent)
        if return_predictions:
            return (*result, predictions)
        return result

    def forward(
        self,
        observation,
        actions,
        noise=None,
        time=None,
        *,
        training_step=None,
        total_train_steps=None,
        history_ae_diagnostics=False,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""

        reconstruction_result = None
        reconstruction_aux = None
        if getattr(self, "tactile_history_autoencoder", None) is not None:
            ae = self.tactile_history_autoencoder
            if self.training and training_step is None:
                raise ValueError("History AE training requires an explicit optimizer step")
            step = training_step if training_step is not None else ae.cfg.warmup_steps + ae.cfg.kl_ramp_steps
            reconstruction_result = ae(observation, reconstruct=True, diagnostics=history_ae_diagnostics)
            reconstruction_aux = ae.auxiliary_loss(reconstruction_result[2], step)
            if self.training and step < ae.cfg.warmup_steps:
                # No VLM/action forward: AdamW does not update parameters whose grad is None.
                return {
                    "loss": reconstruction_aux,
                    "ae_auxiliary_loss": reconstruction_aux,
                    "ae_warmup": reconstruction_aux.new_tensor(1.0),
                    **reconstruction_result[2],
                }

        (
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            state_masks,
            tactiles,
            tactile_function_areas,
            tactile_sensors,
            domain_names,
            action_masks,
        ) = self._preprocess_observation(observation, train=True)

        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Action dim mismatch: batch actions last dim is {actions.shape[-1]}, "
                f"but model.action_dim is {self.action_dim}. "
                "Please align dataset output dim with model config."
            )
        if action_masks is not None and action_masks.shape[-1] != self.action_dim:
            raise ValueError(
                f"Action-mask dim mismatch: action_mask last dim is {action_masks.shape[-1]}, "
                f"but model.action_dim is {self.action_dim}. "
                "Please align dataset output dim with model config."
            )

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)  # (B, T, D)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)  # (B, )

        time_expanded = time[:, None, None]  # (B, 1, 1)
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            x_t, time
        )  # dim=1024 for 300m gemma
        if reconstruction_result is not None:
            tactile_embs, tactile_pad_masks = reconstruction_result[:2]
        else:
            tactile_embs, tactile_pad_masks = self._embed_action_tactile(
                observation, tactiles, tactile_function_areas, tactile_sensors
            )
        if self.config.use_tactile_input and tactile_embs is None:
            raise ValueError(
                "self.config.use_tactile_input=True, requires valid tactile inputs, but tactile embeddings are None."
            )

        if self.state_input_mode != "none":
            state_embs_raw, state_embs, state_pad_masks, state_att_masks = self._encode_state_tokens(state, state_masks)
        else:
            pass

        if self.state_input_mode == "vl_expert":
            prefix_embs = torch.cat([state_embs, prefix_embs], dim=1)
            prefix_pad_masks = torch.cat([state_pad_masks, prefix_pad_masks], dim=1)
            prefix_att_masks = torch.cat([state_att_masks, prefix_att_masks], dim=1)
        elif self.state_input_mode == "action_expert":
            suffix_embs = torch.cat([state_embs, suffix_embs], dim=1)
            suffix_pad_masks = torch.cat([state_pad_masks, suffix_pad_masks], dim=1)
            suffix_att_masks = torch.cat([state_att_masks, suffix_att_masks], dim=1)
        elif self.state_input_mode == "adarms":
            adarms_cond = self._build_adarms_cond_from_state(state_embs_raw, adarms_cond)
        else:
            pass

        tactile_loss = None
        action_tactile_embs = tactile_embs
        action_tactile_pad_masks = tactile_pad_masks
        teacher = False
        if self.foretac is not None:
            if self.training and (training_step is None or total_train_steps is None or total_train_steps <= 0):
                raise ValueError("ForeTac curriculum requires explicit optimizer step and total training steps")
            teacher = self.training and training_step < self.config.foretac_teacher_fraction * total_train_steps
            refined_prefix_embs, future_tactile_embs, future_tactile_pad_masks, tactile_loss = self._foretac_prefix(
                observation, prefix_embs, prefix_pad_masks, teacher=teacher, supervise=True
            )
            if self.config.foretac_condition_action_latent:
                action_tactile_embs = torch.cat((tactile_embs, future_tactile_embs), dim=1)
                action_tactile_pad_masks = torch.cat((tactile_pad_masks, future_tactile_pad_masks), dim=1)
            elif self.config.foretac_condition_action:
                prefix_embs = refined_prefix_embs
                action_tactile_embs = future_tactile_embs
                action_tactile_pad_masks = future_tactile_pad_masks

        # Current FTP1 action branch:
        # - suffix_embs are action tokens (+ optional state tokens for state_input_mode='action_expert'),
        # - timestep is injected via adarms_cond (not an explicit suffix token).
        action_active_tail_tokens = min(self.config.action_horizon, suffix_pad_masks.shape[1])
        adarms_cond = self._cast_action_adarms_cond(adarms_cond)
        action_out = self._forward_action_branch_full(
            prefix_embs,
            prefix_pad_masks,
            suffix_embs,
            suffix_pad_masks,
            suffix_att_masks,
            adarms_cond,
            action_active_tail_tokens=action_active_tail_tokens,
            tactile_embs=action_tactile_embs if self.use_tactile_expert_branch else None,
            tactile_pad_masks=action_tactile_pad_masks if self.use_tactile_expert_branch else None,
            attn_implementation=self._resolve_attn_implementation(for_inference=False),
        )

        action_out = action_out[:, -self.config.action_horizon :]
        action_out = action_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(action_out):
            return self.action_out_proj(action_out)  # (B, T, self.action_dim), self.action_dim is set in the confifg

        v_t = self._apply_checkpoint(action_out_proj_func, action_out)

        if action_masks is not None:
            loss_per_element = F.mse_loss(u_t, v_t, reduction="none")
            loss = loss_per_element * action_masks
            mask_sum = action_masks.sum().clamp(min=1)
            loss = loss.sum() / mask_sum
        else:
            loss = F.mse_loss(u_t, v_t, reduction="none").mean()

        if reconstruction_aux is not None:
            return {
                "loss": loss + reconstruction_aux,
                "action_loss": loss,
                "ae_auxiliary_loss": reconstruction_aux,
                "ae_warmup": loss.new_tensor(0.0),
                **reconstruction_result[2],
            }
        if tactile_loss is not None:
            return {
                "loss": loss + self.config.foretac_loss_weight * tactile_loss,
                "action_loss": loss,
                "tactile_loss": tactile_loss,
                "foretac_teacher": loss.new_tensor(float(teacher)),
            }
        # Return the action loss under the same metric keys for every branch.
        return {"loss": loss, "action_loss": loss}

    @torch.no_grad()
    def sample_actions(
        self,
        device,
        observation,
        noise=None,
        num_steps=10,
        *,
        return_future_tactile_predictions=False,
        return_foretac_latents=False,
    ):
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""

        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        (
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            state_masks,
            tactiles,
            tactile_function_areas,
            tactile_sensors,
            domain_names,
            action_masks,
        ) = self._preprocess_observation(observation, train=False)

        # get tactile embeddings + masks
        if self.config.use_tactile_input:
            tactile_embs, tactile_pad_masks = self._embed_action_tactile(
                observation, tactiles, tactile_function_areas, tactile_sensors
            )
        else:
            tactile_embs, tactile_pad_masks = None, None
        if self.config.use_tactile_input and tactile_embs is None:
            raise ValueError(
                "self.config.use_tactile_input=True, requires valid tactile inputs, but tactile embeddings are None."
            )
        tactile_pack = (tactile_embs, tactile_pad_masks) if tactile_pad_masks is not None else None
        cached_static_suffix_pad_masks = None

        # get prefix embs, masks & position ids (vlm branch cache)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)

        if self.state_input_mode != "none":
            state_embs_raw, state_embs, state_pad_masks, state_att_masks = self._encode_state_tokens(state, state_masks)
            state_embs_pack = (state_embs_raw, state_embs, state_pad_masks, state_att_masks)
        else:
            state_embs_pack = None
        if self.state_input_mode == "vl_expert":
            prefix_embs = torch.cat([state_embs, prefix_embs], dim=1)
            prefix_pad_masks = torch.cat([state_pad_masks, prefix_pad_masks], dim=1)
            prefix_att_masks = torch.cat([state_att_masks, prefix_att_masks], dim=1)
        action_tactile_embs = tactile_embs
        action_tactile_pad_masks = tactile_pad_masks
        future_predictions = None
        foretac_latents = None
        if self.foretac is not None:
            forecast = self._foretac_prefix(
                observation,
                prefix_embs,
                prefix_pad_masks,
                return_predictions=return_future_tactile_predictions,
                return_latents=return_foretac_latents,
            )
            refined_prefix_embs, future_tactile_embs, future_tactile_pad_masks, _ = forecast[:4]
            if return_future_tactile_predictions:
                future_predictions = forecast[4]
            foretac_latents = forecast[5] if return_foretac_latents else None
            if self.config.foretac_condition_action_latent:
                action_tactile_embs = torch.cat((tactile_embs, future_tactile_embs), dim=1)
                action_tactile_pad_masks = torch.cat((tactile_pad_masks, future_tactile_pad_masks), dim=1)
            elif self.config.foretac_condition_action:
                prefix_embs = refined_prefix_embs
                action_tactile_embs = future_tactile_embs
                action_tactile_pad_masks = future_tactile_pad_masks
            tactile_pack = (action_tactile_embs, action_tactile_pad_masks)
        # Cache the same tactile conditioning used by the action training path.
        tactile_embs = action_tactile_embs
        tactile_pad_masks = action_tactile_pad_masks
        past_key_values = None
        attn_impl = self._resolve_attn_implementation(for_inference=True)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = attn_impl  # noqa: SLF001
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001
        if self.use_tactile_expert_branch and tactile_embs is not None:
            assert self.paligemma_with_expert.gemma_tactile_expert is not None
            self.paligemma_with_expert.gemma_tactile_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

        prefix_layout = build_prefix_attention_layout(prefix_pad_masks, prefix_att_masks)
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(
            prefix_layout.att_2d_masks,
            dtype=self._get_vlm_branch_dtype(),
        )
        if self.use_tactile_expert_branch and tactile_embs is not None:
            tactile_branch_dtype = self._get_tactile_branch_dtype()
            if tactile_embs.dtype != tactile_branch_dtype:
                tactile_embs = tactile_embs.to(dtype=tactile_branch_dtype)

            tactile_layout = build_tactile_attention_layout(
                tactile_pad_masks,
                position_offset=prefix_layout.position_ids[:, -1:] + 1,
            )

            # Cache VLM tokens first.
            _, vlm_past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_layout.position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None, None],
                use_cache=True,
            )

            # Then cache tactile tokens and merge both caches.
            tactile_att_2d_masks_4d = self._prepare_attention_masks_4d(
                tactile_layout.att_2d_masks,
                dtype=tactile_branch_dtype,
            )
            _, tactile_past_key_values = self.paligemma_with_expert.forward(
                attention_mask=tactile_att_2d_masks_4d,
                position_ids=tactile_layout.position_ids,
                past_key_values=None,
                inputs_embeds=[None, tactile_embs, None],
                use_cache=True,
            )

            combined_past_key_values = DynamicCache()
            num_layers = len(vlm_past_key_values)
            for layer_idx in range(num_layers):
                vlm_kv = vlm_past_key_values[layer_idx]
                tactile_kv = tactile_past_key_values[layer_idx]
                combined_past_key_values.update(
                    torch.cat([vlm_kv[0], tactile_kv[0]], dim=2),
                    torch.cat([vlm_kv[1], tactile_kv[1]], dim=2),
                    layer_idx,
                )
            past_key_values = combined_past_key_values
        else:
            _, past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_layout.position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)

            v_t = self.denoise_step(
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
                prefix_embs=prefix_embs,
                tactile_pack=tactile_pack,
                state_embs_pack=state_embs_pack,
                cached_static_suffix_pad_masks=cached_static_suffix_pad_masks,
                attn_implementation=attn_impl,
            )

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt
        if return_future_tactile_predictions or return_foretac_latents:
            result = {
                "actions": x_t,
                "future_tactile_normalized": future_predictions,
                "current_spatial_mask": getattr(observation, "tactile_spatial_mask", None),
            }
            if return_foretac_latents:
                result["foretac_latents"] = foretac_latents
            return result
        return x_t

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        prefix_embs=None,
        tactile_pack=None,
        state_embs_pack=None,
        cached_static_suffix_pad_masks=None,
        attn_implementation: str | None = None,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, timestep)
        use_cached_static_suffix = False

        if state_embs_pack is not None:
            state_embs_raw, state_embs, state_pad_masks, state_att_masks = state_embs_pack
        if self.state_input_mode == "action_expert":
            assert state_embs_pack is not None
            if not use_cached_static_suffix:
                suffix_embs = torch.cat([state_embs, suffix_embs], dim=1)
                suffix_pad_masks = torch.cat([state_pad_masks, suffix_pad_masks], dim=1)
                suffix_att_masks = torch.cat([state_att_masks, suffix_att_masks], dim=1)
        elif self.state_input_mode == "adarms":
            assert state_embs_pack is not None
            adarms_cond = self._build_adarms_cond_from_state(state_embs_raw, adarms_cond)
        else:
            pass

        action_active_tail_tokens = min(self.config.action_horizon, suffix_pad_masks.shape[1])
        adarms_cond = self._cast_action_adarms_cond(adarms_cond)
        attn_impl = attn_implementation or self._resolve_attn_implementation(for_inference=False)

        if self.use_tactile_expert_branch:
            tactile_pad_masks = tactile_pack[1] if tactile_pack is not None else None
            denoise_layout = build_action_denoise_layout(
                prefix_pad_masks,
                suffix_pad_masks,
                suffix_att_masks,
                tactile_pad_masks=tactile_pad_masks,
                action_attends_tactile=not self.config.disable_action_tactile_attention,
            )
            full_att_2d_masks_4d = self._prepare_attention_masks_4d(
                denoise_layout.att_2d_masks,
                dtype=self._get_action_branch_dtype(),
            )
            self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

            if tactile_pad_masks is not None:
                outputs_embeds, _ = self.paligemma_with_expert.forward(
                    attention_mask=full_att_2d_masks_4d,
                    position_ids=denoise_layout.position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=[None, None, suffix_embs],
                    use_cache=False,
                    adarms_cond=[None, None, adarms_cond],
                    adarms_active_tail_tokens=[None, None, action_active_tail_tokens],
                )
                action_out = outputs_embeds[2]
            else:
                outputs_embeds, _ = self.paligemma_with_expert.forward(
                    attention_mask=full_att_2d_masks_4d,
                    position_ids=denoise_layout.position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=[None, suffix_embs],
                    use_cache=False,
                    adarms_cond=[None, adarms_cond],
                    adarms_active_tail_tokens=[None, action_active_tail_tokens],
                )
                action_out = outputs_embeds[1]
        else:
            denoise_layout = build_action_denoise_layout(
                prefix_pad_masks,
                suffix_pad_masks,
                suffix_att_masks,
                cached_static_suffix_pad_masks=cached_static_suffix_pad_masks if use_cached_static_suffix else None,
            )
            full_att_2d_masks_4d = self._prepare_attention_masks_4d(
                denoise_layout.att_2d_masks,
                dtype=self._get_action_branch_dtype(),
            )
            self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001
            outputs_embeds, _ = self.paligemma_with_expert.forward(
                attention_mask=full_att_2d_masks_4d,
                position_ids=denoise_layout.position_ids,
                past_key_values=past_key_values,
                inputs_embeds=[None, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
                adarms_active_tail_tokens=[None, action_active_tail_tokens],
            )
            action_out = outputs_embeds[1]

        action_out = action_out[:, -self.config.action_horizon :]
        action_out = action_out.to(dtype=torch.float32)
        return self.action_out_proj(action_out)
