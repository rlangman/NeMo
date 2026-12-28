# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from pathlib import Path
import logging
import math
import numpy as np
from typing import List

import torch
from einops import rearrange
from hydra.utils import instantiate
from lightning.pytorch import Trainer
from omegaconf import DictConfig

from transformers import AutoConfig, AutoProcessor
from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2TextEncoder

from nemo.collections.common.parts.utils import mask_sequence_tensor
from nemo.collections.tts.data.text_to_speech_dataset import create_text_to_speech_dataset
from nemo.collections.tts.losses.aligner_loss import BinLoss, ForwardSumLoss
from nemo.collections.tts.losses.discrete_speech_loss import AudioTokenLoss, MaskedSoftmax, SpeakingRateLoss
from nemo.collections.tts.parts.utils.callbacks import LoggingCallback
from nemo.collections.tts.parts.utils.helpers import get_mask_from_lengths, regulate_len
from nemo.collections.tts.parts.utils.tts_dataset_utils import stack_tensors
from nemo.core import ModelPT
from nemo.core.classes.common import PretrainedModelInfo, typecheck
from nemo.core.neural_types.elements import (
    FloatType,
    LengthsType,
    LogitsType,
    LogprobsType,
    ProbsType,
    TokenDurationType,
    TokenIndex,
)
from nemo.core.neural_types.neural_type import NeuralType
from nemo.utils import model_utils
from nemo.utils.decorators import experimental


@experimental
class DiscreteSpeechModel(ModelPT):

    def __init__(self, cfg: DictConfig, trainer: Trainer = None):
        # Convert to Hydra 1.0 compatible DictConfig
        cfg = model_utils.convert_model_config_to_dict_config(cfg)
        cfg = model_utils.maybe_update_config_version(cfg)

        self.text_tokenizer = self._create_tokenizer(cfg.text_tokenizer)
        self.pad_with_space = self.text_tokenizer.pad_with_space
        self.inference_phoneme_probability = cfg.get("inference_phoneme_probability", 0.0)

        super().__init__(cfg=cfg, trainer=trainer)

        # Text tokenizer information
        num_text_embed = len(self.text_tokenizer.tokens)
        self.text_pad_token = self.text_tokenizer.pad
        self.space_token = self.text_tokenizer.space
        if self.text_tokenizer.add_boundaries:
            self.bos_token = self.text_tokenizer.bos
            self.eos_token = self.text_tokenizer.eos
        else:
            self.bos_token = None
            self.eos_token = None

        # Maximum duration of a single multiphone
        self.max_token_duration = cfg.get("max_token_duration")

        self.context_min_len = cfg.get("context_min_len", 75)
        # Context length in terms of number of audio tokens
        self.context_max_len = cfg.get("context_max_len", 250)

        # Quantizer definitions
        self.semantic_codebook_num = cfg.get("semantic_codebook_num")
        self.acoustic_codebook_num = cfg.get("acoustic_codebook_num")
        self.vector_quantizer = instantiate(cfg.vector_quantizer)

        self.speaking_rate_quantizer = instantiate(cfg.speaking_rate_quantizer)

        self.text_down_sample_rate = cfg.get("text_down_sample_rate", 1)
        self.space_dur = cfg.get("space_dur", 1)

        self.val_audio_weight = cfg.get("val_audio_weight", 2.0)
        self.val_duration_weight = cfg.get("val_duration_weight", 2.0)

        # Encoder, decoder definitions
        self.text_encoder = instantiate(
            cfg.text_encoder,
            n_embed=num_text_embed,
            padding_idx=self.text_pad_token,
            down_sample_rate=self.text_down_sample_rate,
            bos_id=self.bos_token,
            eos_id=self.eos_token,
            space_id=self.space_token,
            space_dur=self.space_dur,
        )
        self.decoder = instantiate(cfg.decoder)
        self.duration_decoder = instantiate(cfg.duration_decoder)
        self.speaking_rate_predictor = instantiate(cfg.speaking_rate_predictor)

        # Context encoder definition
        self.context_encoder = instantiate(cfg.context_encoder)

        if self.text_down_sample_rate == 1:
            self.aligner = instantiate(cfg.aligner, num_text_emb=num_text_embed)
        elif self.text_down_sample_rate > 1:
            self.aligner = instantiate(
                alignment_encoder=cfg.aligner,
                num_text_emb=num_text_embed,
                down_sample_rate=self.text_down_sample_rate,
                bos_id=self.bos_token,
                eos_id=self.eos_token,
                space_id=self.space_token,
                space_dur=self.space_dur,
            )
        else:
            raise ValueError(f"text_down_sample_rate must be >= 1")

        self.freeze_aligner = cfg.get("freeze_aligner", False)
        if self.freeze_aligner:
            self.aligner.eval()
            self.aligner.freeze()

        llm_model_name = "google/t5gemma-2-270m-270m"

        try:
            llm_config = AutoConfig.from_pretrained(llm_model_name, local_files_only=True)
            self.llm_tokenizer = AutoProcessor.from_pretrained(llm_model_name, local_files_only=True)
            self.llm_encoder = T5Gemma2TextEncoder.from_pretrained(
                llm_model_name,
                config=llm_config.encoder.text_config,
                key_mapping={r"^model\.encoder\.": ""},
                local_files_only=True,
            )
        except OSError:
            print("Downloading LLM from HF")
            llm_config = AutoConfig.from_pretrained(llm_model_name, local_files_only=False)
            self.llm_tokenizer = AutoProcessor.from_pretrained(llm_model_name, local_files_only=False)
            self.llm_encoder = T5Gemma2TextEncoder.from_pretrained(
                llm_model_name,
                config=llm_config.encoder.text_config,
                key_mapping={r"^model\.encoder\.": ""},
                local_files_only=False,
            )

        self.llm_encoder.eval()
        for param in self.llm_encoder.parameters():
            param.requires_grad = False

        # Reconstruction losses
        self.audio_token_loss_scale = cfg.get("audio_token_loss_scale", 1.0)
        audio_label_smoothing = cfg.get("audio_label_smoothing", 0.0)
        self.semantic_token_loss_fn = AudioTokenLoss(
            num_codebooks=self.semantic_codebook_num, label_smoothing=audio_label_smoothing
        )
        self.audio_token_loss_fn = AudioTokenLoss(
            num_codebooks=self.semantic_codebook_num + self.acoustic_codebook_num,
            label_smoothing=audio_label_smoothing,
        )
        self.acoustic_token_loss_fn = AudioTokenLoss(
            num_codebooks=self.acoustic_codebook_num, label_smoothing=audio_label_smoothing
        )

        self.duration_loss_scale = cfg.get("duration_loss_scale", 1e-3)
        duration_label_smoothing = cfg.get("duration_label_smoothing", 0.0)
        self.duration_loss_fn = MaskedSoftmax(label_smoothing=duration_label_smoothing)

        self.speaking_rate_loss_scale = cfg.get("speaking_rate_loss_scale", 1e-4)
        speaking_rate_label_smoothing = cfg.get("speaking_rate_label_smoothing", 0.0)
        self.speaking_rate_loss_fn = SpeakingRateLoss(label_smoothing=speaking_rate_label_smoothing)

        # Aligner losses
        self.aligner_bin_loss_scale = cfg.get("aligner_bin_loss_scale", 0.01)
        self.aligner_ctc_loss_scale = cfg.get("aligner_ctc_loss_scale", 0.01)
        self.bin_loss_start_epoch = cfg.get("bin_loss_start_epoch", 0)
        self.bin_loss_warmup_epochs = cfg.get("bin_loss_warmup_epochs", 10)

        self.forward_sum_loss_fn = ForwardSumLoss()
        self.bin_loss_fn = BinLoss()

        self.skip_nan_gradients = cfg.get("skip_nan_gradients", True)

        self.log_config = cfg.get("log_config", None)

    def _create_tokenizer(self, tokenizer_config):
        if "g2p" in tokenizer_config:
            if "phoneme_dict" in tokenizer_config.g2p:
                tokenizer_config.g2p.phoneme_dict = self.register_artifact(
                    'text_tokenizer.g2p.phoneme_dict',
                    tokenizer_config.g2p.phoneme_dict,
                )

            if "heteronyms" in tokenizer_config.g2p:
                tokenizer_config.g2p.heteronyms = self.register_artifact(
                    'text_tokenizer.g2p.heteronyms',
                    tokenizer_config.g2p.heteronyms,
                )

        text_tokenizer = instantiate(tokenizer_config)
        return text_tokenizer

    def parse(self, str_input: str) -> torch.tensor:
        if not hasattr(self.text_tokenizer, "set_phone_prob"):
            text_tokens = self.text_tokenizer.encode(str_input)
        else:
            with self.text_tokenizer.set_phone_prob(prob=self.inference_phoneme_probability):
                text_tokens = self.text_tokenizer.encode(str_input)

        token_tensor = torch.tensor(text_tokens).unsqueeze_(0).long().to(self.device)
        return token_tensor

    def get_llm_emb(self, text_list, text_len):
        """Return embeddings padded to max(text_len), with each example cropped or zero-padded to its length."""
        inputs = self.llm_tokenizer(
            text=text_list,
            padding=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        token_ids = inputs["input_ids"]
        offsets = inputs["offset_mapping"]
        attention_mask = inputs["attention_mask"]

        with torch.no_grad():
            inputs = inputs.to(self.llm_encoder.device)
            output = self.llm_encoder(**inputs, return_dict=True)
            llm_emb = output.last_hidden_state
            llm_emb = llm_emb * rearrange(attention_mask.to(self.llm_encoder.device), 'B T -> B T 1')

        llm_dur_list = []
        max_len = 0
        for i in range(len(text_list)):
            durs = []
            for token_id, (start, end), keep in zip(
                token_ids[i].tolist(),
                offsets[i].tolist(),
                attention_mask[i].tolist(),
            ):
                if not keep:
                    continue
                if token_id == 2:
                    # BOS token
                    durs.append(1)
                else:
                    dur = end - start
                    durs.append(dur)

            # Include EOS duration
            # durs.append(1)
            eos_dur = text_len[i] - sum(durs)
            durs.append(eos_dur)

            max_len = max(max_len, len(durs))
            durs = torch.IntTensor(durs)
            llm_dur_list.append(durs)

        llm_durs = stack_tensors(tensors=llm_dur_list, max_lens=[max_len]).to(llm_emb.device)

        llm_emb = torch.nn.functional.pad(llm_emb, (0, 0, 0, 1))  # Add EOS
        llm_emb, _ = regulate_len(llm_durs, llm_emb, pace=1.0)

        return llm_emb

    def get_context(self, audio_tokens, audio_len, context_ssim):
        if self.training:
            # Select random context length for each batch element
            rand_lens = self.context_min_len + (self.context_max_len - self.context_min_len + 1) * torch.rand(audio_len.shape, device=audio_len.device)
            rand_lens = rand_lens.long()
            context_len = torch.minimum(rand_lens, audio_len)
            max_starts = torch.clamp_min(audio_len - rand_lens, min=0)
            rand_starts = (max_starts + 1) * torch.rand(audio_len.shape, device=audio_len.device)
            rand_starts = rand_starts.long()
            rand_starts = torch.minimum(rand_starts, max_starts)
            context_token_list = []
            for i in range(audio_tokens.shape[0]):
                context_tokens_i = audio_tokens[i, :, rand_starts[i]:rand_starts[i] + context_len[i]]
                context_token_list.append(context_tokens_i)
            context_max_len = torch.max(context_len).cpu().numpy().item()
            context_tokens = stack_tensors(tensors=context_token_list, max_lens=[context_max_len])
        else:
            context_tokens = audio_tokens[:, :, : self.context_max_len]
            context_len = torch.clamp_max(input=audio_len, max=self.context_max_len)
        context_tokens_rearrange = rearrange(context_tokens, 'B C T -> C B T')
        # [batch_size, code_dim, audio_token_len]
        context_codes = self.vector_quantizer.decode(indices=context_tokens_rearrange, input_len=context_len)
        context_emb = self.context_encoder(
            audio_codes=context_codes,
            audio_len=context_len,
            context_ssim=context_ssim,
        )
        return context_emb

    @typecheck(
        input_types={
            "text": NeuralType(('B', 'T_text'), TokenIndex()),
            "text_len": NeuralType(tuple('B'), LengthsType()),
            "audio_tokens": NeuralType(('B', 'C', 'T_audio'), TokenIndex()),
            "audio_len": NeuralType(tuple('B'), LengthsType()),
            "llm_emb": NeuralType(('B', 'T_text', 'D'), TokenIndex()),
            "context_text": NeuralType(('B', 'T_text'), TokenIndex()),
            "context_text_len": NeuralType(tuple('B'), LengthsType()),
            "context_tokens": NeuralType(('B', 'C', 'T_audio'), TokenIndex()),
            "context_len": NeuralType(tuple('B'), LengthsType()),
            "context_ssim": NeuralType(tuple('B'), FloatType()),
        },
        output_types={
            "semantic_tokens_pred": NeuralType(('B', 'C', 'T_audio'), TokenIndex()),
            "semantic_logits": NeuralType(('B', 'C', 'W', 'T_audio'), LogitsType()),
            "audio_tokens_pred_pre": NeuralType(('B', 'C', 'T_audio'), TokenIndex()),
            "audio_parallel_logits": NeuralType(('B', 'C', 'W', 'T_audio'), LogitsType()),
            "acoustic_tokens_pred": NeuralType(('B', 'C', 'T_audio'), TokenIndex()),
            "acoustic_logits": NeuralType(('B', 'C', 'W', 'T_audio'), LogitsType()),
            "dur_indices": NeuralType(('B', 'T_text'), TokenIndex()),
            "dur_indices_pred": NeuralType(('B', 'T_text'), TokenIndex()),
            "dur_logits": NeuralType(('B', 'D', 'T_text'), LogitsType()),
            "dur_indices_pred_pre": NeuralType(('B', 'T_text'), TokenIndex()),
            "dur_parallel_logits": NeuralType(('B', 'D', 'T_text'), LogitsType()),
            "speaking_rate_indices": NeuralType(tuple('B'), TokenIndex()),
            "speaking_rate_indices_pred": NeuralType(tuple('B'), TokenIndex()),
            "speaking_rate_logits": NeuralType(('B', 'C'), LogitsType()),
            "align_hard": NeuralType(('B', 'S', 'T_audio', 'T_text'), ProbsType()),
            "align_soft": NeuralType(('B', 'S', 'T_audio', 'T_text'), ProbsType()),
            "align_logits": NeuralType(('B', 'S', 'T_audio', 'T_text'), LogprobsType()),
        },
    )
    def forward(
        self,
        text,
        text_len,
        audio_tokens,
        audio_len,
        llm_emb,
        context_text,
        context_text_len,
        context_tokens,
        context_len,
        context_ssim,
    ):
        context_tokens_rearrange = rearrange(context_tokens, 'B C T -> C B T')
        # [batch_size, code_dim, context_token_len]
        context_codes = self.vector_quantizer.decode(indices=context_tokens_rearrange, input_len=audio_len).detach()
        context_emb = self.get_context(audio_tokens=context_tokens, audio_len=context_len, context_ssim=context_ssim)
        context_durs, context_dur_len, _, _, _ = self.aligner(
            text=context_text,
            text_len=context_text_len,
            audio_codes=context_codes,
            audio_len=context_len,
            # context_emb=context_emb,
        )
        _, speaking_rate_indices = self.get_speaking_rate(text_len=context_text_len, durs=context_durs, dur_len=context_dur_len)
        speaking_rate_indices = speaking_rate_indices.detach()

        speaking_rate_indices_pred, speaking_rate_logits = self.speaking_rate_predictor(context_emb=context_emb)

        # Get duration information
        audio_tokens_rearrange = rearrange(audio_tokens, 'B C T -> C B T')
        # [batch_size, code_dim, audio_token_len]
        audio_codes = self.vector_quantizer.decode(indices=audio_tokens_rearrange, input_len=audio_len).detach()
        # [batch_size, text_len], [batch_size, audio_token_len, text_len], ...
        durs, dur_len, align_hard, align_soft, align_logits = self.aligner(
            text=text,
            text_len=text_len,
            audio_codes=audio_codes,
            audio_len=audio_len,
        )
        durs = durs.detach()
        dur_len = dur_len.detach()
        speaking_rate, _ = self.get_speaking_rate(text_len=text_len, durs=durs, dur_len=dur_len)
        speaking_rate = speaking_rate.detach()

        dur_indices = self.duration_to_index(durs=durs, lengths=dur_len)

        # [batch_size, text_len, hidden_dim]
        text_enc, dur_len, _ = self.text_encoder(text=text, text_len=text_len, context_emb=context_emb, llm_emb=llm_emb)

        dur_indices_pred, dur_logits, dur_indices_pred_pre, dur_parallel_logits = self.duration_decoder(
            inputs=text_enc,
            dur_len=dur_len,
            dur_indices=dur_indices,
            speaking_rate=speaking_rate,
        )

        text_enc_repeated, _ = regulate_len(durs, text_enc, pace=1.0)
        audio_codes_sample = rearrange(audio_codes, 'B C T -> B T C')
        (
            audio_tokens_pred_pre,
            audio_parallel_logits,
            semantic_tokens_pred,
            semantic_logits,
            acoustic_tokens_pred,
            acoustic_logits,
        ) = self.decoder(
            hidden_state=text_enc_repeated,
            audio_len=audio_len,
            audio_codes=audio_codes_sample,
        )

        return (
            semantic_tokens_pred,
            semantic_logits,
            audio_tokens_pred_pre,
            audio_parallel_logits,
            acoustic_tokens_pred,
            acoustic_logits,
            dur_indices,
            dur_indices_pred,
            dur_logits,
            dur_indices_pred_pre,
            dur_parallel_logits,
            speaking_rate_indices,
            speaking_rate_indices_pred,
            speaking_rate_logits,
            align_hard,
            align_soft,
            align_logits,
        )

    def training_step(self, batch_dict, batch_idx):
        text = batch_dict.get("text")
        text_len = batch_dict.get("text_lens")

        audio_tokens = batch_dict.get("audio_tokens")
        audio_len = batch_dict.get("audio_token_lens")

        text_list = batch_dict.get("text_string")
        llm_emb = self.get_llm_emb(text_list, text_len=text_len)

        context_text = batch_dict.get("context_text")
        context_text_len = batch_dict.get("context_text_lens")

        context_tokens = batch_dict.get("context_tokens")
        context_len = batch_dict.get("context_token_lens")

        context_ssim = batch_dict.get("context_similarity")

        (
            _,
            semantic_logits,
            _,
            audio_parallel_logits,
            _,
            acoustic_logits,
            dur_indices,
            _,
            dur_logits,
            _,
            dur_parallel_logits,
            speaking_rate_indices,
            _,
            speaking_rate_logits,
            align_hard,
            align_soft,
            align_logits,
        ) = self(
            text=text,
            text_len=text_len,
            audio_tokens=audio_tokens,
            audio_len=audio_len,
            llm_emb=llm_emb,
            context_text=context_text,
            context_text_len=context_text_len,
            context_tokens=context_tokens,
            context_len=context_len,
            context_ssim=context_ssim,
        )

        semantic_tokens = audio_tokens[:, : self.semantic_codebook_num, :]
        acoustic_tokens = audio_tokens[:, self.semantic_codebook_num: , :]

        audio_mask = get_mask_from_lengths(audio_len)

        semantic_token_loss = self.semantic_token_loss_fn(
            logits=semantic_logits, target_tokens=semantic_tokens, mask=audio_mask
        )
        train_semantic_token_loss = self.audio_token_loss_scale * semantic_token_loss

        audio_token_parallel_loss = self.audio_token_loss_fn(
            logits=audio_parallel_logits, target_tokens=audio_tokens, mask=audio_mask
        )
        train_audio_token_parallel_loss = self.audio_token_loss_scale * audio_token_parallel_loss

        acoustic_token_loss = self.acoustic_token_loss_fn(
            logits=acoustic_logits, target_tokens=acoustic_tokens, mask=audio_mask
        )
        train_acoustic_token_loss = self.audio_token_loss_scale * acoustic_token_loss

        text_mask = get_mask_from_lengths(text_len)

        duration_loss = self.duration_loss_fn(logits=dur_logits, target_index=dur_indices.detach(), mask=text_mask)
        train_dur_loss = self.duration_loss_scale * duration_loss

        duration_parallel_loss = self.duration_loss_fn(
            logits=dur_parallel_logits, target_index=dur_indices.detach(), mask=text_mask
        )
        train_dur_parallel_loss = self.duration_loss_scale * duration_parallel_loss

        speaking_rate_loss = self.speaking_rate_loss_fn(
            logits=speaking_rate_logits, target_index=speaking_rate_indices.detach()
        )
        train_speaking_rate_loss = self.speaking_rate_loss_scale * speaking_rate_loss

        ctc_loss = self.forward_sum_loss_fn(attn_logprob=align_logits, in_lens=text_len, out_lens=audio_len)
        train_ctc_loss = self.aligner_ctc_loss_scale * ctc_loss

        if self.current_epoch < self.bin_loss_start_epoch:
            bin_loss_weight = 0.0
        elif self.current_epoch >= self.bin_loss_warmup_epochs:
            bin_loss_weight = 1.0
        else:
            bin_loss_weight = (self.current_epoch - self.bin_loss_start_epoch) / (
                self.bin_loss_warmup_epochs - self.bin_loss_start_epoch
            )

        bin_loss = self.bin_loss_fn(hard_attention=align_hard, soft_attention=align_soft)
        train_bin_loss = bin_loss_weight * self.aligner_bin_loss_scale * bin_loss

        loss = (
            train_semantic_token_loss
            + train_audio_token_parallel_loss
            + train_acoustic_token_loss
            + train_dur_loss
            + train_dur_parallel_loss
            + train_speaking_rate_loss
        )

        if not self.freeze_aligner:
            loss += train_ctc_loss + train_bin_loss

        metrics = {
            "t_semantic_token_loss": semantic_token_loss,
            "t_audio_token_parallel_loss": audio_token_parallel_loss,
            "t_acoustic_token_loss": acoustic_token_loss,
            "t_duration_loss": duration_loss,
            "t_duration_parallel_loss": duration_parallel_loss,
            "t_speaking_rate_loss": speaking_rate_loss,
            "t_ctc_loss": ctc_loss,
            "t_bin_loss": bin_loss,
        }

        self.log_dict(metrics, on_step=True, sync_dist=True)
        self.log("t_loss", semantic_token_loss, prog_bar=True, logger=False, sync_dist=True)

        return loss

    def validation_step(self, batch_dict, batch_idx):
        text = batch_dict.get("text")
        text_len = batch_dict.get("text_lens")
        audio_tokens = batch_dict.get("audio_tokens")
        audio_len = batch_dict.get("audio_token_lens")

        text_list = batch_dict.get("text_string")
        llm_emb = self.get_llm_emb(text_list, text_len=text_len)

        context_ssim = torch.ones(size=text_len.shape, device=text_len.device, dtype=torch.float32)

        (
            _,
            semantic_logits,
            _,
            audio_parallel_logits,
            _,
            acoustic_logits,
            dur_indices,
            _,
            dur_logits,
            _,
            dur_parallel_logits,
            speaking_rate_indices,
            speaking_rate_indices_pred,
            speaking_rate_logits,
            _,
            _,
            _,
        ) = self(
            text=text,
            text_len=text_len,
            audio_tokens=audio_tokens,
            audio_len=audio_len,
            llm_emb=llm_emb,
            context_text=text,
            context_text_len=text_len,
            context_tokens=audio_tokens,
            context_len=audio_len,
            context_ssim=context_ssim,
        )

        audio_mask = get_mask_from_lengths(audio_len)
        semantic_tokens = audio_tokens[:, : self.semantic_codebook_num, :]
        acoustic_tokens = audio_tokens[:, self.semantic_codebook_num: , :]

        semantic_token_loss = self.semantic_token_loss_fn(
            logits=semantic_logits, target_tokens=semantic_tokens, mask=audio_mask
        )

        audio_token_parallel_loss = self.audio_token_loss_fn(
            logits=audio_parallel_logits, target_tokens=audio_tokens, mask=audio_mask
        )

        audio_logits = (
            torch.cat([semantic_logits, acoustic_logits], dim=1) + self.val_audio_weight * audio_parallel_logits
        )
        audio_token_weighted_loss = self.audio_token_loss_fn(logits=audio_logits, target_tokens=audio_tokens, mask=audio_mask)
        audio_tokens_pred = audio_logits.argmax(dim=2)
        audio_token_correct = (audio_tokens == audio_tokens_pred) * rearrange(audio_mask, 'B T -> B 1 T')
        audio_token_accuracy = (
            audio_token_correct.sum() / audio_len.sum() / (self.semantic_codebook_num + self.acoustic_codebook_num)
        )

        acoustic_token_loss = self.acoustic_token_loss_fn(
            logits=acoustic_logits, target_tokens=acoustic_tokens, mask=audio_mask
        )

        text_mask = get_mask_from_lengths(text_len)

        duration_loss = self.duration_loss_fn(logits=dur_logits, target_index=dur_indices, mask=text_mask)

        duration_parallel_loss = self.duration_loss_fn(
            logits=dur_parallel_logits, target_index=dur_indices, mask=text_mask
        )
        dur_weighted_logits = dur_logits + self.val_duration_weight * dur_parallel_logits
        duration_weighted_loss = self.duration_loss_fn(
            logits=dur_weighted_logits,
            target_index=dur_indices,
            mask=text_mask,
        )

        dur_indices_pred = dur_weighted_logits.argmax(dim=1)
        dur_token_correct = (dur_indices == dur_indices_pred) * text_mask
        dur_token_accuracy = dur_token_correct.sum() / text_mask.sum()

        speaking_rate_loss = self.speaking_rate_loss_fn(
            logits=speaking_rate_logits, target_index=speaking_rate_indices
        )
        speaking_rate_correct = speaking_rate_indices == speaking_rate_indices_pred
        speaking_rate_accuracy = speaking_rate_correct.float().mean()

        metrics = {
            "val_loss": semantic_token_loss,
            "val_semantic_token_loss": semantic_token_loss,
            "val_acoustic_token_loss": acoustic_token_loss,
            "val_audio_token_parallel_loss": audio_token_parallel_loss,
            "val_audio_token_weighted_loss": audio_token_weighted_loss,
            "val_audio_token_accuracy": audio_token_accuracy,
            "val_duration_loss": duration_loss,
            "val_duration_parallel_loss": duration_parallel_loss,
            "val_duration_weighted_loss": duration_weighted_loss,
            "val_dur_token_accuracy": dur_token_accuracy,
            "val_speaking_rate_loss": speaking_rate_loss,
            "val_speaking_rate_accuracy": speaking_rate_accuracy,
        }

        dataset_loss_map = defaultdict(list)
        dataset_names = batch_dict.get("dataset_names")
        for i, dataset_name in enumerate(dataset_names):
            audio_token_weighted_loss = self.audio_token_loss_fn(
                logits=audio_logits[i : i + 1],
                target_tokens=audio_tokens[i : i + 1],
                mask=audio_mask[i : i + 1],
            )
            audio_token_weighted_loss = audio_token_weighted_loss.cpu().item()
            dataset_loss_map[dataset_name].append(audio_token_weighted_loss)

        for dataset_name, loss_list in dataset_loss_map.items():
            metric_name = f"val_audio_token_weighted_loss_{dataset_name}"
            metric_loss = np.mean(loss_list)
            metrics[metric_name] = metric_loss

        self.log_dict(metrics, on_epoch=True, sync_dist=True)

    def on_before_optimizer_step(self, optimizer):
        for name, param in self.named_parameters():
            if param.grad is None and param.requires_grad:
                print(f"No gradient found for {name}")

        if self.skip_nan_gradients:
            # Iterate over the model's parameters to check gradients
            for name, param in self.named_parameters():
                if param.grad is not None:
                    # Check for NaNs or Infs
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        # Zero out the gradients to prevent corruption
                        optimizer.zero_grad()
                        logging.warning(f'detected inf or nan values in gradients for {name}! Setting gradients to zero.')
                        return  # Skip the optimizer step

    def _setup_train_dataloader(self, dataset_config, dataloader_params):
        dataset = create_text_to_speech_dataset(
            dataset_type=dataset_config.dataset_type,
            text_tokenizer=self.text_tokenizer,
            global_rank=self.trainer.global_rank,
            world_size=self.trainer.world_size,
            dataset_args=dataset_config.dataset_args,
            is_train=True,
        )

        sampler = dataset.get_sampler(dataloader_params.batch_size, world_size=self.trainer.world_size)
        return torch.utils.data.DataLoader(
            dataset, collate_fn=dataset.collate_fn, sampler=sampler, **dataloader_params
        )

    def _setup_test_dataloader(self, dataset_config, dataloader_params):
        dataset = create_text_to_speech_dataset(
            dataset_type=dataset_config.dataset_type,
            text_tokenizer=self.text_tokenizer,
            global_rank=self.trainer.global_rank,
            world_size=self.trainer.world_size,
            dataset_args=dataset_config.dataset_args,
            is_train=False,
            phoneme_probability=self.inference_phoneme_probability,
        )
        return torch.utils.data.DataLoader(dataset, collate_fn=dataset.collate_fn, **dataloader_params)

    def setup_training_data(self, cfg):
        self._train_dl = self._setup_train_dataloader(
            dataset_config=cfg.dataset, dataloader_params=cfg.dataloader_params
        )

    def setup_validation_data(self, cfg):
        self._validation_dl = self._setup_test_dataloader(
            dataset_config=cfg.dataset, dataloader_params=cfg.dataloader_params
        )

    def setup_test_data(self, cfg):
        """Omitted."""
        pass

    def configure_callbacks(self):
        if not self.log_config:
            return []

        data_loader = self._setup_test_dataloader(
            dataset_config=self.log_config.dataset, dataloader_params=self.log_config.dataloader_params
        )
        generators = instantiate(self.log_config.generators)
        log_dir = Path(self.log_config.log_dir) if self.log_config.log_dir else None
        log_callback = LoggingCallback(
            generators=generators,
            data_loader=data_loader,
            log_epochs=self.log_config.log_epochs,
            epoch_frequency=self.log_config.epoch_frequency,
            output_dir=log_dir,
            loggers=self.trainer.loggers,
            log_tensorboard=self.log_config.log_tensorboard,
            log_wandb=self.log_config.log_wandb,
            max_filename_len=self.log_config.max_filename_len,
        )

        return [log_callback]

    @classmethod
    def list_available_models(cls) -> 'List[PretrainedModelInfo]':
        return []

    @typecheck(
        input_types={
            "durs": NeuralType(('B', 'T_text'), TokenDurationType()),
            "lengths": NeuralType(tuple('B'), LengthsType()),
        },
        output_types={"dur_indices": NeuralType(('B', 'T_text'), TokenIndex())},
    )
    def duration_to_index(self, durs, lengths):
        durs = torch.clamp(durs.float(), min=1, max=self.max_token_duration)
        dur_indices = durs - 1
        dur_indices = mask_sequence_tensor(tensor=dur_indices, lengths=lengths)
        dur_indices = dur_indices.int()
        return dur_indices

    def index_to_duration(self, dur_indices, mask):
        # [B, T]
        durs = dur_indices + 1
        durs = durs * mask
        return durs

    @typecheck(
        input_types={
            "text_len": NeuralType(tuple('B'), LengthsType()),
            "durs": NeuralType(('B', 'T_text'), TokenDurationType()),
            "dur_len": NeuralType(tuple('B'), LengthsType()),
        },
        output_types={
            "speaking_rate": NeuralType(tuple('B'), FloatType()),
            "speaking_rate_indices": NeuralType(tuple('B'), TokenIndex()),
        },
    )
    def get_speaking_rate(self, text_len, durs, dur_len):
        sr_text_len = torch.clamp_min(text_len - 2, min=1)

        dur_mask = get_mask_from_lengths(dur_len)
        max_dur_len = dur_mask.shape[1]
        indices = torch.arange(max_dur_len, device=durs.device) + 1
        indices = rearrange(indices, 'T -> 1 T')
        dur_len = rearrange(dur_len, 'B -> B 1')
        dur_mask = torch.where(
            torch.logical_or(indices == dur_len, indices == (dur_len - 1)),
            torch.zeros_like(dur_mask),
            dur_mask
        )
        sr_durs = torch.clamp(durs.float(), min=1, max=self.max_token_duration)
        sr_durs = sr_durs * dur_mask
        sr_durs = sr_durs[:, 2:]
        sr_audio_len = sr_durs.sum(dim=1)
        # Add 1 for first/last chars
        sr_audio_len = sr_audio_len + 2

        fps = (-1.0) * sr_audio_len / sr_text_len.float()
        speaking_rate, speaking_rate_indices = self.speaking_rate_quantizer(inputs=fps)

        return speaking_rate, speaking_rate_indices

    def infer(
        self,
        text,
        text_len,
        text_string,
        context_tokens,
        context_len,
        frames_per_iter=1,
        audio_weight=2.0,
        audio_topk=None,
        audio_temperature=1.0,
        acoustic_topk=None,
        acoustic_temperature=1.0,
        duration_weight=2.0,
        duration_topk=None,
        duration_temperature=1.0,
        speaking_rate=None,
        silence_pad_start=None,
        silence_pad_end=None,
        cond_layers=None,
        min_speaking_rate=-0.5,
        max_speaking_rate=0.5,
        max_infer_length=750,
        input_ssim=1.0,
    ):
        llm_emb = self.get_llm_emb(text_string, text_len=text_len)
        llm_emb = llm_emb.float()

        context_ssim = input_ssim * torch.ones(size=text_len.shape, device=text_len.device, dtype=torch.float32)
        context_emb = self.get_context(audio_tokens=context_tokens, audio_len=context_len, context_ssim=context_ssim)

        if speaking_rate is None:
            speaking_rate_indices, _ = self.speaking_rate_predictor(context_emb=context_emb)
            speaking_rate = self.speaking_rate_quantizer.get_codes(indices=speaking_rate_indices)
            speaking_rate = torch.clamp(speaking_rate, min=min_speaking_rate, max=max_speaking_rate)

        # [batch_size, text_len, hidden_dim]
        text_enc, dur_len, text_durs = self.text_encoder(text=text, text_len=text_len, context_emb=context_emb, llm_emb=llm_emb)
        # [batch_size, text_len]

        dur_indices = self.duration_decoder.infer(
            inputs=text_enc,
            dur_len=dur_len,
            speaking_rate=speaking_rate,
            frames_per_iter=frames_per_iter,
            infer_weight=duration_weight,
            silence_pad_start=silence_pad_start,
            silence_pad_end=silence_pad_end,
            topk=duration_topk,
            temperature=duration_temperature,
        )
        dur_mask = get_mask_from_lengths(dur_len)
        durs = self.index_to_duration(dur_indices=dur_indices, mask=dur_mask)

        text_enc_repeated, audio_len = regulate_len(durs, text_enc, pace=1.0)

        audio_len = torch.clamp_max(audio_len, max=max_infer_length)
        text_enc_repeated = text_enc_repeated[:, :max_infer_length, :]

        # [B, C_semantic, T]
        audio_tokens = self.decoder.infer(
            inputs=text_enc_repeated,
            audio_len=audio_len,
            frames_per_iter=frames_per_iter,
            vector_quantizer=self.vector_quantizer,
            infer_weight=audio_weight,
            topk=audio_topk,
            temperature=audio_temperature,
            cond_layers=cond_layers,
            acoustic_topk=acoustic_topk,
            acoustic_temperature=acoustic_temperature,
        )

        return audio_tokens, audio_len
