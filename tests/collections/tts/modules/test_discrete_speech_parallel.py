# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from nemo.collections.tts.losses.discrete_speech_loss import AudioTokenLoss, MaskedSoftmax
from nemo.collections.tts.models.discrete_speech import DiscreteSpeechModel
from nemo.collections.tts.modules.discrete_speech_modules import AudioDecoder
from nemo.collections.tts.modules.transformer_2501 import Transformer


def _decoder():
    kwargs = dict(n_layers=1, d_model=8, d_ffn=16, sa_n_heads=2, kernel_size=1)
    return AudioDecoder(
        parallel_transformer=Transformer(**kwargs, is_causal=False),
        semantic_transformer=Transformer(**kwargs),
        acoustic_transformer_kwargs=kwargs,
        input_dim=8,
        d_model=8,
        num_acoustic_codebooks=2,
        codebook_size=4,
        codebook_dim=2,
    ).eval()


@pytest.mark.unit
def test_parallel_audio_training_and_validation():
    torch.manual_seed(0)
    decoder = _decoder()
    lengths = torch.tensor([3, 2])
    outputs = decoder(hidden_state=torch.randn(2, 3, 8), audio_len=lengths, audio_codes=torch.randn(2, 3, 6))
    parallel_tokens, parallel_logits, semantic_tokens, semantic_logits, acoustic_tokens, acoustic_logits = outputs
    assert parallel_tokens.shape == (2, 3, 3)
    assert parallel_logits.shape == (2, 3, 4, 3)
    assert torch.count_nonzero(parallel_logits[1, :, :, 2]) == 0
    indices = torch.zeros(2, 3, dtype=torch.long)
    sr_indices = torch.zeros(2, dtype=torch.long)
    duration_logits = torch.randn(2, 4, 3)
    duration_parallel_logits = torch.randn(2, 4, 3)
    model = Mock(
        return_value=(
            semantic_tokens,
            semantic_logits,
            parallel_tokens,
            parallel_logits,
            acoustic_tokens,
            acoustic_logits,
            indices,
            indices,
            duration_logits,
            indices,
            duration_parallel_logits,
            sr_indices,
            sr_indices,
            torch.zeros(2, 4),
            None,
            None,
            None,
        )
    )
    model.semantic_codebook_num = 1
    model.acoustic_codebook_num = 2
    model.val_audio_weight = 2.0
    model.val_duration_weight = 0.75
    model.semantic_token_loss_fn = AudioTokenLoss(num_codebooks=1)
    model.acoustic_token_loss_fn = AudioTokenLoss(num_codebooks=2)
    model.audio_token_loss_fn = AudioTokenLoss(num_codebooks=3)
    model.get_llm_emb = Mock(return_value=torch.zeros(2, 3, 8))
    for name in [
        'audio_token_loss_scale',
        'duration_loss_scale',
        'speaking_rate_loss_scale',
        'aligner_ctc_loss_scale',
        'aligner_bin_loss_scale',
    ]:
        setattr(model, name, 1.0)
    for name in ['duration_loss_fn', 'speaking_rate_loss_fn', 'forward_sum_loss_fn', 'bin_loss_fn']:
        setattr(model, name, Mock(return_value=torch.tensor(0.0)))
    model.freeze_aligner = True
    model.current_epoch = model.bin_loss_start_epoch = 0
    model.bin_loss_warmup_epochs = 10
    targets = torch.randint(4, (2, 3, 3))
    batch = dict(
        text=indices,
        text_lens=lengths,
        audio_tokens=targets,
        audio_token_lens=lengths,
        text_string=['abc', 'ab'],
        dataset_names=['test', 'test'],
    )
    loss = DiscreteSpeechModel.training_step(model, batch, 0)
    loss.backward()
    gradients = decoder.parallel_predict_layer.output_layer.weight.grad.reshape(3, 4, 8)
    assert (gradients.abs().sum(dim=(1, 2)) > 0).all()
    train_metrics = model.log_dict.call_args.args[0]
    mask = torch.arange(3)[None, :] < lengths[:, None]
    expected = model.audio_token_loss_fn(logits=parallel_logits, target_tokens=targets, mask=mask)
    torch.testing.assert_close(train_metrics['t_audio_token_parallel_loss'], expected)
    model.duration_loss_fn = MaskedSoftmax()
    DiscreteSpeechModel.validation_step(model, batch, 0)
    metrics = model.log_dict.call_args.args[0]
    torch.testing.assert_close(metrics['val_audio_token_parallel_loss'], expected)
    assert 'val_audio_token_parallel_loss_test' not in metrics
    combined_logits = torch.cat([semantic_logits, acoustic_logits], dim=1) + 2.0 * parallel_logits
    valid_logits = combined_logits.permute(0, 3, 1, 2)[mask].reshape(-1, 4)
    valid_targets = targets.permute(0, 2, 1)[mask].reshape(-1)
    expected_loss = torch.nn.functional.cross_entropy(valid_logits, valid_targets)
    expected_accuracy = (valid_logits.argmax(dim=-1) == valid_targets).float().mean()
    torch.testing.assert_close(metrics['val_audio_token_weighted_loss'], expected_loss)
    per_example_losses = [
        torch.nn.functional.cross_entropy(
            combined_logits[i, :, :, :length].permute(0, 2, 1).reshape(-1, 4),
            targets[i, :, :length].reshape(-1),
        )
        for i, length in enumerate(lengths.tolist())
    ]
    expected_dataset_loss = torch.stack(per_example_losses).mean().item()
    assert metrics['val_audio_token_weighted_loss_test'] == pytest.approx(expected_dataset_loss)
    torch.testing.assert_close(metrics['val_audio_token_accuracy'], expected_accuracy)
    weighted_duration_logits = duration_logits + model.val_duration_weight * duration_parallel_logits
    expected_duration_loss = torch.nn.functional.cross_entropy(
        weighted_duration_logits.transpose(1, 2)[mask], indices[mask]
    )
    torch.testing.assert_close(metrics['val_duration_weighted_loss'], expected_duration_loss)
    expected_duration_accuracy = (weighted_duration_logits.argmax(dim=1)[mask] == indices[mask]).float().mean()
    torch.testing.assert_close(metrics['val_dur_token_accuracy'], expected_duration_accuracy)


@pytest.mark.unit
@pytest.mark.parametrize('sampled', [False, True])
@pytest.mark.parametrize('weight', [0.0, 2.0])
def test_parallel_acoustic_inference(sampled, weight):
    decoder = _decoder()
    lengths = torch.tensor([3, 2])
    parallel = torch.zeros(2, 2, 4, 3)
    parallel[:, 0, 0] = 4.0
    parallel[:, 1, 1] = 5.0
    ar_logits = torch.zeros(2, 1, 4, 3)
    ar_logits[:, :, 3] = 3.0
    patches = [
        patch.object(layer, 'forward', return_value=(torch.zeros(2, 3, 8), None, ar_logits))
        for layer in decoder.acoustic_layers
    ]
    quantizer = SimpleNamespace(
        decode=lambda indices, input_len: indices.permute(1, 0, 2).float().repeat_interleave(2, dim=1)
    )

    def sample(logits, **kwargs):
        layer = sample.calls
        expected = (ar_logits + weight * parallel[:, layer : layer + 1]).permute(0, 3, 1, 2)
        torch.testing.assert_close(logits, expected)
        sample.calls += 1
        return logits.argmax(dim=-1)

    sample.calls = 0
    with (
        patches[0],
        patches[1],
        patch('nemo.collections.tts.modules.discrete_speech_modules.sample_tokens', side_effect=sample),
    ):
        tokens = decoder._infer_acoustic(
            hidden_state=torch.zeros(2, 3, 8),
            audio_len=lengths,
            semantic_codes=torch.zeros(2, 3, 2),
            vector_quantizer=quantizer,
            cond_layers={0, 1},
            logits_parallel=parallel,
            infer_weight=weight,
            topk=1 if sampled else None,
            temperature=1.0,
        )
    expected = torch.full((2, 2, 3), 3, dtype=torch.long)
    if weight:
        expected[:, 0] = 0
        expected[:, 1] = 1
    torch.testing.assert_close(tokens, expected)
    assert sample.calls == (2 if sampled else 0)


@pytest.mark.unit
@pytest.mark.parametrize('frames_per_iter', [1, 2])
@pytest.mark.parametrize('sampled', [False, True])
def test_parallel_full_audio_inference(frames_per_iter, sampled):
    decoder = _decoder()
    quantizer = SimpleNamespace(
        decode=lambda indices, input_len: indices.permute(1, 0, 2).float().repeat_interleave(2, dim=1)
    )
    with torch.no_grad():
        tokens = decoder.infer(
            inputs=torch.randn(2, 3, 8),
            audio_len=torch.tensor([3, 2]),
            frames_per_iter=frames_per_iter,
            vector_quantizer=quantizer,
            topk=1 if sampled else None,
            temperature=1.0,
            acoustic_topk=1 if sampled else None,
            acoustic_temperature=1.0,
        )
    assert tokens.shape == (2, 3, 3)
    assert torch.count_nonzero(tokens[1, :, 2]) == 0
    assert ((tokens >= 0) & (tokens < 4)).all()
