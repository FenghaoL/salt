"""Episode-level language alignment for an independently trained residual VQ-VAE."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU(), nn.Linear(width, outputs))


def positions(length, width, device):
    steps = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    rates = torch.exp(torch.arange(0, width, 2, device=device).float()
                      * (-math.log(10000.0) / width))
    phase = steps * rates
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :width]


class ResidualTokenizer(nn.Module):
    horizon = 8
    action_dim = 7
    groups = 7
    codes = 256
    latent_dim = 896
    width = 128
    commitment = 0.25

    def __init__(self):
        super().__init__()
        size = self.horizon * self.action_dim
        self.encoder = mlp(size, self.latent_dim, self.width)
        self.decoder = mlp(self.latent_dim, size, self.width)
        self.codebooks = nn.Parameter(torch.randn(self.groups, self.codes, self.latent_dim) * 0.02)
        self.gain = nn.Parameter(torch.ones(()))

    def quantize(self, latent):
        residual = latent
        combined = torch.zeros_like(latent)
        ids, losses = [], []
        for table in self.codebooks:
            distances = (residual.square().sum(-1, keepdim=True) + table.square().sum(-1)
                         - 2 * residual @ table.T)
            code = distances.argmin(dim=-1)
            embedding = F.embedding(code, table)
            losses.append(F.mse_loss(embedding, residual.detach())
                          + self.commitment * F.mse_loss(residual, embedding.detach()))
            combined = combined + embedding
            residual = residual - embedding.detach()
            ids.append(code)
        # Match the reference forward value and send the language gradient
        # through both the encoder and the selected codebook entries.
        straight = latent + (combined - latent).detach() + (combined - combined.detach())
        return straight, torch.stack(ids, dim=-1), torch.stack(losses).mean()

    def forward(self, actions):
        quantized, ids, vq_loss = self.quantize(self.encoder(actions.flatten(-2)))
        return self.decode_latent(quantized), quantized, ids, vq_loss

    def decode_latent(self, latent):
        return self.decoder(latent).reshape(*latent.shape[:-1], self.horizon, self.action_dim)

    def embed_codes(self, ids):
        if ids.shape[-1] != self.groups or torch.any((ids < 0) | (ids >= self.codes)):
            raise ValueError('Expected a complete ordered sequence of valid residual codes')
        return sum(F.embedding(ids[..., i], self.codebooks[i]) for i in range(self.groups))


class FrozenInstructionModel(nn.Module):
    def __init__(self, model_path, prompt):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa'
        ).eval().requires_grad_(False)
        self.prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

    def forward(self, prefixes, instructions):
        embed = self.lm.get_input_embeddings()
        if prefixes[0].shape[-1] != embed.weight.shape[1]:
            raise ValueError('RQ-VAE and Qwen embedding dimensions differ')
        device = embed.weight.device
        prompt = embed(torch.tensor(self.prompt_ids, device=device))
        sequences, labels = [], []
        for prefix, instruction in zip(prefixes, instructions, strict=True):
            target = self.tokenizer.encode(instruction, add_special_tokens=False)
            target.append(self.tokenizer.eos_token_id)
            target = torch.tensor(target, device=device)
            sequence = torch.cat((prefix.to(embed.weight.dtype), prompt, embed(target)))
            if len(sequence) > self.lm.config.max_position_embeddings:
                raise ValueError('Episode exceeds the frozen Qwen context length')
            sequences.append(sequence)
            labels.append(F.pad(target, (len(prefix) + len(prompt), 0), value=-100))
        width = max(map(len, sequences))
        inputs = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in sequences])
        targets = torch.stack([F.pad(row, (0, width - len(row)), value=-100) for row in labels])
        attention = torch.stack([torch.arange(width, device=device) < len(row) for row in sequences])
        logits = self.lm(inputs_embeds=inputs, attention_mask=attention, use_cache=False).logits
        losses = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets[:, 1:],
                                 ignore_index=-100, reduction='none')
        return (losses.sum(1) / targets[:, 1:].ne(-100).sum(1)).mean()


def objective(tokenizer, batch, aligner, alignment_weight):
    actions, mask, counts, instructions = batch
    reconstructed, quantized, _, vq = tokenizer(actions)
    l1 = ((reconstructed - actions).abs() * mask[..., None]).sum() / (mask.sum() * actions.shape[-1])
    alignment = l1.new_zeros(())
    if aligner is not None:
        prefixes = [
            tokenizer.gain * sequence + positions(len(sequence), sequence.shape[-1], sequence.device)
            for sequence in quantized.split(counts)
        ]
        alignment = aligner(prefixes, instructions)
    return l1 + vq + alignment_weight * alignment, (l1, vq, alignment)
