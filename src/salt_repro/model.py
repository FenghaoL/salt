"""Residual VQ tokenizer and episode-level frozen causal LM alignment.

Hidden MLP sizes, trainable codebooks, sinusoidal PE and alignment LM are
explicit reimplementation choices; see docs/REPRODUCTION_SPEC_ZH.md.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, inp, out, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


class RVQTokenizer(nn.Module):
    def __init__(self, horizon=8, action_dim=7, latent_dim=896, groups=7, codes=256, hidden=128, commitment=.25):
        super().__init__()
        self.config = dict(horizon=horizon, action_dim=action_dim, latent_dim=latent_dim, groups=groups, codes=codes, hidden=hidden, commitment=commitment)
        self.encoder = MLP(horizon*action_dim, latent_dim, hidden)
        self.decoder = MLP(latent_dim, horizon*action_dim, hidden)
        self.codebooks = nn.Parameter(torch.randn(groups, codes, latent_dim)*.02)
        self.gain = nn.Parameter(torch.tensor(1.))

    def quantize(self, z):
        residual, total, ids, losses = z, torch.zeros_like(z), [], []
        for table in self.codebooks:
            # Full precision distance computation; no dependence on local batch order.
            d = residual.square().sum(-1, keepdim=True) + table.square().sum(-1) - 2*residual@table.T
            index = d.argmin(-1)
            e = F.embedding(index, table)
            losses.append(F.mse_loss(e, residual.detach()) + self.config["commitment"]*F.mse_loss(residual, e.detach()))
            total = total + e
            residual = residual - e.detach()
            ids.append(index)
        # Forward == sum of codes; backward passes to BOTH encoder and codebooks.
        # Plain z+(total-z).detach() would block LM gradients to codebooks.
        straight = z + (total-z).detach() + (total-total.detach())
        return straight, torch.stack(ids, -1), torch.stack(losses).mean()

    def forward(self, actions):
        z = self.encoder(actions.flatten(-2))
        q, ids, vq = self.quantize(z)
        recon = self.decoder(q).reshape(*actions.shape)
        return recon, q, ids, vq

    def decode(self, ids):
        if ids.shape[-1] != self.config["groups"]:
            raise ValueError("A complete ordered residual-group sequence is required")
        if (ids < 0).any() or (ids >= self.config["codes"]).any():
            raise ValueError("Out-of-range action code")
        q = sum(F.embedding(ids[..., k], self.codebooks[k]) for k in range(self.config["groups"]))
        return self.decoder(q).reshape(*ids.shape[:-1], self.config["horizon"], self.config["action_dim"])


def sinusoidal(n, d, device):
    pos = torch.arange(n, device=device).float()[:, None]
    freq = torch.exp(torch.arange(0,d,2,device=device).float()*(-math.log(10000)/d))
    pe = torch.zeros(n,d,device=device)
    pe[:,0::2] = torch.sin(pos*freq)
    pe[:,1::2] = torch.cos(pos*freq[:d//2])
    return pe


class FrozenLMAlignment(nn.Module):
    def __init__(self, model_path, revision=None, prompt="Describe the robot action: "):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.text_tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
        self.lm = AutoModelForCausalLM.from_pretrained(model_path, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        self.lm.requires_grad_(False)
        self.lm.eval()
        self.prompt = prompt
        self.dim = self.lm.get_input_embeddings().weight.shape[1]

    def train(self, mode=True):
        super().train(mode)
        self.lm.eval()
        return self

    def forward(self, prefix_list):
        # prefix_list: [(quantized episode latents, target instruction), ...].
        embed = self.lm.get_input_embeddings()
        device, dtype = embed.weight.device, embed.weight.dtype
        inputs, labels = [], []
        prompt_ids = self.text_tokenizer.encode(self.prompt, add_special_tokens=False)
        for prefix, text in prefix_list:
            target_ids = self.text_tokenizer.encode(text, add_special_tokens=False) + [self.text_tokenizer.eos_token_id]
            context = embed(torch.tensor(prompt_ids, device=device))
            target = embed(torch.tensor(target_ids, device=device))
            seq = torch.cat([prefix.to(dtype), context, target])
            if len(seq) > self.lm.config.max_position_embeddings:
                raise ValueError("Episode exceeds frozen LM context; explicit data policy required")
            inputs.append(seq)
            labels.append(torch.tensor([-100]*(len(prefix)+len(context)) + target_ids, device=device))
        maxlen = max(map(len, inputs))
        x = torch.stack([F.pad(a,(0,0,0,maxlen-len(a))) for a in inputs])
        y = torch.stack([F.pad(a,(0,maxlen-len(a)),value=-100) for a in labels])
        attention = torch.stack([torch.arange(maxlen,device=device)<len(a) for a in inputs])
        # No torch.no_grad here: the LM is frozen, but input gradients are essential.
        logits = self.lm(inputs_embeds=x, attention_mask=attention, use_cache=False).logits
        per_token = F.cross_entropy(logits[:,:-1].float().transpose(1,2),y[:,1:],ignore_index=-100,reduction="none")
        return (per_token.sum(1)/(y[:,1:]!=-100).sum(1)).mean()


class SALTObjective(nn.Module):
    def __init__(self, tokenizer, alignment=None, weight=0.):
        super().__init__()
        self.tokenizer, self.alignment, self.weight = tokenizer, alignment, weight
        tokenizer.gain.requires_grad_(weight>0)
        if weight>0 and (alignment is None or alignment.dim != tokenizer.config["latent_dim"]):
            raise ValueError("SALT latent dimension must equal frozen LM embedding dimension")

    def forward(self, actions, timestep_mask, counts, texts):
        recon, q, ids, vq = self.tokenizer(actions)
        rec = ((recon-actions).abs()*timestep_mask[...,None]).sum()/(timestep_mask.sum()*actions.shape[-1])
        align = rec.new_zeros(())
        if self.weight>0:
            seqs = q.split(counts)
            prefixes = [(self.tokenizer.gain*s + sinusoidal(len(s),s.shape[-1],s.device),text) for s,text in zip(seqs,texts)]
            align = self.alignment(prefixes)
        return rec+vq+self.weight*align, dict(recon=rec.detach(),vq=vq.detach(),align=align.detach())
