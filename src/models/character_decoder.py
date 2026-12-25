"""Character Transformer shared by Welsh and English experiments."""
import torch
from torch import nn

PARAMS = dict(width=128, layers=2, heads=4, dropout=0.15)


def positions(size, width):
    angles = torch.arange(size)[:, None] * 10000 ** (-torch.arange(0, width, 2) / width)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class Transformer(nn.Module):
    def __init__(self, blank, max_tokens=256):
        super().__init__()
        self.blank = blank
        self.max_tokens = max_tokens
        d = PARAMS["width"]
        self.memory = nn.Sequential(nn.Linear(256, d), nn.LayerNorm(d))
        self.embedding = nn.Embedding(blank+4, d)
        self.register_buffer("pos", positions(1024, d))
        layer = nn.TransformerDecoderLayer(d, PARAMS["heads"], 4*d, PARAMS["dropout"],
                                           batch_first=True, norm_first=True, activation="gelu")
        self.layers = nn.TransformerDecoder(layer, PARAMS["layers"], norm=nn.LayerNorm(d))
        self.out = nn.Linear(d, blank+4)

    def prepare(self, states, lengths):
        n = states.size(1)
        mask = torch.arange(n, device=states.device)[None, :] >= lengths[:, None]
        return self.memory(states) + self.pos[:n], mask

    def forward(self, states, lengths, tokens):
        memory, mask = self.prepare(states, lengths)
        n = tokens.size(1)
        causal = torch.ones(n, n, device=tokens.device, dtype=torch.bool).triu(1)
        x = self.embedding(tokens) + self.pos[:n]
        return self.out(self.layers(x, memory, tgt_mask=causal, memory_key_padding_mask=mask))

    def generate(self, states, lengths):
        # Cache each layer's previous self-attention inputs during greedy decoding.
        memory, mask = self.prepare(states, lengths)
        history = [[] for _ in self.layers.layers]
        BLANK = self.blank
        BOS, EOS, PAD = BLANK+1, BLANK+2, BLANK+3
        token = torch.full((len(states), 1), BOS, device=states.device)
        done = torch.zeros_like(token, dtype=torch.bool)
        output = []
        for t in range(min(states.size(1)+1, self.max_tokens)):
            x = self.embedding(token) + self.pos[t]
            for layer, cache in zip(self.layers.layers, history):
                q = layer.norm1(x)
                cache.append(q)
                prev = torch.cat(cache, dim=1)
                x = x + layer.self_attn(q, prev, prev, need_weights=False)[0]
                x = x + layer.multihead_attn(layer.norm2(x), memory, memory,
                                               key_padding_mask=mask, need_weights=False)[0]
                x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
            scores = self.out(self.layers.norm(x))
            scores[:, :, [BLANK, BOS, PAD]] = -torch.inf
            token = scores.argmax(-1)
            done |= token == EOS
            output.append(token)
            if done.all():
                break
        ids = torch.cat(output, dim=1).tolist()
        return [row[:row.index(EOS)] if EOS in row else row for row in ids]
