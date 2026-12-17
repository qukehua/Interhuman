import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import words
from .masking import geometry, training_mask, contact_error, select


class PairLayer(nn.Module):
    """Shared within-person attention followed by attention to partner and text."""
    def __init__(self, dim):
        super().__init__()
        self.block = nn.TransformerDecoderLayer(dim, 8, dim*4, batch_first=True,
                                                 norm_first=True, activation='gelu')

    def forward(self, x, valid, text, text_pad):
        b, p, n, d = x.shape
        other = x.flip(1).flatten(0, 1)
        memory = torch.cat([other, text.repeat_interleave(p, 0)], 1)
        mem_pad = torch.cat([~valid.flip(1).flatten(0, 1), text_pad.repeat_interleave(p, 0)], 1)
        return self.block(x.reshape(b*p, n, d), memory,
                          tgt_key_padding_mask=~valid.flatten(0, 1),
                          memory_key_padding_mask=mem_pad).view_as(x)


def classification(logits, ids, mask):
    # Only selected entries contribute to either CE or Dice, even in padded batches.
    b = ids.shape[0]
    owner = torch.where(mask)[0]
    target = ids[mask]
    logits = logits[mask].float()
    ce = F.cross_entropy(logits, target, reduction='none')
    ce = logits.new_zeros(b).index_add_(0, owner, ce) / mask.flatten(1).sum(1)
    probs = logits.softmax(-1)
    hits = probs.gather(1, target[:, None]).flatten()
    cells = owner*logits.size(1) + target
    mass = probs.new_zeros((b, logits.size(1))).index_add_(0, owner, probs)
    true = torch.zeros_like(mass).view(-1).index_add_(0, cells, torch.ones_like(hits)).view_as(mass)
    inter = torch.zeros_like(mass).view(-1).index_add_(0, cells, hits).view_as(mass)
    dice = 1 - (2*inter + 1e-5) / (mass + true + 1e-5)
    return .5*(ce.mean() + dice.mean())


class FrozenText:
    """Keep the frozen CLIP tower external to optimizer and experiment weights."""
    def __init__(self, path, device):
        import clip
        self.tokenize = clip.tokenize
        self.model, _ = clip.load(str(path), device='cpu', jit=False)
        del self.model.visual
        self.model.requires_grad_(False).eval().to(device)

    @torch.no_grad()
    def __call__(self, texts, null):
        m = self.model
        ids = self.tokenize(texts, truncate=True).to(null.device)
        x = m.token_embedding(ids) + m.positional_embedding
        x = m.ln_final(m.transformer(x.transpose(0, 1)).transpose(0, 1))
        end = ids.argmax(1)
        pad = torch.arange(ids.size(1), device=ids.device)[None] > end[:, None]
        x[null] = 0
        pad[null] = True
        pad[null, 0] = False
        return x, pad


class Unified(nn.Module):
    def __init__(self, codes, vocab, dim=192, layers=4, contact=False, use_clip=False):
        super().__init__()
        self.mask_id, self.vocab = codes, vocab
        self.motion = nn.Embedding(codes+1, dim)
        self.use_clip = use_clip
        if use_clip:
            self.proj = nn.Linear(768, dim)
        else:
            self.word = nn.Embedding(len(vocab)+3, dim, padding_idx=0)
            self.word_pos = nn.Embedding(77, dim)
            self.text = nn.TransformerEncoderLayer(dim, 8, dim*2, batch_first=True)
        self.person = nn.Embedding(2, dim)
        self.part = nn.Embedding(5, dim)
        self.time = nn.Embedding(75, dim)
        self.layers = nn.ModuleList(PairLayer(dim) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, codes)
        self.contact = nn.Linear(dim*2, 1) if contact else None

    def condition(self, texts, null):
        if self.use_clip:
            if null.all():
                blank = self.proj.bias.expand(len(texts), 1, -1)
                return blank, torch.zeros_like(null[:, None])
            x, pad = self.clip(texts, null)
            return self.proj(x), pad
        rows = [[self.vocab.get(w, 2) for w in words(s)[:77]] or [1] for s in texts]
        tokens = torch.zeros(len(rows), 77, dtype=torch.long)
        for i, row in enumerate(rows):
            tokens[i, :len(row)] = torch.tensor(row)
        tokens = tokens.to(null.device)
        tokens[null] = 0
        tokens[null, 0] = 1
        pad = tokens.eq(0)
        return self.text(self.word(tokens)+self.word_pos.weight, src_key_padding_mask=pad), pad

    def forward(self, ids, valid, condition):
        b, p, l, k = ids.shape
        x = (self.motion(ids) + self.time.weight[:l, None, :] +
             self.person.weight[:, None, None, :] + self.part.weight)
        x = x.flatten(2, 3)
        for layer in self.layers:
            x = layer(x, valid.flatten(2), *condition)
        x = self.norm(x.view(b, p, l, k, -1))
        contacts = None
        if self.contact is not None:
            # Pairwise dot product permits non-additive part-to-part compatibility.
            a, other = x.unbind(1)
            contacts = self.contact(torch.cat([a[:, :, :, None, :].expand(-1,-1,-1,k,-1),
                                               other[:, :, None, :, :].expand(-1,-1,k,-1,-1)], -1)).squeeze(-1)
            contacts = contacts + (a @ other.transpose(-1, -2)) / math.sqrt(x.size(-1))
        return self.out(x), contacts

    def loss(self, vq, x, lengths, texts, strategy, mix, rho, beta):
        ids, valid = vq.encode(x, lengths)
        task = torch.multinomial(mix, len(x), replacement=True)
        scores, d = geometry(x, lengths)
        mask = training_mask(valid, scores, task != 0, strategy, rho, beta)
        logits, contact = self(ids.masked_fill(mask, self.mask_id), valid,
                               self.condition(texts, task == 2))
        loss = classification(logits, ids, mask)
        info = dict(cls=loss.item(), masked=mask.sum().item(),
                    accuracy=(logits.argmax(-1)[mask] == ids[mask]).float().mean().item())
        if contact is not None:
            active = valid[:, 0, :, 0]
            target = (d[active] < .12).float()
            aux = F.binary_cross_entropy_with_logits(contact[active], target,
                                                     pos_weight=x.new_tensor(5.))
            loss = loss + .1*aux
            info['contact'] = aux.item()
        return loss, info

    @torch.no_grad()
    def sample(self, vq, lengths, texts=None, reference=None, steps=10, weight=0., temperature=1.):
        """Reference is [B,T,262] in A's frame. No ground-truth B input."""
        if weight and self.contact is None:
            raise ValueError('Geometry resampling requires a contact-head checkpoint (E3)')
        if steps < 1 or temperature <= 0 or lengths.min() < 1 or lengths.max() > 300:
            raise ValueError('Require positive steps, temperature and 1..300 frames')
        b = len(lengths)
        device = lengths.device
        l = (int(lengths.max())+3)//4
        null = torch.full((b,), texts is None, device=device, dtype=torch.bool)
        cond = self.condition(texts if texts is not None else ['']*b, null)
        valid = torch.arange(l, device=device)[None, :] * 4 < lengths[:, None]
        valid = valid[:, None, :, None].expand(b, 2, l, 5)
        eligible = valid.clone()
        ids = torch.full(valid.shape, self.mask_id, device=device, dtype=torch.long)
        if reference is not None:
            index = torch.arange(4*l, device=device)[None].minimum(lengths[:, None]-1)
            fixed = reference.gather(1, index[..., None].expand(-1, -1, 262))
            ids[:, :1], _ = vq.encode(fixed[:, None], lengths)
            eligible[:, 0] = False

        def decode():
            x = vq.decode(ids.masked_fill(~valid, 0))
            if reference is not None:
                x[:, 0] = fixed
            return x

        mask = eligible
        confidence = torch.zeros_like(ids, dtype=torch.float)
        for i in range(steps):
            logits, contact = self(ids.masked_fill(mask, self.mask_id), valid, cond)
            top, choices = logits[mask].topk(min(32, self.mask_id))
            pick = torch.multinomial((top / temperature).softmax(-1), 1)
            ids[mask] = choices.gather(1, pick).flatten()
            if i+1 == steps:
                break
            confidence[mask] = logits[mask].softmax(-1).gather(1, ids[mask][:, None]).flatten()
            rank = 1 - confidence
            if weight and i >= steps//2:
                _, d = geometry(decode(), lengths)
                rank += weight * contact_error(d, contact)
            count = (eligible.flatten(1).sum(1)*math.cos(math.pi*(i+1)/(2*steps))).round()
            mask = select(rank, eligible, count.clamp_min(1))
        return decode()[:, :, :int(lengths.max())]
