"""Optional InterCLIP metrics using the repository's InterHuman evaluator."""
from pathlib import Path

import numpy as np
import torch


class Embeddings:
    def __init__(self, root, device):
        from models.evaluator.interhuman.t2m_eval_modules import InterCLIP
        from options.option_data import inter_clip_cfg
        path = Path(root) / 'eval_model' / 'interclip.ckpt'
        types = [np.core.multiarray.scalar, np.dtype]
        types.extend(type(np.dtype(t)) for t in ('float32', 'float64', 'int64'))
        with torch.serialization.safe_globals(types):
            state = torch.load(path, weights_only=True, map_location='cpu')['state_dict']
        self.model = InterCLIP(inter_clip_cfg, from_checkpoint=True)
        self.model.load_state_dict({k.removeprefix('model.'): v for k, v in state.items()})
        self.model.to(device).eval()
        self.text, self.gt, self.pred = [], [], []

    def add(self, x, y, lengths, texts):
        for motion, store in [(x, self.gt), (y, self.pred)]:
            batch = dict(motions=motion.transpose(1, 2).flatten(2), motion_lens=lengths.cpu())
            store.append(self.model.encode_motion(batch)['motion_emb'].cpu())
        if texts:
            self.text.append(self.model.encode_text(dict(text=texts))['text_emb'].cpu())

    def compute(self):
        gt, pred = [torch.cat(items).double()*6 for items in (self.gt, self.pred)]
        if len(gt) < 2:
            raise ValueError('FID requires at least two clips')
        a, b = [z.T.cov() for z in (gt, pred)]
        vals, vecs = torch.linalg.eigh(a)
        root = (vecs * vals.clamp_min(0).sqrt()) @ vecs.T
        trace = torch.linalg.eigvalsh(root @ b @ root).clamp_min(0).sqrt().sum()
        fid = (gt.mean(0)-pred.mean(0)).square().sum() + a.trace() + b.trace() - 2*trace
        result = dict(fid=max(0., fid.item()), diversity=torch.pdist(pred).mean().item()/2)
        if self.text:
            # Fixed 96-way retrieval independent of inference batch size.
            text = torch.cat(self.text).double()
            ranks = []
            for start in range(0, len(gt)-95, 96):
                dist = torch.cdist(text[start:start+96], pred[start:start+96]/6)
                ranks.append(dist.argsort(1).argsort(1).diag())
            result['matching'] = (text-pred/6).norm(dim=1).mean().item()
            result['R_precision_96'] = ([float((torch.cat(ranks) < k).float().mean())
                                         for k in (1, 2, 3)] if ranks else None)
        return result
