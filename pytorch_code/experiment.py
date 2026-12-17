"""InterHuman experiments. See EXPERIMENTS.md for the protocol."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from unified.data import Pairs, collate, statistics, read_motion, reference, features, world_positions
from unified.codec import MotionVQ
from unified.model import Unified, FrozenText
from unified.masking import geometry
from unified.events import InteractionMetrics

STRATEGY = {'E0': 'uniform', 'E1': 'time', 'E2': 'part', 'E3': 'part', 'shuffle': 'shuffle'}
MODES = ('text', 'react-text', 'react')


def load(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    vq = MotionVQ(ck['codes'])
    vq.load_state_dict(ck['vq'])
    net = None
    if 'net' in ck:
        net = Unified(**ck['config'])
        net.load_state_dict(ck['net'])
        net.to(device).eval()
    return ck, vq.to(device).eval(), net


def attach_text(net, args):
    if net is not None and net.use_clip and getattr(args, 'mode', None) != 'react':
        with torch.random.fork_rng():
            net.clip = FrozenText(Path(args.root)/'checkpoints'/'ViT-L-14-336px.pt', args.device)


def batches(dataset, args, done):
    """Resume the same permutation without replaying already consumed clips."""
    steps_per_epoch = (len(dataset) + args.batch - 1) // args.batch
    epoch, offset = divmod(done, steps_per_epoch)
    while True:
        rng = torch.Generator().manual_seed(args.seed + epoch)
        indices = torch.randperm(len(dataset), generator=rng).tolist()[offset*args.batch:]
        yield from DataLoader(dataset, sampler=indices, batch_size=args.batch,
                              collate_fn=collate, num_workers=args.workers, generator=rng)
        epoch += 1
        offset = 0


def train(args):
    stage = args.stage
    target = args.out
    if target.exists() and not args.resume:
        raise FileExistsError(f'{target} already exists. Use --resume or a new --out.')
    dataset = Pairs(args.root, 'train', args.frames, args.limit, train=True)
    if args.resume:
        ck, vq, net = load(target, args.device)
        for key in ('stage', 'frames', 'limit', 'mix', 'rho', 'beta', 'batch', 'seed'):
            if ck['args'][key] != vars(args)[key]:
                raise ValueError(f'Resume configuration mismatch: {key}')
    elif stage == 'vq':
        ck = dict(codes=args.codes, step=0)
        vq = MotionVQ(args.codes)
        print(f'Computing train statistics ({len(dataset)} clips)', flush=True)
        vq.mean, vq.std = statistics(dataset)
        vq.to(args.device)
        net = None
    else:
        if not args.vq:
            raise ValueError('Training a generator requires --vq')
        old, vq, existing = load(args.vq, args.device)
        if existing is not None:
            raise ValueError('Expected a VQ checkpoint')
        config = dict(codes=vq.codes, vocab={} if args.clip else dataset.vocab(),
                      use_clip=args.clip, contact=stage == 'E3')
        ck = dict(codes=vq.codes, config=config, step=0, vq_step=old['step'])
        net = Unified(**config).to(args.device)
    attach_text(net, args)
    model = (net if net is not None else vq).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if args.resume:
        opt.load_state_dict(ck.pop('optimizer'))
        random.setstate(ck['random'])
        torch.set_rng_state(ck['torch_rng'])
        if args.device.startswith('cuda') and 'cuda_rng' in ck:
            torch.cuda.set_rng_state(ck['cuda_rng'], args.device)
    mix = torch.tensor(args.mix, device=args.device)
    if args.steps <= ck['step']:
        raise ValueError(f"Set --steps above completed step {ck['step']}")
    it = batches(dataset, args, ck['step'])
    target.parent.mkdir(parents=True, exist_ok=True)
    for step in range(ck['step']+1, args.steps+1):
        _, x, texts, lengths = next(it)
        x, lengths = x.to(args.device), lengths.to(args.device)
        opt.zero_grad(set_to_none=True)
        if net is None:
            loss, info = vq.loss(x, lengths)
        else:
            loss, info = net.loss(vq, x, lengths, texts, STRATEGY[stage], mix, args.rho, args.beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            record = json.dumps(dict(step=step, loss=loss.item(), **info))
            print(record, flush=True)
            with target.with_suffix('.jsonl').open('a', encoding='utf8') as log:
                print(record, file=log)
        if step % args.save_every == 0 or step == args.steps:
            ck.update(step=step, vq=vq.state_dict(), optimizer=opt.state_dict(),
                      args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                      torch_rng=torch.get_rng_state(), random=random.getstate())
            if args.device.startswith('cuda'):
                ck['cuda_rng'] = torch.cuda.get_rng_state(args.device)
            if net is not None:
                ck['net'] = net.state_dict()
            tmp = target.with_name(target.name+'.tmp')
            torch.save(ck, tmp)
            tmp.replace(target)


def generate(args, net, vq, lengths, texts, a):
    if net is None:
        raise ValueError('Expected a generator checkpoint')
    return net.sample(vq, lengths, texts if args.mode != 'react' else None,
                      a if args.mode != 'text' else None, args.rounds, args.weight)


def infer(args, net, vq):
    if args.mode != 'react' and not args.text:
        raise ValueError('Provide --text')
    frame = (np.zeros(3, dtype='f'), np.eye(3, dtype='f'))
    ref = None
    if args.mode != 'text':
        if not args.a:
            raise ValueError('Provide --a with a motions_processed file')
        raw = read_motion(args.a)
        frame = reference(raw[0])
        ref = torch.from_numpy(features(raw, frame))[None].to(args.device)
        frames = ref.size(1)
    else:
        frames = args.frames
    lengths = torch.tensor([frames], device=args.device)
    pair = generate(args, net, vq, lengths, [args.text], ref)[0].cpu().numpy()
    pos = world_positions(pair, frame)
    if ref is not None:
        pos[0] = np.load(args.a, allow_pickle=False)[:-1, :66].reshape(-1, 22, 3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, features=pair, joints=pos, origin=frame[0], basis=frame[1])
    print(args.out, pair.shape, pos.shape)


def evaluate(args, net, vq):
    data = Pairs(args.root, args.split, args.frames, args.limit)
    loader = DataLoader(data, batch_size=args.batch, collate_fn=collate)
    errors, drifts, events, timings, overlaps, diversity = [], [], [], [], [], []
    names_seen = []
    metrics = InteractionMetrics()
    if args.interclip:
        from unified.metrics import Embeddings
        with torch.random.fork_rng():
            evaluator = Embeddings(args.root, args.device)
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(args.device)
    for names, x, texts, lengths in loader:
        names_seen.extend(names)
        x, lengths = x.to(args.device), lengths.to(args.device)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        start = time.perf_counter()
        if net is None:
            y = vq.decode(vq.encode(x, lengths)[0])
            y[:, 0] = x[:, 0]
        else:
            y = generate(args, net, vq, lengths, texts, x[:, 0])
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        timings.append(time.perf_counter()-start)
        pad = x.size(2)-y.size(2)
        y = torch.nn.functional.pad(y, (0, 0, 0, pad))
        if args.interclip:
            evaluator.add(x, y, lengths, texts if args.mode != 'react' and net else None)
        valid = torch.arange(x.size(2), device=x.device)[None] < lengths[:, None]
        if args.mode != 'text' or net is None:
            drifts.append((y[:, 0]-x[:, 0]).abs()[valid].max().item())
        if net is None:
            errors.append((y[:, 1, :, :66]-x[:, 1, :, :66])[valid].view(-1, 3).norm(dim=-1).cpu())
        elif args.repeat:
            other = generate(args, net, vq, lengths, texts, x[:, 0])
            other = torch.nn.functional.pad(other, (0, 0, 0, pad))
            diversity.append((y[:, 1, :, :66]-other[:, 1, :, :66])[valid].view(-1, 3).norm(dim=-1).cpu())
        pred, gt = [geometry(m, lengths)[1] for m in (y, x)]
        metrics.add(x, y, lengths, gt, pred, net is None or args.mode != 'text')
        windows = torch.arange(gt.size(1), device=x.device)[None]*4 < lengths[:, None]
        overlaps.append((pred[windows].amin((-1, -2)) < .035).float().cpu())
        hit, expected = pred[windows] < .12, gt[windows] < .12
        events.append(torch.stack([(hit & expected).sum(), hit.sum(), expected.sum()]).cpu())
    tp, pred_n, gt_n = torch.stack(events).sum(0).tolist()
    result = dict(samples=len(data), split=args.split, mode=args.mode if net else 'reconstruction',
                  seconds_per_clip=sum(timings)/len(data),
                  contact_window_f1=2*tp/(pred_n+gt_n) if pred_n+gt_n else None,
                  near_overlap_fraction=torch.cat(overlaps).mean().item(),
                  reference_max_error=max(drifts) if drifts else None)
    result.update(metrics.report())
    if args.device.startswith('cuda'):
        result['peak_MiB'] = torch.cuda.max_memory_allocated(args.device)/2**20
    if errors:
        result['B_mpjpe_m'] = torch.cat(errors).mean().item()
    if diversity:
        result['B_sample_distance_m'] = torch.cat(diversity).mean().item()
    if args.interclip:
        result.update(evaluator.compute())
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(result=result, ids=names_seen, args=vars(args)),
                                        default=str, indent=2), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--root', default='data/InterHuman')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--limit', type=int)
    sub = parser.add_subparsers(dest='command', required=True)
    train_p = sub.add_parser('train')
    train_p.add_argument('stage', choices=['vq', *STRATEGY])
    train_p.add_argument('--out', type=Path, required=True)
    train_p.add_argument('--vq', type=Path)
    train_p.add_argument('--resume', action='store_true')
    train_p.add_argument('--clip', action='store_true', help='Frozen local CLIP ViT-L/14@336 text features')
    train_p.add_argument('--steps', type=int, required=True)
    train_p.add_argument('--save-every', type=int, default=1000)
    train_p.add_argument('--lr', type=float, default=2e-4)
    train_p.add_argument('--codes', type=int, default=1024)
    train_p.add_argument('--workers', type=int, default=0)
    train_p.add_argument('--mix', type=float, nargs=3, default=[.5, .25, .25])
    train_p.add_argument('--rho', type=float, default=.8)
    train_p.add_argument('--beta', type=float, default=4.)
    for cmd in ['infer', 'eval']:
        p = sub.add_parser(cmd)
        p.add_argument('--ckpt', type=Path, required=True)
        p.add_argument('--mode', choices=MODES, required=True)
        p.add_argument('--weight', type=float, default=0.)
        p.add_argument('--rounds', type=int, default=10)
        p.add_argument('--out', type=Path, required=cmd == 'infer')
        if cmd == 'infer':
            p.add_argument('--text')
            p.add_argument('--a', type=Path)
        else:
            p.add_argument('--split', choices=['val', 'test'], default='val')
            p.add_argument('--repeat', action='store_true')
            p.add_argument('--interclip', action='store_true')
    args = parser.parse_args()
    if not 2 <= args.frames <= 300 or args.batch < 1:
        parser.error('Set --frames in 2..300 and --batch >= 1')
    if args.command == 'train':
        if args.out.suffix not in ('.pt', '.pth'):
            parser.error('Use a .pt or .pth checkpoint path')
        if not 0 <= args.rho <= 1 or min(args.mix) < 0 or sum(args.mix) <= 0:
            parser.error('Invalid --rho or --mix')
        if min(args.steps, args.codes, args.save_every) <= 0:
            parser.error('Training counts must be positive')
    elif args.out and args.out.suffix != ('.npz' if args.command == 'infer' else '.json'):
        parser.error('Use .npz for infer and .json for eval output')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == 'train':
        train(args)
    else:
        _, vq, net = load(args.ckpt, args.device)
        attach_text(net, args)
        with torch.no_grad():
            (infer if args.command == 'infer' else evaluate)(args, net, vq)


if __name__ == '__main__':
    main()
