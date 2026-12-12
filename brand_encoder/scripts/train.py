"""Brand-supervised metric learning on train brands; select on val (unseen brands); final eval on test.
Usage: python train.py <run_name> <model_key> [--blocks N] [--epochs E] [--res H W] [--bs B] [--lr LR]
  --blocks 0 => frozen backbone, train projection head only.
Supervision: brand identity (ArcFace + SupCon over PK batches); logo invariance by sampling with_logo/no_logo
versions of the same item at random. No price is used anywhere."""
import sys, os, json, time, math, random, argparse, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import torchvision.transforms as T
sys.path.insert(0, os.path.dirname(__file__)); from common import *
import evaluate as EV

ap = argparse.ArgumentParser()
ap.add_argument('run'); ap.add_argument('model')
ap.add_argument('--blocks', type=int, default=4); ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--res', type=int, nargs=2, default=None); ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--P', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--head_lr', type=float, default=1e-3); ap.add_argument('--dim', type=int, default=512)
ap.add_argument('--margin', type=float, default=0.25); ap.add_argument('--scale', type=float, default=30.)
ap.add_argument('--supcon', type=float, default=1.0); ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--eval_only', action='store_true'); ap.add_argument('--hard_type', type=float, default=0.0); ap.add_argument('--tta', action='store_true'); ap.add_argument('--brand_frac', type=float, default=1.0); ap.add_argument('--skip_final', action='store_true'); ap.add_argument('--tag', default=''); ap.add_argument('--init', default=''); ap.add_argument('--workers', type=int, default=20)
# v3: sub-center ArcFace, cross-batch memory (+ same-type-negative term), regularization
ap.add_argument('--subK', type=int, default=1); ap.add_argument('--xbm', type=int, default=0); ap.add_argument('--xbm_start', type=int, default=200)
ap.add_argument('--type_w', type=float, default=0.0); ap.add_argument('--drop_path', type=float, default=0.0)
ap.add_argument('--ema', type=float, default=0.0); ap.add_argument('--text_anchor', default=''); ap.add_argument('--anchor_lr', type=float, default=0.0); ap.add_argument('--views', default=''); ap.add_argument('--wise', type=float, default=0.0); ap.add_argument('--train_split', default='train'); ap.add_argument('--val_split', default='val'); ap.add_argument('--embed_train', action='store_true'); ap.add_argument('--erase', type=float, default=0.0)
args = ap.parse_args()
torch.manual_seed(0); random.seed(0); np.random.seed(0)
OUT = f'{ROOT}/runs/{args.run}'; os.makedirs(OUT, exist_ok=True)
log = open(f'{OUT}/log.txt', 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
P('ARGS', vars(args))

# ---------------- model ----------------
backbone, eval_tf, fwd, info = build(args.model, tuple(args.res) if args.res else None)
kind, size = info['kind'], info['size']
norm = [t for t in (eval_tf.transforms if kind == 'timm' else eval_tf.transforms[1].transforms) if isinstance(t, T.Normalize)][0]
if kind == 'timm':
    blocks = backbone.blocks; extra = [backbone.norm]
    train_tf = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.68, 0.82), interpolation=T.InterpolationMode.BICUBIC),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.05, 0.0), T.ToTensor(), norm])
else:
    v = backbone.visual
    if hasattr(v, 'trunk'): blocks = v.trunk.blocks; extra = [v.trunk.norm] + ([v.trunk.attn_pool] if getattr(v.trunk, 'attn_pool', None) is not None else []) + ([v.head] if hasattr(v, 'head') else [])
    else: blocks = v.transformer.resblocks; extra = [v.ln_post] + ([v.proj] if isinstance(v.proj, nn.Parameter) else [])
    train_tf = T.Compose([PadSquare(), T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1), interpolation=T.InterpolationMode.BICUBIC),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.05, 0.0), T.ToTensor(), norm])
if args.erase > 0: train_tf = T.Compose(list(train_tf.transforms) + [T.RandomErasing(args.erase, scale=(0.02, 0.15))])
for p in backbone.parameters(): p.requires_grad = False
if args.blocks > 0:
    for b in list(blocks)[-args.blocks:]:
        for p in b.parameters(): p.requires_grad = True
    for e in extra:
        for p in (e.parameters() if isinstance(e, nn.Module) else [e]): p.requires_grad = True
    if args.drop_path > 0:
        from timm.layers import DropPath
        tb = list(blocks)[-args.blocks:]
        for i, b in enumerate(tb):
            dp = args.drop_path * (i + 1) / len(tb)
            for a in ('drop_path1', 'drop_path2', 'drop_path'):
                if hasattr(b, a): setattr(b, a, DropPath(dp))
        P('drop_path set on', len(tb), 'blocks, max', args.drop_path, 'attrs', [a for a in ('drop_path1', 'drop_path2', 'drop_path') if hasattr(tb[0], a)])
    try: backbone.set_grad_checkpointing(True)
    except Exception as e: P('no grad ckpt', e)

with torch.no_grad():
    d_in = fwd(backbone.eval(), torch.zeros(1, 3, *size)).shape[-1]
class ResHead(nn.Module):
    # identity + zero-initialised residual MLP: starts exactly in SigLIP2's joint image-text space
    def __init__(s, d):
        super().__init__(); s.mlp = nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, d)); nn.init.zeros_(s.mlp[2].weight); nn.init.zeros_(s.mlp[2].bias)
    def forward(s, f): return f + s.mlp(f)
if args.text_anchor: args.dim = d_in; head = ResHead(d_in)
else: head = nn.Sequential(nn.Linear(d_in, 1024), nn.GELU(), nn.Linear(1024, args.dim))

# ---------------- data ----------------
rows = load_rows(args.train_split)
if args.brand_frac < 1:
    _bs = sorted({r['brand_norm'] for r in rows}); random.Random(123).shuffle(_bs)
    _keep = set(_bs[:int(len(_bs) * args.brand_frac)]); rows = [r for r in rows if r['brand_norm'] in _keep]
brands = sorted({r['brand_norm'] for r in rows}); bid = {b: i for i, b in enumerate(brands)}
items_ = [([cache_path(r[v]) for v in ('with_logo', 'no_logo') if r[v]], bid[r['brand_norm']]) for r in rows]
by_brand = collections.defaultdict(list)
for i, (_, y) in enumerate(items_): by_brand[y].append(i)
by_bt = collections.defaultdict(list)
for i, r in enumerate(rows): by_bt[(bid[r['brand_norm']], r['type'])].append(i)
TYPES = sorted({r['type'] for r in rows}); TID = {t: i for i, t in enumerate(TYPES)}; item_type = [TID[r['type']] for r in rows]
BT = {t: [b for (b, tt) in by_bt if tt == t] for t in TYPES}
K = args.bs // args.P
steps_per_epoch = args.max_steps or len(items_) // args.bs
class TrainDS(torch.utils.data.Dataset):
    def __init__(self, n): self.n = n
    def __len__(self): return self.n
    def __getitem__(self, j):
        rng = random.Random(j * 7919 + EPOCH[0] * 104729)
        batch_id = j // args.P
        brng = random.Random(batch_id * 31 + EPOCH[0] * 1000003)
        if brng.random() < args.hard_type:
            # type-homogeneous batch: every brand in this batch contributes items of the same garment type
            t = brng.choices(TYPES, weights=[len(BT[t]) for t in TYPES])[0]
            cands = BT[t]; w = [math.sqrt(len(by_bt[(b, t)])) for b in cands]
            yb = rng.choices(cands, weights=w)[0]; idxs = by_bt[(yb, t)]
        else:
            # PK sampling: brand chosen with prob ~ sqrt(size) (balances head vs tail brands); K items per brand
            yb = rng.choices(BR, weights=BW)[0]; idxs = by_brand[yb]
        pick = rng.sample(idxs, K) if len(idxs) >= K else [rng.choice(idxs) for _ in range(K)]
        xs = [train_tf(Image.open(rng.choice(items_[i][0])).convert('RGB')) for i in pick]
        return torch.stack(xs), torch.full((K,), yb), torch.tensor([item_type[i] for i in pick])
BR = list(by_brand); BW = [math.sqrt(len(by_brand[b])) for b in BR]; EPOCH = [0]

# ---------------- losses ----------------
class ArcFace(nn.Module):
    # subK > 1: sub-center ArcFace -- each brand owns subK centers; a sample only has to be near its closest one,
    # so a brand with several distinct looks (tailoring + streetwear) is not forced onto a single vector.
    def __init__(s, d, n, m, sc, k=1):
        super().__init__(); s.W = nn.Parameter(torch.randn(n * k, d) * 0.01); s.m, s.s, s.k, s.n = m, sc, k, n
    def forward(s, z, y):
        cos = (z @ Fn.normalize(s.W, dim=1).T).view(len(z), s.n, s.k).max(2).values
        th = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        logits = torch.where(Fn.one_hot(y, cos.shape[1]).bool(), torch.cos(th + s.m), cos) * s.s
        return Fn.cross_entropy(logits, y)
def supcon(z, y, t=0.07):
    S = z @ z.T / t; n = len(y); eye = torch.eye(n, device=z.device, dtype=torch.bool)
    S = S.masked_fill(eye, -1e4); pos = (y[:, None] == y[None]) & ~eye
    logp = S - torch.logsumexp(S, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()
arc = ArcFace(args.dim, len(brands), args.margin, args.scale, args.subK)
if args.text_anchor:   # brand centres = SigLIP2 text embeddings of the brand names (text-anchored / FLYP-style)
    _t = np.load(args.text_anchor); _m = dict(zip(_t['brands'], _t['emb']))
    with torch.no_grad(): arc.W.copy_(torch.tensor(np.stack([_m[b] for b in brands])).repeat_interleave(args.subK, 0))
    arc.W.requires_grad = args.anchor_lr > 0
    P('text-anchored centres from', args.text_anchor, '| centre lr', args.anchor_lr)
def supcon_mem(z, y, t, Zm, Ym, Tm, tau=0.07, type_only=False):
    # SupCon of the batch against [batch + memory queue]. type_only: negatives restricted to the anchor's garment type,
    # so the loss can only be lowered by separating brands *within* a type, not by telling dresses from jackets.
    Za, Ya, Ta = torch.cat([z, Zm]), torch.cat([y, Ym]), torch.cat([t, Tm])
    S = z @ Za.T / tau; n = len(z)
    self_ = torch.zeros_like(S, dtype=torch.bool); self_[:, :n] = torch.eye(n, device=z.device, dtype=torch.bool)
    pos = (y[:, None] == Ya[None]) & ~self_
    keep = ~self_
    if type_only: keep &= (t[:, None] == Ta[None]) | pos
    S = S.masked_fill(~keep, -1e4); logp = S - torch.logsumexp(S, 1, keepdim=True)
    has = pos.sum(1) > 0
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()
MQ = {'Z': torch.zeros(0, args.dim).cuda(), 'Y': torch.zeros(0, dtype=torch.long).cuda(), 'T': torch.zeros(0, dtype=torch.long).cuda()}

if args.init:
    ck0 = torch.load(args.init, map_location='cpu'); head.load_state_dict(ck0['head'])
    if ck0['bb'] is not None: backbone.load_state_dict(ck0['bb'])
    P('init from', args.init)
backbone, head, arc = backbone.cuda(), head.cuda(), arc.cuda()
bb_params = [p for p in backbone.parameters() if p.requires_grad]
groups = [{'params': bb_params, 'lr': args.lr}, {'params': list(head.parameters()), 'lr': args.head_lr}]
if arc.W.requires_grad: groups.append({'params': [arc.W], 'lr': args.anchor_lr if args.text_anchor else args.head_lr})
opt = torch.optim.AdamW(groups, weight_decay=0.05)
total = steps_per_epoch * args.epochs; warm = steps_per_epoch // 2
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
scaler = torch.amp.GradScaler()
ema_params = list(bb_params) + list(head.parameters())
ema_shadow = [p.detach().clone() for p in ema_params] if args.ema > 0 else None
def swap_ema():
    if ema_shadow is None: return
    for p, e in zip(ema_params, ema_shadow): tmp = p.data.clone(); p.data.copy_(e); e.copy_(tmp)
gstep = [0]
P(f'train items {len(items_)} brands {len(brands)} | trainable backbone params {sum(p.numel() for p in bb_params)/1e6:.1f}M | steps/epoch {steps_per_epoch}')

class DSTTA(torch.utils.data.Dataset):
    # full garment + top 60% + bottom 60% crops (detail at ~1.6x effective resolution)
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        im = Image.open(s.p[i]).convert('RGB'); w, h = im.size
        return torch.stack([eval_tf(im), eval_tf(im.crop((0, 0, w, int(h * .6)))), eval_tf(im.crop((0, int(h * .4), w, h)))])
def tight_crop(im, thr=18, margin=0.03):
    a = np.asarray(im).astype(np.int16); bg = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), 0)
    ys, xs = np.where(np.abs(a - bg).max(2) > thr)
    if len(ys) < 100: return im
    h, w = a.shape[:2]; my, mx = int(h * margin), int(w * margin)
    return im.crop((max(0, xs.min() - mx), max(0, ys.min() - my), min(w, xs.max() + mx), min(h, ys.max() + my)))
class DSViews(torch.utils.data.Dataset):
    # --views tight: segmented tight crop. --views tight+close: tight crop + 3 close-ups (top/collar 40%, centre 50%, bottom 40%)
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        im = tight_crop(Image.open(s.p[i]).convert('RGB')); w, h = im.size; v = [eval_tf(im)]
        if args.views == 'tight+close':
            v += [eval_tf(im.crop((0, 0, w, int(h * .4)))), eval_tf(im.crop((int(w * .25), int(h * .25), int(w * .75), int(h * .75)))),
                  eval_tf(im.crop((0, int(h * .6), w, h)))]
        return torch.stack(v)
def embed_split(split, fdir, variants=('no_logo', 'with_logo')):
    backbone.eval(); head.eval(); os.makedirs(fdir, exist_ok=True)
    for variant in variants:
        it = items(split, variant)
        if args.views:
            dl = torch.utils.data.DataLoader(DSViews([r['path'] for r in it]), batch_size=32, num_workers=args.workers); fs = []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                for x in dl:
                    B, V = x.shape[:2]; z = Fn.normalize(head(fwd(backbone, x.flatten(0, 1).cuda()).float()), dim=-1).view(B, V, -1)
                    fs.append(z.float().cpu())
            Z = torch.cat(fs); np.save(f'{fdir}/{split}_{variant}_views.npy', Z.numpy().astype(np.float16))   # all views kept for weighting
            np.save(f'{fdir}/{split}_{variant}.npy', Z[:, 0].numpy().astype(np.float16))
            json.dump({'skus': [r['source'] + '_' + r['sku'] for r in it]}, open(f'{fdir}/{split}_{variant}.json', 'w')); continue
        dl = torch.utils.data.DataLoader(DSTTA([r['path'] for r in it]) if args.tta else DS([r['path'] for r in it], eval_tf),
                                         batch_size=32 if args.tta else 128, num_workers=args.workers)
        fs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x in dl:
                if args.tta:
                    B = x.shape[0]; z = Fn.normalize(head(fwd(backbone, x.flatten(0, 1).cuda()).float()), dim=-1).view(B, 3, -1)
                    fs.append(Fn.normalize(z[:, 0] * 2 + z[:, 1] + z[:, 2], dim=-1).float().cpu())
                else: fs.append(Fn.normalize(head(fwd(backbone, x.cuda()).float()), dim=-1).float().cpu())
        np.save(f'{fdir}/{split}_{variant}.npy', torch.cat(fs).numpy().astype(np.float16))
        json.dump({'skus': [r['source'] + '_' + r['sku'] for r in it]}, open(f'{fdir}/{split}_{variant}.json', 'w'))

best, t0 = -1, time.time()
for ep in range(0 if args.eval_only else args.epochs):
    EPOCH[0] = ep; backbone.train() if args.blocks > 0 else backbone.eval(); head.train()
    dl = torch.utils.data.DataLoader(TrainDS(steps_per_epoch * args.P), batch_size=args.P, num_workers=args.workers, shuffle=False, persistent_workers=False, prefetch_factor=4)
    la = ls = n = 0; te = time.time()
    for x, y, tt in dl:
        x = x.flatten(0, 1).cuda(non_blocking=True); y = y.flatten().cuda(); tt = tt.flatten().cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            if args.blocks > 0: f = fwd(backbone, x)
            else:
                with torch.no_grad(): f = fwd(backbone, x)
            z = Fn.normalize(head(f.float()), dim=-1)
        z32 = z.float(); l_arc = arc(z32, y)
        use_m = args.xbm > 0 and gstep[0] >= args.xbm_start
        Zm, Ym, Tm = (MQ['Z'], MQ['Y'], MQ['T']) if use_m else (MQ['Z'][:0], MQ['Y'][:0], MQ['T'][:0])
        l_sc = supcon_mem(z32, y, tt, Zm, Ym, Tm) if args.xbm > 0 else supcon(z32, y)
        loss = l_arc + args.supcon * l_sc
        if args.type_w > 0: loss = loss + args.type_w * supcon_mem(z32, y, tt, Zm, Ym, Tm, type_only=True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(bb_params + list(head.parameters()), 1.0); scaler.step(opt); scaler.update(); sched.step(); gstep[0] += 1
        if args.xbm > 0:
            MQ['Z'] = torch.cat([z32.detach(), MQ['Z']])[:args.xbm]; MQ['Y'] = torch.cat([y, MQ['Y']])[:args.xbm]; MQ['T'] = torch.cat([tt, MQ['T']])[:args.xbm]
        if ema_shadow is not None:
            d = min(args.ema, (1 + gstep[0]) / (10 + gstep[0]))
            with torch.no_grad(): torch._foreach_lerp_(ema_shadow, [p.detach() for p in ema_params], 1 - d)
        la += l_arc.item(); ls += l_sc.item(); n += 1
        if n % 100 == 0: P(f'ep {ep} step {n}/{steps_per_epoch} arc {la/n:.3f} supcon {ls/n:.3f} {n*args.bs/(time.time()-te):.0f} img/s')
    swap_ema(); embed_split(args.val_split, f'{OUT}/feats_val'); r = EV.evaluate(f'{OUT}/feats_val', args.val_split)
    score = r['no_logo']['5shot_top1_macro']
    P(f'EPOCH {ep} done {(time.time()-te)/60:.1f} min | val no_logo {json.dumps(r["no_logo"])} | val with_logo 5shot_macro {r["with_logo"]["5shot_top1_macro"]}')
    if score > best:
        best = score; torch.save({'head': head.state_dict(), 'bb': {k: v for k, v in backbone.state_dict().items()} if args.blocks > 0 else None, 'args': vars(args), 'ep': ep}, f'{OUT}/best.pt')
        P(f'  new best {best}')
    swap_ema()
# final: reload best, eval on test
if args.skip_final: P('SKIP_FINAL best', best); sys.exit(0)
if args.wise: orig_sd = {k: v.detach().clone() for k, v in backbone.state_dict().items()}   # pretrained weights (eval_only: untouched)
ck = torch.load(f'{OUT}/best.pt', map_location='cuda'); head.load_state_dict(ck['head'])
if ck['bb'] is not None: backbone.load_state_dict(ck['bb'])
if args.wise:   # WiSE-FT: interpolate fine-tuned and pretrained backbone weights (head stays fine-tuned)
    backbone.load_state_dict({k: (args.wise * v.float() + (1 - args.wise) * orig_sd[k].float()).to(v.dtype) if v.is_floating_point() else v for k, v in backbone.state_dict().items()})
    P('WiSE-FT alpha', args.wise)
FD = f'{OUT}/feats' + args.tag; os.makedirs(FD, exist_ok=True)
if args.embed_train: embed_split('train', FD, ('with_logo',)); P('embedded train'); sys.exit(0)
embed_split('val', FD); embed_split('test', FD)
res = {s: EV.evaluate(FD, s) for s in ('val', 'test')}
res['best_epoch'] = ck['ep']; res['train_minutes'] = round((time.time() - t0) / 60, 1); res['gpu_mem_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(res, open(f'{OUT}/final{args.tag}.json', 'w'), indent=1)
P('FINAL', json.dumps(res))
