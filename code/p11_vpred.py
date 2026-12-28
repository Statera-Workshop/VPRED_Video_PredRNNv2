"""
Phase 11 W1 - video prediction (VPRED), S-train from scratch on Moving-FL36 (two FL36 object crops moving with constant velocity
and bouncing, 64x64 grey; train glyphs from trainval, test glyphs from test). Observe 5 frames, predict 5 open loop.
Every model is a LIGHT re-implementation of the core idea of its paper (small width, 64x64, no tuning) - not the official code and
not a reproduction of paper numbers. value = 1 - MSE(model) / MSE(copy last observed frame), 512 fixed test sequences.
Pass: last-10% loss <= 0.8 x first-10% loss and value > 0. Adam 1e-3 (max-norm 1), batch 32, time-boxed.
"""
import argparse
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

S, G, OBS, PRE = 64, 16, 5, 5
T = OBS + PRE


def batch(bank, B, g):
    dev = bank.device; k = torch.randint(0, len(bank), (B, 2), device=dev, generator=g)
    p = torch.rand(B, 2, 2, device=dev, generator=g) * (S - G); v = torch.rand(B, 2, 2, device=dev, generator=g) * 8 - 4
    t = torch.arange(T, device=dev).view(1, T, 1, 1); M = S - G
    q = (p[:, None] + v[:, None] * t) % (2 * M); q = torch.where(q > M, 2 * M - q, q).round().long().clamp(0, M)   # reflect at walls
    x = torch.zeros(B, T, 2, S, S, device=dev); r = torch.arange(G, device=dev)
    b = torch.arange(B, device=dev).view(B, 1, 1, 1, 1); tt = torch.arange(T, device=dev).view(1, T, 1, 1, 1); o = torch.arange(2, device=dev).view(1, 1, 2, 1, 1)
    x[b, tt, o, (q[..., 1][..., None] + r)[..., None], (q[..., 0][..., None] + r)[..., None, :]] = bank[k][:, None].expand(B, T, 2, G, G)
    return x.amax(2, keepdim=True)


def cv(i, o, k=3, s=1):
    return nn.Conv2d(i, o, k, s, k // 2)


def gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


def patch(x):
    return F.pixel_unshuffle(x, 4)


def unpatch(x):
    return F.pixel_shuffle(x, 4)


class CLSTM(nn.Module):
    def __init__(s, i, h, k=3):
        super().__init__(); s.c = cv(i + h, 4 * h, k); s.h = h

    def forward(s, x, st):
        if st is None:
            z = x.new_zeros(x.shape[0], s.h, *x.shape[2:]); st = (z, z)
        h, c = st; i, f, o, g = s.c(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f + 1) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c); return h, (h, c)


class Enc(nn.Module):       # 64 -> 16 -> vector
    def __init__(s, d):
        super().__init__(); s.a = nn.Sequential(cv(1, 32, 4, 2), nn.LeakyReLU(.2)); s.a[0].padding = (1, 1)
        s.b = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), gn(64), nn.LeakyReLU(.2)); s.c = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), gn(128), nn.LeakyReLU(.2), nn.Flatten(), nn.Linear(128 * 64, d))

    def forward(s, x):
        a = s.a(x); b = s.b(a); return s.c(b), (a, b)


class Dec(nn.Module):
    def __init__(s, d, skip=True):
        super().__init__(); k = 2 if skip else 1; s.sk = skip; s.f = nn.Linear(d, 128 * 64); s.a = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), gn(64), nn.LeakyReLU(.2))
        s.b = nn.Sequential(nn.ConvTranspose2d(64 * k, 32, 4, 2, 1), gn(32), nn.LeakyReLU(.2)); s.c = nn.ConvTranspose2d(32 * k, 1, 4, 2, 1)

    def forward(s, z, sk=None):
        x = s.a(s.f(z).view(-1, 128, 8, 8)); x = s.b(torch.cat([x, sk[1]], 1) if s.sk else x); return torch.sigmoid(s.c(torch.cat([x, sk[0]], 1) if s.sk else x))


class Rec(nn.Module):
    """recurrent frame predictors: step(x_t, state) -> next frame; teacher forcing with decaying probability while training"""
    aux = 0.
    lin = False                                 # True: linear output layer (v2 of MAU / MCnet; the sigmoid output collapsed to black frames)

    def forward(s, x, tf=0.):
        st, out, inp = None, [], x[:, 0]; s.aux = 0.
        for t in range(T - 1):
            y, st = s.step(inp, st); out.append(y)
            if t + 1 < OBS:
                inp = x[:, t + 1]
            elif tf > 0:
                inp = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < tf, x[:, t + 1], y)
            else:
                inp = y
        return torch.stack(out, 1)

    def loss(s, x, tf):
        return F.mse_loss(s(x, tf), x[:, 1:]) * 100 + s.aux

    def predict(s, x):
        return s(x)[:, -PRE:]


class PredNet(Rec):
    def __init__(s, ch=(1, 32, 64, 96)):
        super().__init__(); s.ch = ch; L = len(ch); s.L = L
        s.r = nn.ModuleList(CLSTM(2 * ch[l] + (ch[l + 1] if l < L - 1 else 0), ch[l]) if l else CLSTM(2 + ch[1], 16) for l in range(L))
        s.ahat = nn.ModuleList(cv(ch[l] if l else 16, ch[l]) for l in range(L)); s.a = nn.ModuleList(cv(2 * ch[l], ch[l + 1]) for l in range(L - 1))

    def step(s, x, st):                         # error units E, representation LSTM top-down, then the next prediction
        B = len(x)
        if st is None:
            st = ([None] * s.L, [x.new_zeros(B, c, S >> l, S >> l) for l, c in enumerate(s.ch)])
        R, Ah = st; A, E = x, []
        for l in range(s.L):
            E.append(torch.cat([F.relu(Ah[l] - A), F.relu(A - Ah[l])], 1))
            if l:
                s.aux = s.aux + .1 * E[l].mean() / T
            if l < s.L - 1:
                A = F.relu(F.max_pool2d(s.a[l](E[l]), 2))
        nR, nA, up = [None] * s.L, [None] * s.L, None
        for l in reversed(range(s.L)):
            h, nR[l] = s.r[l](E[l] if up is None else torch.cat([E[l], F.interpolate(up, scale_factor=2)], 1), R[l]); up = h
            nA[l] = torch.sigmoid(s.ahat[l](h)) if l == 0 else F.relu(s.ahat[l](h))
        return nA[0], (nR, nA)


class STCell(nn.Module):                        # PredRNN spatiotemporal LSTM (returns the cell increments for the v2 loss)
    def __init__(s, i, h):
        super().__init__(); s.x = cv(i, 7 * h, 5); s.h_ = cv(h, 4 * h, 5); s.m_ = cv(h, 3 * h, 5); s.o = cv(2 * h, h, 5); s.l = nn.Conv2d(2 * h, h, 1); s.h = h

    def forward(s, x, h, c, m):
        gx, ix, fx, gxx, ixx, fxx, ox = s.x(x).chunk(7, 1); gh, ih, fh, oh = s.h_(h).chunk(4, 1); gm, im, fm = s.m_(m).chunk(3, 1)
        dc = torch.sigmoid(ix + ih) * torch.tanh(gx + gh); c = torch.sigmoid(fx + fh + 1) * c + dc
        dm = torch.sigmoid(ixx + im) * torch.tanh(gxx + gm); m = torch.sigmoid(fxx + fm + 1) * m + dm
        mem = torch.cat([c, m], 1); return torch.sigmoid(ox + oh + s.o(mem)) * torch.tanh(s.l(mem)), c, m, dc, dm


class PredRNNv2(Rec):
    def __init__(s, h=64, L=3):
        super().__init__(); s.h, s.L = h, L; s.c = nn.ModuleList(STCell(16 if l == 0 else h, h) for l in range(L)); s.o = nn.Conv2d(h, 16, 1); s.ad = nn.Conv2d(h, h, 1, bias=False)

    def step(s, x, st):
        x = patch(x)
        if st is None:
            z = x.new_zeros(len(x), s.h, 16, 16); st = ([z] * s.L, [z] * s.L, z)
        H, C, m = list(st[0]), list(st[1]), st[2]
        for l in range(s.L):
            H[l], C[l], m, dc, dm = s.c[l](x, H[l], C[l], m); x = H[l]
            s.aux = s.aux + .1 * F.cosine_similarity(s.ad(dc).flatten(2), s.ad(dm).flatten(2), dim=2).abs().mean() / (T * s.L)   # memory decoupling
        return torch.sigmoid(unpatch(s.o(x))), (H, C, m)


class Causal(nn.Module):                        # PredRNN++ causal LSTM: cascaded temporal then spatial memory
    def __init__(s, i, h):
        super().__init__(); s.a = cv(i + 2 * h, 3 * h, 5); s.b = cv(i + 2 * h, 3 * h, 5); s.mm = cv(h, h, 5); s.o = cv(i + 3 * h, h, 5); s.l = nn.Conv2d(2 * h, h, 1)

    def forward(s, x, h, c, m):
        g, i, f = s.a(torch.cat([x, h, c], 1)).chunk(3, 1); c = torch.sigmoid(f + 1) * c + torch.sigmoid(i) * torch.tanh(g)
        g, i, f = s.b(torch.cat([x, c, m], 1)).chunk(3, 1); m = torch.sigmoid(f + 1) * torch.tanh(s.mm(m)) + torch.sigmoid(i) * torch.tanh(g)
        return torch.tanh(s.o(torch.cat([x, h, c, m], 1))) * torch.tanh(s.l(torch.cat([c, m], 1))), c, m


class PredRNNpp(Rec):
    def __init__(s, h=64, L=3):
        super().__init__(); s.h, s.L = h, L; s.c = nn.ModuleList(Causal(16 if l == 0 else h, h) for l in range(L)); s.g = cv(2 * h, 2 * h, 5); s.o = nn.Conv2d(h, 16, 1)

    def step(s, x, st):
        x = patch(x)
        if st is None:
            z = x.new_zeros(len(x), s.h, 16, 16); st = ([z] * s.L, [z] * s.L, z, z)
        H, C, m, z = list(st[0]), list(st[1]), st[2], st[3]
        for l in range(s.L):
            H[l], C[l], m = s.c[l](x, H[l], C[l], m); x = H[l]
            if l == 0:                          # gradient highway unit
                p, u = s.g(torch.cat([x, z], 1)).chunk(2, 1); u = torch.sigmoid(u); z = u * torch.tanh(p) + (1 - u) * z; x = z
        return torch.sigmoid(unpatch(s.o(x))), (H, C, m, z)


class E3D(Rec):                                 # eidetic 3D LSTM: 3D-conv gates on a 2-frame window + attention recall over past cells
    def __init__(s, h=48):
        super().__init__(); s.h = h; s.inp = nn.Conv3d(16, h, (2, 3, 3), padding=(0, 1, 1)); s.c = nn.ModuleList(nn.Conv3d(2 * h, 7 * h, (2, 3, 3), padding=(1, 1, 1)) for _ in range(2)); s.o = nn.Conv2d(h, 16, 1); s.ln = nn.GroupNorm(1, h); s.l = nn.Conv2d(2 * h, h, 1)

    def step(s, x, st):
        x = patch(x)
        if st is None:
            z = x.new_zeros(len(x), s.h, 16, 16); st = (x, [z, z], [[z], [z]], z)
        px, H, C, m = st[0], list(st[1]), [list(c) for c in st[2]], st[3]; y = s.inp(torch.stack([px, x], 2))[:, :, 0]
        for l in range(2):
            r, i, g, i2, g2, f2, o = s.c[l](torch.cat([y, H[l]], 1)[:, :, None]).mean(2).chunk(7, 1)
            K = torch.stack(C[l][-4:], 1); a = torch.einsum("bchw,btchw->bthw", r, K) / math.sqrt(s.h); rec = (a.softmax(1)[:, :, None] * K).sum(1)
            c = torch.sigmoid(i) * torch.tanh(g) + s.ln(C[l][-1] + rec); m = torch.sigmoid(i2) * torch.tanh(g2) + torch.sigmoid(f2 + 1) * m
            C[l].append(c); H[l] = torch.sigmoid(o) * torch.tanh(s.l(torch.cat([c, m], 1))); y = H[l]
        return torch.sigmoid(unpatch(s.o(y))), (x, H, C, m)


class MIM(Rec):                                 # memory in memory: non-stationary (MIM-N) and stationary (MIM-S) modules replace the forget gate
    def __init__(s, h=56, L=3):
        super().__init__(); s.h, s.L = h, L; s.c = nn.ModuleList(STCell(16 if l == 0 else h, h) for l in range(L)); s.n = nn.ModuleList(CLSTM(h, h) for _ in range(L - 1)); s.s = nn.ModuleList(CLSTM(2 * h, h) for _ in range(L - 1)); s.o = nn.Conv2d(h, 16, 1)

    def step(s, x, st):
        x = patch(x)
        if st is None:
            z = x.new_zeros(len(x), s.h, 16, 16); st = ([z] * s.L, [z] * s.L, z, [None] * (s.L - 1), [None] * (s.L - 1))
        H, C, m, N, Q = list(st[0]), list(st[1]), st[2], list(st[3]), list(st[4]); prev = H[0]
        for l in range(s.L):
            old = H[l]; c = C[l]
            if l:
                d, N[l - 1] = s.n[l - 1](x - prev, N[l - 1]); c, Q[l - 1] = s.s[l - 1](torch.cat([d, C[l]], 1), Q[l - 1])
            H[l], C[l], m, _, _ = s.c[l](x, H[l], c, m); x, prev = H[l], old
        return torch.sigmoid(unpatch(s.o(x))), (H, C, m, N, Q)


class MAU(Rec):                                 # motion-aware unit: attention over the last tau spatial states selects temporal states
    def __init__(s, h=64, L=4, tau=5):
        super().__init__(); s.h, s.L, s.tau = h, L, tau; s.i = nn.Sequential(nn.Conv2d(16, h, 3, 1, 1), nn.LeakyReLU(.2)); s.w = nn.ModuleList(cv(h, h, 5) for _ in range(L)); s.t = nn.ModuleList(cv(h, 3 * h, 5) for _ in range(L)); s.s = nn.ModuleList(cv(h, 3 * h, 5) for _ in range(L)); s.o = nn.Conv2d(2 * h, 16, 1)

    def step(s, x, st):
        e = z = s.i(patch(x))
        if st is None:
            o = torch.zeros_like(z); st = ([[o] for _ in range(s.L)], [[o] for _ in range(s.L)])
        Ss, Ts = [list(a) for a in st[0]], [list(a) for a in st[1]]
        for l in range(s.L):
            KS, KT = torch.stack(Ss[l][-s.tau:], 1), torch.stack(Ts[l][-s.tau:], 1); a = ((s.w[l](z)[:, None] * KS).sum((2, 3, 4)) / math.sqrt(s.h * 256)).softmax(1)
            att = (a[:, :, None, None, None] * KT).sum(1); tl = Ts[l][-1]; u = torch.sigmoid(tl); mo = u * tl + (1 - u) * att
            tg, tt, ts = s.t[l](mo).chunk(3, 1); sg, st_, ss = s.s[l](z).chunk(3, 1); tg, sg = torch.sigmoid(tg), torch.sigmoid(sg); Ss[l].append(z); z2 = sg * ss + (1 - sg) * ts
            Ts[l].append(tg * tt + (1 - tg) * st_); z = z2 + z
        y = unpatch(s.o(torch.cat([z, e], 1))); return (y if s.lin else torch.sigmoid(y)), (Ss, Ts)


class TAU(nn.Module):                           # one-shot encoder - temporal attention units - decoder + differential divergence regularisation
    def __init__(s, c=16, d=160, n=6):
        super().__init__(); s.c = c; s.e1 = nn.Sequential(cv(1, c), gn(c), nn.SiLU()); s.e2 = nn.Sequential(nn.Conv2d(c, c, 4, 2, 1), gn(c), nn.SiLU(), nn.Conv2d(c, c, 4, 2, 1), gn(c), nn.SiLU()); s.i = nn.Conv2d(OBS * c, d, 1)
        s.b = nn.ModuleList(nn.ModuleDict(dict(n=gn(d), dw=nn.Conv2d(d, d, 5, padding=2, groups=d), dd=nn.Conv2d(d, d, 7, padding=9, dilation=3, groups=d), p=nn.Conv2d(d, d, 1), se=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d, d // 8, 1), nn.SiLU(), nn.Conv2d(d // 8, d, 1), nn.Sigmoid()), f=nn.Sequential(gn(d), nn.Conv2d(d, 2 * d, 1), nn.GELU(), nn.Conv2d(2 * d, d, 1)))) for _ in range(n))
        s.o = nn.Conv2d(d, PRE * c, 1); s.d = nn.Sequential(nn.ConvTranspose2d(c, c, 4, 2, 1), gn(c), nn.SiLU(), nn.ConvTranspose2d(c, c, 4, 2, 1), gn(c), nn.SiLU()); s.l = cv(2 * c, 1)

    def predict(s, x):
        B = len(x); a = s.e1(x[:, :OBS].flatten(0, 1)); z = s.i(s.e2(a).view(B, -1, 16, 16))
        for b in s.b:
            y = b["n"](z); z = z + b["p"](b["dd"](b["dw"](y))) * b["se"](y) * y; z = z + b["f"](z)
        y = s.d(s.o(z).view(B * PRE, s.c, 16, 16)); sk = a.view(B, OBS, s.c, S, S)[:, -1:].expand(-1, PRE, -1, -1, -1).flatten(0, 1); return torch.sigmoid(s.l(torch.cat([y, sk], 1))).view(B, PRE, 1, S, S)

    def loss(s, x, tf):
        y, g = s.predict(x), x[:, OBS:]; dy, dg = (y[:, 1:] - y[:, :-1]).flatten(2) / .1, (g[:, 1:] - g[:, :-1]).flatten(2) / .1
        return F.mse_loss(y, g) * 100 + .1 * F.kl_div(dy.log_softmax(-1), dg.log_softmax(-1), log_target=True, reduction="batchmean") / (PRE - 1)


def bwarp(x, fl):
    B, _, H, W = x.shape; yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    return F.grid_sample(x, torch.stack([(xx + fl[:, 0]) * 2 / (W - 1) - 1, (yy + fl[:, 1]) * 2 / (H - 1) - 1], -1), align_corners=True, padding_mode="border")


class DMVFN(Rec):                               # dynamic multi-scale voxel flow: MVFBs at scales 4,2,1 refine flows and fusion map; routing gates
    def __init__(s, scales=(4, 4, 2, 2, 1, 1), c=48):
        super().__init__(); s.sc = scales; s.b = nn.ModuleList(nn.Sequential(nn.Conv2d(9, c, 3, 2, 1), nn.PReLU(c), cv(c, c), nn.PReLU(c), cv(c, c), nn.PReLU(c), nn.ConvTranspose2d(c, 5, 4, 2, 1)) for _ in scales); s.r = nn.Sequential(nn.Conv2d(2, 16, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, len(scales)))
        nn.init.constant_(s.r[-1].bias, 2.)

    def step(s, x, st):
        p = x if st is None else st; fl = x.new_zeros(len(x), 4, S, S); mk = x.new_zeros(len(x), 1, S, S); pr = torch.sigmoid(s.r(torch.cat([p, x], 1))); hard = (pr > .5).float(); g = hard + pr - pr.detach()   # straight-through routing
        for i, (b, k) in enumerate(zip(s.b, s.sc)):
            a = torch.cat([p, x, bwarp(p, fl[:, :2]), bwarp(x, fl[:, 2:]), fl, mk], 1); d = b(F.interpolate(a, scale_factor=1 / k, mode="bilinear") if k > 1 else a); d = F.interpolate(d, scale_factor=k, mode="bilinear") if k > 1 else d
            w = g[:, i, None, None, None]; fl = fl + w * d[:, :4] * k; mk = mk + w * d[:, 4:]
        m = torch.sigmoid(mk); s.aux = s.aux + 1e-3 * pr.mean() / T; return m * bwarp(p, fl[:, :2]) + (1 - m) * bwarp(x, fl[:, 2:]), x


def kl(m1, l1, m2=None, l2=None):
    if m2 is None:
        m2, l2 = torch.zeros_like(m1), torch.zeros_like(l1)
    return .5 * (l2 - l1 + (l1.exp() + (m1 - m2) ** 2) / l2.exp() - 1).flatten(1).sum(1).mean()


def samp(m, l):
    return m + torch.randn_like(m) * (.5 * l).exp()


class SVG(nn.Module):                           # SVG-LP: learned prior, frame-predictor LSTM, skip connections from the last observed frame
    learned = True

    def __init__(s, d=128, z=16, h=256):
        super().__init__(); s.zd = z; s.e, s.d = Enc(d), Dec(d); s.f1 = nn.LSTMCell(d + z, h); s.f2 = nn.LSTMCell(h, h); s.o = nn.Sequential(nn.Linear(h, d), nn.Tanh()); s.q = nn.LSTMCell(d, h); s.qo = nn.Linear(h, 2 * z); s.p = nn.LSTMCell(d, h); s.po = nn.Linear(h, 2 * z)

    def run(s, x, train):
        h1 = h2 = hq = hp = None; out, K, inp = [], 0., x[:, 0]
        for t in range(1, T):
            e, sk = s.e(inp)
            if t <= OBS:
                skip = sk
            hp = s.p(e, hp); mp, lp = s.po(hp[0]).chunk(2, 1); lp = lp.clamp(-6, 4); z = mp
            if train or t < OBS:
                hq = s.q(s.e(x[:, t])[0], hq); mq, lq = s.qo(hq[0]).chunk(2, 1); lq = lq.clamp(-6, 4); z = samp(mq, lq) if train else mq; K = K + kl(mq, lq, mp, lp)
            h1 = s.f1(torch.cat([e, z], 1), h1); h2 = s.f2(h1[0], h2); y = s.d(s.o(h2[0]), skip); out.append(y); inp = x[:, t] if t < OBS else y
        return torch.stack(out, 1), K / (T - 1)

    def loss(s, x, tf):
        y, K = s.run(x, True); return F.mse_loss(y, x[:, 1:]) * 100 + 1e-3 * K

    def predict(s, x):
        return s.run(x, False)[0][:, -PRE:]


class SV2P(nn.Module):                          # one latent per sequence (inferred from all frames, prior N(0,I)), CDNA-style kernels moving the last frame
    def __init__(s, z=8, h=64, n=8):
        super().__init__(); s.zd, s.n = z, n; s.inf = nn.Sequential(nn.Conv2d(T, 32, 4, 2, 1), nn.LeakyReLU(.2), nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(.2), nn.Conv2d(64, 64, 4, 2, 1), nn.LeakyReLU(.2), nn.Flatten(), nn.Linear(64 * 64, 2 * z))
        s.i = nn.Conv2d(16 + z, h, 3, 1, 1); s.l1, s.l2 = CLSTM(h, h, 5), CLSTM(h, h, 5); s.k = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(h * 16, n * 121)); s.m = nn.Conv2d(h, (n + 2) * 16, 1)

    def run(s, x, z):
        a = b = None; out, inp = [], x[:, 0]
        for t in range(1, T):
            u = s.i(torch.cat([patch(inp), z[:, :, None, None].expand(-1, -1, 16, 16)], 1)); u, a = s.l1(u, a); u, b = s.l2(u, b); B = len(x)
            ker = s.k(u).view(B * s.n, 1, 11, 11).flatten(1).softmax(1).view(B, s.n, 11, 11).flatten(0, 1)[:, None]; mv = F.conv2d(inp.expand(-1, s.n, -1, -1).reshape(1, B * s.n, S, S), ker, padding=5, groups=B * s.n).view(B, s.n, S, S)
            m = unpatch(s.m(u)); w = m[:, :s.n + 1].softmax(1); y = (torch.cat([mv, torch.sigmoid(m[:, s.n + 1:])], 1) * w).sum(1, keepdim=True); out.append(y); inp = x[:, t] if t < OBS else y
        return torch.stack(out, 1)

    def loss(s, x, tf):
        m, l = s.inf(x[:, :, 0]).chunk(2, 1); l = l.clamp(-8, 4); return F.mse_loss(s.run(x, samp(m, l)), x[:, 1:]) * 100 + 1e-3 * kl(m, l)

    def predict(s, x):
        return s.run(x, x.new_zeros(len(x), s.zd))[:, -PRE:]


class SRVP(nn.Module):                          # latent residual dynamics y_{t+1} = y_t + f(y_t, z_{t+1}) with a content variable w from the observed frames
    def __init__(s, d=128, y=32, z=8, h=256):
        super().__init__(); s.e, s.d = Enc(d), Dec(y + d); s.w = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d)); s.y0 = nn.Sequential(nn.Linear(OBS * d, h), nn.ReLU(), nn.Linear(h, 2 * y)); s.q = nn.LSTM(d, h, batch_first=True); s.qo = nn.Linear(h, 2 * z)
        s.p = nn.Sequential(nn.Linear(y, h), nn.ReLU(), nn.Linear(h, 2 * z)); s.f = nn.Sequential(nn.Linear(y + z, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, y))

    def run(s, x, train):
        n = T if train else OBS; e, sk = s.e(x[:, :n].flatten(0, 1)); B = len(x); e = e.view(B, n, -1); sk = [a.view(B, n, *a.shape[1:])[:, OBS - 1] for a in sk]; w = s.w(e[:, :OBS]).amax(1)
        m, l = s.y0(e[:, :OBS].flatten(1)).chunk(2, 1); l = l.clamp(-8, 4); y = samp(m, l) if train else m; K = kl(m, l); hq = s.q(e)[0]; out = [s.d(torch.cat([y, w], 1), sk)]
        for t in range(1, T):
            mp, lp = s.p(y).chunk(2, 1); lp = lp.clamp(-8, 4); z = mp
            if t < n:
                mq, lq = s.qo(hq[:, t]).chunk(2, 1); lq = lq.clamp(-8, 4); z = samp(mq, lq) if train else mq; K = K + kl(mq, lq, mp, lp)
            y = y + s.f(torch.cat([y, z], 1)); out.append(s.d(torch.cat([y, w], 1), sk))
        return torch.stack(out, 1), K / T

    def loss(s, x, tf):
        y, K = s.run(x, True); return F.mse_loss(y, x) * 100 + 1e-3 * K

    def predict(s, x):
        return s.run(x, False)[0][:, -PRE:]


class MCnet(Rec):                               # motion encoder on frame differences (ConvLSTM) + content encoder on the last frame, residual skips
    def __init__(s, c=32):
        super().__init__(); f = lambda: nn.ModuleList([nn.Sequential(cv(1, c), nn.ReLU()), nn.Sequential(nn.MaxPool2d(2), cv(c, 2 * c), nn.ReLU()), nn.Sequential(nn.MaxPool2d(2), cv(2 * c, 4 * c), nn.ReLU())])
        s.m, s.c = f(), f(); s.l = CLSTM(4 * c, 4 * c, 5); s.j = nn.Sequential(cv(8 * c, 4 * c), nn.ReLU(), cv(4 * c, 4 * c), nn.ReLU()); s.r = nn.ModuleList(cv(2 * k * c, k * c) for k in (1, 2)); s.u1 = nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1); s.u2 = nn.ConvTranspose2d(2 * c, c, 4, 2, 1); s.o = cv(c, 1)

    def step(s, x, st):
        p, h = (x, None) if st is None else st; a, b, M, C = x - p, x, [], []
        for i in range(3):
            a, b = s.m[i](a), s.c[i](b); M.append(a); C.append(b)
        a, h = s.l(a, h); y = s.j(torch.cat([a, b], 1)); y = F.relu(s.u1(y) + s.r[1](torch.cat([M[1], C[1]], 1))); y = F.relu(s.u2(y) + s.r[0](torch.cat([M[0], C[0]], 1))); y = s.o(y); return (y if s.lin else torch.sigmoid(y)), (x, h)

    def loss(s, x, tf):
        y, g = s(x, tf), x[:, 1:]; gd = sum(((y.diff(dim=d).abs() - g.diff(dim=d).abs()).abs()).mean() for d in (3, 4)); return F.mse_loss(y, g) * 100 + gd


class DYAN(nn.Module):                          # per-pixel sparse code over damped-sinusoid atoms (learned poles), FISTA encoder, extrapolation by the atoms
    def __init__(s, n=40, it=30, lam=.01):
        super().__init__(); s.r = nn.Parameter(torch.rand(n) * .2 + .85); s.th = nn.Parameter(torch.linspace(.05, 3.0, n)); s.it, s.lam = it, lam

    def D(s, t):
        t = torch.arange(t, device=s.r.device).float()[:, None]; r = s.r.clamp(.5, 1.15) ** t; return torch.cat([torch.ones_like(t), r * torch.cos(s.th * t), r * torch.sin(s.th * t)], 1)

    def run(s, x):
        B = len(x); D = s.D(T); nrm = D[:OBS].norm(dim=0, keepdim=True) + 1e-6; D = D / nrm; Do = D[:OBS]; Y = x[:, :OBS, 0].flatten(2).transpose(0, 1).flatten(1); A = Do.T @ Do; L = torch.linalg.matrix_norm(A.detach(), 2) + 1e-3; b = Do.T @ Y; c = z = torch.zeros_like(b); t = 1.
        for _ in range(s.it):
            v = z - (A @ z - b) / L; n = v.sign() * F.relu(v.abs() - s.lam / L); t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2; z = n + (t - 1) / t2 * (n - c); c, t = n, t2
        return (D @ c).view(T, B, S, S).transpose(0, 1)[:, :, None].clamp(-.5, 1.5)

    def loss(s, x, tf):
        return F.mse_loss(s.run(x), x) * 100

    def predict(s, x):
        return s.run(x)[:, OBS:].clamp(0, 1)


M = {"prednet": PredNet, "predrnnpp": PredRNNpp, "predrnnv2": PredRNNv2, "e3dlstm": E3D, "mim": MIM, "mau": MAU, "tau": TAU, "dmvfn": DMVFN, "sv2p": SV2P, "svg": SVG, "srvp": SRVP, "mcnet": MCnet, "dyan": DYAN}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(M)); ap.add_argument("--name", required=True); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--glyphs", type=int, default=3000); ap.add_argument("--linear-out", type=int, default=0); ap.add_argument("--ntest", type=int, default=8); a = ap.parse_args()

    def body(job):
        import wm_moving as W
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); tr = torch.from_numpy(W.glyph_bank("trainval", a.glyphs)).to(dev); te = torch.from_numpy(W.glyph_bank("test", max(100, a.glyphs // 3))).to(dev)
        g = torch.Generator(dev).manual_seed(P.SEED); gt = torch.Generator(dev).manual_seed(12345); test = [batch(te, 64, gt) for _ in range(a.ntest)]; m = M[a.model]().to(dev); m.lin = bool(a.linear_out); opt = torch.optim.Adam(m.parameters(), 1e-3)
        job.extra(params=sum(p.numel() for p in m.parameters()), data="Moving-FL36 64x64, observe 5 predict 5", light_reimplementation=True, seed=P.SEED, bs=a.bs, linear_out=a.linear_out, max_steps=a.steps); t0 = time.time(); st = 0
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            fr = max(st / a.steps, (time.time() - t0) / (a.minutes * 60)); loss = m.loss(batch(tr, a.bs, g), max(0., .5 - fr)); opt.zero_grad(set_to_none=True); loss.backward(); gnorm = nn.utils.clip_grad_norm_(m.parameters(), 1.)
            if not torch.isfinite(gnorm):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); job.log_step(st, 0, loss.item()); st += 1
            if st % 500 == 0:
                print(st, round(loss.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        m.eval(); se = sc = 0.; per = torch.zeros(PRE)
        with torch.no_grad():
            for x in test:
                y = m.predict(x).clamp(0, 1); q = x[:, OBS:]; se += F.mse_loss(y, q).item() / a.ntest; sc += F.mse_loss(x[:, OBS - 1:OBS].expand_as(q), q).item() / a.ntest; per += ((y - q) ** 2).mean((0, 2, 3, 4)).cpu() / a.ntest
        torch.save(m.state_dict(), job.dir / "model.pth"); job.extra(eval_mse_model=se, eval_mse_copy_last=sc, eval_mse_per_step=[round(float(v), 5) for v in per], train_min=round((time.time() - t0) / 60, 1)); job.finish(1 - se / sc)
    P.run_guarded(lambda: P.Job(a.name, "VPRED", "S-train", "skill_vs_copy_last", baseline=0., criteria={"loss_drop": .8, "metric_min": 1e-6}), body)
