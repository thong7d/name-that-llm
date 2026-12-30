"""One layer at a time for Kimi-K3, across two disjoint queues of passages.

Adapted from Siddhant Rajhans and collaborators, Apache-2.0,
siddhantrajhans/name-that-llm-pipeline-code v1, kimi_reader.py.
The multi-device math and tokenizer are unchanged. This version removes
the single-device entry point and timing test. It also checks tensor
boundaries, limits prefetch and closes the store explicitly.
"""

# Layer-streamed PyTorch reader for Kimi-K3 from andy2709/kimi-k3-int3-t4 (bf16 dense weights, INT3 experts), for
# Kaggle's T4s. Passages run behind a fixed chat prefix through all 93 layers while each layer's weights stream from the
# safetensors files; the output is per-token log-probs (plus entropy, log-prob moments, rank-1 flags) and pooled hidden
# states. The math follows modeling_kimi_linear.py of the K3 release, with KDA as in fla and sglang: safe gate
# g = lb * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias)), q and k l2-normalised (eps 1e-6 inside the sqrt), q scaled by
# head_dim^-0.5, beta = sigmoid(b), S <- diag(exp(g)) S; u = beta * (v - k S); S <- S + k^T u; o = q S.
# INT3 layout as read off the data (correlation 0.93 against the GGUF experts): codes of a 16x64 block sit in 32 word
# triples, nibble j of a triple's 3 words is a 12-bit lane of 4 codes, k = 8*j0 + 2*t4 + j2 and n = 16*s + 8*j1 + tn
# (t = 4*tn + t4, j = 4*j2 + 2*j1 + j0); scales and 4-bit zero points use Marlin's 64-column scale permutation;
# w = (q - z) * s, w13 = [gate | up] along n.
import os, json, struct, math, time, threading, queue
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F

DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I32": torch.int32}
PFX = "language_model.model."
_SP = []
for _i in range(8):
    _SP.extend([_i + 8 * _j for _j in range(8)])
INV_SPERM = np.argsort(np.array(_SP))


class Cfg:
    def __init__(self, t):
        self.H = t["hidden_size"]
        self.L = t["num_hidden_layers"]
        self.V = t["vocab_size"]
        la = t["linear_attn_config"]
        self.NH = la["num_heads"]
        self.HD = la["head_dim"]
        self.conv = la["short_conv_kernel_size"]
        self.kda = set(la["kda_layers"])
        self.lb = la.get("gate_lower_bound")
        self.full_gate = la.get("use_full_rank_gate", False)
        self.MH = t["num_attention_heads"]
        self.qlr = t["q_lora_rank"]
        self.kvlr = t["kv_lora_rank"]
        self.nope = t["qk_nope_head_dim"]
        self.rope = t["qk_rope_head_dim"]
        self.vhd = t["v_head_dim"]
        self.E = t["num_experts"]
        self.topk = t["num_experts_per_token"]
        self.lat = t.get("routed_expert_hidden_size")
        self.mi = t["moe_intermediate_size"]
        self.nsh = t["num_shared_experts"]
        self.dense_i = t["intermediate_size"]
        self.first_dense = t["first_k_dense_replace"]
        self.eps = t["rms_norm_eps"]
        self.beta = t.get("activation_situ_beta") or 1.0
        self.lbeta = t.get("activation_situ_linear_beta")
        self.res_block = t.get("attn_res_block_size")
        self.rsf = t.get("routed_scaling_factor", 1.0)
        self.renorm = t.get("moe_renormalize", True)
        self.out_gate = t.get("mla_use_output_gate", False)
        self.lat_norm = t.get("latent_moe_use_norm", False)

    def is_kda(self, i):
        return i + 1 in self.kda

    def is_moe(self, i):
        return i >= self.first_dense


class Store:
    def __init__(self, roots, threads=16, piece_mb=32, many=False):
        self.loc = {}
        self.many = many
        for r in roots:
            for f in sorted(os.listdir(r)):
                if not f.endswith(".safetensors"):
                    continue
                p = os.path.join(r, f)
                with open(p, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    if not 2 <= n <= 100_000_000:
                        raise ValueError(f"Invalid header size in {f}")
                    h = json.loads(fh.read(n))
                    size = os.fstat(fh.fileno()).st_size
                for k, v in h.items():
                    if k == "__metadata__":
                        continue
                    a, b = v["data_offsets"]
                    if k in self.loc:
                        raise ValueError(f"Duplicate Kimi tensor {k}")
                    if v["dtype"] in DT:
                        need = (
                            math.prod(v["shape"])
                            * torch.empty((), dtype=DT[v["dtype"]]).element_size()
                        )
                        if need != b - a:
                            raise ValueError(f"Invalid byte count for {k}")
                    if a < 0 or b < a or 8 + n + b > size:
                        raise ValueError(f"Bad tensor bounds for {k}")
                    self.loc[k] = (p, v["dtype"], v["shape"], 8 + n + a, b - a)
        self.fds = {}
        self.pool = ThreadPoolExecutor(threads)
        self.piece = piece_mb << 20
        self.lock = threading.Lock()
        self.bytes = 0
        self.secs = 0.0

    def _fd(self, p):
        with self.lock:
            if p not in self.fds:
                self.fds[p] = os.open(p, os.O_RDONLY)
            return self.fds[p]

    def _pread(self, p, off, nb, buf):
        fd = self._fd(p)
        P = self.piece
        mv = memoryview(buf)

        def job(a):
            b = min(nb, a + P)
            got = a
            while got < b:
                if hasattr(os, "preadv"):
                    k = os.preadv(fd, [mv[got:b]], off + got)
                else:
                    data = os.pread(fd, b - got, off + got)
                    k = len(data)
                    mv[got : got + k] = data
                if k <= 0:
                    raise IOError("short read %s at %d" % (p, off + got))
                got += k

        list(self.pool.map(job, range(0, nb, P)))

    def get(self, name, rows=None):
        p, dt, shape, off, nb = self.loc[name]
        shape = list(shape)
        if rows is not None:
            per = nb // shape[0]
            off += rows[0] * per
            nb = (rows[1] - rows[0]) * per
            shape[0] = rows[1] - rows[0]
        t0 = time.time()
        buf = np.empty(nb, np.uint8)
        self._pread(p, off, nb, buf)
        self.secs += time.time() - t0
        self.bytes += nb
        return torch.from_numpy(buf).view(DT[dt]).reshape(shape)

    def get_many(self, items):
        t0 = time.time()
        jobs = []
        outs = {}
        for name, rows in items:
            p, dt, shape, off, nb = self.loc[name]
            shape = list(shape)
            if rows is not None:
                per = nb // shape[0]
                off += rows[0] * per
                nb = (rows[1] - rows[0]) * per
                shape[0] = rows[1] - rows[0]
            buf = np.empty(nb, np.uint8)
            outs[name] = (buf, dt, shape)
            fd = self._fd(p)
            mv = memoryview(buf)
            jobs += [(fd, mv, a, min(nb, a + self.piece), off, p) for a in range(0, nb, self.piece)]

        def job(j):
            fd, mv, a, b, off, p = j
            got = a
            while got < b:
                if hasattr(os, "preadv"):
                    k = os.preadv(fd, [mv[got:b]], off + got)
                else:
                    data = os.pread(fd, b - got, off + got)
                    k = len(data)
                    mv[got : got + k] = data
                if k <= 0:
                    raise IOError("short read %s at %d" % (p, off + got))
                got += k

        list(self.pool.map(job, jobs))
        self.secs += time.time() - t0
        self.bytes += sum((o[0].nbytes for o in outs.values()))
        return {
            nm: torch.from_numpy(b).view(DT[dt]).reshape(sh) for nm, (b, dt, sh) in outs.items()
        }

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            for fd in self.fds.values():
                os.close(fd)
            self.fds.clear()

    def names(self, prefix):
        return sorted((k for k in self.loc if k.startswith(prefix)))


class Prefetch:
    def __init__(self, store, plan, depth=2):
        self.q = queue.Queue(maxsize=depth)
        self.store = store
        self.plan = plan
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        self.wait = 0.0

    def _run(self):
        try:
            for key, items in self.plan:
                self.q.put(
                    (
                        key,
                        self.store.get_many(items)
                        if getattr(self.store, "many", False)
                        else {nm: self.store.get(nm, rows) for nm, rows in items},
                    )
                )
        except Exception as e:
            self.q.put(("ERROR", e))

    def get(self, key):
        t0 = time.time()
        k, d = self.q.get()
        self.wait += time.time() - t0
        if k == "ERROR":
            raise d
        assert k == key, (k, key)
        return d


def layer_plan(store, cfg, i, chunk):
    pre = f"{PFX}layers.{i}."
    dense = [(n, None) for n in store.names(pre) if ".experts.int3." not in n]
    plan = [(("dense", i), dense)]
    if cfg.is_moe(i):
        ex = pre + "block_sparse_moe.experts.int3."
        for e0 in range(0, cfg.E, chunk):
            e1 = min(cfg.E, e0 + chunk)
            plan.append(
                (
                    ("exp", i, e0),
                    [
                        (ex + s, (e0, e1))
                        for s in (
                            "w13_weight",
                            "w13_weight_scale",
                            "w13_zero_point",
                            "w2_weight",
                            "w2_weight_scale",
                            "w2_zero_point",
                        )
                    ],
                )
            )
    return plan


def unpack_int3(qw, K, N):
    E = qw.shape[0]
    R = K // 16
    NB = N // 64
    w = qw.reshape(E, R, NB, 8, 4, 3)
    sh = 4 * torch.arange(8, device=qw.device, dtype=torch.int32)

    def nib(x):
        return x.unsqueeze(-1) >> sh & 15

    L = nib(w[..., 0]) | nib(w[..., 1]) << 4 | nib(w[..., 2]) << 8
    A = L & 7
    B = L >> 4 & 3 | L >> 1 & 4
    C = L >> 8 & 1 | L >> 5 & 6
    D = L >> 9 & 7
    c = torch.stack([A, B, C, D], -1).to(torch.uint8)
    c = c.reshape(E, R, NB, 8, 4, 2, 2, 2, 4)
    return c.permute(0, 1, 7, 4, 5, 2, 8, 6, 3).reshape(E, K, N)


def unperm_cols(x, N):
    idx = torch.as_tensor(INV_SPERM, device=x.device)
    return x.reshape(*x.shape[:-1], N // 64, 64)[..., idx].reshape(*x.shape[:-1], N)


def dequant(qw, s, z, K, N, dtype=torch.float16):
    E = qw.shape[0]
    G = K // 128
    codes = unpack_int3(qw, K, N)
    zz = (z.unsqueeze(-1) >> 4 * torch.arange(8, device=z.device, dtype=torch.int32) & 15).reshape(
        E, G, N
    )
    zz = unperm_cols(zz, N).to(dtype)
    ss = unperm_cols(s, N).to(dtype)
    return ((codes.reshape(E, G, 128, N).to(dtype) - zz[:, :, None]) * ss[:, :, None]).reshape(
        E, K, N
    )


def rms(x, w, eps, out=torch.float16):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * w.float()).to(out)


def situ(gate, up, beta, lbeta, out=torch.float16):
    g = gate.float()
    u = up.float()
    a = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    if lbeta is not None:
        u = lbeta * torch.tanh(u / lbeta)
    return (a * u).to(out)


def attn_res(prefix, banks, w, eps, chunk=2048):
    if not banks:
        return prefix.float()
    n = prefix.shape[0]
    out = torch.empty(n, prefix.shape[1], dtype=torch.float32, device=prefix.device)
    w = w.float()
    for a in range(0, n, chunk):
        v = torch.stack(
            [b[a : a + chunk].float() for b in banks] + [prefix[a : a + chunk].float()], 1
        )
        sc = v @ w * torch.rsqrt(v.pow(2).mean(-1) + eps)
        out[a : a + chunk] = torch.bmm(sc.softmax(-1).unsqueeze(1), v).squeeze(1)
    return out


def l2n(x, eps=1e-06):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def kda_naive(q, k, v, g, beta, S0=None):
    B, T, H, D = q.shape
    S = (
        torch.zeros(B, H, D, v.shape[-1], dtype=torch.float32, device=q.device)
        if S0 is None
        else S0.clone()
    )
    o = torch.empty(B, T, H, v.shape[-1], dtype=torch.float32, device=q.device)
    for t in range(T):
        S = S * g[:, t].exp().unsqueeze(-1)
        u = (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S)) * beta[:, t].unsqueeze(-1)
        S = S + k[:, t].unsqueeze(-1) * u.unsqueeze(-2)
        o[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t], S)
    return (o, S)


def kda_chunked(q, k, v, g, beta, S0=None, C=16):
    B, T, H, D = q.shape
    Dv = v.shape[-1]
    pad = -T % C
    if pad:
        zp = lambda x: F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad))
        q, k, v, g, beta = (zp(q), zp(k), zp(v), zp(g), F.pad(beta, (0, 0, 0, pad)))
    N = (T + pad) // C
    r = lambda x: x.reshape(B, N, C, H, x.shape[-1]).permute(0, 3, 1, 2, 4)
    q, k, v, g = (r(q), r(k), r(v), r(g))
    beta = beta.reshape(B, N, C, H).permute(0, 3, 1, 2)
    gc = g.cumsum(-2)
    kt = k * gc.exp()
    kh = k * (-gc).exp()
    qt = q * gc.exp()
    A = kt @ kh.transpose(-1, -2) * beta.unsqueeze(-2)
    ones = torch.ones(C, C, dtype=torch.bool, device=q.device)
    A = A.masked_fill(~torch.tril(ones, -1), 0.0)
    I = torch.eye(C, dtype=torch.float32, device=q.device)
    Tm = torch.linalg.solve_triangular(I + A, I.expand_as(A), upper=False, unitriangular=True)
    M = (qt @ kh.transpose(-1, -2) * beta.unsqueeze(-2)).masked_fill(~torch.tril(ones), 0.0)
    kbar = k * (gc[..., -1:, :] - gc).exp() * beta.unsqueeze(-1)
    dl = gc[..., -1, :].exp()
    S = torch.zeros(B, H, D, Dv, dtype=torch.float32, device=q.device) if S0 is None else S0.clone()
    o = torch.empty(B, H, N, C, Dv, dtype=torch.float32, device=q.device)
    for n in range(N):
        U = Tm[:, :, n] @ (v[:, :, n] - kt[:, :, n] @ S)
        o[:, :, n] = qt[:, :, n] @ S + M[:, :, n] @ U
        S = dl[:, :, n].unsqueeze(-1) * S + kbar[:, :, n].transpose(-1, -2) @ U
    o = o.permute(0, 2, 3, 1, 4).reshape(B, N * C, H, Dv)[:, :T]
    return (o, S)


def causal_conv(x, w, tail=None):
    B, L, D = x.shape
    K = w.shape[-1]
    x = x.float()
    ext = (
        torch.cat([tail.float().unsqueeze(0).expand(B, K - 1, D), x], 1)
        if tail is not None
        else F.pad(x, (0, 0, K - 1, 0))
    )
    y = F.conv1d(ext.transpose(1, 2), w.float(), groups=D)
    return F.silu(y).transpose(1, 2)


def lin(x, w):
    return x @ w.t()


def kda_layer(x, W, cfg, pre, cache=None, chunked=True):
    B, L, _ = x.shape
    NH, HD = (cfg.NH, cfg.HD)
    qp, kp, vp = (
        lin(x, W[pre + "q_proj.weight"]),
        lin(x, W[pre + "k_proj.weight"]),
        lin(x, W[pre + "v_proj.weight"]),
    )
    K = cfg.conv
    q = causal_conv(qp, W[pre + "q_conv1d.weight"], cache and cache["tq"])
    k = causal_conv(kp, W[pre + "k_conv1d.weight"], cache and cache["tk"])
    v = causal_conv(vp, W[pre + "v_conv1d.weight"], cache and cache["tv"])
    graw = (
        lin(lin(x, W[pre + "f_a_proj.weight"]), W[pre + "f_b_proj.weight"])
        .float()
        .reshape(B, L, NH, HD)
    )
    A = W[pre + "A_log"].float()[:NH].exp().reshape(1, 1, NH, 1)
    graw = graw + W[pre + "dt_bias"].float().reshape(1, 1, NH, HD)
    if cfg.lb is not None:
        g = cfg.lb * torch.sigmoid(A * graw)
    else:
        g = -A * F.softplus(graw)
    beta = torch.sigmoid(lin(x, W[pre + "b_proj.weight"]).float())
    q = l2n(q.reshape(B, L, NH, HD)) * HD ** (-0.5)
    k = l2n(k.reshape(B, L, NH, HD))
    v = v.reshape(B, L, NH, HD)
    S0 = None if cache is None else cache["S"].expand(B, -1, -1, -1)
    o, S = (kda_chunked if chunked else kda_naive)(q, k, v, g, beta, S0)
    gate = (
        lin(x, W[pre + "g_proj.weight"])
        if cfg.full_gate
        else lin(lin(x, W[pre + "g_a_proj.weight"]), W[pre + "g_b_proj.weight"])
    )
    o = (
        o
        * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + cfg.eps)
        * W[pre + "o_norm.weight"].float()
        * torch.sigmoid(gate.float().reshape(B, L, NH, HD))
    )
    out = lin(o.reshape(B, L, NH * HD).to(x.dtype), W[pre + "o_proj.weight"])
    newc = {
        "S": S,
        "tq": qp[0, L - (K - 1) :],
        "tk": kp[0, L - (K - 1) :],
        "tv": vp[0, L - (K - 1) :],
    }
    return (out, newc)


def mla_layer(x, W, cfg, pre, cache=None, lens=None):
    B, L, _ = x.shape
    MH = cfg.MH
    dq = cfg.nope + cfg.rope
    qa = rms(lin(x, W[pre + "q_a_proj.weight"]), W[pre + "q_a_layernorm.weight"], 1e-06, x.dtype)
    q = lin(qa, W[pre + "q_b_proj.weight"]).reshape(B, L, MH, dq)
    ckv = lin(x, W[pre + "kv_a_proj_with_mqa.weight"])
    kv = lin(
        rms(ckv[..., : cfg.kvlr], W[pre + "kv_a_layernorm.weight"], 1e-06, x.dtype),
        W[pre + "kv_b_proj.weight"],
    ).reshape(B, L, MH, cfg.nope + cfg.vhd)
    k = torch.cat(
        [kv[..., : cfg.nope], ckv[..., cfg.kvlr :].unsqueeze(2).expand(B, L, MH, cfg.rope)], -1
    )
    v = kv[..., cfg.nope :]
    newc = {"k": k[0], "v": v[0]}
    P = 0
    if cache is not None:
        P = cache["k"].shape[0]
        k = torch.cat([cache["k"].unsqueeze(0).expand(B, -1, -1, -1), k], 1)
        v = torch.cat([cache["v"].unsqueeze(0).expand(B, -1, -1, -1), v], 1)
    qi = torch.arange(L, device=x.device).unsqueeze(1)
    ki = torch.arange(P + L, device=x.device).unsqueeze(0)
    mask = ki <= qi + P
    o = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=dq ** (-0.5)
    )
    o = o.transpose(1, 2).reshape(B, L, MH * cfg.vhd)
    if cfg.out_gate:
        o = o * torch.sigmoid(lin(x, W[pre + "g_proj.weight"]).float()).to(o.dtype)
    return (lin(o, W[pre + "o_proj.weight"]), newc)


def mlp_tok(x, wg, wu, wd, cfg, chunk=8192):
    out = torch.empty(x.shape[0], wd.shape[0], dtype=x.dtype, device=x.device)
    for a in range(0, x.shape[0], chunk):
        xb = x[a : a + chunk]
        out[a : a + chunk] = lin(situ(lin(xb, wg), lin(xb, wu), cfg.beta, cfg.lbeta, x.dtype), wd)
    return out


def dense_mlp(x, W, cfg, pre):
    return mlp_tok(
        x, W[pre + "gate_proj.weight"], W[pre + "up_proj.weight"], W[pre + "down_proj.weight"], cfg
    )


def route(x, W, cfg, pre):
    logits = x.float() @ W[pre + "gate.weight"].float().t()
    scores = logits.sigmoid()
    idx = torch.topk(
        scores + W[pre + "gate.e_score_correction_bias"].float().unsqueeze(0),
        cfg.topk,
        dim=-1,
        sorted=False,
    ).indices
    wts = scores.gather(1, idx)
    if cfg.topk > 1 and cfg.renorm:
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
    return (idx, wts * cfg.rsf)


class MoEAcc:
    def __init__(self, x, W, cfg, pre):
        self.cfg = cfg
        self.pre = pre
        self.idx, self.wts = route(x, W, cfg, pre)
        self.xl = lin(x, W[pre + "routed_expert_down_proj.weight"]) if cfg.lat else x
        fe = self.idx.reshape(-1)
        self.order = torch.argsort(fe)
        self.tok = self.order // cfg.topk
        self.w = self.wts.reshape(-1)[self.order].float()
        cnt = torch.bincount(fe, minlength=cfg.E)
        self.start = [0] + torch.cumsum(cnt, 0).tolist()
        self.y = torch.zeros(x.shape[0], self.xl.shape[1], dtype=torch.float32, device=x.device)

    def feed(self, e0, W13, W2):
        mi = self.cfg.mi
        for j in range(W13.shape[0]):
            a, b = (self.start[e0 + j], self.start[e0 + j + 1])
            if a == b:
                continue
            rows = self.tok[a:b]
            h = self.xl[rows] @ W13[j]
            o = situ(h[:, :mi], h[:, mi:], self.cfg.beta, self.cfg.lbeta, h.dtype) @ W2[j]
            self.y.index_add_(0, rows, o.float() * self.w[a:b].unsqueeze(1))

    def finish(self, x, W):
        pre, cfg = (self.pre, self.cfg)
        y = self.y
        self.y = None
        if cfg.lat:
            if cfg.lat_norm:
                y = rms(y, W[pre + "routed_expert_norm.weight"], cfg.eps, x.dtype)
            y = lin(y.to(x.dtype), W[pre + "routed_expert_up_proj.weight"])
        sh = pre + "shared_experts."
        s = mlp_tok(
            x, W[sh + "gate_proj.weight"], W[sh + "up_proj.weight"], W[sh + "down_proj.weight"], cfg
        )
        return y.to(x.dtype) + s


class Group:
    def __init__(self, seqs, device, bucket_tokens=4096):
        self.seqs = seqs
        self.dev = device
        self.lens = [len(s) for s in seqs]
        self.off = np.concatenate([[0], np.cumsum(self.lens)]).astype(np.int64)
        self.n = int(self.off[-1])
        order = np.argsort(self.lens)[::-1]
        self.buckets = []
        cur = []
        for i in order:
            if cur and (len(cur) + 1) * self.lens[cur[0]] > bucket_tokens:
                self.buckets.append(cur)
                cur = []
            cur.append(int(i))
        if cur:
            self.buckets.append(cur)
        self.bidx = []
        for bk in self.buckets:
            Lm = self.lens[bk[0]]
            pos = torch.full((len(bk), Lm), -1, dtype=torch.long)
            for r, i in enumerate(bk):
                pos[r, : self.lens[i]] = torch.arange(self.off[i], self.off[i + 1])
            self.bidx.append(pos.to(device))

    def seq_op(self, x_tok, fn):
        out = None
        for pos in self.bidx:
            xb = x_tok[pos.clamp(min=0)]
            ob = fn(xb)
            if out is None:
                out = torch.empty(self.n, ob.shape[-1], dtype=ob.dtype, device=x_tok.device)
            m = pos >= 0
            out[pos[m]] = ob[m]
        return out


def to_dev(d, dev, half=torch.float16):
    out = {}
    for k, v in d.items():
        v = v.to(dev, non_blocking=False)
        out[k] = v.to(half) if v.dtype == torch.bfloat16 else v
    return out


PAT = "|".join(
    [
        "[\\p{Han}]+",
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        "\\p{N}{1,3}",
        " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*",
        "\\s*[\\r\\n]+",
        "\\s+(?!\\S)",
        "\\s+",
    ]
)
SPECIAL = {
    "[BOS]": 163584,
    "[EOS]": 163585,
    "<|end_of_msg|>": 163586,
    "<|open|>": 163587,
    "<|close|>": 163588,
    "<|sep|>": 163589,
}


class Tok:
    def __init__(self, path):
        import base64

        self.ranks = {}
        for line in open(path, "rb"):
            if line.strip():
                t, r = line.split()
                self.ranks[base64.b64decode(t)] = int(r)
        try:
            import tiktoken

            self.enc = tiktoken.Encoding(
                name="kimi", pat_str=PAT, mergeable_ranks=self.ranks, special_tokens={}
            )
            self.kind = "tiktoken"
        except Exception:
            import regex

            self.pat = regex.compile(PAT, flags=regex.V1)
            self.enc = None
            self.kind = "python"
            self.cache = {}

    def _bpe(self, b):
        r = self.ranks.get(b)
        if r is not None:
            return [r]
        parts = [bytes([c]) for c in b]
        while len(parts) > 1:
            best, bi = (None, -1)
            for i in range(len(parts) - 1):
                rr = self.ranks.get(parts[i] + parts[i + 1])
                if rr is not None and (best is None or rr < best):
                    best, bi = (rr, i)
            if best is None:
                break
            parts[bi : bi + 2] = [parts[bi] + parts[bi + 1]]
        return [self.ranks[p] for p in parts]

    def encode(self, text):
        if self.enc is not None:
            return self.enc.encode_ordinary(text)
        out = []
        for m in self.pat.findall(text):
            if m not in self.cache:
                self.cache[m] = self._bpe(m.encode("utf-8"))
            out += self.cache[m]
        return out

    def prefix(self, prefix_txt):
        ids = []
        for line in open(prefix_txt, encoding="utf-8"):
            line = line.rstrip("\n")
            if not line:
                continue
            kind, txt = (line[0], line[2:])
            ids += [SPECIAL[txt]] if kind == "C" else self.encode(txt)
        return ids


class GState:
    def __init__(
        self,
        cfg,
        prefix_ids,
        seqs,
        dev,
        dtype,
        bank_dtype,
        bank_host,
        pool_layers,
        bucket_tokens=4096,
        pin=False,
        gpu_banks=0,
    ):
        self.cfg = cfg
        self.dev = torch.device(dev)
        self.dtype = dtype
        self.bank_dtype = bank_dtype
        self.pin = pin
        self.gpu_banks = gpu_banks
        self.bank_host = bank_host
        self.pool_layers = set(pool_layers)
        self.P = len(prefix_ids)
        self.prefix_ids = prefix_ids
        self.seqs = seqs
        self.grp = Group(seqs, self.dev, bucket_tokens)
        g = self.grp
        self.copy = []
        for pos in g.bidx:
            flat = pos.reshape(-1)
            src = torch.nonzero(flat >= 0).squeeze(1)
            self.copy.append((src, flat[src]))
        npas = len(seqs)
        t2p = np.repeat(np.arange(npas), g.lens)
        first = np.zeros(g.n, bool)
        first[g.off[:-1]] = True
        self.t2p = torch.as_tensor(t2p, device=self.dev)
        self.pw = torch.as_tensor(~first, dtype=torch.float32, device=self.dev)
        self.pcnt = torch.as_tensor(
            np.maximum(np.array(g.lens) - 1, 1), dtype=torch.float32, device=self.dev
        )
        self.banks, self.banks_p, self.pooled = ([], [], {})

    def seq_op(self, x_tok, fn):
        out = None
        for pos, (src, dst) in zip(self.grp.bidx, self.copy):
            ob = fn(x_tok[pos.clamp(min=0)])
            if out is None:
                out = torch.empty(self.grp.n, ob.shape[-1], dtype=ob.dtype, device=self.dev)
            out[dst] = ob.reshape(-1, ob.shape[-1])[src]
        return out

    def embed(self, emb):
        allids = torch.tensor([t for s in self.seqs for t in s], dtype=torch.long)
        self.h = emb[allids].to(self.dev).float()
        self.hp = (
            emb[torch.tensor(self.prefix_ids, dtype=torch.long)].to(self.dev).float()
            if self.P
            else None
        )

    def _bank(self, x):
        if self.bank_host and len(self.banks) >= self.gpu_banks:
            b = x.to(self.bank_dtype).to("cpu")
            return b.pin_memory() if self.pin and torch.cuda.is_available() else b
        return x.to(self.bank_dtype)

    def res_norm(self, h, banks, rw, nw, pool_key=None, chunk=2048):
        cfg = self.cfg
        n = h.shape[0]
        out = torch.empty(n, h.shape[1], dtype=self.dtype, device=self.dev)
        nwf = nw.float()
        ps = (
            torch.zeros(len(self.seqs), h.shape[1], dtype=torch.float32, device=self.dev)
            if pool_key is not None
            else None
        )
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            if rw is not None and banks:
                v = torch.stack(
                    [bk[a:b].to(self.dev, non_blocking=True).float() for bk in banks]
                    + [h[a:b].float()],
                    1,
                )
                sc = v @ rw * torch.rsqrt(v.pow(2).mean(-1) + cfg.eps)
                x = torch.bmm(sc.softmax(-1).unsqueeze(1), v).squeeze(1)
            else:
                x = h[a:b].float()
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.eps) * nwf
            if ps is not None:
                ps.index_add_(0, self.t2p[a:b], y * self.pw[a:b].unsqueeze(1))
            out[a:b] = y.to(self.dtype)
        if ps is not None:
            self.pooled[pool_key] = (ps / self.pcnt.unsqueeze(1)).cpu()
        return out

    def res_norm_p(self, hp, banks_p, rw, nw):
        if hp is None:
            return None
        x = attn_res(hp, banks_p, rw, self.cfg.eps) if rw is not None and banks_p else hp.float()
        return rms(x, nw, self.cfg.eps, self.dtype)

    def attn(self, i, W, chunked=True):
        cfg = self.cfg
        pre = f"{PFX}layers.{i}."
        sa = pre + "self_attn."
        rw = (
            W[pre + "self_attention_res_norm.weight"].float()
            * W[pre + "self_attention_res_proj.weight"].float().reshape(-1)
            if cfg.res_block
            else None
        )
        xn = self.res_norm(
            self.h,
            self.banks,
            rw,
            W[pre + "input_layernorm.weight"],
            i if i in self.pool_layers else None,
        )
        xpn = self.res_norm_p(self.hp, self.banks_p, rw, W[pre + "input_layernorm.weight"])
        if cfg.res_block and i % cfg.res_block == 0:
            self.banks.append(self._bank(self.h))
            self.h = None
            if self.P:
                self.banks_p.append(self.hp.to(self.bank_dtype))
                self.hp = None
        cache = None
        if self.P:
            ap, cache = (
                kda_layer(xpn.unsqueeze(0), W, cfg, sa, None, chunked)
                if cfg.is_kda(i)
                else mla_layer(xpn.unsqueeze(0), W, cfg, sa, None)
            )
            self.hp = ap[0].float() if self.hp is None else self.hp + ap[0].float()
        if cfg.is_kda(i):
            a = self.seq_op(xn, lambda xb: kda_layer(xb, W, cfg, sa, cache, chunked)[0])
        else:
            a = self.seq_op(xn, lambda xb: mla_layer(xb, W, cfg, sa, cache)[0])
        del xn
        if self.h is None:
            self.h = a.float()
        else:
            self.h.add_(a)
        self.a_max = a.abs().max()

    def mlp_begin(self, i, W):
        cfg = self.cfg
        pre = f"{PFX}layers.{i}."
        rw = (
            W[pre + "mlp_res_norm.weight"].float()
            * W[pre + "mlp_res_proj.weight"].float().reshape(-1)
            if cfg.res_block
            else None
        )
        self.x2 = self.res_norm(self.h, self.banks, rw, W[pre + "post_attention_layernorm.weight"])
        self.x2p = self.res_norm_p(
            self.hp, self.banks_p, rw, W[pre + "post_attention_layernorm.weight"]
        )
        if not cfg.is_moe(i):
            return None
        bm = pre + "block_sparse_moe."
        self.accs = [MoEAcc(self.x2, W, cfg, bm)] + (
            [MoEAcc(self.x2p, W, cfg, bm)] if self.P else []
        )
        used = torch.zeros(cfg.E, dtype=torch.bool, device=self.dev)
        for acc in self.accs:
            used[acc.idx.reshape(-1)] = True
        return used.cpu().numpy()

    def feed(self, e0, W13, W2):
        for acc in self.accs:
            acc.feed(e0, W13, W2)

    def mlp_end(self, i, W):
        cfg = self.cfg
        pre = f"{PFX}layers.{i}."
        if cfg.is_moe(i):
            m = self.accs[0].finish(self.x2, W)
            mp = self.accs[1].finish(self.x2p, W) if self.P else None
            self.accs = None
        else:
            m = dense_mlp(self.x2, W, cfg, pre + "mlp.")
            mp = dense_mlp(self.x2p, W, cfg, pre + "mlp.") if self.P else None
        self.h.add_(m)
        if self.P:
            self.hp = self.hp + mp.float()
        self.m_max = m.abs().max()
        self.x2 = self.x2p = None

    def final(self, Wf):
        cfg = self.cfg
        g = self.grp
        rw = (
            Wf[PFX + "output_attn_res_norm.weight"].float()
            * Wf[PFX + "output_attn_res_proj.weight"].float().reshape(-1)
            if cfg.res_block
            else None
        )
        hn = self.res_norm(self.h, self.banks, rw, Wf[PFX + "norm.weight"], "final")
        self.h = None
        self.banks = []
        lm = Wf["language_model.lm_head.weight"]
        tgt = torch.full((g.n,), -1, dtype=torch.long)
        for j, s in enumerate(self.seqs):
            tgt[g.off[j] : g.off[j + 1] - 1] = torch.tensor(s[1:], dtype=torch.long)
        tgt = tgt.to(self.dev)
        out = {
            k: torch.empty(g.n, dtype=torch.float32, device=self.dev)
            for k in ("logp", "ent", "m2", "top1")
        }
        for a in range(0, g.n, 1024):
            b = min(g.n, a + 1024)
            lg = (hn[a:b] @ lm.t()).float()
            lp = lg.log_softmax(-1)
            del lg
            p = lp.exp()
            t = tgt[a:b].clamp(min=0)
            out["logp"][a:b] = lp.gather(1, t.unsqueeze(1)).squeeze(1)
            pl = p * lp
            out["ent"][a:b] = -pl.sum(-1)
            out["m2"][a:b] = (pl * lp).sum(-1)
            del pl, p
            out["top1"][a:b] = (lp.argmax(-1) == t).float()
            del lp
        out = {k: v.cpu() for k, v in out.items()}
        res = {
            k: [v[g.off[j] : g.off[j + 1] - 1].numpy() for j in range(len(self.seqs))]
            for k, v in out.items()
        }
        res["pooled"] = {k: list(v) for k, v in self.pooled.items()}
        return res


def _expert_chunks(pf, cfg, i, chunk, sub, expert_src, dq_fn, dtype, ex):
    if expert_src is None:
        for e0 in range(0, cfg.E, chunk):
            d = pf.get(("exp", i, e0))

            def mk(s0, dv, d=d):
                gg = lambda nm: d[ex + nm][s0 : s0 + sub].to(dv, non_blocking=False)
                return (
                    (dq_fn or dequant)(
                        gg("w13_weight"),
                        gg("w13_weight_scale"),
                        gg("w13_zero_point"),
                        cfg.lat,
                        2 * cfg.mi,
                        dtype,
                    ),
                    (dq_fn or dequant)(
                        gg("w2_weight"),
                        gg("w2_weight_scale"),
                        gg("w2_zero_point"),
                        cfg.mi,
                        cfg.lat,
                        dtype,
                    ),
                )

            yield (e0, d[ex + "w13_weight"].shape[0], mk)
    else:
        for e0, W13s, W2s in expert_src(i):

            def mk(s0, dv, W13s=W13s, W2s=W2s):
                return (W13s[s0 : s0 + sub].to(dv, dtype), W2s[s0 : s0 + sub].to(dv, dtype))

            yield (e0, W13s.shape[0], mk)


def run_groups(
    store,
    cfg,
    prefix_ids,
    groups,
    layers=None,
    chunk=16,
    sub=4,
    log=print,
    pool_layers=(),
    stats_every=1,
    expert_src=None,
    dtype=torch.float16,
    chunked=True,
    bank_dtype=torch.bfloat16,
    bank_host=False,
    dq_fn=None,
    bucket_tokens=4096,
    gpu_banks=0,
    final=True,
):
    L = cfg.L if layers is None else layers
    plan = [(("emb",), [(PFX + "embed_tokens.weight", None)])]
    for i in range(L):
        if expert_src is None:
            plan += layer_plan(store, cfg, i, chunk)
        else:
            plan.append(
                (
                    ("dense", i),
                    [
                        (n, None)
                        for n in store.names(f"{PFX}layers.{i}.")
                        if ".experts.int3." not in n
                    ],
                )
            )
    fin = [PFX + "norm.weight", "language_model.lm_head.weight"]
    if cfg.res_block:
        fin += [PFX + "output_attn_res_norm.weight", PFX + "output_attn_res_proj.weight"]
    if final:
        plan.append((("final",), [(n, None) for n in fin]))
    missing = [nm for _, items in plan for nm, _ in items if nm not in store.loc]
    assert not missing, ("missing tensors", missing[:8])
    pf = Prefetch(store, plan)
    sts = [
        GState(
            cfg,
            prefix_ids,
            seqs,
            dev,
            dtype,
            bank_dtype,
            bank_host,
            pool_layers,
            bucket_tokens,
            gpu_banks=gpu_banks,
        )
        for dev, seqs in groups
    ]
    devs = []
    for st in sts:
        if st.dev not in devs:
            devs.append(st.dev)
    emb = pf.get(("emb",))[PFX + "embed_tokens.weight"]
    for st in sts:
        st.embed(emb)
    del emb
    t_start = time.time()
    T = {"deq": 0.0, "skip": 0}
    for i in range(L):
        t0 = time.time()
        Wh = pf.get(("dense", i))
        Wd = {d: to_dev(Wh, d, dtype) for d in devs}
        del Wh
        for st in sts:
            st.attn(i, Wd[st.dev], chunked)
        useds = [st.mlp_begin(i, Wd[st.dev]) for st in sts]
        if cfg.is_moe(i):
            bm = f"{PFX}layers.{i}.block_sparse_moe."
            ex = bm + "experts.int3."
            used = np.any(np.stack(useds), 0)
            T["skip"] += int((~used).sum())
            for e0, ne, mk in _expert_chunks(pf, cfg, i, chunk, sub, expert_src, dq_fn, dtype, ex):
                for s0 in range(0, ne, sub):
                    lo, hi = (e0 + s0, min(e0 + ne, e0 + s0 + sub))
                    need = [
                        dv
                        for dv in devs
                        if any((st.dev == dv and u[lo:hi].any() for st, u in zip(sts, useds)))
                    ]
                    if not need:
                        continue
                    td = time.time()
                    Wx = {dv: mk(s0, dv) for dv in need}
                    T["deq"] += time.time() - td
                    for st, u in zip(sts, useds):
                        if u[lo:hi].any():
                            st.feed(lo, *Wx[st.dev])
                    del Wx
        for st in sts:
            st.mlp_end(i, Wd[st.dev])
        del Wd
        if stats_every and i % stats_every == 0:
            hm = max((st.h.abs().max().item() for st in sts))
            am = max((st.a_max.item() for st in sts))
            mm = max((st.m_max.item() for st in sts))
            log(
                "layer %2d %s  %.1fs  |h| max %.3g |a| max %.3g |m| max %.3g  banks %d  wait %.0fs deq %.0fs read %.2f GB/s  t %.0fs"
                % (
                    i,
                    "kda" if cfg.is_kda(i) else "mla",
                    time.time() - t0,
                    hm,
                    am,
                    mm,
                    len(sts[0].banks),
                    pf.wait,
                    T["deq"],
                    store.bytes / max(store.secs, 1e-09) / 1000000000.0,
                    time.time() - t_start,
                )
            )
    if not final:
        return [
            {
                "pooled": {k: list(v) for k, v in st.pooled.items()},
                "times": dict(
                    T, total=time.time() - t_start, wait=pf.wait, read_gb=store.bytes / 1000000000.0
                ),
            }
            for st in sts
        ]
    Wfh = pf.get(("final",))
    out = []
    for st in sts:
        Wf = to_dev(Wfh, st.dev, dtype)
        out.append(st.final(Wf))
        del Wf
    for r in out:
        r["times"] = dict(
            T, total=time.time() - t_start, wait=pf.wait, read_gb=store.bytes / 1000000000.0
        )
    return out
