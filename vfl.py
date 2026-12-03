"""
Vehicular federated-learning simulator (v2) for

  "DRL-Driven Adaptive Aggregation for Trust-Aware Federated Learning in
   Digital Twin-Assisted Vehicular Edge Networks"

Changes w.r.t. v1 (the version reviewed as IoT-75808-2026), each tied to a review point:
  * Feasibility mapping now admits a_i = 0 and skips predicted-infeasible vehicles
    (R1.1, R2, R4.2). Predicted and actual feasibility are logged separately.
  * Adaptive, threshold-aware and colluding attacks (R1.4, R2, R3.8, R4.5).
  * Two extra non-learning budget-aware controllers: one-step drift-plus-penalty
    ("lyapunov") and a queue bang-bang tracker ("threshold")  (R1.5, R4.7).
  * Two learning tasks and two model sizes: Fashion-MNIST (MLP or CNN) and
    UCI-HAR inertial sensing partitioned by subject (R2, R3.2/3.6, R4.6).
  * Per-module wall-clock instrumentation (R3.3/3.7, R4.13) and richer logging
    (queue trajectory, participation, trust FP/FN) for CIs (R4.9).
"""
import gzip, os, math, time, numpy as np, torch

torch.set_num_threads(int(os.environ.get("NTH", "2")))
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_CACHE = {}


# ----------------------------------------------------------------- data
def _read_idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    nd = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)


def load_fmnist():
    if "fm" not in _CACHE:
        Xtr = _read_idx(f"{DATA}/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255.
        ytr = _read_idx(f"{DATA}/train-labels-idx1-ubyte.gz").astype(np.int64)
        Xte = _read_idx(f"{DATA}/t10k-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255.
        yte = _read_idx(f"{DATA}/t10k-labels-idx1-ubyte.gz").astype(np.int64)
        mu, sd = Xtr.mean(), Xtr.std()
        _CACHE["fm"] = ((Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte)
    return _CACHE["fm"]


def load_har():
    """UCI HAR: 561 inertial-sensor features, 6 activities, 30 subjects."""
    if "har" not in _CACHE:
        d = np.load(f"{DATA}/har.npz")
        Xtr, ytr, sub = d["Xtr"], d["ytr"], d["str"]
        Xte, yte = d["Xte"], d["yte"]
        _CACHE["har"] = (Xtr, ytr, Xte, yte, sub)
    return _CACHE["har"]


def partition_dirichlet(ytr, N, n_per, alpha, rng, exclude):
    idx_by_c = [np.setdiff1d(np.where(ytr == c)[0], exclude) for c in range(int(ytr.max()) + 1)]
    for l in idx_by_c:
        rng.shuffle(l)
    ptr = [0] * len(idx_by_c)
    parts = []
    for _ in range(N):
        p = rng.dirichlet(alpha * np.ones(len(idx_by_c)))
        cnt = rng.multinomial(n_per, p)
        ids = []
        for c in range(len(idx_by_c)):
            take = idx_by_c[c][ptr[c]:ptr[c] + cnt[c]]
            if len(take) < cnt[c]:
                ptr[c] = 0
                take = idx_by_c[c][:cnt[c]]
            ptr[c] += cnt[c]
            ids.append(take)
        parts.append(np.concatenate(ids))
    return parts


def partition_subject(sub, N, n_per, rng, exclude):
    """Natural non-IID split: each vehicle gets the data of one subject (cycled)."""
    subs = np.unique(sub)
    rng.shuffle(subs)
    parts = []
    for i in range(N):
        ids = np.setdiff1d(np.where(sub == subs[i % len(subs)])[0], exclude)
        if len(ids) >= n_per:
            ids = rng.choice(ids, n_per, replace=False)
        else:
            ids = rng.choice(ids, n_per, replace=True)
        parts.append(ids)
    return parts


# ----------------------------------------------------------------- models
class Model:
    """Flat-parameter models so that updates are plain vectors."""

    def __init__(self, kind, d_in, n_cls):
        self.kind, self.d_in, self.n_cls = kind, d_in, n_cls
        if kind == "mlp_big":
            self.h = 512
            self.shapes = [(d_in, self.h), (self.h,), (self.h, n_cls), (n_cls,)]
        elif kind == "mlp":
            self.h = 64
            self.shapes = [(d_in, self.h), (self.h,), (self.h, n_cls), (n_cls,)]
        elif kind == "mlp_har":
            self.h = 128
            self.shapes = [(d_in, self.h), (self.h,), (self.h, n_cls), (n_cls,)]
        elif kind == "cnn":                      # 1x28x28 -> conv32 -> conv64 -> fc128 -> fc
            self.c1, self.c2, self.fc = 32, 64, 128
            self.shapes = [(32, 1, 3, 3), (32,), (64, 32, 3, 3), (64,),
                           (64 * 7 * 7, 128), (128,), (128, n_cls), (n_cls,)]
        else:
            raise ValueError(kind)
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.P = sum(self.sizes)

    def init(self, g):
        ws = []
        for s in self.shapes:
            if len(s) == 1:
                ws.append(torch.zeros(s[0]))
            else:
                fan_in = int(np.prod(s[1:])) if len(s) == 4 else s[0]
                ws.append(torch.randn(*s, generator=g) * math.sqrt(2. / fan_in))
        return torch.cat([w.flatten() for w in ws])

    def split(self, w):
        out, o = [], 0
        K = w.shape[0]
        for s, n in zip(self.shapes, self.sizes):
            out.append(w[:, o:o + n].view(K, *s))
            o += n
        return out

    def forward(self, w, X):
        """w: (K,P); X: (K,B,d_in) -> logits (K,B,C)."""
        K, B = X.shape[0], X.shape[1]
        p = self.split(w)
        if self.kind in ("mlp", "mlp_har", "mlp_big"):
            W1, b1, W2, b2 = p
            h = torch.relu(torch.bmm(X, W1) + b1.view(K, 1, -1))
            return torch.bmm(h, W2) + b2.view(K, 1, -1)
        W1, b1, W2, b2, W3, b3, W4, b4 = p
        # one grouped convolution evaluates all K clients' filters at once:
        # layout (B, K*channels, H, W) with groups=K
        x = X.reshape(K, B, 28, 28).permute(1, 0, 2, 3)                      # (B,K,28,28)
        h = torch.nn.functional.conv2d(x, W1.reshape(K * 32, 1, 3, 3), b1.reshape(-1),
                                       padding=1, groups=K)                   # (B,K*32,28,28)
        h = torch.nn.functional.max_pool2d(torch.relu(h), 2)                  # (B,K*32,14,14)
        h = torch.nn.functional.conv2d(h, W2.reshape(K * 64, 32, 3, 3), b2.reshape(-1),
                                       padding=1, groups=K)                   # (B,K*64,14,14)
        h = torch.nn.functional.max_pool2d(torch.relu(h), 2)                  # (B,K*32,7,7)
        h = h.reshape(B, K, 64 * 7 * 7).permute(1, 0, 2)                      # (K,B,3136)
        h = torch.relu(torch.bmm(h, W3) + b3.view(K, 1, -1))
        return torch.bmm(h, W4) + b4.view(K, 1, -1)

    def evaluate(self, w, X, y, bs=2000):
        with torch.no_grad():
            ls, acc, n = 0., 0., 0
            for i in range(0, len(y), bs):
                xb, yb = X[i:i + bs], y[i:i + bs]
                lo = self.forward(w.view(1, -1), xb.unsqueeze(0))[0]
                ls += torch.nn.functional.cross_entropy(lo, yb, reduction="sum").item()
                acc += (lo.argmax(1) == yb).sum().item()
                n += len(yb)
        return ls / n, acc / n

    def local_train(self, w0, Xs, ys, steps, lr, batch, g, prox_mu=0.0):
        K, n = ys.shape
        steps = np.asarray(steps)
        mx = int(steps.max()) if len(steps) else 0
        w = w0.clone().requires_grad_(True)
        st = torch.as_tensor(steps, dtype=torch.float32)
        for s in range(mx):
            active = (st > s).float().view(K, 1)
            if active.sum() == 0:
                break
            bi = torch.randint(0, n, (K, batch), generator=g)
            Xb = torch.gather(Xs, 1, bi.unsqueeze(-1).expand(K, batch, Xs.shape[2]))
            yb = torch.gather(ys, 1, bi)
            lo = self.forward(w, Xb)
            loss = torch.nn.functional.cross_entropy(lo.reshape(-1, self.n_cls), yb.reshape(-1),
                                                     reduction="sum") / batch
            if prox_mu > 0:
                loss = loss + 0.5 * prox_mu * ((w - w0) ** 2).sum()
            gr, = torch.autograd.grad(loss, w)
            with torch.no_grad():
                w -= lr * active * gr
        return w.detach()


# ----------------------------------------------------------------- aggregation rules
def agg_mean(D, wts):
    wts = wts / wts.sum()
    return (wts.view(-1, 1) * D).sum(0)


def agg_median(D):
    return D.median(0).values


def agg_trmean(D, beta=0.2):
    K = D.shape[0]
    k = int(beta * K)
    if K - 2 * k <= 0:
        return D.median(0).values
    return D.sort(0).values[k:K - k].mean(0)


def agg_krum(D, f=None):
    K = D.shape[0]
    f = f if f is not None else max(1, int(0.3 * K))
    m = max(1, K - f - 2)
    d = torch.cdist(D, D) ** 2
    return D[d.sort(1).values[:, 1:m + 1].sum(1).argmin()]


def agg_fltrust(D, ref):
    cs = torch.nn.functional.cosine_similarity(D, ref.view(1, -1), dim=1).clamp(min=0)
    if cs.sum() == 0:
        return torch.zeros_like(ref)
    Dn = D / (D.norm(dim=1, keepdim=True) + 1e-12) * ref.norm()
    return (cs.view(-1, 1) * Dn).sum(0) / cs.sum()


# ----------------------------------------------------------------- configuration
class Cfg:
    def __init__(self, **kw):
        # scenario
        self.N = 20; self.T = 50; self.n_per = 500; self.dir_alpha = 0.5
        self.task = "fmnist"; self.model = "mlp"
        self.road_len = 2000.; self.D_RSU = 500.; self.lanes = 3; self.lane_w = 4.; self.rsu_off = 10.
        self.v_mean = 20.; self.v_std = 4.; self.v_rho = 0.9
        # radio
        self.B_total = 20e6; self.p_tx = 0.2; self.nf_db = 9.; self.shadow_db = 8.; self.snr_min_db = 0.
        self.bits = 32
        # compute / energy
        self.C = 2e6; self.batch = 32; self.kappa = 1e-28
        self.f_lo = 0.8e9; self.f_hi = 2.5e9; self.f_rho = 0.8; self.f_std = 0.15
        self.T_max = 2.0; self.budget_frac = 0.5
        # learning / control
        self.lr = 0.05; self.actions = [5, 10, 20, 30, 40]; self.V = 40.0
        # digital twin
        self.use_dt = True; self.dt_noise = 0.05; self.dt_margin = 0.5
        self.feas_rule = "corrected"   # 'corrected' (a_i>=0, skip infeasible) or 'v1' (a_i>=1, as submitted)
        # trust
        self.agg = "ours"; self.cos_th = 0.0; self.norm_lo = 0.5; self.norm_hi = 2.0
        self.forget = 0.9; self.trust_th = 0.5
        self.use_loss_screen = False    # validation-influence screen (reported as a negative result)
        self.screen_n = 256             # validation samples used by the screen
        self.screen_c = 3.0             # robust z-threshold (median + c * MAD)
        # staleness
        self.use_stale = True; self.stale_lam = 1.0
        # attack
        self.attack = "none"; self.rho = 0.0
        self.adapt_cos = 0.25        # cosine the adaptive attacker aims for
        self.adapt_scale = 1.0       # per-step norm ratio it aims for
        self.prox_mu = 0.01
        self.n_val = 1000
        self.timing = False
        self.__dict__.update(kw)


# ----------------------------------------------------------------- environment
class VehEnv:
    def __init__(self, cfg, seed, data_seed=0):
        self.c = cfg
        self.rng = np.random.default_rng(seed)
        self.g = torch.Generator().manual_seed(seed)
        drng = np.random.default_rng(1000 + data_seed)
        N = cfg.N

        if cfg.task == "fmnist":
            Xtr, ytr, Xte, yte = load_fmnist()
            val = drng.choice(len(ytr), cfg.n_val, replace=False)
            parts = partition_dirichlet(ytr, N, cfg.n_per, cfg.dir_alpha, drng, val)
            d_in, n_cls = 784, 10
        else:
            Xtr, ytr, Xte, yte, sub = load_har()
            val = drng.choice(len(ytr), cfg.n_val, replace=False)
            parts = partition_subject(sub, N, cfg.n_per, drng, val)
            d_in, n_cls = Xtr.shape[1], 6
        self.net = Model(cfg.model, d_in, n_cls)
        self.Xv = torch.from_numpy(Xtr[val]); self.yv = torch.from_numpy(ytr[val])
        self.Xte = torch.from_numpy(Xte); self.yte = torch.from_numpy(yte)
        self.Xs = torch.from_numpy(np.stack([Xtr[p] for p in parts]))
        ys = np.stack([ytr[p] for p in parts])

        nb = int(round(cfg.rho * N)) if cfg.attack != "none" else 0
        self.byz = np.zeros(N, bool)
        self.byz[self.rng.choice(N, nb, replace=False)] = True
        if cfg.attack == "labelflip":
            ys[self.byz] = (n_cls - 1) - ys[self.byz]
        self.ys = torch.from_numpy(ys)

        self.w = self.net.init(self.g)
        self.M = self.net.P * cfg.bits
        # mobility / compute state
        self.x = self.rng.uniform(0, cfg.road_len, N)
        self.lane = self.rng.integers(0, cfg.lanes, N)
        self.v = np.clip(self.rng.normal(cfg.v_mean, cfg.v_std, N), 5, 40)
        self.rsu_x = np.arange(cfg.D_RSU / 2, cfg.road_len, cfg.D_RSU)
        self.f_bar = self.rng.uniform(cfg.f_lo, cfg.f_hi, N)
        self.f = self.f_bar.copy()
        self.dt_f = self.f.copy(); self.dt_x = self.x.copy(); self.dt_v = self.v.copy()
        # trust / staleness state
        self.alpha = np.ones(N); self.beta = np.ones(N)
        self.trust_hist = []
        self.pending = []
        # energy budget and queue
        stepE = cfg.kappa * cfg.C * cfg.batch * self.f_bar ** 2
        self.E_max = float((max(cfg.actions) * stepE).sum() + N * cfg.p_tx * self.M / 20e6)
        self.E_bar = cfg.budget_frac * self.E_max
        self.Q = 0.0
        self.t = 0; self.prev_a = 0
        self.loss, self.acc = self.net.evaluate(self.w, self.Xv, self.yv)
        self.loss0 = self.loss
        self.prog_ema = None          # progress per local step, for the Lyapunov baseline
        self.timers = dict(dt=0., train=0., trust=0., agg=0., ctrl=0., total=0.)
        self.log = {k: [] for k in ["acc", "loss", "energy", "Ecmp", "Ecom", "Q", "action", "miss",
                                    "lost", "skipped", "part", "excl_tp", "excl_fp", "fn", "lat",
                                    "mean_a", "miss_feasible", "dev", "dev_bound"]}

    # ---------------- radio
    def _rates(self, x, fading=True, shadow=True):
        c = self.c
        N = len(x)
        y = self.lane * c.lane_w + c.rsu_off
        dx = np.abs(x[:, None] - self.rsu_x[None, :])
        dx = np.minimum(dx, c.road_len - dx)
        r = np.argmin(dx, 1)
        d = np.sqrt(dx[np.arange(N), r] ** 2 + y ** 2)
        pl = 128.1 + 37.6 * np.log10(np.maximum(d, 10) / 1000.)
        if shadow:
            pl = pl + self.rng.normal(0, c.shadow_db, N)
        gain = 10 ** (-pl / 10)
        if fading:
            gain = gain * self.rng.exponential(1.0, N)
        n_assoc = np.bincount(r, minlength=len(self.rsu_x))[r]
        W = c.B_total / n_assoc
        noise = 10 ** ((-174 + c.nf_db) / 10) / 1000 * W
        snr = c.p_tx * gain / noise
        return W * np.log2(1 + snr), 10 * np.log10(snr + 1e-30) < c.snr_min_db, r

    # ---------------- digital twin
    def dt_predict(self):
        c = self.c
        if c.use_dt:
            f_hat = self.dt_f
            x_hat = (self.dt_x + self.dt_v * c.T_max) % c.road_len
            rate_hat, _, _ = self._rates(x_hat, fading=False, shadow=False)
            rate_hat = rate_hat * c.dt_margin
        else:                                   # nominal values registered at onboarding
            f_hat = np.full(c.N, (c.f_lo + c.f_hi) / 2)
            rate_hat = np.full(c.N, 20e6)
        return f_hat, rate_hat, c.C * c.batch / f_hat, self.M / np.maximum(rate_hat, 1e3)

    def feasible_steps(self, tau):
        """Eq. (13), corrected: a_i = 0 when the DT predicts the deadline cannot be met."""
        c = self.c
        f_hat, rate_hat, t_step, t_com = self.dt_predict()
        if not c.use_dt:
            return np.full(c.N, tau, dtype=int)
        room = c.T_max - t_com
        if c.feas_rule == "v1":          # rule of the submitted version: at least one step
            return np.minimum(tau, np.maximum(np.floor(room / t_step), 1)).astype(int)
        a = np.where(room <= 0, 0, np.floor(np.maximum(room, 0) / t_step))
        return np.minimum(tau, np.maximum(a, 0)).astype(int)

    def predicted_energy(self):
        c = self.c
        f_hat, rate_hat, t_step, t_com = self.dt_predict()
        out = []
        for tau in c.actions:
            a = self.feasible_steps(tau)
            up = (a > 0).astype(float)
            out.append(float((a * c.kappa * c.C * c.batch * f_hat ** 2).sum()
                             + (up * c.p_tx * self.M / np.maximum(rate_hat, 1e3)).sum()))
        return np.array(out)

    # ---------------- controller state
    def state(self):
        c = self.c
        f_hat, rate_hat, t_step, t_com = self.dt_predict()
        e_hat = self.predicted_energy() / self.E_bar
        r = self.alpha / (self.alpha + self.beta)
        oh = np.zeros(len(c.actions)); oh[self.prev_a] = 1
        s = np.array([self.loss / self.loss0,
                      self.acc,
                      (self.log["loss"][-2] - self.loss) if len(self.log["loss"]) > 1 else 0.,
                      self.Q / self.E_bar,
                      np.log10(np.mean(rate_hat)) - 7,
                      np.mean(f_hat) / 1e9 - 1.5,
                      float(np.mean(r < c.trust_th)),
                      self.t / c.T], dtype=np.float32)
        return np.concatenate([s, np.minimum(e_hat, 5.0), oh]).astype(np.float32)

    def influence(self, D):
        """Validation-loss change of each candidate update, evaluated in one batched pass."""
        c = self.c
        n = min(c.screen_n, len(self.yv))
        X = self.Xv[:n]; y = self.yv[:n]
        K = D.shape[0]
        with torch.no_grad():
            W = self.w.view(1, -1) + D
            lo = self.net.forward(W, X.unsqueeze(0).expand(K, -1, -1))
            li = torch.nn.functional.cross_entropy(
                lo.reshape(-1, self.net.n_cls), y.repeat(K), reduction="none").view(K, n).mean(1)
            l0 = torch.nn.functional.cross_entropy(
                self.net.forward(self.w.view(1, -1), X.unsqueeze(0))[0], y).item()
        return (li - l0).numpy()

    # ---------------- attacks
    def _poison(self, D, a, ids_honest_mean=None):
        """Replace the Byzantine rows of D in place."""
        c = self.c
        b = torch.from_numpy(self.byz)
        nb = int(b.sum())
        if nb == 0:
            return D
        if c.attack == "signflip":
            D[b] = -3.0 * D[b]
        elif c.attack == "gaussian":
            D[b] = torch.randn(nb, D.shape[1], generator=self.g) * D[~b].std() * 3
        elif c.attack == "lazy":
            D[b] = torch.randn(nb, D.shape[1], generator=self.g) * 1e-4
        elif c.attack in ("adaptive", "adaptive_collude", "adaptive_max"):
            # Threshold-aware: keep cos(Delta, honest direction) ~ adapt_cos > c_min and the
            # per-step norm at the honest scale, while injecting a malicious component.
            H = D[b].clone()                                   # honest updates of the attackers
            hn = H / (H.norm(dim=1, keepdim=True) + 1e-12)
            if c.attack == "adaptive_collude":                 # one shared malicious direction
                m = torch.randn(1, D.shape[1], generator=self.g).repeat(nb, 1)
            elif c.attack == "adaptive_max":                   # persistent direction, boundary-maximal
                if not hasattr(self, "_mdir"):
                    self._mdir = torch.randn(nb, D.shape[1], generator=self.g)
                m = self._mdir.clone()
            else:
                m = torch.randn(nb, D.shape[1], generator=self.g)
            m = m - (m * hn).sum(1, keepdim=True) * hn          # orthogonal component
            m = m / (m.norm(dim=1, keepdim=True) + 1e-12)
            ct = (c.cos_th + 0.05) if c.attack == "adaptive_max" else c.adapt_cos
            dirn = ct * hn + math.sqrt(max(1 - ct ** 2, 0.)) * m
            amp = (0.95 * c.norm_hi) if c.attack == "adaptive_max" else c.adapt_scale
            scale = (torch.from_numpy(np.maximum(a[self.byz], 1)).float().view(-1, 1)
                     * self._honest_step_norm() * amp)
            D[b] = -dirn * scale                                # points away from consensus, same size
            if c.attack == "adaptive_collude":
                D[b] = D[b].mean(0, keepdim=True).repeat(nb, 1)
        elif c.attack == "collude":
            u = torch.randn(1, D.shape[1], generator=self.g)
            u = u / u.norm()
            scale = float(torch.from_numpy(np.maximum(a[self.byz], 1)).float().mean()) * self._honest_step_norm()
            D[b] = u.repeat(nb, 1) * scale
        return D

    def _honest_step_norm(self):
        """Running estimate of the per-step update norm (what an attacker can observe)."""
        return getattr(self, "_hsn", 0.05)

    # ---------------- one round
    def step(self, a_idx, timing=False):
        c = self.c
        N = c.N
        t0 = time.perf_counter()
        tau = c.actions[a_idx]
        td = time.perf_counter()
        a = self.feasible_steps(tau)
        self.timers["dt"] += time.perf_counter() - td
        part = a > 0                                     # predicted-feasible participants

        rate, outage, _ = self._rates(self.x, fading=True)
        t_step = c.C * c.batch / self.f
        lat = np.where(part, a * t_step + self.M / np.maximum(rate, 1e3), 0.0)
        Ecmp = a * c.kappa * c.C * c.batch * self.f ** 2
        Ecom = np.where(part, c.p_tx * self.M / np.maximum(rate, 1e3), 0.0)
        if c.attack == "lazy":
            Ecmp[self.byz] = 0.

        tt = time.perf_counter()
        W0 = self.w.view(1, -1).expand(N, -1).contiguous()
        prox = c.prox_mu if c.agg == "fedprox" else 0.0
        Wl = self.net.local_train(W0, self.Xs, self.ys, a, c.lr, c.batch, self.g, prox)
        Dl = Wl - W0
        self.timers["train"] += time.perf_counter() - tt
        hon = (~self.byz) & part
        if hon.any():
            self._hsn = float((Dl[torch.from_numpy(hon)].norm(dim=1)
                               / torch.from_numpy(np.maximum(a[hon], 1)).float()).median())
        Dl = self._poison(Dl, a)

        on_time = part & (lat <= c.T_max) & (~outage)
        late = part & (lat > c.T_max) & (lat <= 2 * c.T_max) & (~outage)

        ids, deltas, stal = [], [], []
        for i in np.where(on_time)[0]:
            ids.append(i); deltas.append(Dl[i]); stal.append(0)
        for (i, d, dl, ai) in self.pending:
            if c.use_stale:
                ids.append(i); deltas.append(d); stal.append(dl)
        a_used = {i: a[i] for i in range(N)}
        for (i, d, dl, ai) in self.pending:
            a_used[i] = ai                                    # steps the stale update was made with
        self.pending = [(i, Dl[i].clone(), 1, a[i]) for i in np.where(late)[0]]

        excl_tp = excl_fp = fn = 0
        if len(ids) > 0:
            D = torch.stack(deltas)
            ids = np.array(ids); stal = np.array(stal)
            nw = torch.full((len(ids),), float(c.n_per))
            sw = torch.from_numpy((1 + stal) ** (-c.stale_lam)).float() if c.use_stale else torch.ones(len(ids))
            ta = time.perf_counter()
            if c.agg in ("fedavg", "fedprox"):
                upd = agg_mean(D, nw * sw)
            elif c.agg == "median":
                upd = agg_median(D)
            elif c.agg == "trmean":
                upd = agg_trmean(D)
            elif c.agg == "krum":
                upd = agg_krum(D)
            elif c.agg == "fltrust":
                ref = self.net.local_train(self.w.view(1, -1), self.Xv.unsqueeze(0), self.yv.unsqueeze(0),
                                           [max(int(np.median(a[part])) if part.any() else 1, 1)],
                                           c.lr, c.batch, self.g)[0] - self.w
                upd = agg_fltrust(D, ref)
            elif c.agg in ("ours", "notrust"):
                if c.agg == "ours":
                    tr = time.perf_counter()
                    med = D.median(0).values
                    cs = torch.nn.functional.cosine_similarity(D, med.view(1, -1), dim=1).numpy()
                    steps_used = np.array([max(a_used[i], 1) for i in ids], dtype=float)
                    pn = (D.norm(dim=1).numpy() / steps_used)
                    nr = pn / (np.median(pn) + 1e-12)
                    ok = (cs > c.cos_th) & (nr > c.norm_lo) & (nr < c.norm_hi)
                    if c.use_loss_screen and len(ids) >= 4:
                        dl = self.influence(D)
                        med = np.median(dl)
                        mad = np.median(np.abs(dl - med)) + 1e-12
                        ok = ok & (dl <= med + c.screen_c * 1.4826 * mad)
                        self._last_dl = dl
                    self._last_obs = (ids.copy(), cs.copy(), nr.copy(), ok.copy())
                    for j, i in enumerate(ids):
                        self.alpha[i] = c.forget * self.alpha[i] + float(ok[j])
                        self.beta[i] = c.forget * self.beta[i] + float(not ok[j])
                    rep = self.alpha[ids] / (self.alpha[ids] + self.beta[ids])
                    keep = rep >= c.trust_th
                    excl = ~keep
                    excl_tp = int((excl & self.byz[ids]).sum()); excl_fp = int((excl & ~self.byz[ids]).sum())
                    fn = int((keep & self.byz[ids]).sum())
                    tw = torch.from_numpy(rep * keep).float()
                    self.timers["trust"] += time.perf_counter() - tr
                else:
                    tw = torch.ones(len(ids))
                wts = nw * sw * tw
                upd = agg_mean(D, wts) if wts.sum() > 0 else torch.zeros_like(self.w)
                hmask = torch.from_numpy(~self.byz[ids])
                if wts.sum() > 0 and hmask.any() and (wts * hmask).sum() > 0:
                    upd_h = agg_mean(D[hmask], wts[hmask])
                    self.log["dev"].append(float((upd - upd_h).norm()))
                    wB = float((wts * (~hmask)).sum()); wH = float((wts * hmask).sum())
                    steps_u = torch.from_numpy(np.array([max(a_used[i], 1) for i in ids], dtype=np.float32))
                    sbar = float(np.median(pn)) if "pn" in dir() else self._hsn
                    self.log["dev_bound"].append(2 * wB / max(wH + wB, 1e-9) * c.norm_hi * float(steps_u.max()) * sbar)
            else:
                raise ValueError(c.agg)
            self.w = self.w + upd
            self.timers["agg"] += time.perf_counter() - ta

        if c.use_dt:
            self.dt_f = self.f * (1 + self.rng.normal(0, c.dt_noise, N))
            self.dt_x = (self.x + self.rng.normal(0, 5, N)) % c.road_len
            self.dt_v = self.v + self.rng.normal(0, 0.5, N)

        E_cmp_t = float(Ecmp.sum()); E_com_t = float(Ecom[~outage].sum())
        E_t = E_cmp_t + E_com_t
        Q_prev = self.Q
        self.Q = max(self.Q + E_t - self.E_bar, 0.0)

        prev_loss = self.loss
        self.loss, self.acc = self.net.evaluate(self.w, self.Xv, self.yv)
        if not np.isfinite(self.loss):
            self.loss = 10.0
        d_prog = math.log(max(prev_loss, 1e-6)) - math.log(max(self.loss, 1e-6))
        steps_done = max(float(a.sum()), 1.0)
        self.prog_ema = d_prog / steps_done if self.prog_ema is None else 0.7 * self.prog_ema + 0.3 * d_prog / steps_done

        self.v = np.clip(c.v_rho * self.v + (1 - c.v_rho) * c.v_mean
                         + self.rng.normal(0, c.v_std * math.sqrt(1 - c.v_rho ** 2), N), 5, 40)
        self.x = (self.x + self.v * c.T_max) % c.road_len
        self.f = np.clip(self.f_bar + c.f_rho * (self.f - self.f_bar)
                         + self.rng.normal(0, c.f_std * self.f_bar, N), c.f_lo * 0.5, c.f_hi)

        self.t += 1
        self.prev_a = a_idx
        L = self.log
        L["acc"].append(self.acc); L["loss"].append(self.loss); L["energy"].append(E_t)
        L["Ecmp"].append(E_cmp_t); L["Ecom"].append(E_com_t); L["Q"].append(self.Q)
        L["action"].append(tau); L["mean_a"].append(float(a.mean()))
        L["miss"].append(float(np.mean(lat > c.T_max)))
        L["miss_feasible"].append(float(np.mean(lat[part] > c.T_max)) if part.any() else 0.0)
        L["skipped"].append(float(np.mean(~part))); L["part"].append(float(np.mean(part)))
        L["lost"].append(float(np.mean(outage)))
        L["excl_tp"].append(excl_tp); L["excl_fp"].append(excl_fp); L["fn"].append(fn)
        L["lat"].append(float(np.minimum(lat, 2 * c.T_max).max()))
        self.trust_hist.append((self.alpha / (self.alpha + self.beta)).copy())

        reward = c.V * d_prog - (Q_prev / self.E_bar) * (E_t / self.E_bar)
        self.timers["total"] += time.perf_counter() - t0
        return self.state(), reward, self.t >= c.T

    def test_accuracy(self):
        return self.net.evaluate(self.w, self.Xte, self.yte)


# ----------------------------------------------------------------- DQN
class QNet(torch.nn.Module):
    def __init__(self, s_dim, n_a, h=64):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(s_dim, h), torch.nn.ReLU(),
                                     torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, n_a))

    def forward(self, s):
        return self.f(s)


class DQNAgent:
    def __init__(self, s_dim, n_a, seed=0, lr=1e-3, gamma=0.95, buf=20000, bs=64, sync=100):
        torch.manual_seed(seed)
        self.q = QNet(s_dim, n_a); self.qt = QNet(s_dim, n_a); self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.bs, self.sync, self.n_a = gamma, bs, sync, n_a
        self.buf = []; self.cap = buf; self.ptr = 0; self.steps = 0
        self.rng = np.random.default_rng(seed)

    def act(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_a))
        with torch.no_grad():
            return int(self.q(torch.from_numpy(s).view(1, -1)).argmax())

    def push(self, *tr):
        if len(self.buf) < self.cap:
            self.buf.append(tr)
        else:
            self.buf[self.ptr] = tr
        self.ptr = (self.ptr + 1) % self.cap

    def learn(self):
        if len(self.buf) < 500:
            return None
        idx = self.rng.integers(0, len(self.buf), self.bs)
        s, a, r, s2, d = zip(*[self.buf[i] for i in idx])
        s = torch.from_numpy(np.stack(s)); s2 = torch.from_numpy(np.stack(s2))
        a = torch.tensor(a); r = torch.tensor(r, dtype=torch.float32); d = torch.tensor(d, dtype=torch.float32)
        with torch.no_grad():
            a2 = self.q(s2).argmax(1)
            y = r + self.gamma * (1 - d) * self.qt(s2).gather(1, a2.view(-1, 1)).squeeze(1)
        qv = self.q(s).gather(1, a.view(-1, 1)).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(qv, y)
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.)
        self.opt.step()
        self.steps += 1
        if self.steps % self.sync == 0:
            self.qt.load_state_dict(self.q.state_dict())
        return loss.item()


# ----------------------------------------------------------------- episode driver
def choose_action(policy, env, cfg, agent, eps, prng):
    """Controllers: 'dqn', 'fixed:<k>', 'random', 'greedy', 'lyapunov', 'threshold'."""
    if policy == "dqn":
        return agent.act(env.state(), eps)
    if policy.startswith("fixed:"):
        return int(policy.split(":")[1])
    if policy == "random":
        return int(prng.integers(len(cfg.actions)))
    Epred = env.predicted_energy()
    if policy == "greedy":                       # largest level whose predicted energy fits
        k = 0
        for i, E in enumerate(Epred):
            if E <= env.E_bar:
                k = i
        return k
    if policy == "lyapunov":                     # one-step drift-plus-penalty with DT estimates
        prog = env.prog_ema if env.prog_ema is not None else 1e-3
        best, bk = -1e18, 0
        for i, tau in enumerate(cfg.actions):
            steps = float(env.feasible_steps(tau).sum())
            val = cfg.V * prog * steps - (env.Q / env.E_bar) * (Epred[i] / env.E_bar)
            if val > best:
                best, bk = val, i
        return bk
    if policy == "threshold":                    # bang-bang queue tracker
        if env.Q > 0:
            return 0
        k = 0
        for i, E in enumerate(Epred):
            if E <= env.E_bar:
                k = i
        return k
    raise ValueError(policy)


def run_episode(cfg, seed, policy, agent=None, eps=0.0, train=False, data_seed=0):
    env = VehEnv(cfg, seed, data_seed)
    s = env.state()
    tot_r = 0.
    prng = np.random.default_rng(seed + 77)
    while True:
        a = choose_action(policy, env, cfg, agent, eps, prng)
        s2, r, done = env.step(a)
        tot_r += r
        if train:
            agent.push(s, a, r, s2, float(done))
            agent.learn()
        s = s2
        if done:
            break
    return env, tot_r
