"""Centralized (pooled-data) and local-only (non-cooperative) reference points."""
import os, json, numpy as np
os.environ.setdefault("NTH", "2")
import torch
from vfl import *

out = {}
for seed in [100, 101, 102]:
    cfg = Cfg()
    env = VehEnv(cfg, seed)
    g = torch.Generator().manual_seed(seed)
    net = env.net
    Xp = env.Xs.reshape(1, -1, env.Xs.shape[2]); yp = env.ys.reshape(1, -1)
    w0 = net.init(g).view(1, -1)
    w1 = net.local_train(w0, Xp, yp, [1000], cfg.lr, cfg.batch, g)
    w2 = net.local_train(w1, Xp, yp, [4000], cfg.lr, cfg.batch, g)
    c1 = net.evaluate(w1[0], env.Xte, env.yte)[1]; c2 = net.evaluate(w2[0], env.Xte, env.yte)[1]
    W0 = net.init(g).view(1, -1).expand(cfg.N, -1).contiguous()
    Wl = net.local_train(W0, env.Xs, env.ys, [1000] * cfg.N, cfg.lr, cfg.batch, g)
    accs = [net.evaluate(Wl[i], env.Xte, env.yte)[1] for i in range(cfg.N)]
    out[seed] = dict(central_1000=c1, central_5000=c2, local_mean=float(np.mean(accs)),
                     local_min=float(np.min(accs)), local_max=float(np.max(accs)))
    print(seed, out[seed], flush=True)
json.dump(out, open("results2/reference.json", "w"), indent=1)
