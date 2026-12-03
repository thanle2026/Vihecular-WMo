"""Observation-level statistics of the trust module (R1.3, R2, R4.4).

Logs every binary observation o_u so that we can estimate the honest/Byzantine pass
probabilities, their confidence intervals, false-positive / false-negative rates and
detection rounds, for several forgetting factors, attacks and heterogeneity levels.
"""
import os, json, numpy as np
os.environ.setdefault("NTH", "1")
from multiprocessing import Pool
from vfl import *

OUT = "results2"
os.makedirs(OUT, exist_ok=True)
ATTACKS = ["signflip", "gaussian", "labelflip", "lazy", "adaptive", "collude", "adaptive_collude"]


def one(args):
    forget, atk, alpha, seed = args
    cfg = Cfg(attack=atk, rho=0.2, forget=forget, dir_alpha=alpha)
    env = VehEnv(cfg, seed)
    obs = []
    for t in range(cfg.T):
        env.step(2)
        ids, cs, nr, ok = env._last_obs
        for i, o, c_, n_ in zip(ids, ok, cs, nr):
            obs.append((t + 1, int(i), int(env.byz[i]), int(o), float(c_), float(n_)))
    tr = np.array(env.trust_hist)
    det = [int(np.where(tr[:, i] < cfg.trust_th)[0][0]) + 1 if (tr[:, i] < cfg.trust_th).any() else -1
           for i in np.where(env.byz)[0]]
    o = np.array([(r[2], r[3]) for r in obs])
    hon, byz = o[o[:, 0] == 0, 1], o[o[:, 0] == 1, 1]
    # vehicle-round level errors from the reputation scores
    fe = float((tr[:, ~env.byz] < cfg.trust_th).mean())          # honest wrongly excluded
    fn = float((tr[:, env.byz] >= cfg.trust_th).mean()) if env.byz.any() else 0.0
    return dict(forget=forget, attack=atk, dir_alpha=alpha, seed=seed,
                p_h=float(hon.mean()), p_b=float(byz.mean()) if len(byz) else 0.0,
                n_h=int(len(hon)), n_b=int(len(byz)), det=det, fe=fe, fn=fn,
                test_acc=env.net.evaluate(env.w, env.Xte, env.yte)[1],
                cos_h=[float(np.percentile([r[4] for r in obs if r[2] == 0], q)) for q in (1, 50, 99)],
                nr_h=[float(np.percentile([r[5] for r in obs if r[2] == 0], q)) for q in (1, 50, 99)])


if __name__ == "__main__":
    J = [(f, a, 0.5, s) for f in (0.9, 1.0) for a in ATTACKS for s in range(100, 105)]
    J += [(0.9, a, al, s) for a in ("adaptive", "signflip") for al in (0.1, 5.0) for s in range(100, 103)]
    J += [(0.9, "none", al, s) for al in (0.1, 0.5, 5.0) for s in range(100, 103)]
    with Pool(int(os.environ.get("PROCS", "2"))) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(one, J)):
            res.append(r)
            if i % 10 == 0:
                print(i + 1, "/", len(J), flush=True)
    json.dump(res, open(f"{OUT}/trust.json", "w"), indent=1)
