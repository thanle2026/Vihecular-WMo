"""Experiment driver (v2). Each job writes one JSON file under results2/runs/."""
import os, sys, json, time, numpy as np
os.environ.setdefault("NTH", "1")
import torch
from multiprocessing import Pool
from vfl import *

OUT = "results2"
os.makedirs(f"{OUT}/runs", exist_ok=True)
ATTACKS = ["signflip", "gaussian", "labelflip", "lazy", "adaptive", "collude", "adaptive_collude"]
AGGS = ["fedavg", "fedprox", "krum", "median", "trmean", "fltrust", "ours"]
CTRLS = ["fixed:0", "fixed:1", "fixed:2", "fixed:3", "fixed:4", "random", "greedy", "threshold", "lyapunov", "dqn"]
SEEDS10 = tuple(range(100, 110))
SEEDS5 = tuple(range(100, 105))
SEEDS3 = tuple(range(100, 103))


def summarize(env, t0):
    L = env.log
    te_loss, te_acc = env.net.evaluate(env.w, env.Xte, env.yte)
    tr = np.array(env.trust_hist)
    det = []
    for i in np.where(env.byz)[0]:
        below = np.where(tr[:, i] < env.c.trust_th)[0]
        det.append(int(below[0]) + 1 if len(below) else -1)
    return dict(test_acc=te_acc, test_loss=te_loss, val_acc=L["acc"], val_loss=L["loss"],
                energy=L["energy"], Ecmp=L["Ecmp"], Ecom=L["Ecom"], Q=L["Q"], action=L["action"],
                mean_a=L["mean_a"], miss=L["miss"], miss_feasible=L["miss_feasible"],
                skipped=L["skipped"], part=L["part"], lost=L["lost"],
                excl_tp=L["excl_tp"], excl_fp=L["excl_fp"], fn=L["fn"],
                dev=L["dev"], dev_bound=L["dev_bound"],
                E_bar=env.E_bar, E_max=env.E_max, E_total=float(np.sum(L["energy"])),
                Q_final=L["Q"][-1], Q_max=float(np.max(L["Q"])), det_rounds=det,
                n_byz=int(env.byz.sum()), byz=env.byz.tolist(),
                trust_final=tr[-1].tolist(),
                trust_curve_h=tr[:, ~env.byz].mean(1).tolist(),
                trust_curve_b=(tr[:, env.byz].mean(1).tolist() if env.byz.any() else []),
                timers=env.timers, P=env.net.P, M=env.M,
                sec_per_round=(time.time() - t0) / env.c.T)


AGENTS = {}


def _agent(tag=""):
    if tag not in AGENTS:
        cfg = Cfg()
        a = DQNAgent(8 + 2 * len(cfg.actions), len(cfg.actions))
        a.q.load_state_dict(torch.load(f"{OUT}/dqn{tag}.pt"))
        AGENTS[tag] = a
    return AGENTS[tag]


def job(args):
    name, kw, seed, policy = args
    path = f"{OUT}/runs/{name}__s{seed}.json"
    if os.path.exists(path):
        return path
    cfg = Cfg(**kw)
    t0 = time.time()
    agent = None
    if policy.startswith("dqn"):
        agent = _agent(policy[3:]); policy = "dqn"
    env, R = run_episode(cfg, seed, policy, agent=agent, eps=0.0)
    d = summarize(env, t0); d.update(name=name, seed=seed, policy=policy, cfg=kw, ret=R)
    json.dump(d, open(path, "w"))
    return path


# ------------------------------------------------------------------ training
def train_dqn(n_ep=120, seed=0, V=40.0, tag=""):
    cfg0 = Cfg()
    agent = DQNAgent(8 + 2 * len(cfg0.actions), len(cfg0.actions), seed=seed)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(n_ep):
        atk = rng.choice(["none"] + ATTACKS)
        rho = float(rng.choice([0.1, 0.2, 0.3]))
        bf = float(rng.choice([0.3, 0.4, 0.5, 0.6, 0.7]))
        cfg = Cfg(attack=atk, rho=rho if atk != "none" else 0.0, budget_frac=bf, V=V)
        eps = max(0.05, 1.0 - ep / (0.6 * n_ep))
        t0 = time.time()
        env, R = run_episode(cfg, 10_000 + ep, "dqn", agent=agent, eps=eps, train=True, data_seed=ep % 5)
        hist.append(dict(ep=ep, ret=R, eps=eps, acc=env.acc, E=float(np.sum(env.log["energy"])),
                         Ebar=env.E_bar * cfg.T, attack=atk, rho=rho, budget_frac=bf,
                         mean_tau=float(np.mean(env.log["action"]))))
        print(f"ep {ep} ret {R:.1f} acc {env.acc:.3f} E/Eb {hist[-1]['E']/hist[-1]['Ebar']:.2f} "
              f"tau {hist[-1]['mean_tau']:.1f} eps {eps:.2f} {time.time()-t0:.1f}s", flush=True)
        if ep % 10 == 9:
            torch.save(agent.q.state_dict(), f"{OUT}/dqn{tag}.pt"); json.dump(hist, open(f"{OUT}/dqn_train{tag}.json", "w"))
    torch.save(agent.q.state_dict(), f"{OUT}/dqn{tag}.pt"); json.dump(hist, open(f"{OUT}/dqn_train{tag}.json", "w"))


# ------------------------------------------------------------------ job sets
def jobs_feasibility():
    J = []
    for model, N, tmax, seeds in [("mlp_big", 20, 2.0, SEEDS3), ("mlp_big", 40, 2.0, SEEDS3),
                                  ("mlp_big", 40, 1.0, SEEDS3), ("mlp_big", 40, 0.75, SEEDS3),
                                  ("mlp", 40, 0.5, SEEDS5)]:
        for s in seeds:
            for rule in ["v1", "corrected"]:
                J.append((f"feas_{model}_{N}_{tmax}_{rule}",
                          dict(model=model, N=N, T_max=tmax, T=30, feas_rule=rule,
                               attack="adaptive", rho=0.2), s, "fixed:2"))
    return J


def jobs_robust():
    J = []
    for s in SEEDS5:
        for agg in AGGS:
            J.append((f"rob_{agg}_none_0", dict(agg=agg), s, "fixed:2"))
            for atk in ATTACKS:
                for rho in [0.1, 0.2, 0.3]:
                    J.append((f"rob_{agg}_{atk}_{rho}", dict(agg=agg, attack=atk, rho=rho), s, "fixed:2"))
    return J


def jobs_highrho():
    J = []
    for s in SEEDS3:
        for agg in ["ours", "median", "trmean", "fltrust"]:
            for atk in ["signflip", "adaptive", "adaptive_collude"]:
                for rho in [0.35, 0.4, 0.45, 0.5]:
                    J.append((f"hr_{agg}_{atk}_{rho}", dict(agg=agg, attack=atk, rho=rho), s, "fixed:2"))
    return J


def jobs_control():
    J = []
    for s in SEEDS10:
        for p in CTRLS:
            for atk, rho in [("none", 0.0), ("adaptive", 0.2)]:
                J.append((f"ctl_{p.replace(':','')}_{atk}", dict(attack=atk, rho=rho), s, p))
    for s in SEEDS5:
        for p in CTRLS:
            for bf in [0.3, 0.7]:
                J.append((f"bud_{bf}_{p.replace(':','')}", dict(attack="adaptive", rho=0.2, budget_frac=bf), s, p))
    return J


def jobs_vsweep():
    return [(f"vs_V{v}", dict(attack="adaptive", rho=0.2, V=float(v)), s, f"dqn_V{v}")
            for s in SEEDS5 for v in [10, 160]]


def jobs_long():
    return [(f"long_{p.replace(':','')}", dict(T=200, attack="adaptive", rho=0.2), s, p)
            for s in SEEDS5 for p in ["fixed:2", "greedy", "lyapunov", "dqn"]]


def jobs_ablation():
    J = []
    base = dict(attack="adaptive", rho=0.2)
    for s in SEEDS5:
        for dt in [True, False]:
            for trust in ["ours", "notrust"]:
                for st in [True, False]:
                    J.append((f"abl_dt{int(dt)}_tr{int(trust=='ours')}_st{int(st)}",
                              dict(base, use_dt=dt, agg=trust, use_stale=st), s, "dqn"))
    for s in SEEDS3:
        for a in [2, 3, 4]:
            for dt in [True, False]:
                J.append((f"dtfix_{a}_{'dt' if dt else 'nodt'}", dict(base, use_dt=dt), s, f"fixed:{a}"))
    return J


def jobs_sens():
    J = []
    base = dict(attack="adaptive", rho=0.2)
    for s in SEEDS3:
        for sg in [0.0, 0.1, 0.2, 0.4]:
            J.append((f"dtn_{sg}", dict(base, dt_noise=sg), s, "dqn"))
        for v in [10, 30]:
            J.append((f"speed_{v}", dict(base, v_mean=v), s, "dqn"))
            J.append((f"speed_{v}_nodt", dict(base, v_mean=v, use_dt=False), s, "dqn"))
        for N in [10, 40, 80]:
            J.append((f"scal_{N}_dqn", dict(base, N=N), s, "dqn"))
            J.append((f"scal_{N}_fedavg", dict(base, N=N, agg="fedavg"), s, "fixed:2"))
        J.append(("scal_20_fedavg", dict(base, agg="fedavg"), s, "fixed:2"))
    for s in SEEDS3:
        for nh in [1.2, 1.5, 3.0]:
            J.append((f"nmax_{nh}", dict(base, norm_hi=nh), s, "dqn"))
        for nh in [1.2, 1.5, 2.0, 3.0]:
            J.append((f"nmax_clean_{nh}", dict(attack="none", rho=0.0, norm_hi=nh), s, "dqn"))
    for s in SEEDS3[:2]:
        J.append(("scal_200_dqn", dict(base, N=200, T=30), s, "dqn"))
        J.append(("scal_200_fedavg", dict(base, N=200, T=30, agg="fedavg"), s, "fixed:2"))
    return J


def jobs_har():
    J = []
    for s in SEEDS5:
        for p in ["fixed:2", "greedy", "lyapunov", "dqn"]:
            for atk, rho in [("none", 0.0), ("adaptive", 0.2)]:
                J.append((f"har_ctl_{p.replace(':','')}_{atk}",
                          dict(task="har", model="mlp_har", attack=atk, rho=rho), s, p))
    for s in SEEDS3:
        for agg in AGGS:
            for atk in ["signflip", "adaptive"]:
                J.append((f"har_rob_{agg}_{atk}",
                          dict(task="har", model="mlp_har", agg=agg, attack=atk, rho=0.2), s, "fixed:2"))
    return J


def jobs_cnn():
    J = []
    for s in SEEDS3:
        for p in ["fixed:2", "greedy", "dqn"]:
            J.append((f"cnn_ctl_{p.replace(':','')}", dict(task="fmnist", model="cnn", T=30,
                                                           attack="adaptive", rho=0.2), s, p))
        for agg in ["fedavg", "median", "ours"]:
            J.append((f"cnn_rob_{agg}", dict(task="fmnist", model="cnn", T=30, agg=agg,
                                             attack="adaptive", rho=0.2), s, "fixed:2"))
    return J


def jobs_nmax():
    """Magnitude threshold as a security parameter, under the boundary-maximal attack."""
    J = []
    for s in SEEDS3:
        for nh in [1.2, 1.5, 2.0, 3.0]:
            J.append((f"nmaxb_{nh}", dict(attack="adaptive_max", rho=0.3, norm_hi=nh), s, "dqn"))
            J.append((f"nmax_clean_{nh}", dict(attack="none", rho=0.0, norm_hi=nh), s, "dqn"))
    return J


def jobs_abl2():
    """Factorial ablation under a damaging (non-adaptive) attack, where trust matters."""
    J = []
    base = dict(attack="signflip", rho=0.2)
    for s in SEEDS5:
        for dt in [True, False]:
            for trust in ["ours", "notrust"]:
                for st in [True, False]:
                    J.append((f"abl2_dt{int(dt)}_tr{int(trust=='ours')}_st{int(st)}",
                              dict(base, use_dt=dt, agg=trust, use_stale=st), s, "dqn"))
    return J


def jobs_extra():
    """Boundary-maximal adaptive attack: the worst case the trust thresholds admit."""
    J = []
    for s in SEEDS5:
        for agg in AGGS:
            for rho in [0.1, 0.2, 0.3]:
                J.append((f"rob_{agg}_adaptive_max_{rho}", dict(agg=agg, attack="adaptive_max", rho=rho), s, "fixed:2"))
    for s in SEEDS3:
        for agg in ["ours", "median", "trmean", "fltrust", "fedavg"]:
            for rho in [0.35, 0.4, 0.45, 0.5]:
                J.append((f"hr_{agg}_adaptive_max_{rho}", dict(agg=agg, attack="adaptive_max", rho=rho), s, "fixed:2"))
        for nh in [1.2, 1.5, 2.0, 3.0]:
            J.append((f"nmaxb_{nh}", dict(attack="adaptive_max", rho=0.3, norm_hi=nh), s, "dqn"))
    for s in SEEDS5:
        for p in ["fixed:2", "greedy", "lyapunov", "dqn"]:
            J.append((f"ctlb_{p.replace(':','')}", dict(attack="adaptive_max", rho=0.3), s, p))
    return J


SETS = dict(extra=jobs_extra, abl2=jobs_abl2, nmax=jobs_nmax, feasibility=jobs_feasibility, robust=jobs_robust, highrho=jobs_highrho, control=jobs_control,
            vsweep=jobs_vsweep, long=jobs_long, ablation=jobs_ablation, sens=jobs_sens, har=jobs_har, cnn=jobs_cnn)


def run_pool(J, procs=int(os.environ.get("PROCS", "2"))):
    t0 = time.time()
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(job, J)):
            if i % 10 == 0 or i == len(J) - 1:
                el = time.time() - t0
                print(f"{i+1}/{len(J)} {el/60:.1f} min elapsed, eta {el/(i+1)*(len(J)-i-1)/60:.1f} min", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "train":
        train_dqn(int(sys.argv[2]) if len(sys.argv) > 2 else 120)
    elif what == "trainV":
        V = float(sys.argv[2]); train_dqn(100, 0, V, f"_V{int(V)}")
    elif what == "all":
        for k in ["control", "robust", "ablation", "har", "sens", "highrho", "long", "cnn"]:
            print(f"=== {k}", flush=True); run_pool(SETS[k]())
    else:
        run_pool(SETS[what]())
