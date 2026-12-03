"""Analysis for the revised manuscript: tables, figures and \Res macros from results2/.

Reports means with 95% confidence intervals (t-distribution over seeds) and paired
Wilcoxon tests for the headline comparisons (review point R4.9).
"""
import json, glob, os, itertools, numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, P = "results2", "../manuscript"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": .3,
                     "legend.fontsize": 6.5, "figure.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 1.2})
MAC = {}
AGG_LBL = dict(fedavg="FedAvg", fedprox="FedProx", krum="Krum", median="Median",
               trmean="Trimmed mean", fltrust="FLTrust", ours="Ours (trust)")
ATK_LBL = dict(signflip="Sign-flip", gaussian="Gaussian", labelflip="Label-flip", lazy="Lazy",
               adaptive="Adaptive", collude="Colluding", adaptive_collude="Adapt.+collude")
CTL_LBL = [("fixed0", r"Fixed $\tau{=}5$"), ("fixed1", r"Fixed $\tau{=}10$"), ("fixed2", r"Fixed $\tau{=}20$"),
           ("fixed3", r"Fixed $\tau{=}30$"), ("fixed4", r"Fixed $\tau{=}40$"), ("random", "Random"),
           ("threshold", "Queue bang-bang"), ("greedy", "Greedy-DT"), ("lyapunov", "Lyapunov-greedy"),
           ("dqn", "Double DQN (ours)")]


def load(prefix=""):
    out = {}
    for f in glob.glob(f"{R}/runs/{prefix}*.json"):
        d = json.load(open(f))
        out.setdefault(d["name"], []).append(d)
    for v in out.values():
        v.sort(key=lambda d: d["seed"])
    return out


def ci(x, pct=False):
    """mean and half-width of the 95% CI."""
    x = np.asarray(x, float) * (100 if pct else 1)
    m = x.mean()
    if len(x) < 2:
        return m, 0.0
    return m, float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def fmt(x, pct=False, d=1):
    m, h = ci(x, pct)
    return f"${m:.{d}f}\\pm{h:.{d}f}$"


def paired(a, b):
    """Wilcoxon signed-rank on paired seeds; returns (diff, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    if n < 5:
        return float(a[:n].mean() - b[:n].mean()), float("nan")
    try:
        p = stats.wilcoxon(a[:n], b[:n]).pvalue
    except ValueError:
        p = 1.0
    return float(a[:n].mean() - b[:n].mean()), float(p)


acc = lambda rs: [r["test_acc"] for r in rs]
ener = lambda rs: [r["E_total"] for r in rs]
ratio = lambda rs: [np.mean(r["energy"]) / r["E_bar"] for r in rs]
qT = lambda rs: [r["Q_final"] / len(r["Q"]) / r["E_bar"] for r in rs]
missr = lambda rs: [np.mean(r["miss"]) for r in rs]
skipr = lambda rs: [np.mean(r["skipped"]) for r in rs]


# --------------------------------------------------------------- feasibility (R1.1,R2,R4.2)
def tab_feasibility(D):
    rows = [("mlp_big", 20, 2.0, r"MLP-512, $N{=}20$, $T_{\max}{=}2$ s"),
            ("mlp_big", 40, 2.0, r"MLP-512, $N{=}40$, $T_{\max}{=}2$ s"),
            ("mlp_big", 40, 1.0, r"MLP-512, $N{=}40$, $T_{\max}{=}1$ s"),
            ("mlp_big", 40, 0.75, r"MLP-512, $N{=}40$, $T_{\max}{=}0.75$ s"),
            ("mlp", 40, 0.5, r"MLP-64, $N{=}40$, $T_{\max}{=}0.5$ s")]
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Corrected versus original feasibility mapping (adaptive attack, $\rho=0.2$, $\tau=20$). ``Miss$\mid$feas.'' counts only predicted-feasible vehicles.}",
         r"\label{tab:feas}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llccccc}", r"\toprule",
         r"Scenario & Rule & Skip (\%) & Miss (\%) & Miss$\mid$feas.\ (\%) & $\sum_tE(t)$ (J) & Acc.\ (\%) \\", r"\midrule"]
    out = {}
    for model, N, tm, lbl in rows:
        for k, rule in enumerate(["v1", "corrected"]):
            rs = D.get(f"feas_{model}_{N}_{tm}_{rule}", [])
            if not rs:
                continue
            mf = [np.mean(r["miss_feasible"]) for r in rs]
            out[(model, N, tm, rule)] = dict(skip=ci(skipr(rs), True)[0], miss=ci(missr(rs), True)[0],
                                             missf=ci(mf, True)[0], acc=ci(acc(rs), True)[0], E=ci(ener(rs))[0])
            L.append(f"{lbl if k == 0 else ''} & {'original ($a_i\\ge1$)' if rule == 'v1' else 'corrected'} & "
                     f"{fmt(skipr(rs), True)} & {fmt(missr(rs), True)} & {fmt(mf, True)} & "
                     f"{fmt(ener(rs), d=0)} & {fmt(acc(rs), True)} \\\\")
        L.append(r"\addlinespace[1pt]")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_feas.tex", "w").write("\n".join(L))
    # headline numbers for the text
    k1, k0 = ("mlp_big", 40, 1.0, "corrected"), ("mlp_big", 40, 1.0, "v1")
    if k1 in out and k0 in out:
        MAC["FeasMissV1"] = f"{out[k0]['miss']:.1f}"; MAC["FeasMissNew"] = f"{out[k1]['miss']:.1f}"
        MAC["FeasAccV1"] = f"{out[k0]['acc']:.1f}"; MAC["FeasAccNew"] = f"{out[k1]['acc']:.1f}"
        MAC["FeasSkipNew"] = f"{out[k1]['skip']:.0f}"
        MAC["FeasEnergySave"] = f"{100 * (1 - out[k1]['E'] / out[k0]['E']):.0f}"
    k1, k0 = ("mlp_big", 40, 2.0, "corrected"), ("mlp_big", 40, 2.0, "v1")
    if k1 in out:
        MAC["FeasMissEasyV1"] = f"{out[k0]['miss']:.1f}"; MAC["FeasMissEasyNew"] = f"{out[k1]['miss']:.1f}"
        MAC["FeasSkipEasy"] = f"{out[k1]['skip']:.0f}"
    return out


# --------------------------------------------------------------- controllers (R1.5, R4.3, R4.7)
def tab_control(D):
    L = [r"\begin{table*}[!t]", r"\centering\footnotesize",
         r"\caption{Controllers, trust-aware aggregator ($N{=}20$, $T{=}50$, 10 seeds, mean$\pm$95\% CI). Right-hand columns: accuracy\,/\,$\overline{E}/\bar E$ at two other budgets (5 seeds; gray: $>$5\% over budget).}",
         r"\label{tab:control}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccccccc}", r"\toprule",
         r"\multirow{2}{*}{Controller} & Acc.\ (\%) & \multicolumn{5}{c}{Adaptive attack, $\rho=0.2$, $\bar E=0.5E_{\max}$} & \multicolumn{2}{c}{Other budgets} \\",
         r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}",
         r" & no attack & Acc.\ (\%) & $\sum_tE(t)$ (J) & $\overline{E}/\bar E$ & $\frac{Q(T+1)}{T\bar E}$ & Miss (\%) & $0.3E_{\max}$ & $0.7E_{\max}$ \\", r"\midrule"]
    S = {}
    for key, lbl in CTL_LBL:
        rs = D.get(f"ctl_{key}_adaptive", []); rn = D.get(f"ctl_{key}_none", [])
        if not rs:
            continue
        S[key] = dict(acc=acc(rs), accn=acc(rn), E=ener(rs), ratio=ratio(rs), q=qT(rs), miss=missr(rs),
                      tau=[np.mean(r["action"]) for r in rs])
        cells = []
        for bf in [0.3, 0.7]:
            b = D.get(f"bud_{bf}_{key}", [])
            if not b:
                cells.append("--"); continue
            a_, r_ = ci(acc(b), True)[0], ci(ratio(b))[0]
            S[(key, bf)] = (a_, r_)
            c = f"{a_:.1f} / {r_:.2f}"
            cells.append(r"\textcolor{gray}{" + c + "}" if r_ > 1.05 else c)
        L.append(" & ".join([lbl, fmt(accn := acc(rn), True), fmt(acc(rs), True), fmt(ener(rs), d=0),
                             fmt(ratio(rs), d=2), fmt(qT(rs), d=3), fmt(missr(rs), True)] + cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{P}/tab_control.tex", "w").write("\n".join(L))

    # paired tests and matched-energy comparison
    if "dqn" in S and "lyapunov" in S:
        d, p = paired(S["dqn"]["acc"], S["lyapunov"]["acc"])
        MAC["DqnVsLyapAcc"] = f"{d:+.1f}"; MAC["DqnVsLyapP"] = f"{p:.2f}"
        d, p = paired(S["dqn"]["E"], S["lyapunov"]["E"])
        MAC["DqnVsLyapE"] = f"{d:+.0f}"; MAC["DqnVsLyapEP"] = f"{p:.3f}"
    for k in ("greedy", "fixed2", "lyapunov", "threshold", "dqn"):
        if k in S:
            MAC[f"Ctl{k.capitalize()}Acc"] = f"{ci(S[k]['acc'], True)[0]:.1f}"
            MAC[f"Ctl{k.capitalize()}E"] = f"{ci(S[k]['E'])[0]:.0f}"
            MAC[f"Ctl{k.capitalize()}Q"] = f"{ci(S[k]['q'])[0]:.3f}"
    # energy-matched fixed policy: interpolate accuracy of fixed tau at the DQN's energy
    xs = np.array([ci(S[k]["E"])[0] for k, _ in CTL_LBL[:5] if k in S])
    ys = np.array([ci(S[k]["acc"], True)[0] for k, _ in CTL_LBL[:5] if k in S])
    if "dqn" in S and len(xs) >= 2:
        e = ci(S["dqn"]["E"])[0]
        MAC["MatchedFixedAcc"] = f"{np.interp(e, xs, ys):.1f}"
        MAC["MatchedGain"] = f"{ci(S['dqn']['acc'], True)[0] - np.interp(e, xs, ys):+.1f}"
    return S


def fig_control(D, S):
    fig, ax = plt.subplots(1, 3, figsize=(7.15, 1.7))
    for key, lbl in CTL_LBL:
        rs = D.get(f"ctl_{key}_adaptive", [])
        if not rs or key in ("fixed1", "fixed3", "random"):
            continue
        cE = np.mean([np.cumsum(r["energy"]) for r in rs], 0)
        st = dict(lw=1.8, color="k") if key == "dqn" else dict(lw=1.0)
        ax[0].plot(np.arange(1, len(cE) + 1), cE, label=lbl, **st)
    Eb = np.mean([r["E_bar"] for r in D["ctl_dqn_adaptive"]])
    ax[0].plot(np.arange(1, 51), Eb * np.arange(1, 51), "k:", lw=1, label=r"budget $t\bar E$")
    ax[0].set_xlabel("Round $t$"); ax[0].set_ylabel("Cumulative energy (J)"); ax[0].legend(ncol=2, fontsize=6)
    mk = dict(fixed0="o", fixed1="o", fixed2="o", fixed3="o", fixed4="o", random="x",
              threshold="P", greedy="s", lyapunov="D", dqn="*")
    for key, lbl in CTL_LBL:
        if key not in S:
            continue
        x, y = ci(S[key]["E"])[0], ci(S[key]["acc"], True)[0]
        xe, ye = ci(S[key]["E"])[1], ci(S[key]["acc"], True)[1]
        col = "0.55" if key.startswith("fixed") else dict(random="C2", threshold="C4", greedy="C1",
                                                          lyapunov="C0", dqn="k")[key]
        ax[1].errorbar(x, y, xerr=xe, yerr=ye, marker=mk[key], color=col, ms=7 if key == "dqn" else 4,
                       lw=0, elinewidth=0.8, capsize=1.5,
                       label=None if key.startswith("fixed") and key != "fixed0" else (r"fixed $\tau$" if key == "fixed0" else lbl))
    fx = sorted([(ci(S[k]["E"])[0], ci(S[k]["acc"], True)[0]) for k, _ in CTL_LBL[:5] if k in S])
    ax[1].plot([p[0] for p in fx], [p[1] for p in fx], "-", color="0.55", lw=0.8)
    ax[1].axvline(Eb * 50, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel(r"Total energy $\sum_tE(t)$ (J)"); ax[1].set_ylabel("Test accuracy (%)")
    ax[1].legend(fontsize=6, loc="lower right")
    for key, lbl, c in [("fixed2", r"Fixed $\tau{=}20$", "C0"), ("greedy", "Greedy-DT", "C1"),
                        ("lyapunov", "Lyapunov-greedy", "C2"), ("dqn", "Double DQN (ours)", "k")]:
        rs = D.get(f"long_{key}", [])
        if not rs:
            continue
        Q = np.array([np.array(r["Q"]) / r["E_bar"] for r in rs])
        x = np.arange(1, Q.shape[1] + 1)
        ax[2].plot(x, Q.mean(0), color=c, lw=1.1)
        ax[2].fill_between(x, Q.min(0), Q.max(0), color=c, alpha=.13, lw=0)
    ax[2].set_xlabel("Round $t$ ($T=200$)"); ax[2].set_ylabel(r"Backlog $Q(t)/\bar E$")
    fig.tight_layout(pad=0.35); fig.savefig(f"{P}/fig_control.pdf"); plt.close(fig)


def fig_queue(D):
    """Long-horizon queue behaviour (R4.3)."""
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 1.75))
    for key, lbl, c in [("fixed2", r"Fixed $\tau{=}20$", "C0"), ("greedy", "Greedy-DT", "C1"),
                        ("lyapunov", "Lyapunov-greedy", "C2"), ("dqn", "Double DQN (ours)", "k")]:
        rs = D.get(f"long_{key}", [])
        if not rs:
            continue
        Q = np.array([np.array(r["Q"]) / r["E_bar"] for r in rs])
        x = np.arange(1, Q.shape[1] + 1)
        ax.plot(x, Q.mean(0), color=c, label=lbl, lw=1.2)
        ax.fill_between(x, Q.min(0), Q.max(0), color=c, alpha=.13, lw=0)
        MAC[f"Long{key.capitalize()}Q"] = f"{ci([r['Q_final'] / len(r['Q']) / r['E_bar'] for r in rs])[0]:.3f}"
        MAC[f"Long{key.capitalize()}Ratio"] = f"{ci([np.mean(r['energy']) / r['E_bar'] for r in rs])[0]:.2f}"
        MAC[f"Long{key.capitalize()}Qmax"] = f"{ci([r['Q_max'] / r['E_bar'] for r in rs])[0]:.1f}"
        MAC[f"Long{key.capitalize()}Qworst"] = f"{max(r['Q_max'] / r['E_bar'] for r in rs):.1f}"
    plt.close(fig)


# --------------------------------------------------------------- robustness (R1.4, R2, R4.5)
def tab_robust(D):
    AG = list(AGG_LBL)
    cols = [("none", 0)] + [(a, 0.2) for a in ATK_LBL] + [(a, 0.3) for a in ATK_LBL]
    best = {c: max(ci(acc(D.get(f"rob_{ag}_{c[0]}_{c[1]}", [])), True)[0] if D.get(f"rob_{ag}_{c[0]}_{c[1]}") else -1
                   for ag in AG) for c in cols}
    L = [r"\begin{table*}[!t]", r"\centering\footnotesize",
         r"\caption{Test accuracy (\%) under seven attacks (fixed $\tau=20$, $N=20$, 5 seeds; best per column in bold). The last three are adaptive: constructed to pass the trust tests.}",
         r"\label{tab:robust}", r"\setlength{\tabcolsep}{2.2pt}", r"\begin{tabular}{l c " + "c" * 7 + " " + "c" * 7 + "}", r"\toprule",
         r"\multirow{2}{*}{Aggregator} & No attack & \multicolumn{7}{c}{$\rho=0.2$} & \multicolumn{7}{c}{$\rho=0.3$} \\",
         r"\cmidrule(lr){3-9}\cmidrule(lr){10-16}",
         " & & " + " & ".join(ATK_LBL[a] for a in ATK_LBL) + " & " + " & ".join(ATK_LBL[a] for a in ATK_LBL) + r" \\", r"\midrule"]
    for ag in AG:
        cells = []
        for c in cols:
            rs = D.get(f"rob_{ag}_{c[0]}_{c[1]}", [])
            if not rs:
                cells.append("--"); continue
            m, h = ci(acc(rs), True)
            t = f"{m:.1f}" + r"{\tiny$\pm$" + f"{h:.1f}" + "}"
            cells.append(r"\textbf{" + t + "}" if abs(m - best[c]) < 1e-9 else t)
        L.append(AGG_LBL[ag] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{P}/tab_robust.tex", "w").write("\n".join(L))

    nonad = ["signflip", "gaussian", "labelflip", "lazy"]
    ad = ["adaptive", "collude", "adaptive_collude"]
    for grp, nm in [(nonad, "NonAd"), (ad, "Ad")]:
        for ag in AG:
            vals = [ci(acc(D[f"rob_{ag}_{a}_{r}"]), True)[0] for a in grp for r in (0.1, 0.2, 0.3)
                    if D.get(f"rob_{ag}_{a}_{r}")]
            if vals:
                MAC[f"Rob{nm}{ag.capitalize()}Avg"] = f"{np.mean(vals):.1f}"
                MAC[f"Rob{nm}{ag.capitalize()}Min"] = f"{np.min(vals):.1f}"
    MAC["RobOursNone"] = f"{ci(acc(D['rob_ours_none_0']), True)[0]:.1f}"
    MAC["RobFedAvgNone"] = f"{ci(acc(D['rob_fedavg_none_0']), True)[0]:.1f}"
    d, p = paired(acc(D["rob_ours_adaptive_0.2"]), acc(D["rob_median_adaptive_0.2"]))
    MAC["OursVsMedianAdapt"] = f"{d*100:+.1f}"; MAC["OursVsMedianAdaptP"] = f"{p:.3f}"
    # drop caused by the adaptive attack for each rule
    for ag in AG:
        b = ci(acc(D[f"rob_{ag}_none_0"]), True)[0]
        a_ = ci(acc(D[f"rob_{ag}_adaptive_0.2"]), True)[0]
        MAC[f"Drop{ag.capitalize()}"] = f"{b - a_:.1f}"
    # fig: accuracy vs rho, sign-flip and adaptive
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.7), sharey=True)
    mk = dict(fedavg="o", fedprox="s", krum="^", median="v", trmean="D", fltrust="P", ours="*")
    for k, a_ in enumerate(["signflip", "adaptive", "adaptive_collude"]):
        for ag in AG:
            xs = [0, .1, .2, .3]
            ys = [ci(acc(D[f"rob_{ag}_none_0"]), True)[0]] + \
                 [ci(acc(D.get(f"rob_{ag}_{a_}_{r}", [])), True)[0] if D.get(f"rob_{ag}_{a_}_{r}") else np.nan
                  for r in xs[1:]]
            st = dict(color="k", lw=1.6, ms=6) if ag == "ours" else dict(ms=2.5, lw=.9)
            ax[k].plot(xs, ys, marker=mk[ag], label=AGG_LBL[ag], **st)
        # high-rho extension
        for ag in ["ours", "median"]:
            xs2 = [.35, .4, .45, .5]
            ys2 = [ci(acc(D.get(f"hr_{ag}_{a_}_{r}", [])), True)[0] if D.get(f"hr_{ag}_{a_}_{r}") else np.nan for r in xs2]
            if np.isfinite(ys2).any():
                ax[k].plot(xs2, ys2, ls="--", marker=mk[ag], color="k" if ag == "ours" else "C3", ms=3, lw=.9)
        ax[k].set_title(ATK_LBL[a_], fontsize=7.5); ax[k].set_xlabel(r"Byzantine ratio $\rho$")
    ax[0].set_ylabel("Test accuracy (%)"); ax[0].set_ylim(0, 92); ax[0].legend(fontsize=5.5, ncol=2, loc="lower left")
    fig.tight_layout(pad=0.4); fig.savefig(f"{P}/fig_robust.pdf"); plt.close(fig)


def tab_nmax(D):
    """Security/utility trade-off of the magnitude threshold (Proposition 3)."""
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Magnitude threshold as a security parameter (boundary-maximal attack, $\rho=0.3$, 3 seeds): measured deviation of the aggregate versus the bound of Proposition~\ref{prop:influence}.}",
         r"\label{tab:nmax}", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{ccccc}", r"\toprule",
         r"$n_{\max}$ & Acc.\ attacked (\%) & Acc.\ clean (\%) & $\|\mathbf{g}-\mathbf{g}_\mathcal{H}\|$ & bound \eqref{eq:influence} \\", r"\midrule"]
    for nh in [1.2, 1.5, 2.0, 3.0]:
        a_ = D.get(f"nmaxb_{nh}", [])
        c_ = D.get(f"nmax_clean_{nh}", [])
        if not a_:
            continue
        dev = [np.mean(r["dev"]) for r in a_ if r.get("dev")]
        bnd = [np.mean(r["dev_bound"]) for r in a_ if r.get("dev_bound")]
        if dev and bnd:
            MAC[f"DevRatio{str(nh).replace('.', 'p')}"] = f"{np.mean(dev) / np.mean(bnd):.2f}"
            MAC[f"NmaxAcc{str(nh).replace('.', 'p')}"] = f"{ci(acc(a_), True)[0]:.1f}"
            if c_:
                MAC[f"NmaxClean{str(nh).replace('.', 'p')}"] = f"{ci(acc(c_), True)[0]:.1f}"
        L.append(f"{nh} & {fmt(acc(a_), True)} & {fmt(acc(c_), True) if c_ else '--'} & "
                 f"{fmt(dev, d=3) if dev else '--'} & {fmt(bnd, d=3) if bnd else '--'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_nmax.tex", "w").write("\n".join(L))


# --------------------------------------------------------------- trust statistics
def tab_trust():
    T = json.load(open(f"{R}/trust.json"))

    def kl(q, p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))

    L = [r"\begin{table*}[!t]", r"\centering\footnotesize",
         r"\caption{Trust module per attack ($\rho=0.2$, $N=20$, 5 seeds). $\hat p_h,\hat p_b$: pass probabilities; $n^\star$: bound \eqref{eq:nstar} at $\delta=0.05$ ($n_{\mathrm{eff}}=19$ when $\lambda_f=0.9$); det.: median detection round; FE/FN: honest rounds wrongly excluded / Byzantine rounds missed.}",
         r"\label{tab:trust}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lcccc cc cc}", r"\toprule",
         r"& & & & & \multicolumn{2}{c}{$\lambda_f=0.9$} & \multicolumn{2}{c}{$\lambda_f=1$} \\ \cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Attack & $\hat p_h$ & $\hat p_b$ & $\mathcal{K}$ & $n^\star$ & det.\ & FE/FN (\%) & det.\ & FE/FN (\%) \\", r"\midrule"]
    out = {}
    for a in ATK_LBL:
        r9 = [x for x in T if x["attack"] == a and x["forget"] == 0.9 and x["dir_alpha"] == 0.5]
        r1 = [x for x in T if x["attack"] == a and x["forget"] == 1.0 and x["dir_alpha"] == 0.5]
        if not r9:
            continue
        ph = ci([x["p_h"] for x in r9 + r1]); pb = ci([x["p_b"] for x in r9 + r1])
        K = min(kl(0.5, ph[0]), kl(0.5, pb[0]))
        ns = np.log(2 * 20 / 0.05) / K if K > 0 else np.inf
        def det(rs):
            d = [v for x in rs for v in x["det"]]
            if not d:
                return "--"
            if any(v < 0 for v in d):
                frac = np.mean([v < 0 for v in d])
                return f"n/d ({100*frac:.0f}\\%)"
            return f"{np.median(d):.0f}"
        out[a] = dict(ph=ph[0], pb=pb[0], K=K, nstar=ns, det9=det(r9), det1=det(r1),
                      fe9=100 * np.mean([x["fe"] for x in r9]), fn9=100 * np.mean([x["fn"] for x in r9]),
                      fe1=100 * np.mean([x["fe"] for x in r1]), fn1=100 * np.mean([x["fn"] for x in r1]))
        o = out[a]
        L.append(f"{ATK_LBL[a]} & ${ph[0]:.3f}\\pm{ph[1]:.3f}$ & ${pb[0]:.3f}\\pm{pb[1]:.3f}$ & {K:.2f} & "
                 f"{ns:.0f} & {o['det9']} & {o['fe9']:.1f}/{o['fn9']:.0f} & {o['det1']} & {o['fe1']:.1f}/{o['fn1']:.0f} \\\\")
    # heterogeneity rows
    L.append(r"\midrule \multicolumn{9}{l}{\emph{Effect of data heterogeneity ($\lambda_f=0.9$, 3 seeds)}} \\")
    for al in (0.1, 0.5, 5.0):
        rr = [x for x in T if x["dir_alpha"] == al and x["attack"] == "none"]
        if rr:
            ph = ci([x["p_h"] for x in rr]); fe = 100 * np.mean([x["fe"] for x in rr])
            L.append(f"No attack, Dir($\\alpha={al}$) & ${ph[0]:.3f}\\pm{ph[1]:.3f}$ & -- & -- & -- & -- & {fe:.1f}/-- & -- & -- \\\\")
            MAC[f"PhAlpha{str(al).replace('.','')}"] = f"{ph[0]:.3f}"; MAC[f"FeAlpha{str(al).replace('.','')}"] = f"{fe:.1f}"
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{P}/tab_trust.tex", "w").write("\n".join(L))
    if out:
        na = [v for k, v in out.items() if k in ("signflip", "gaussian", "labelflip", "lazy")]
        MAC["NstarMin"] = f"{min(v['nstar'] for v in na):.0f}"; MAC["NstarMax"] = f"{max(v['nstar'] for v in na):.0f}"
        MAC["KminNonAd"] = f"{min(v['K'] for v in na):.2f}"
        MAC["FeMax"] = f"{max(max(v['fe9'], v['fe1']) for v in na):.1f}"
        for a in ("adaptive", "collude", "adaptive_collude"):
            if a in out:
                MAC[f"Ph{a.capitalize()}"] = f"{out[a]['ph']:.2f}"; MAC[f"Pb{a.capitalize()}"] = f"{out[a]['pb']:.2f}"
                MAC[f"Fn{a.capitalize()}"] = f"{out[a]['fn9']:.0f}"
    return out


# --------------------------------------------------------------- ablation, sensitivity, overhead
def tab_ablation(D):
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Factorial ablation (DQN controller, sign-flip, $\rho=0.2$, 5 seeds); the adaptive-attack version is in the released logs.}",
         r"\label{tab:ablation}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{cccccc}", r"\toprule",
         r"DT & Trust & Stale & Acc.\ (\%) & $\sum_tE(t)$ (J) & Miss (\%) \\", r"\midrule"]
    res = {}
    for dt, tr, st in [(1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 1)]:
        rs = D.get(f"abl2_dt{dt}_tr{tr}_st{st}", []) or D.get(f"abl_dt{dt}_tr{tr}_st{st}", [])
        if not rs:
            continue
        res[(dt, tr, st)] = ci(acc(rs), True)[0]
        chk = lambda b: r"\checkmark" if b else "--"
        L.append(f"{chk(dt)} & {chk(tr)} & {chk(st)} & {fmt(acc(rs), True)} & {fmt(ener(rs), d=0)} & {fmt(missr(rs), True)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_ablation.tex", "w").write("\n".join(L))
    if (1, 1, 1) in res:
        full = res[(1, 1, 1)]
        for k, nm in [((0, 1, 1), "NoDt"), ((1, 0, 1), "NoTrust"), ((1, 1, 0), "NoStale")]:
            if k in res:
                MAC[f"Abl{nm}"] = f"{res[k]:.1f}"; MAC[f"AblDelta{nm}"] = f"{full - res[k]:+.1f}"
        MAC["AblFull"] = f"{full:.1f}"
        if (0, 0, 1) in res and (0, 1, 1) in res:
            MAC["TrustGainNoDt"] = f"{res[(0, 1, 1)] - res[(0, 0, 1)]:+.1f}"
            MAC["TrustGainDt"] = f"{full - res[(1, 0, 1)]:+.1f}"
    return res


def tab_sens(D):
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Sensitivity to digital-twin error and vehicle speed (DQN controller, adaptive attack, $\rho=0.2$, 3 seeds; miss rate without the DT in brackets).}",
         r"\label{tab:sens}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llccc}", r"\toprule",
         r"Factor & Setting & Acc.\ (\%) & Miss (\%) \\", r"\midrule"]
    base = D.get("abl_dt1_tr1_st1", [])
    for sg in [0.0, 0.1, 0.2, 0.4]:
        rs = D.get(f"dtn_{sg}", [])
        if rs:
            L.append(f"{'DT error $\\epsilon_{dt}$' if sg == 0.0 else ''} & {sg} & {fmt(acc(rs), True)} & {fmt(missr(rs), True)} \\\\")
    if base:
        L.append(f" & 0.05 (default) & {fmt(acc(base), True)} & {fmt(missr(base), True)} \\\\")
    for v in [10, 30]:
        rs = D.get(f"speed_{v}", []); rn = D.get(f"speed_{v}_nodt", [])
        if rs:
            L.append(f"{'Speed $\\bar v$ (m/s)' if v == 10 else ''} & {v} (w/o DT) & {fmt(acc(rs), True)} & "
                     f"{fmt(missr(rs), True)} ({ci(missr(rn), True)[0]:.1f}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_sens.tex", "w").write("\n".join(L))
    for N in [10, 20, 40, 80, 200]:
        rs = D.get(f"scal_{N}_dqn", []) if N != 20 else base
        if rs:
            MAC[f"ScalAcc{N}"] = f"{ci(acc(rs), True)[0]:.1f}"
            MAC[f"ScalSec{N}"] = f"{ci([r['sec_per_round'] for r in rs])[0]:.2f}"
        fa = D.get(f"scal_{N}_fedavg", [])
        if fa:
            MAC[f"ScalFedAvg{N}"] = f"{ci(acc(fa), True)[0]:.1f}"


def tab_overhead(D):
    """Measured per-module cost, merged into the scalability block (R3.3, R3.7, R4.13)."""
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Scalability, sensitivity and measured edge-server cost per round (single core, adaptive attack, $\rho=0.2$, 3 seeds); simulated local training is shown for scale.}",
         r"\label{tab:overhead}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{cccccc}", r"\toprule",
         r"$N$ & Acc.\ (\%) & DT + mapping (ms) & Trust (ms) & Aggregation (ms) & Training (ms) \\", r"\midrule"]
    base = D.get("abl_dt1_tr1_st1", [])
    for N in [10, 20, 40, 80, 200]:
        rs = D.get(f"scal_{N}_dqn", []) if N != 20 else base
        if not rs:
            continue
        T = rs[0]["cfg"].get("T", 50)
        g = lambda k: 1000 * np.mean([r["timers"][k] / T for r in rs])
        L.append(f"{N} & {fmt(acc(rs), True)} & {g('dt'):.1f} & {g('trust'):.1f} & {g('agg'):.1f} & {g('train'):.0f} \\\\")
        MAC[f"OvTrust{N}"] = f"{g('trust'):.1f}"; MAC[f"OvDt{N}"] = f"{g('dt'):.1f}"
        MAC[f"ScalAcc{N}"] = f"{ci(acc(rs), True)[0]:.1f}"
    base = D.get("abl_dt1_tr1_st1", [])
    L.append(r"\midrule \multicolumn{6}{l}{\emph{Sensitivity at $N=20$: accuracy (\%) / deadline miss (\%)}} \\")
    cells = []
    for sg in [0.0, 0.1, 0.2, 0.4]:
        rs = D.get(f"dtn_{sg}", [])
        if rs:
            cells.append(f"$\\epsilon_{{dt}}{{=}}{sg}$: {ci(acc(rs), True)[0]:.1f}/{ci(missr(rs), True)[0]:.1f}")
    L.append(r"\multicolumn{6}{l}{" + ";\\quad ".join(cells) + r"} \\")
    cells = []
    for v in [10, 20, 30]:
        rs = D.get(f"speed_{v}", []) if v != 20 else base
        if rs:
            cells.append(f"$\\bar v{{=}}{v}$ m/s: {ci(acc(rs), True)[0]:.1f}/{ci(missr(rs), True)[0]:.1f}")
    L.append(r"\multicolumn{6}{l}{" + ";\\quad ".join(cells) + r"} \\")
    L.append(r"\midrule \multicolumn{6}{l}{\emph{Deadline miss (\%) with / without the DT at fixed workload levels}} \\")
    cells = []
    for a_, tau in [(2, 20), (3, 30), (4, 40)]:
        rd = D.get(f"dtfix_{a_}_dt", []); rn = D.get(f"dtfix_{a_}_nodt", [])
        if rd and rn:
            cells.append(f"$\\tau{{=}}{tau}$: {ci(missr(rd), True)[0]:.1f} / {ci(missr(rn), True)[0]:.1f}")
            MAC[f"DtfixMiss{tau}"] = f"{ci(missr(rd), True)[0]:.1f}"
            MAC[f"DtfixMissNo{tau}"] = f"{ci(missr(rn), True)[0]:.1f}"
    L.append(r"\multicolumn{6}{l}{" + ";\\quad ".join(cells) + r"} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_overhead.tex", "w").write("\n".join(L))


def tab_tasks(D):
    """Second task (HAR) and larger models (R2, R3.2/3.6, R4.6)."""
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Second task and larger model; the controller is the one trained on Fashion-MNIST/MLP-64, applied without retraining (adaptive attack, $\rho=0.2$).}",
         r"\label{tab:tasks}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llccc}", r"\toprule",
         r"Setting & Controller / rule & Acc.\ (\%) & $\sum_tE(t)$ (J) & $\overline{E}/\bar E$ \\", r"\midrule"]
    for key, lbl in [("fixed2", r"fixed $\tau{=}20$"), ("greedy", "Greedy-DT"),
                     ("lyapunov", "Lyapunov-greedy"), ("dqn", "Double DQN (ours)")]:
        rs = D.get(f"har_ctl_{key}_adaptive", [])
        if rs:
            L.append(f"{'HAR, MLP-128' if key == 'fixed2' else ''} & {lbl} & {fmt(acc(rs), True)} & {fmt(ener(rs), d=0)} & {fmt(ratio(rs), d=2)} \\\\")
            MAC[f"Har{key.capitalize()}Acc"] = f"{ci(acc(rs), True)[0]:.1f}"
    for agg in ["fedavg", "median", "ours"]:
        rs = D.get(f"har_rob_{agg}_adaptive", [])
        if rs:
            L.append(f" & {AGG_LBL[agg]}, fixed $\\tau$ & {fmt(acc(rs), True)} & {fmt(ener(rs), d=0)} & {fmt(ratio(rs), d=2)} \\\\")
            MAC[f"HarRob{agg.capitalize()}"] = f"{ci(acc(rs), True)[0]:.1f}"
    L.append(r"\addlinespace[1pt]")
    for key, lbl in [("fixed2", r"fixed $\tau{=}20$"), ("greedy", "Greedy-DT"), ("dqn", "Double DQN (ours)")]:
        rs = D.get(f"cnn_ctl_{key}", [])
        if rs:
            L.append(f"{'Fashion-MNIST, CNN' if key == 'fixed2' else ''} & {lbl} & {fmt(acc(rs), True)} & {fmt(ener(rs), d=0)} & {fmt(ratio(rs), d=2)} \\\\")
            MAC[f"Cnn{key.capitalize()}Acc"] = f"{ci(acc(rs), True)[0]:.1f}"
    for agg in ["fedavg", "median", "ours"]:
        rs = D.get(f"cnn_rob_{agg}", [])
        if rs:
            L.append(f" & {AGG_LBL[agg]}, fixed $\\tau$ & {fmt(acc(rs), True)} & {fmt(ener(rs), d=0)} & {fmt(ratio(rs), d=2)} \\\\")
            MAC[f"CnnRob{agg.capitalize()}"] = f"{ci(acc(rs), True)[0]:.1f}"
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_tasks.tex", "w").write("\n".join(L))


def reference_macros():
    import os as _os
    if not _os.path.exists(f"{R}/reference.json"):
        return
    ref = json.load(open(f"{R}/reference.json"))
    v = list(ref.values())
    for k in ["central_1000", "central_5000", "local_mean", "local_min", "local_max"]:
        MAC["Ref" + "".join(p.capitalize() for p in k.split("_"))] = f"{100 * np.mean([x[k] for x in v]):.1f}"


def training_macros():
    h = json.load(open(f"{R}/dqn_train.json"))
    ret = np.array([x["ret"] for x in h]); ratio_ = np.array([x["E"] / x["Ebar"] for x in h])
    MAC["TrainEpisodes"] = str(len(h))
    MAC["TrainFinalRatio"] = f"{ratio_[-20:].mean():.2f}"
    k = 10
    sm = np.convolve(ret, np.ones(k) / k, "valid")
    MAC["TrainStableEp"] = str(int(np.argmax(sm > 0.8 * sm[-20:].mean()) + k))
    MAC["TrainHours"] = f"{len(h) * 14 / 3600:.1f}"


if __name__ == "__main__":
    D = load()
    print(f"{len(D)} configurations, {sum(len(v) for v in D.values())} runs")
    def safe(fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            print(f"  [skip] {fn.__name__}: {type(e).__name__} {e}")
            return None
    safe(training_macros); safe(reference_macros)
    safe(tab_feasibility, D)
    S = safe(tab_control, D)
    if S:
        safe(fig_control, D, S)
    safe(fig_queue, D)
    safe(tab_robust, D); safe(tab_nmax, D)
    if os.path.exists(f"{R}/trust.json"):
        safe(tab_trust)
    safe(tab_ablation, D); safe(tab_sens, D); safe(tab_overhead, D); safe(tab_tasks, D)
    with open(f"{P}/results_macros.tex", "w") as f:
        f.write("% auto-generated by sim/make_figures2.py\n")
        dig = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                             "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
                             ".": "p", "_": ""})
        for k, v in MAC.items():
            f.write(f"\\newcommand{{\\Res{k.translate(dig)}}}{{{v}}}\n")
    print(f"wrote {len(MAC)} macros")
