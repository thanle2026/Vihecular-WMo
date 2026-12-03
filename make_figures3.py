"""Compact tables and figures for the 8-page version (plus fuller ones for the supplement).

Reads the same results2/ logs as make_figures2.py; writes *_c.tex (compact, main paper)
and *_s.tex (full, supplement) into ../manuscript/.
"""
import json, glob, os, itertools, numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_figures2 import (load, ci, fmt, paired, acc, ener, ratio, qT, missr, skipr, tab_sens,
                           AGG_LBL, ATK_LBL, MAC, training_macros, reference_macros,
                           tab_trust, tab_feasibility, tab_control, tab_robust, tab_nmax,
                           tab_ablation, tab_overhead, tab_tasks, fig_control, fig_queue)

P = "../manuscript"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.grid": True, "grid.alpha": .3,
                     "legend.fontsize": 6, "figure.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 1.1})
CTL_C = [("fixed0", r"Fixed $\tau{=}5$"), ("fixed2", r"Fixed $\tau{=}20$"), ("fixed4", r"Fixed $\tau{=}40$"),
         ("random", "Random"), ("threshold", "Queue bang-bang"), ("greedy", "Greedy-DT"),
         ("lyapunov", "Lyapunov-greedy"), ("dqn", "Double DQN (ours)")]


# ------------------------------------------------------------------ compact tables
def tab_feas_c(D):
    rows = [("mlp_big", 20, 2.0, r"$N{=}20$, $T_{\max}{=}2$ s"),
            ("mlp_big", 40, 2.0, r"$N{=}40$, $T_{\max}{=}2$ s"),
            ("mlp_big", 40, 1.0, r"$N{=}40$, $T_{\max}{=}1$ s"),
            ("mlp_big", 40, 0.75, r"$N{=}40$, $T_{\max}{=}0.75$ s")]
    L = [r"\begin{table}[!t]", r"\centering\scriptsize",
         r"\caption{Feasibility mapping with ($a_i\!\ge\!0$) and without ($a_i\!\ge\!1$) skipping; MLP-512, adaptive attack $\rho{=}0.2$, $\tau{=}20$, 3 seeds.}",
         r"\label{tab:feas}", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l cc cc cc}", r"\toprule",
         r"\multirow{2}{*}{Scenario} & \multicolumn{2}{c}{Skip / Miss (\%)} & \multicolumn{2}{c}{$\sum_tE(t)$ (J)} & \multicolumn{2}{c}{Acc.\ (\%)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r" & $a_i\!\ge\!1$ & $a_i\!\ge\!0$ & $a_i\!\ge\!1$ & $a_i\!\ge\!0$ & $a_i\!\ge\!1$ & $a_i\!\ge\!0$ \\", r"\midrule"]
    for model, N, tm, lbl in rows:
        c = {}
        for rule in ["v1", "corrected"]:
            rs = D.get(f"feas_{model}_{N}_{tm}_{rule}", [])
            if not rs:
                continue
            c[rule] = (ci(skipr(rs), True)[0], ci(missr(rs), True)[0], ci(ener(rs))[0], ci(acc(rs), True)[0])
        if len(c) < 2:
            continue
        v, n = c["v1"], c["corrected"]
        L.append(f"{lbl} & {v[0]:.0f}\\,/\\,{v[1]:.1f} & {n[0]:.0f}\\,/\\,{n[1]:.1f} & "
                 f"{v[2]:.0f} & {n[2]:.0f} & {v[3]:.1f} & {n[3]:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_feas_c.tex", "w").write("\n".join(L))


def tab_control_c(D):
    L = [r"\begin{table}[!t]", r"\centering\scriptsize",
         r"\caption{Controllers under the trust-aware aggregator, adaptive attack $\rho{=}0.2$ ($N{=}20$, 10 seeds, mean$\pm$95\% CI); last column: accuracy at $\bar E\in\{0.3,0.7\}E_{\max}$ (gray: $>$5\% over budget).}",
         r"\label{tab:control}", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Controller & Acc.\ (\%) & $\sum_tE(t)$ (J) & $\frac{Q(T{+}1)}{T\bar E}$ & $0.3/0.7E_{\max}$ \\", r"\midrule"]
    S = {}
    for key, lbl in CTL_C:
        rs = D.get(f"ctl_{key}_adaptive", [])
        if not rs:
            continue
        S[key] = dict(acc=acc(rs), E=ener(rs), ratio=ratio(rs), q=qT(rs), miss=missr(rs),
                      accn=acc(D.get(f"ctl_{key}_none", [])))
        cells = []
        for bf in [0.3, 0.7]:
            b = D.get(f"bud_{bf}_{key}", [])
            if not b:
                cells.append("--"); continue
            a_, r_ = ci(acc(b), True)[0], ci(ratio(b))[0]
            S[(key, bf)] = (a_, r_)
            cells.append((r"\textcolor{gray}{" + f"{a_:.1f}" + "}") if r_ > 1.05 else f"{a_:.1f}")
        L.append(" & ".join([lbl, fmt(acc(rs), True), fmt(ener(rs), d=0),
                             fmt(qT(rs), d=3), "/".join(cells)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_control_c.tex", "w").write("\n".join(L))
    # all controller rows (incl. the ones omitted) go to the supplement
    return S


def tab_robust_c(D):
    """Rows = aggregators, columns = attacks at rho=0.3 plus the no-attack column."""
    AG = list(AGG_LBL)
    atks = ["signflip", "gaussian", "labelflip", "lazy", "adaptive", "adaptive_collude", "adaptive_max"]
    lbl = dict(ATK_LBL, adaptive_max="Boundary")
    L = [r"\begin{table*}[!t]", r"\centering\scriptsize",
         r"\caption{Test accuracy (\%) at $\rho=0.3$ (fixed $\tau{=}20$, $N{=}20$, 5 seeds, mean$\pm$95\% CI; best per column in bold). The last three attacks are constructed to pass the trust tests; $\rho{=}0.2$ is in the supplement and $\rho{=}0.1$ in Fig.~\ref{fig:all}.}",
         r"\label{tab:robust}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l c " + "c" * len(atks) + "}", r"\toprule",
         r"Aggregator & No attack & " + " & ".join(lbl[a] for a in atks) + r" \\", r"\midrule"]
    cols = [("none", 0)] + [(a, 0.3) for a in atks]
    best = {}
    for c in cols:
        vals = [ci(acc(D[f"rob_{ag}_{c[0]}_{c[1]}"]), True)[0] for ag in AG if D.get(f"rob_{ag}_{c[0]}_{c[1]}")]
        best[c] = max(vals) if vals else -1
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
    open(f"{P}/tab_robust_c.tex", "w").write("\n".join(L))


def tab_trust_abl_c(D):
    """Trust statistics and the factorial ablation side by side in one float."""
    T = json.load(open("results2/trust.json"))

    def kl(q, p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))

    rows = []
    for a in ["signflip", "gaussian", "labelflip", "lazy", "adaptive", "adaptive_collude"]:
        r9 = [x for x in T if x["attack"] == a and x["forget"] == 0.9 and x["dir_alpha"] == 0.5]
        if not r9:
            continue
        ph = ci([x["p_h"] for x in r9]); pb = ci([x["p_b"] for x in r9])
        K = min(kl(0.5, ph[0]), kl(0.5, pb[0]))
        ns = np.log(2 * 20 / 0.05) / K if K > 1e-6 else np.inf
        d = [v for x in r9 for v in x["det"]]
        det = "n/d" if any(v < 0 for v in d) else f"{np.median(d):.0f}"
        rows.append((ATK_LBL[a], ph[0], pb[0], K, ns, det,
                     100 * np.mean([x["fe"] for x in r9]), 100 * np.mean([x["fn"] for x in r9])))
    L = [r"\begin{table}[!t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Trust module ($\rho{=}0.2$, $\lambda_f{=}0.9$, 5 seeds): pass probabilities, KL margin, bound \eqref{eq:nstar} at $\delta{=}0.05$, median detection round, false exclusions / false negatives (\%).}",
         r"\label{tab:trust}", r"\begin{tabular}{lccccccc}", r"\toprule",
         r"Attack & $\hat p_h$ & $\hat p_b$ & $\mathcal{K}$ & $n^\star$ & det. & FE & FN \\", r"\midrule"]
    for r in rows:
        ns = "--" if not np.isfinite(r[4]) else f"{r[4]:.0f}"
        L.append(f"{r[0]} & {r[1]:.2f} & {r[2]:.2f} & {r[3]:.2f} & {ns} & {r[5]} & {r[6]:.1f} & {r[7]:.0f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}",
          r"\begin{table}[!t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
          r"\caption{Ablation: DQN controller, sign-flip $\rho{=}0.2$, 5 seeds.}",
          r"\label{tab:ablation}", r"\begin{tabular}{lccc}", r"\toprule",
          r"Variant & Acc.\ (\%) & $\sum_tE(t)$ & Miss (\%) \\", r"\midrule"]
    lbl = [((1, 1, 1), "Full"), ((0, 1, 1), "w/o DT"), ((1, 0, 1), "w/o trust"), ((1, 1, 0), "w/o staleness")]
    for k, nm in lbl:
        rs = D.get(f"abl2_dt{k[0]}_tr{k[1]}_st{k[2]}", [])
        if rs:
            L.append(f"{nm} & {ci(acc(rs), True)[0]:.1f} & {ci(ener(rs))[0]:.0f} & {ci(missr(rs), True)[0]:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_trust_abl_c.tex", "w").write("\n".join(L))


def tab_params_c():
    L = [r"\begin{table}[!t]", r"\centering\footnotesize",
         r"\caption{Simulation parameters (ranges in brackets are swept).}", r"\label{tab:params}",
         r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}p{0.22\linewidth}p{0.74\linewidth}@{}}", r"\toprule",
         r"Road, mobility & 2-km ring, $3\times4$ m lanes, RSU every 500 m; $\bar v{=}20$ [10--30] m/s, $\sigma_v{=}4$, $\varphi{=}0.9$ \\",
         r"Radio & $\mathrm{PL}{=}128.1{+}37.6\log_{10}d_{\mathrm{km}}$, $\sigma_\xi{=}8$ dB, $W{=}20$ MHz/RSU, $p{=}23$ dBm, $N_0{=}{-}174$ dBm/Hz${+}9$ dB, $\gamma_{\min}{=}0$ dB \\",
         r"Compute, energy & $C{=}2{\times}10^6$ cyc./sample, $B{=}32$, $\kappa{=}10^{-28}$, $\bar f_i{\sim}\mathcal{U}[0.8,2.5]$ GHz, $\varphi_f{=}0.8$, $\sigma_f{=}0.15$; $T_{\max}{=}2$ [0.75--2] s, $\bar E{=}0.5$ [0.3--0.7] $E_{\max}$, $V{=}40$, $\lambda_s{=}1$ \\",
         r"Learning & Fashion-MNIST Dir($0.5$) [$0.1$--$5$], 500 samples/vehicle, or UCI-HAR by subject; MLP-64 / MLP-512 / CNN; $\eta{=}0.05$, $T{=}50$ [200], $\mathcal{T}{=}\{5,10,20,30,40\}$, $N{=}20$ [10--200] \\",
         r"DT, trust & $\epsilon_{\mathrm{dt}}{=}0.05$ [0--0.4], 5 m / 0.5 m/s, $\mu{=}0.5$; $c_{\min}{=}0$, $n_{\min}{=}0.5$, $n_{\max}{=}2$ [1.2--3], $\lambda_f{=}0.9$, $\theta{=}0.5$ \\",
         r"Double DQN & $(8{+}2K)$--64--64--$K$, Adam $10^{-3}$, $\gamma{=}0.95$, replay 20k, batch 64, target 100, clip 10, $\varepsilon{:}1{\to}0.05$, \ResTrainEpisodes{} episodes \\",
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_params_c.tex", "w").write("\n".join(L))


# ------------------------------------------------------------------ compact figures
def fig_main_c(D, S):
    """Three panels: cumulative energy, accuracy-energy frontier, backlog over 200 rounds."""
    fig, ax = plt.subplots(1, 3, figsize=(7.15, 1.6))
    for key, lbl in CTL_C:
        rs = D.get(f"ctl_{key}_adaptive", [])
        if not rs or key == "random":
            continue
        cE = np.mean([np.cumsum(r["energy"]) for r in rs], 0)
        st = dict(lw=1.7, color="k") if key == "dqn" else dict(lw=0.9)
        ax[0].plot(np.arange(1, len(cE) + 1), cE, label=lbl, **st)
    Eb = np.mean([r["E_bar"] for r in D["ctl_dqn_adaptive"]])
    ax[0].plot(np.arange(1, 51), Eb * np.arange(1, 51), "k:", lw=1, label=r"budget $t\bar E$")
    ax[0].set_xlabel("Round $t$"); ax[0].set_ylabel("Cum. energy (J)"); ax[0].legend(ncol=2, fontsize=5)
    mk = dict(fixed0="o", fixed2="o", fixed4="o", threshold="P", greedy="s", lyapunov="D", dqn="*")
    for key, lbl in CTL_C:
        if key not in S or key == "random":
            continue
        x, y = ci(S[key]["E"])[0], ci(S[key]["acc"], True)[0]
        col = "0.55" if key.startswith("fixed") else dict(threshold="C4", greedy="C1", lyapunov="C0", dqn="k")[key]
        ax[1].errorbar(x, y, xerr=ci(S[key]["E"])[1], yerr=ci(S[key]["acc"], True)[1], marker=mk[key],
                       color=col, ms=7 if key == "dqn" else 4, lw=0, elinewidth=0.7, capsize=1.2,
                       label=None if key.startswith("fixed") and key != "fixed0" else (r"fixed $\tau$" if key == "fixed0" else lbl))
    fx = sorted([(ci(S[k]["E"])[0], ci(S[k]["acc"], True)[0]) for k in ["fixed0", "fixed2", "fixed4"] if k in S])
    ax[1].plot([p[0] for p in fx], [p[1] for p in fx], "-", color="0.55", lw=0.8)
    ax[1].axvline(Eb * 50, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel(r"$\sum_tE(t)$ (J)"); ax[1].set_ylabel("Test acc. (%)"); ax[1].legend(fontsize=5, loc="lower right")
    for key, c in [("fixed2", "C0"), ("greedy", "C1"), ("lyapunov", "C2"), ("dqn", "k")]:
        rs = D.get(f"long_{key}", [])
        if not rs:
            continue
        Q = np.array([np.array(r["Q"]) / r["E_bar"] for r in rs])
        x = np.arange(1, Q.shape[1] + 1)
        ax[2].plot(x, Q.mean(0), color=c, lw=1.1)
        ax[2].fill_between(x, Q.min(0), Q.max(0), color=c, alpha=.13, lw=0)
    ax[2].set_xlabel("Round $t$ ($T{=}200$)"); ax[2].set_ylabel(r"Backlog $Q(t)/\bar E$")
    fig.tight_layout(pad=0.3); fig.savefig(f"{P}/fig_main_c.pdf"); plt.close(fig)


def fig_robust_c(D):
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.5), sharey=True)
    mk = dict(fedavg="o", fedprox="s", krum="^", median="v", trmean="D", fltrust="P", ours="*")
    for k, a_ in enumerate(["signflip", "adaptive_max"]):
        for ag in AGG_LBL:
            xs = [0, .1, .2, .3]
            ys = [ci(acc(D[f"rob_{ag}_none_0"]), True)[0]] + \
                 [ci(acc(D.get(f"rob_{ag}_{a_}_{r}", [])), True)[0] if D.get(f"rob_{ag}_{a_}_{r}") else np.nan for r in xs[1:]]
            st = dict(color="k", lw=1.5, ms=5) if ag == "ours" else dict(ms=2.2, lw=0.8)
            ax[k].plot(xs, ys, marker=mk[ag], label=AGG_LBL[ag], **st)
        for ag, c in [("ours", "k"), ("median", "C3")]:
            xs2 = [.35, .4, .45, .5]
            key = a_ if a_ != "adaptive_max" else "adaptive_max"
            ys2 = [ci(acc(D.get(f"hr_{ag}_{key}_{r}", [])), True)[0] if D.get(f"hr_{ag}_{key}_{r}") else np.nan for r in xs2]
            if np.isfinite(ys2).any():
                ax[k].plot(xs2, ys2, ls="--", marker=mk[ag], color=c, ms=2.5, lw=0.8)
        ax[k].set_title("Sign-flip" if a_ == "signflip" else "Boundary (adaptive)", fontsize=7)
        ax[k].set_xlabel(r"$\rho$")
    ax[0].set_ylabel("Test acc. (%)"); ax[0].set_ylim(0, 92); ax[0].legend(fontsize=4.5, ncol=2, loc="lower left")
    fig.tight_layout(pad=0.3); fig.savefig(f"{P}/fig_robust_c.pdf"); plt.close(fig)




SHORT = {"threshold": "bang-bang", "greedy": "Greedy-DT", "lyapunov": "Lyap.-greedy", "dqn": "DQN (ours)"}


def fig_all_c(D, S):
    """One wide figure for the 8-page version: frontier, backlog, and two robustness panels."""
    fig, ax = plt.subplots(1, 4, figsize=(7.15, 1.38))
    Eb = np.mean([r["E_bar"] for r in D["ctl_dqn_adaptive"]])
    mk = dict(fixed0="o", fixed2="o", fixed4="o", threshold="P", greedy="s", lyapunov="D", dqn="*")
    for key, lbl in CTL_C:
        if key not in S or key == "random":
            continue
        x, y = ci(S[key]["E"])[0], ci(S[key]["acc"], True)[0]
        col = "0.55" if key.startswith("fixed") else dict(threshold="C4", greedy="C1", lyapunov="C0", dqn="k")[key]
        ax[0].errorbar(x, y, xerr=ci(S[key]["E"])[1], yerr=ci(S[key]["acc"], True)[1], marker=mk[key],
                       color=col, ms=7 if key == "dqn" else 4, lw=0, elinewidth=0.7, capsize=1.2,
                       label=None if key.startswith("fixed") and key != "fixed0" else (r"fixed $\tau$" if key == "fixed0" else SHORT.get(key, lbl)))
    fx = sorted([(ci(S[k]["E"])[0], ci(S[k]["acc"], True)[0]) for k in ["fixed0", "fixed2", "fixed4"] if k in S])
    ax[0].plot([p[0] for p in fx], [p[1] for p in fx], "-", color="0.55", lw=0.8)
    ax[0].axvline(Eb * 50, color="k", ls=":", lw=0.8)
    ax[0].set_xlabel(r"$\sum_tE(t)$ (J)"); ax[0].set_ylabel("Test acc. (%)")
    ax[0].legend(fontsize=5.4, loc="lower right", handlelength=1.0, labelspacing=0.2,
                 borderpad=0.2, handletextpad=0.4, borderaxespad=0.3)
    ax[0].set_title("(a) accuracy vs energy", fontsize=6.5)
    for key, c, lbl in [("fixed2", "C0", r"fixed $\tau{=}20$"), ("greedy", "C1", "Greedy-DT"),
                        ("lyapunov", "C2", "Lyap.-greedy"), ("dqn", "k", "DQN (ours)")]:
        rs = D.get(f"long_{key}", [])
        if not rs:
            continue
        Q = np.array([np.array(r["Q"]) / r["E_bar"] for r in rs])
        x = np.arange(1, Q.shape[1] + 1)
        ax[1].plot(x, Q.mean(0), color=c, lw=1.1, label=lbl)
        ax[1].fill_between(x, Q.min(0), Q.max(0), color=c, alpha=.13, lw=0)
    ax[1].set_xlabel("Round $t$ ($T{=}200$)"); ax[1].set_ylabel(r"Backlog $Q(t)/\bar E$")
    ax[1].legend(fontsize=5.4, loc="upper left", handlelength=1.2, labelspacing=0.25, borderpad=0.25); ax[1].set_title("(b) long-horizon backlog", fontsize=6.5)
    mk2 = dict(fedavg="o", fedprox="s", krum="^", median="v", trmean="D", fltrust="P", ours="*")
    for k, a_ in enumerate(["signflip", "adaptive_max"]):
        axk = ax[2 + k]
        for ag in AGG_LBL:
            xs = [0, .1, .2, .3]
            ys = [ci(acc(D[f"rob_{ag}_none_0"]), True)[0]] + \
                 [ci(acc(D.get(f"rob_{ag}_{a_}_{r}", [])), True)[0] if D.get(f"rob_{ag}_{a_}_{r}") else np.nan for r in xs[1:]]
            st = dict(color="k", lw=1.5, ms=5) if ag == "ours" else dict(ms=2.2, lw=0.8)
            axk.plot(xs, ys, marker=mk2[ag], label=AGG_LBL[ag], **st)
        for ag, c in [("ours", "k"), ("median", "C3")]:
            xs2 = [.35, .4, .45, .5]
            ys2 = [ci(acc(D.get(f"hr_{ag}_{a_}_{r}", [])), True)[0] if D.get(f"hr_{ag}_{a_}_{r}") else np.nan for r in xs2]
            if np.isfinite(ys2).any():
                axk.plot(xs2, ys2, ls="--", marker=mk2[ag], color=c, ms=2.5, lw=0.8)
        axk.set_xlabel(r"$\rho$"); axk.set_ylim(0, 92)
        axk.set_title(("(c) sign-flip" if k == 0 else "(d) boundary (adaptive)"), fontsize=6.5)
    ax[2].set_ylabel("Test acc. (%)")
    ax[3].set_yticklabels([])
    ax[3].legend(fontsize=5.6, ncol=2, loc="lower left", handlelength=1.3, columnspacing=0.7,
                 labelspacing=0.25, borderpad=0.25, framealpha=0.9)
    fig.tight_layout(pad=0.25); fig.savefig(f"{P}/fig_all_c.pdf"); plt.close(fig)


if __name__ == "__main__":
    D = load()
    training_macros(); reference_macros()
    tab_feasibility(D); tab_control(D); tab_robust(D); tab_nmax(D); tab_trust()
    tab_ablation(D); tab_overhead(D); tab_tasks(D); tab_sens(D)   # full versions -> supplement
    fig_queue(D)                                           # long-horizon macros
    tab_params_c(); tab_feas_c(D); tab_robust_c(D); tab_trust_abl_c(D)
    S = tab_control_c(D)
    fig_main_c(D, S); fig_robust_c(D); fig_all_c(D, S); fig_control(D, S)
    with open(f"{P}/results_macros.tex", "w") as f:
        f.write("% auto-generated\n")
        dig = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
                             "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine", ".": "p", "_": ""})
        for k, v in MAC.items():
            f.write(f"\\newcommand{{\\Res{k.translate(dig)}}}{{{v}}}\n")
    print("macros:", len(MAC))
