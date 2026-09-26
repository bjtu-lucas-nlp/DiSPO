"""Compact, evidence-preserving scientific figures; no model/data mutation."""
from __future__ import annotations

from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
import numpy as np

PALETTE = {"purple": "#b2a2c7", "blue": "#8fb5e3", "orange": "#fac08f",
           "red": "#da9694", "sand": "#dfd9c4"}
INK, MUTED, GRID = "#28313b", "#67717c", "#e9edf1"
ARM_COLORS = [PALETTE[k] for k in ("red", "blue", "sand", "purple")]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0,
        "axes.titlesize": 9.4, "axes.titleweight": "semibold", "axes.titlepad": 10,
        "axes.labelsize": 8.6, "xtick.labelsize": 8.1, "ytick.labelsize": 8.1,
        "legend.fontsize": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#a7afb7",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans", "savefig.bbox": None,
    })


def stat(s, scale=1):
    if not isinstance(s, dict) or not math.isfinite(float(s.get("mean", float("nan")))):
        raise ValueError("Missing/invalid estimate: never replace missing evidence with zero")
    y = float(s["mean"]) * scale
    lo, hi = s.get("ci95_low"), s.get("ci95_high")
    if lo is not None and hi is not None:
        lo, hi = float(lo)*scale, float(hi)*scale
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError("Invalid confidence interval")
    else:
        lo = hi = np.nan
    return y, lo, hi


def axes(ax, title, ylabel=None, grid="y"):
    ax.set_title(title, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=3)
    ax.grid(axis=grid, color=GRID, lw=.65)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def save(fig, out, name, dpi):
    # Pixel bounds catch accidental clipped panel titles before export.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w, h = fig.bbox.width, fig.bbox.height
    outside = []
    for ax in fig.axes:
        for t in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label,
                  *ax.get_xticklabels(), *ax.get_yticklabels()]:
            if not t.get_visible() or not t.get_text():
                continue
            b = t.get_window_extent(renderer)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > w+1 or b.y1 > h+1:
                outside.append(t.get_text())
    if outside:
        raise ValueError(f"Clipped text in {name}: {outside}")
    paths = []
    for ext in ("pdf", "svg", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi, facecolor="white", bbox_inches=None)
        paths.append(str(p))
    plt.close(fig)
    return paths, {"figure": name, "out_of_canvas_axis_text": outside}


def method_color(c):
    return PALETTE["orange"] if int(c.get("training_k", 0)) == 1 else PALETTE["red"]


def research(data):
    fig, aa = plt.subplots(1, 4, figsize=(7.2, 2.55))
    fig.subplots_adjust(left=.068, right=.987, bottom=.22, top=.74, wspace=.64)
    specs = [("margin", "(a) Preference", "Reward margin", 1),
             ("accuracy", "(b) Ranking", "Accuracy (%)", 100),
             ("slate_mass", "(c) Slate support", r"Mean $Z_S$ (%)", 100),
             ("greedy", "(d) Violations", "Greedy violation (%)", 100)]
    for ax, (key, title, ylabel, scale) in zip(aa, specs):
        axes(ax, title, ylabel)
        baseline = None
        for c in data["curves"]:
            points = sorted(c["points"], key=lambda p:p["step"])
            x = np.array([p["step"] for p in points], dtype=float)
            if np.any(np.diff(x) <= 0):
                raise ValueError("Duplicate/out-of-order checkpoint steps")
            y, lo, hi = np.array([stat(p[key], scale) for p in points]).T
            color = method_color(c)
            marker = "o" if c["training_k"] == 1 else "^"
            ax.fill_between(x, lo, hi, color=color, alpha=.19, linewidth=0)
            ax.plot(x, y, color=color, lw=1.7, marker=marker, ms=3.8,
                    mec="white", mew=.5, zorder=4)
            if x[0] == 0:
                if baseline is not None and not math.isclose(baseline, y[0], abs_tol=1e-8):
                    raise ValueError("Inconsistent common SFT baseline")
                baseline = y[0]
        if baseline is not None:
            ax.axhline(baseline, color=PALETTE["purple"], ls=(0,(3,3)), lw=.95, zorder=2)
            ax.plot(0, baseline, "s", color=PALETTE["purple"], ms=4.6, mec="white", mew=.5, zorder=6)
        ax.set_xlim(-65, 2090)
        ax.set_xticks([0,1000,2000], ["0","1k","2k"])
        if key == "accuracy":
            ax.set_ylim(55,75); ax.set_yticks([55,60,65,70,75])
        elif key in {"slate_mass","greedy"}:
            ax.set_ylim(-3,104); ax.set_yticks([0,25,50,75,100])
        else:
            ax.set_ylim(-.08, max(2.5, ax.get_ylim()[1]*1.06))
    handles = [Line2D([],[], color=method_color(c), marker="o" if c["training_k"]==1 else "^",
                     lw=1.7, ms=4, label=c["label"]) for c in data["curves"]]
    handles.append(Line2D([],[],color=PALETTE["purple"],ls="--",marker="s",ms=4,lw=1,label="SFT reference"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55,1.00), ncol=3,
               frameon=False, handlelength=1.8, columnspacing=1.9)
    fig.text(.535,.060,"Optimizer step",ha="center",fontsize=9)
    return fig


def hpoint(ax, y, s, color, scale=1, marker="o", filled=True):
    m,lo,hi=stat(s,scale)
    if math.isfinite(lo) and math.isfinite(hi):
        ax.hlines(y,lo,hi,color=color,lw=1.25,zorder=2)
        ax.plot([lo,hi],[y,y],"|",color=color,ms=4,mew=.85,zorder=2)
    ax.plot(m,y,marker=marker,ms=5.7,mfc=color if filled else "white",mec=INK,
            mew=.45,ls="none",zorder=4)


def motivation(data):
    rows=data["ablations"]
    if len(rows)!=4 or len({r["batch"] for r in rows})!=1:
        raise ValueError("Expected four matched ablations with a common effective batch")
    fig, aa=plt.subplots(1,3,figsize=(7.2,2.65))
    fig.subplots_adjust(left=.183,right=.987,bottom=.265,top=.76,wspace=.47)
    labels=["S-DPO","+ Prefix","+ Dual Mass","+ LPR (0.1)"]
    for ax in aa:
        ax.set_ylim(3.55,-.55);ax.set_yticks(range(4));ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y",length=0)
        for y in range(4):
            ax.axhline(y,color=GRID,lw=.6,zorder=0)
    aa[0].set_yticklabels(labels,color=INK,fontsize=9)
    aa[1].set_yticklabels([]); aa[2].set_yticklabels([])
    for ax,title in zip(aa,["(a) Slate support","(b) Violations","(c) Ranking"]):
        ax.set_title(title,loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.6)
    budget=float(data["budget_nats"])
    all_positive=all(stat(r["mass_nll"])[1]>0 for r in rows)
    if not all_positive or budget<=0:
        raise ValueError("Log mass plot requires positive estimates/intervals")
    aa[0].set_xscale("log");aa[0].set_xlim(.005,6)
    aa[0].set_xticks([.01,.1,1], ["0.01","0.1","1"])
    aa[0].xaxis.set_minor_locator(NullLocator())
    aa[0].axvline(budget,color=MUTED,ls=(0,(3,3)),lw=.85,zorder=1)
    aa[0].text(budget,.99,r"$\epsilon$",transform=aa[0].get_xaxis_transform(),
               ha="center",va="top",color=MUTED,fontsize=9,
               bbox={"facecolor":"white","edgecolor":"none","pad":.3})
    aa[0].set_xlabel(r"Mean $-\log Z_S$ (nats)",labelpad=6)
    aa[1].set_xscale("log");aa[1].set_xlim(.12,80)
    aa[1].set_xticks([.2,1,10], ["0.2","1","10"])
    aa[1].set_xlim(.12,80);aa[1].xaxis.set_minor_locator(NullLocator())
    aa[1].set_xlabel("Violation rate (%)",labelpad=6)
    aa[2].set_xlim(57,74);aa[2].set_xticks([60,65,70]);aa[2].set_xlabel("Accuracy (%)",labelpad=6)
    for i,(r,color) in enumerate(zip(rows,ARM_COLORS)):
        hpoint(aa[0],i,r["mass_nll"],color)
        for key,off,marker,fill in [("greedy",-.10,"o",False),("sample10",.10,"D",True)]:
            if stat(r[key],100)[1]<=0:
                raise ValueError("A zero interval cannot be silently hidden on a log axis")
            hpoint(aa[1],i+off,r[key],color,100,marker,fill)
        hpoint(aa[2],i,r["accuracy"],color,100)
    fig.text(.183,.96,f"Matched ablations  |  effective batch {rows[0]['batch']}",
             color=MUTED,fontsize=8.6,va="top")
    handles=[Line2D([],[],ls="none",marker="o",mfc="white",mec=INK,ms=5,label="Greedy"),
             Line2D([],[],ls="none",marker="D",mfc=PALETTE["blue"],mec=INK,mew=.5,ms=5,label="Sample-10")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.58,.015),ncol=2,
               frameon=False,handlelength=1,columnspacing=2)
    return fig


def sweep(data):
    rows=sorted(data["sweep"],key=lambda r:r["lambda_rank"])
    if not rows:raise ValueError("No sweep evidence")
    fig,aa=plt.subplots(1,3,figsize=(7.2,2.55))
    fig.subplots_adjust(left=.078,right=.985,bottom=.23,top=.76,wspace=.52)
    chosen=float(data["highlight_lambda"])
    xx=np.array([r["lambda_rank"] for r in rows])
    for ax,key,title,ylabel,scale in zip(aa,["accuracy","outside_slate_risk","mass_nll"],
        ["(a) Candidate ranking","(b) Outside-slate risk","(c) Mass penalty"],
        ["Accuracy (%)",r"Mean $(1-Z_S)$ (%)",r"Mean $-\log Z_S$ (nats)"],[100,100,1]):
        axes(ax,title,ylabel)
        yy,lo,hi=np.array([stat(r[key],scale) for r in rows]).T
        ax.plot(xx,yy,color=PALETTE["purple"],lw=1.7,zorder=3)
        ax.vlines(xx,lo,hi,color=PALETTE["purple"],lw=1.2,zorder=2)
        ax.plot(xx,lo,"_",color=PALETTE["purple"],ms=5)
        ax.plot(xx,hi,"_",color=PALETTE["purple"],ms=5)
        for x,y in zip(xx,yy):
            selected=math.isclose(x,chosen)
            ax.plot(x,y,marker="D" if selected else "o",ms=6 if selected else 4.5,
                    mfc=PALETTE["purple"],mec=INK if selected else "white",mew=.65,zorder=4)
        ax.set_xticks(xx,[f"{v:g}" for v in xx]);ax.set_xlim(xx[0]-.005,xx[-1]+.005)
        if key=="accuracy":
            ax.set_ylim(58,72);ax.set_yticks([60,65,70])
            for x,y in zip(xx,yy): ax.annotate(f"{y:.2f}",(x,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
        elif key=="mass_nll":
            ax.axhline(float(data["budget_nats"]),ls=(0,(3,3)),color=MUTED,lw=.85)
            ax.set_ylim(0,max(hi)*1.12)
        else: ax.set_ylim(0,max(hi)*1.15)
    batches=sorted({r.get("batch") for r in rows})
    fig.text(.078,.96,"Separate validation sweep  |  effective batch " + "/".join(map(str,batches)),
             fontsize=8.6,color=MUTED,va="top")
    fig.text(.535,.06,r"Ranking weight $\lambda_{\mathrm{rank}}$",ha="center",fontsize=9)
    return fig


def logs(data):
    fig,aa=plt.subplots(1,4,figsize=(7.2,2.6))
    fig.subplots_adjust(left=.071,right=.987,bottom=.245,top=.74,wspace=.66)
    curves=data["curves"]
    if len(curves)!=2:raise ValueError("Expected DPO and S-DPO log curves")
    for i,c in enumerate(curves):
        ax=aa[i];name="DPO" if c["training_k"]==1 else "S-DPO"
        axes(ax,f"({'ab'[i]}) {name} loss","Preference loss")
        col=method_color(c)
        for field in ["loss_train","loss_eval"]:
            xy=np.asarray(c["values"][field],dtype=float)
            if not len(xy):continue
            if field.endswith("train"):
                ax.scatter(xy[:,0],xy[:,1],s=3,color=col,alpha=.28,edgecolors="none",zorder=2)
            else:
                ax.plot(xy[:,0],xy[:,1],color=INK,lw=1.3,marker="o",ms=3.7,mfc=col,mec=INK,mew=.55,zorder=4)
        ax.set_ylim(bottom=0)
        ax=aa[i+2];axes(ax,f"({'cd'[i]}) {name}","Implicit reward")
        for key,col in [("chosen",PALETTE["blue"]),("rejected",PALETTE["orange"])]:
            for phase in ["train","eval"]:
                xy=np.asarray(c["values"][key+"_"+phase],dtype=float)
                if not len(xy):continue
                if phase=="train": ax.scatter(xy[:,0],xy[:,1],s=3,color=col,alpha=.28,edgecolors="none",zorder=2)
                else: ax.plot(xy[:,0],xy[:,1],color=col,lw=1.5,marker="o",ms=3.6,mec=INK,mew=.4,zorder=4)
        ax.axhline(0,color=MUTED,lw=.6,ls=(0,(3,3)))
    for ax in aa:
        ax.set_xlim(-55,2060);ax.set_xticks([0,1000,2000],["0","1k","2k"])
    handles=[Line2D([],[],ls="none",marker=".",ms=5,color=MUTED,alpha=.5,label="Train (raw)"),
             Line2D([],[],lw=1.3,marker="o",ms=3.5,color=INK,label="Validation"),
             Line2D([],[],lw=2,color=PALETTE["blue"],label="Chosen"),
             Line2D([],[],lw=2,color=PALETTE["orange"],label="Rejected")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.545,1.0),ncol=4,frameon=False,
               handlelength=1.3,columnspacing=1.3,handletextpad=.5)
    fig.text(.535,.068,"Optimizer step",ha="center",fontsize=9)
    return fig


CAPTIONS = {
"research_problem_training": r"""\textbf{Preference progress does not guarantee valid generation.}
MovieLens validation, $n=1{,}324$ prompts from 61 users, one training seed (1958).
(a) Minimum SFT-relative reward margin against all 19 unchosen slate items.
(b) Policy-ranking accuracy using EOS-inclusive, unnormalized sequence log-probabilities.
(c) Exact probability mass of the displayed slate strings, not the entire catalog.
(d) Strict catalog-string violation rate under unconstrained greedy decoding, against the observed-union diagnostic catalog.
Markers denote all measured checkpoints; lines only connect measurements, without smoothing.
Shading shows pointwise 95\% prompt-weighted user-cluster bootstrap intervals, not simultaneous or multi-seed uncertainty.
The SFT reference is shared; its zero reward margin is an identity. Drift is non-monotonic.
Greedy violations are not estimates of ancestral probability mass outside the slate.""",
"method_motivation_training": r"""\textbf{Support control and ranking have distinct trade-offs.}
Matched MovieLens validation endpoints (effective batch 16, seed 1958), evaluated on 1,324 prompts from 61 users.
Rows cumulatively add Prefix, Dual Mass, and LPR ($\lambda_{\mathrm{rank}}=0.1$) to the compute-matched S-DPO baseline;
they are separate trained models, not a training trajectory.
(a) Mean negative log slate mass (logarithmic horizontal axis); the dashed line is the SFT-calibrated budget $\epsilon=0.0083969$ nats,
not evidence that the held-out constraint is satisfied.
(b) Greedy and nucleus sample-10 strict catalog violation rates (logarithmic horizontal axis).
Sample-10 measures the invalid-output fraction, not the per-prompt any-invalid event.
(c) EOS-inclusive policy-ranking accuracy; adding LPR need not improve all metrics.
Bars are pointwise 95\% user-cluster intervals. Catalog scope is observed-union diagnostic; slate mass is not catalog mass.
The separate batch-32 LPR sweep is not pooled into this matched comparison.""",
"lambda_rank_sensitivity": r"""\textbf{LPR weight trades off ranking and sequence support.}
A separate full-method MovieLens validation sweep with effective batch 32 and seed 1958.
(a) EOS-inclusive policy-ranking accuracy. (b) Mean outside-slate sequence risk $1-Z_S$, calculated from complete candidate-sequence scores,
not a measured catalog violation rate. (c) Mean negative log slate mass; the dashed line is the fixed SFT budget.
Diamonds mark the validation-selected $\lambda_{\mathrm{rank}}=0.03$, not established statistical superiority or held-out test performance.
All three settings use identical training controls within this sweep. Bars are 95\% user-cluster intervals across 1,324 validation prompts / 61 users.
No free-generation results are inferred from these ranking-only evaluations.""",
"training_log_diagnostics": r"""\textbf{Optimization signals from the original training logs.}
MovieLens, seed 1958. (a,b) DPO ($K=1$) and S-DPO ($K=3$) preference losses; their absolute scales are not directly interchangeable.
(c,d) Chosen and rejected SFT-relative implicit rewards. Faint points show every raw training log entry without temporal smoothing;
rejected rewards summarize $K$-dependent negative sets and are not directly comparable as a common full-slate quantity.
Lines and outlined markers denote separate validation evaluations at the actual logged steps.
The nine logged validation evaluations end at step 1791; no step-1986 validation point is imputed.
Teacher-forced rewards and losses are not direct measurements of catalog support or free-generation validity.""",
}


def render_all(data, out: Path, dpi=400):
    style()
    outputs,checks=[],[]
    for function,source,name in [(research,"problem","research_problem_training"),
                                 (motivation,"motivation","method_motivation_training"),
                                 (sweep,"motivation","lambda_rank_sensitivity"),
                                 (logs,"logs","training_log_diagnostics")]:
        fig=function(data[source])
        paths,check=save(fig,out,name,dpi)
        outputs.extend(paths);checks.append(check)
    return outputs,checks
