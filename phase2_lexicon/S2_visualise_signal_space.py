#!/usr/bin/env python3
"""
S2_visualise_signal_space.py  [final_outcome_phase2]
All 8 decision figures.  Run AFTER S3 + S4.

CHANGES FROM PREVIOUS VERSION
- PAR_CHD_THRESHOLD = 0.20 (was 0.30)
- Ratio formula: par/(par+chd) in [0,1]  (was par/(chd+1), unbounded)
- Fig 6: removed entities from removed_by_ratio.csv shown below threshold
- Fig 7: both removed and kept plotted; named noise examples annotated
- Fig 8: left (noise) panel reads actual removed_by_ratio.csv
- All figures: larger canvas, annotations repositioned to avoid overlap
"""

import logging, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from matplotlib.lines import Line2D
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
TOP_PCT           = 75
PAR_CHD_THRESHOLD = 0.20
DPI               = 600
B                 = 21   # base font size

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE    = Path("/home/satyartha.p/Manan/CVD_BERT_phase2/final_outcome_phase2")
RAW     = BASE / "intermediary" / "19_filtered_candidates.csv"
T1_F    = BASE / "lexicon" / "T1_entities.csv"
T2_F    = BASE / "lexicon" / "T2_entities.csv"
T3_F    = BASE / "lexicon" / "T3_entities.csv"
REM_RAT = BASE / "lexicon" / "removed_by_ratio.csv"
REM_STY = BASE / "lexicon" / "removed_by_sty.csv"
REM_ANC = BASE / "lexicon" / "removed_cvd_anchor.csv"
FIG_DIR = BASE / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = BASE / "logs";    LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── COLOURS ───────────────────────────────────────────────────────────────────
C_T1  = "#16a34a"; C_T2  = "#1d4ed8"; C_T3  = "#9ca3af"
C_CTD = "#d97706"; C_THR = "#dc2626"; C_NOI = "#f97316"
C_CLN = "#0ea5e9"; C_REM = "#be123c"

PALETTE = [
    "#e6194b","#3cb44b","#4363d8","#f58231","#911eb4","#42d4f4",
    "#f032e6","#469990","#9a6324","#800000","#aaffc3","#808000",
    "#ffd8b1","#000075","#a9a9a9","#1a7aff","#ff6b35","#2ecc71",
    "#9b59b6","#e74c3c","#1abc9c","#f39c12","#2980b9","#27ae60",
    "#8e44ad","#c0392b","#16a085","#d35400","#7f8c8d","#2c3e50",
    "#e91e63","#00bcd4","#8bc34a","#ff5722","#607d8b",
]
MARKERS = {"SEMMEDDB|CTD": "^", "SEMMEDDB": "s", "CTD": "o"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": B,
    "axes.titlesize": B+4, "axes.labelsize": B+2,
    "xtick.labelsize": B-1, "ytick.labelsize": B-1,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "#f9fafb",
})


def setup_log():
    log = logging.getLogger("S2"); log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
        for h in (logging.StreamHandler(),
                  logging.FileHandler(LOG_DIR/"S2_visualise_signal_space.log",
                                      mode="w", encoding="utf-8")):
            h.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
    return log


def save(fig, name, log):
    p = FIG_DIR / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); log.info(f"  Saved: {p}")


def kde_fill(ax, data, color, label, bw=0.04):
    data = np.array(data); data = data[~np.isnan(data) & (data > 0)]
    if len(data) < 2: return 1.0
    kde = gaussian_kde(data, bw_method=bw)
    xs  = np.linspace(max(data.min()-0.02,0), min(data.max()+0.02,1.01), 500)
    ys  = kde(xs)
    ax.fill_between(xs, ys, alpha=0.50, color=color, label=label)
    ax.plot(xs, ys, color=color, lw=2.5, alpha=0.95)
    return float(ys.max())


def num_cols(df_):
    for c in ["semmeddb_pmids","semmeddb_n_diseases","ctd_pmids","ctd_n_diseases",
              "umls_par_count","umls_chd_count","composite_score"]:
        if c in df_.columns:
            df_[c] = pd.to_numeric(df_[c], errors="coerce").fillna(0)
    denom = df_["umls_par_count"] + df_["umls_chd_count"]
    df_["par_chd_ratio"] = np.where(denom > 0, df_["umls_par_count"] / denom, 0.0)
    return df_


def annot(ax, xv, yv, label, color, off=(0.12, 0.22), fs=None):
    fs = fs or (B - 6)
    ax.scatter([xv], [yv], c=color, s=230, edgecolors="black", linewidths=1.5, zorder=7)
    ax.annotate(label, xy=(xv, yv), xytext=(xv+off[0], yv+off[1]),
                fontsize=fs, fontweight="bold", color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, lw=1.2, alpha=0.93),
                zorder=8)


def main():
    log = setup_log(); t0 = time.time()
    log.info("="*70); log.info("S2 — All Decision Figures  [final_outcome_phase2]")

    raw   = num_cols(pd.read_csv(RAW))
    t1    = num_cols(pd.read_csv(T1_F))
    t2    = num_cols(pd.read_csv(T2_F))
    t3    = num_cols(pd.read_csv(T3_F))
    rem_r = num_cols(pd.read_csv(REM_RAT))
    log.info(f"  raw={len(raw):,}  T1={len(t1):,}  T2={len(t2):,}  T3={len(t3):,}")
    log.info(f"  removed_by_ratio={len(rem_r):,}")

    s_t2 = t2[t2["source"]=="SEMMEDDB"]; s_t3 = t3[t3["source"]=="SEMMEDDB"]
    c_t2 = t2[t2["source"]=="CTD"];      c_t3 = t3[t3["source"]=="CTD"]
    semmed_thresh = float(s_t2["composite_score"].min()) if len(s_t2) else 0
    ctd_thresh    = float(c_t2["composite_score"].min()) if len(c_t2) else 0
    s_t2_med = float(s_t2["composite_score"].median())
    s_t3_med = float(s_t3["composite_score"].median())
    c_t2_med = float(c_t2["composite_score"].median())
    c_t3_med = float(c_t3["composite_score"].median())
    log.info(f"  SemMedDB thresh={semmed_thresh:.4f}  CTD thresh={ctd_thresh:.4f}")

    # ── FIG 1 ─────────────────────────────────────────────────────────────────
    log.info("Fig 1 — Cross-source overlap scatter...")
    fig, ax = plt.subplots(figsize=(24, 20))
    fig.suptitle(
        "Fig 1  |  Cross-Source Signal Overlap\n"
        "T1 = confirmed by BOTH SemMedDB NLP extraction AND CTD human curation\n"
        "Top-right quadrant = high evidence on both axes  ·  ▲ = T1 entities",
        fontsize=B+4, fontweight="bold", y=1.01)
    ax.set_facecolor("#f9fafb")
    xlim = (np.log10(0.5), np.log10(5000)); ylim = (np.log10(0.5), np.log10(400))
    x_thr = np.log10(2); y_thr = np.log10(2)
    ax.fill_between([x_thr,xlim[1]], y_thr, ylim[1], color="#dcfce7", alpha=0.4, zorder=0)
    ax.fill_between([xlim[0],x_thr], ylim[0], ylim[1], color="#fff7ed", alpha=0.35, zorder=0)
    ax.fill_between([x_thr,xlim[1]], ylim[0], y_thr, color="#dbeafe", alpha=0.35, zorder=0)
    for src in ["SEMMEDDB","CTD","SEMMEDDB|CTD"]:
        m = raw[raw["source"]==src]
        ax.scatter(np.log10(m["semmeddb_pmids"]+1), np.log10(m["ctd_pmids"]+1),
                   marker=MARKERS[src], c="#d1d5db", s=18, alpha=0.2, linewidths=0, zorder=2)
    n15b = raw[raw["source"]=="SEMMEDDB|CTD"].nlargest(15,"semmeddb_pmids")
    n15s = raw[raw["source"]=="SEMMEDDB"].nlargest(15,"semmeddb_pmids")
    n15c = raw[raw["source"]=="CTD"].nlargest(15,"ctd_pmids")
    handles_named = []
    for i, (_, row) in enumerate(pd.concat([n15b,n15s,n15c]).iterrows()):
        xv=np.log10(row["semmeddb_pmids"]+1); yv=np.log10(row["ctd_pmids"]+1)
        col=PALETTE[i%len(PALETTE)]; mkr=MARKERS[row["source"]]
        ax.scatter([xv],[yv],marker=mkr,c=col,s=200,alpha=0.92,edgecolors="black",
                   linewidths=1.2,zorder=5)
        handles_named.append(Line2D([0],[0],marker=mkr,color="w",markerfacecolor=col,
            markeredgecolor="black",markeredgewidth=1.2,markersize=13,
            label=str(row["preferred_name"])[:28]))
    ax.axvline(x_thr,color="#374151",lw=1.5,ls=":",alpha=0.5)
    ax.axhline(y_thr,color="#374151",lw=1.5,ls=":",alpha=0.5)
    ax.text(np.log10(1200),np.log10(60),
            f"T1 ZONE\n▲ Both sources agreed\n(n={len(t1):,})",
            color=C_T1,fontsize=B+1,fontweight="bold",ha="center",va="center",alpha=0.85)
    ax.text(np.log10(0.7),np.log10(60),"CTD only\n●",
            color=C_CTD,fontsize=B-1,ha="center",alpha=0.75)
    ax.text(np.log10(300),np.log10(0.65),"SemMedDB only\n■",
            color=C_T2,fontsize=B-1,ha="center",alpha=0.75)
    src_handles=[
        Line2D([0],[0],marker="^",color="w",markerfacecolor="#6b7280",
               markeredgecolor="black",markersize=14,label="SEMMEDDB+CTD ▲"),
        Line2D([0],[0],marker="s",color="w",markerfacecolor="#6b7280",
               markeredgecolor="black",markersize=14,label="SEMMEDDB only ■"),
        Line2D([0],[0],marker="o",color="w",markerfacecolor="#6b7280",
               markeredgecolor="black",markersize=14,label="CTD only ●"),
    ]
    ax.legend(handles=src_handles,fontsize=B-2,loc="upper left",framealpha=0.92,title="Source")
    tx=[1,5,10,50,100,500,1000,3000]; ty=[1,2,5,10,50,100,300]
    ax.set_xticks([np.log10(v+1) for v in tx])
    ax.set_xticklabels([str(v) for v in tx],fontsize=B-2,rotation=30,ha="right")
    ax.set_yticks([np.log10(v+1) for v in ty])
    ax.set_yticklabels([str(v) for v in ty],fontsize=B-2)
    ax.set_xlabel("SemMedDB PMIDs  [log scale]",fontsize=B+1)
    ax.set_ylabel("CTD PMIDs  [log scale]",fontsize=B+1)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    fig.legend(handles=handles_named,loc="lower center",ncol=5,fontsize=B-5,
               framealpha=0.95,title="Named entities (top 15 per source)",
               title_fontsize=B-4,bbox_to_anchor=(0.5,-0.05))
    fig.subplots_adjust(bottom=0.24)
    save(fig,"S2_fig1_overlap_signal.png",log)

    # ── FIG 2 ─────────────────────────────────────────────────────────────────
    log.info("Fig 2 — SemMedDB signal space...")
    s_all = raw[raw["source"].isin(["SEMMEDDB","SEMMEDDB|CTD"])]
    fig, ax = plt.subplots(figsize=(22,18))
    fig.suptitle(
        "Fig 2  |  SemMedDB Signal Space\n"
        "x = unique papers where NLP found CAUSES/PREDISPOSES CVD  ·  "
        "y = distinct CVD diseases linked",
        fontsize=B+3,fontweight="bold",y=1.01)
    ax.set_facecolor("#f0f7ff")
    for src,col in [("SEMMEDDB|CTD",C_T1),("SEMMEDDB",C_T2)]:
        m = s_all[s_all["source"]==src]
        ax.scatter(np.log10(m["semmeddb_pmids"]+1),np.log10(m["semmeddb_n_diseases"]+1),
                   c=col,s=18,alpha=0.3,linewidths=0,label=f"{src} (n={len(m):,})",zorder=2)
    for name,col,off in [
        ("Smoking",              C_T2, ( 0.12, 0.22)),
        ("Obesity",              C_T2, ( 0.12,-0.35)),
        ("Hypercholesterolemia", C_T2, ( 0.10, 0.28)),
        ("C-reactive protein",   C_T2, (-0.85, 0.28)),
        ("cholesterol",          C_T1, ( 0.12, 0.22)),
        ("homocysteine",         C_T1, (-1.30, 0.22)),
        ("Disease",              C_NOI,( 0.12, 0.22)),
    ]:
        row = s_all[s_all["preferred_name"].str.lower()==name.lower()]
        if row.empty: continue
        r=row.iloc[0]
        annot(ax,np.log10(r["semmeddb_pmids"]+1),np.log10(r["semmeddb_n_diseases"]+1),
              name,col,off)
    tv=[0,1,2,5,10,50,100,500,2000]; td=[0,1,2,5,10,20,50,100,200]
    ax.set_xticks([np.log10(v+1) for v in tv])
    ax.set_xticklabels([str(v) for v in tv],fontsize=B-3,rotation=30)
    ax.set_yticks([np.log10(v+1) for v in td])
    ax.set_yticklabels([str(v) for v in td],fontsize=B-3)
    ax.set_xlabel("SemMedDB PMIDs  [log scale]",fontsize=B+1)
    ax.set_ylabel("SemMedDB N diseases  [log scale]",fontsize=B+1)
    ax.legend(fontsize=B-2,framealpha=0.92)
    save(fig,"S2_fig2_semmeddb_signal.png",log)

    # ── FIG 3 ─────────────────────────────────────────────────────────────────
    log.info("Fig 3 — CTD signal space...")
    c_all = raw[raw["source"].isin(["CTD","SEMMEDDB|CTD"])]
    fig, ax = plt.subplots(figsize=(22,18))
    fig.suptitle(
        "Fig 3  |  CTD Signal Space\n"
        "x = unique human-curated papers  ·  y = distinct CVD diseases curated",
        fontsize=B+3,fontweight="bold",y=1.01)
    ax.set_facecolor("#fffbeb")
    for src,col in [("SEMMEDDB|CTD",C_T1),("CTD",C_CTD)]:
        m = c_all[c_all["source"]==src]
        ax.scatter(np.log10(m["ctd_pmids"]+1),np.log10(m["ctd_n_diseases"]+1),
                   c=col,s=18,alpha=0.3,linewidths=0,label=f"{src} (n={len(m):,})",zorder=2)
    for name,col,off in [
        ("cholesterol",  C_T1, ( 0.12, 0.22)),
        ("homocysteine", C_T1, ( 0.12,-0.35)),
        ("Isoproterenol",C_T1, (-1.20, 0.22)),
    ]:
        row = c_all[c_all["preferred_name"].str.lower()==name.lower()]
        if row.empty: continue
        r=row.iloc[0]
        annot(ax,np.log10(r["ctd_pmids"]+1),np.log10(r["ctd_n_diseases"]+1),name,col,off)
    tv=[0,1,2,5,10,50,100,500]; td=[0,1,2,5,10,20,50,100]
    ax.set_xticks([np.log10(v+1) for v in tv])
    ax.set_xticklabels([str(v) for v in tv],fontsize=B-3,rotation=30)
    ax.set_yticks([np.log10(v+1) for v in td])
    ax.set_yticklabels([str(v) for v in td],fontsize=B-3)
    ax.set_xlabel("CTD PMIDs  [log scale]",fontsize=B+1)
    ax.set_ylabel("CTD N diseases  [log scale]",fontsize=B+1)
    ax.legend(fontsize=B-2,framealpha=0.92)
    save(fig,"S2_fig3_ctd_signal.png",log)

    # ── FIG 4 ─────────────────────────────────────────────────────────────────
    log.info("Fig 4 — KDE distributions...")
    fig, axes = plt.subplots(1,2,figsize=(34,18))
    fig.suptitle(
        f"Fig 4  |  Tier Assignment — Composite Score Distributions\n"
        f"T2 = top {100-TOP_PCT}% per source stratum  ·  T3 = bottom {TOP_PCT}%\n"
        "Composite score = geometric mean of within-stratum percentile ranks",
        fontsize=B+5,fontweight="bold",y=1.02)

    def kde_panel(ax,t2d,t3d,thr,t2m,t3m,c2,bg,title,xlabel):
        ax.set_facecolor(bg)
        ym3=kde_fill(ax,t3d["composite_score"].values,C_T3,f"T3 — bottom {TOP_PCT}%  (n={len(t3d):,})")
        ym2=kde_fill(ax,t2d["composite_score"].values,c2,f"T2 — top {100-TOP_PCT}%  (n={len(t2d):,})")
        ym=max(ym3,ym2)*1.18
        ax.axvline(thr,color=C_THR,lw=4,ls="--",zorder=8)
        ax.text(thr+0.01,ym*0.95,f"p{TOP_PCT} = {thr:.3f}",color=C_THR,fontsize=B,
                fontweight="bold",va="top",bbox=dict(boxstyle="round,pad=0.5",fc="white",ec=C_THR,lw=2))
        ax.axvline(t2m,color=c2,lw=2.5,ls=":",zorder=7)
        ax.text(t2m+0.008,ym*0.68,f"T2 median\n{t2m:.3f}",color=c2,fontsize=B-2,
                fontweight="bold",va="top",
                bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=c2,lw=1.5))
        ax.axvline(t3m,color=C_T3,lw=2.5,ls=":",zorder=7)
        ax.text(t3m-0.01,ym*0.50,f"T3 median\n{t3m:.3f}",color="#4b5563",fontsize=B-2,
                fontweight="bold",va="top",ha="right",
                bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=C_T3,lw=1.5))
        ax.text(thr*0.55,ym*0.85,"T3",color="#6b7280",fontsize=B+10,
                fontweight="bold",ha="center",alpha=0.3)
        ax.text((thr+1.01)*0.5,ym*0.85,"T2",color=c2,fontsize=B+10,
                fontweight="bold",ha="center",alpha=0.3)
        ax.set_ylim(0,ym); ax.set_xlim(0.15,1.02)
        ax.set_xlabel(xlabel,fontsize=B+1); ax.set_ylabel("Density",fontsize=B+1)
        ax.set_title(title,fontsize=B+3,pad=18,fontweight="bold")
        ax.legend(fontsize=B-1,framealpha=0.95,loc="upper left")

    kde_panel(axes[0],s_t2,s_t3,semmed_thresh,s_t2_med,s_t3_med,C_T2,"#f0f7ff",
              f"SemMedDB Stratum  (n={len(s_t2)+len(s_t3):,})\n"
              "Signals: semmeddb_pmids × semmeddb_n_diseases",
              "Composite score (geometric mean of percentile ranks)")
    kde_panel(axes[1],c_t2,c_t3,ctd_thresh,c_t2_med,c_t3_med,C_CTD,"#fffbeb",
              f"CTD Stratum  (n={len(c_t2)+len(c_t3):,})\n"
              "Signals: ctd_pmids × ctd_n_diseases",
              "Composite score (geometric mean of percentile ranks)")
    plt.tight_layout(pad=4)
    save(fig,"S2_fig4_kde_distributions.png",log)

    # ── FIG 5 ─────────────────────────────────────────────────────────────────
    log.info("Fig 5 — Cumulative curves...")
    fig, axes = plt.subplots(1,2,figsize=(34,18))
    fig.suptitle(
        "Fig 5  |  Cumulative Score Curve — Knee at the 75th Percentile\n"
        "Entities sorted by composite score descending.\n"
        "Blue shaded = T2 (top 25%)  ·  Grey shaded = T3 (bottom 75%)",
        fontsize=B+5,fontweight="bold",y=1.02)

    def cum_panel(ax,t2d,t3d,thr,t2m,t3m,c2,bg,title):
        ax.set_facecolor(bg)
        pool=pd.concat([t2d,t3d]).sort_values("composite_score",ascending=False).reset_index(drop=True)
        pool["rank"]=np.arange(1,len(pool)+1)
        n2=len(t2d); sm=pool["composite_score"].max()
        ax.axvspan(0,n2,alpha=0.12,color=c2,zorder=0)
        ax.axvspan(n2,len(pool),alpha=0.08,color=C_T3,zorder=0)
        ax.plot(pool["rank"],pool["composite_score"],color="#1f2937",lw=2.5,alpha=0.9,zorder=3)
        ax.axvline(n2,color=C_THR,lw=3.5,ls="--",zorder=6)
        ax.text(n2+len(pool)*0.01,sm*0.97,f"p{TOP_PCT} = {thr:.3f}\n(n={n2:,} → T2)",
                color=C_THR,fontsize=B-1,fontweight="bold",va="top",
                bbox=dict(boxstyle="round,pad=0.4",fc="white",ec=C_THR,lw=2))
        ax.axhline(t2m,color=c2,lw=2,ls=":",zorder=5)
        ax.text(n2*0.05,t2m+sm*0.015,f"T2 median = {t2m:.3f}",color=c2,fontsize=B-2,
                fontweight="bold",bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=c2,lw=1.5))
        ax.axhline(t3m,color=C_T3,lw=2,ls=":",zorder=5)
        ax.text(n2+(len(pool)-n2)*0.05,t3m+sm*0.015,f"T3 median = {t3m:.3f}",
                color="#4b5563",fontsize=B-2,fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=C_T3,lw=1.5))
        ax.text(n2*0.45,sm*0.50,f"T2\n(n={n2:,})",color=c2,fontsize=B+5,
                fontweight="bold",ha="center",alpha=0.45)
        ax.text(n2+(len(pool)-n2)*0.45,sm*0.50,f"T3\n(n={len(t3d):,})",
                color="#6b7280",fontsize=B+5,fontweight="bold",ha="center",alpha=0.45)
        ax.set_xlabel("Entity rank within stratum (score descending)",fontsize=B+1)
        ax.set_ylabel("Composite score",fontsize=B+1)
        ax.set_title(title,fontsize=B+3,pad=18,fontweight="bold")
        ax.set_ylim(0,sm*1.10); ax.set_xlim(0,len(pool)+10)

    cum_panel(axes[0],s_t2,s_t3,semmed_thresh,s_t2_med,s_t3_med,C_T2,"#f0f7ff",
              f"SemMedDB Stratum  (n={len(s_t2)+len(s_t3):,})")
    cum_panel(axes[1],c_t2,c_t3,ctd_thresh,c_t2_med,c_t3_med,C_CTD,"#fffbeb",
              f"CTD Stratum  (n={len(c_t2)+len(c_t3):,})")
    plt.tight_layout(pad=4)
    save(fig,"S2_fig5_cumulative_curve.png",log)

    # ── FIG 6 — WITH removed entities below threshold ─────────────────────────
    log.info("Fig 6 — Parent vs Child scatter...")
    all_kept = pd.concat([t1,t2,t3])
    hd_kept  = all_kept[(all_kept["umls_par_count"]>0)|(all_kept["umls_chd_count"]>0)].copy()
    hd_rem   = rem_r[(rem_r["umls_par_count"]>0)|(rem_r["umls_chd_count"]>0)].copy()

    fig, ax = plt.subplots(figsize=(24,20))
    fig.suptitle(
        "Fig 6  |  UMLS Hierarchy Position: Parent Count vs Child Count\n"
        f"Ratio = par / (par + chd)  ∈  [0,1]  ·  Threshold = {PAR_CHD_THRESHOLD}\n"
        "Orange = REMOVED (below threshold, generic root nodes)  ·  "
        "Blue = KEPT (above threshold, specific entities)",
        fontsize=B+3,fontweight="bold",y=1.02)
    ax.set_facecolor("#f9fafb")

    # Draw threshold curve: par/(par+chd)=T  →  par = T*chd/(1-T)
    chd_v = np.linspace(0,np.log10(12000),300)
    T = PAR_CHD_THRESHOLD
    par_line = np.log10(T*(10**chd_v)/(1-T)+1)
    ax.plot(chd_v,par_line,color=C_THR,lw=3,ls="--",zorder=6,
            label=f"ratio = {PAR_CHD_THRESHOLD}")
    ax.fill_between(chd_v,par_line,0,alpha=0.07,color=C_NOI,
                    label=f"REMOVED (ratio < {PAR_CHD_THRESHOLD})")
    ax.fill_between(chd_v,par_line,np.log10(10001),alpha=0.05,color=C_CLN,
                    label=f"KEPT (ratio ≥ {PAR_CHD_THRESHOLD})")

    ax.scatter(np.log10(hd_kept["umls_chd_count"]+1),np.log10(hd_kept["umls_par_count"]+1),
               c=C_CLN,s=12,alpha=0.18,linewidths=0,zorder=2,
               label=f"Kept entities (n={len(hd_kept):,})")
    ax.scatter(np.log10(hd_rem["umls_chd_count"]+1),np.log10(hd_rem["umls_par_count"]+1),
               c=C_NOI,s=12,alpha=0.30,linewidths=0,zorder=3,
               label=f"Removed by ratio (n={len(hd_rem):,})")

    # Noise examples (from removed) — offsets tuned to avoid overlap
    for name,off in [("Disease",                    ( 0.20,  0.55)),
                     ("Therapeutic procedure",       ( 0.20, -0.55)),
                     ("Pharmaceutical Preparations", ( 0.20,  0.45)),
                     ("Syndrome",                   (-0.50, -0.45))]:
        row=hd_rem[hd_rem["preferred_name"].str.lower()==name.lower()]
        if row.empty: row=all_kept[all_kept["preferred_name"].str.lower()==name.lower()]
        if row.empty: continue
        r=row.iloc[0]
        annot(ax,np.log10(r["umls_chd_count"]+1),np.log10(r["umls_par_count"]+1),
              f"{name}\n(r={r['par_chd_ratio']:.2f})",C_REM,off,fs=B-6)

    # Clean examples (from kept — verified above threshold)
    # C-reactive protein: ~7 children, 12 parents → sits far left, offset RIGHT
    # Hyperhomocysteinemia: ~2 children, 9 parents → also far left, offset RIGHT
    # Smoking: ~8 children, 8 parents → mid-left, offset RIGHT
    # Obesity: ~106 children, 41 parents → mid-right of kept zone, offset UP-RIGHT
    for name,off in [("Smoking",              ( 0.20,  0.55)),
                     ("Obesity",              ( 0.20,  0.55)),
                     ("Hyperhomocysteinemia", ( 0.20, -0.55)),
                     ("C-reactive protein",   ( 0.20, -0.55))]:
        row=hd_kept[hd_kept["preferred_name"].str.lower()==name.lower()]
        if row.empty: continue
        r=row.iloc[0]
        if r["par_chd_ratio"] < PAR_CHD_THRESHOLD: continue
        annot(ax,np.log10(r["umls_chd_count"]+1),np.log10(r["umls_par_count"]+1),
              f"{name}\n(r={r['par_chd_ratio']:.2f})",C_CLN,off,fs=B-6)

    tv=[0,1,2,5,10,20,50,100,500,1000,5000]
    ax.set_xticks([np.log10(v+1) for v in tv])
    ax.set_xticklabels([str(v) for v in tv],fontsize=B-3,rotation=30)
    ax.set_yticks([np.log10(v+1) for v in tv])
    ax.set_yticklabels([str(v) for v in tv],fontsize=B-3)
    ax.set_xlabel("Number of children in UMLS  [log scale]\n← more children = more generic",fontsize=B+1)
    ax.set_ylabel("Number of parents in UMLS  [log scale]",fontsize=B+1)
    # Move legend to lower right — away from annotations on left
    ax.legend(fontsize=B-2,framealpha=0.95,loc="lower right")
    ax.set_xlim(-0.1,np.log10(9000)); ax.set_ylim(-0.1,np.log10(400))
    save(fig,"S2_fig6_parent_child_scatter.png",log)

    # ── FIG 7 — Ranked ratio: removed + kept ──────────────────────────────────
    log.info("Fig 7 — Ranked ratio curves...")
    fig, axes = plt.subplots(1,2,figsize=(34,18))
    fig.suptitle(
        f"Fig 7  |  Ranked Par:Chd Ratio — Natural Boundary at {PAR_CHD_THRESHOLD}\n"
        "Ratio = par / (par + chd)  ·  Entities sorted ascending\n"
        "Orange = REMOVED  ·  Blue = KEPT  ·  Named examples annotated",
        fontsize=B+4,fontweight="bold",y=1.02)

    def ratio_panel(ax,kept_df,removed_df,tier_name,bg,ct):
        ax.set_facecolor(bg)
        kept_has  = kept_df[(kept_df["umls_par_count"]+kept_df["umls_chd_count"])>0].copy()
        rem_has   = removed_df[(removed_df["umls_par_count"]+removed_df["umls_chd_count"])>0].copy()
        kept_has["_g"]="kept"; rem_has["_g"]="removed"
        both = pd.concat([kept_has,rem_has]).sort_values("par_chd_ratio").reset_index(drop=True)
        both["rank"]=np.arange(1,len(both)+1)
        nn=(both["par_chd_ratio"]<PAR_CHD_THRESHOLD).sum()
        nc=(both["par_chd_ratio"]>=PAR_CHD_THRESHOLD).sum()
        ax.axvspan(0,nn,alpha=0.12,color=C_NOI,zorder=0,
                   label=f"REMOVED: ratio < {PAR_CHD_THRESHOLD}  (n={nn:,})")
        ax.axvspan(nn,len(both),alpha=0.08,color=C_CLN,zorder=0,
                   label=f"KEPT: ratio ≥ {PAR_CHD_THRESHOLD}  (n={nc:,})")
        rem_plot=both[both["_g"]=="removed"]; kept_plot=both[both["_g"]=="kept"]
        ax.scatter(rem_plot["rank"],rem_plot["par_chd_ratio"],
                   c=C_NOI,s=10,alpha=0.5,linewidths=0,zorder=3)
        ax.scatter(kept_plot["rank"],kept_plot["par_chd_ratio"],
                   c=C_CLN,s=10,alpha=0.3,linewidths=0,zorder=3)
        ax.plot(both["rank"],both["par_chd_ratio"],color="#1f2937",lw=1.5,alpha=0.5,zorder=4)
        ax.axvline(nn,color=C_THR,lw=3.5,ls="--",zorder=6)
        ax.axhline(PAR_CHD_THRESHOLD,color=C_THR,lw=2,ls=":",alpha=0.7)
        ax.text(nn+len(both)*0.01,min(both["par_chd_ratio"].max()*0.93,15),
                f"Threshold = {PAR_CHD_THRESHOLD}\n({nn:,} removed)",
                color=C_THR,fontsize=B-1,fontweight="bold",va="top",
                bbox=dict(boxstyle="round,pad=0.4",fc="white",ec=C_THR,lw=2))
        # Noise labels (staggered)
        noise_ex=[("Disease",0.06),("Syndrome",0.14),
                  ("Pharmaceutical Preparations",0.22)]
        for nm,yo in noise_ex:
            row=both[both["preferred_name"].str.lower()==nm.lower()]
            if row.empty: continue
            r=row.iloc[0]
            ax.annotate(f"{nm}\n(r={r['par_chd_ratio']:.2f})",
                        xy=(r["rank"],r["par_chd_ratio"]),
                        xytext=(r["rank"]-len(both)*0.04,r["par_chd_ratio"]+yo),
                        fontsize=B-7,color=C_REM,fontweight="bold",
                        arrowprops=dict(arrowstyle="->",color=C_REM,lw=1),
                        bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=C_REM,lw=1,alpha=0.92),
                        zorder=8)
        # Clean labels
        for nm,yo in [("Smoking",-0.12),("C-reactive protein",-0.20)]:
            row=both[both["preferred_name"].str.lower()==nm.lower()]
            if row.empty: continue
            r=row.iloc[0]
            ax.annotate(f"{nm}\n(r={r['par_chd_ratio']:.2f})",
                        xy=(r["rank"],r["par_chd_ratio"]),
                        xytext=(r["rank"]+len(both)*0.02,r["par_chd_ratio"]+yo),
                        fontsize=B-7,color=C_CLN,fontweight="bold",
                        arrowprops=dict(arrowstyle="->",color=C_CLN,lw=1),
                        bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=C_CLN,lw=1,alpha=0.92),
                        zorder=8)
        ax.set_xlabel("Entity rank (ratio ascending)",fontsize=B+1)
        ax.set_ylabel("Ratio = par / (par + chd)",fontsize=B+1)
        ax.set_title(f"{tier_name}  (n with MRREL = {len(both):,})",
                     fontsize=B+3,pad=18,fontweight="bold",color=ct)
        ax.legend(fontsize=B-2,framealpha=0.92,loc="upper left")
        ax.set_ylim(-0.05,min(both["par_chd_ratio"].max()*1.12,20))

    ratio_panel(axes[0],pd.concat([t2,t3]),rem_r,"T2+T3 (kept) + removed","#f0f7ff",C_T2)
    ratio_panel(axes[1],t1,rem_r,"T1 (kept) + removed","#f0fff4",C_T1)
    plt.tight_layout(pad=4)
    save(fig,"S2_fig7_ratio_ranked.png",log)

    # ── FIG 8 — Ratio bands: left panel from removed_by_ratio ─────────────────
    log.info("Fig 8 — Ratio bands...")
    all_t2t3 = pd.concat([t2,t3])
    bands = [
        (f"0 – {PAR_CHD_THRESHOLD}\nREMOVED  (generic roots)", (0.001,PAR_CHD_THRESHOLD),True),
        (f"{PAR_CHD_THRESHOLD} – 0.40\nKEPT  (borderline)",    (PAR_CHD_THRESHOLD,0.40),False),
        ("0.40 – 0.60\nKEPT  (moderate)",                      (0.40,0.60),             False),
        ("0.60 – 0.80\nKEPT  (specific)",                       (0.60,0.80),             False),
        ("0.80 – 1.0\nKEPT  (very specific)",                   (0.80,1.00),             False),
        ("> 1.0\nKEPT  (leaf / no children)",                   (1.00,999),              False),
    ]
    fig, axes = plt.subplots(2,3,figsize=(42,30))
    fig.suptitle(
        f"Fig 8  |  Named Examples by Par:Chd Ratio Band\n"
        f"Ratio = par / (par + chd)  ·  Threshold = {PAR_CHD_THRESHOLD}\n"
        "Left panel = REMOVED entities (from removed_by_ratio.csv)  ·  "
        "Right panels = KEPT entities (T2+T3)  ·  Bar length = SemMedDB PMIDs",
        fontsize=B+5,fontweight="bold",y=1.01)
    for ax,(bl,(lo,hi),is_noise) in zip(axes.flat,bands):
        if is_noise:
            bd=rem_r[(rem_r["par_chd_ratio"]>=lo)&(rem_r["par_chd_ratio"]<hi)
                    ].sort_values("semmeddb_pmids",ascending=False).head(10)
            nb=len(rem_r[(rem_r["par_chd_ratio"]>=lo)&(rem_r["par_chd_ratio"]<hi)])
            src_label="removed"
        else:
            bd=all_t2t3[(all_t2t3["par_chd_ratio"]>=lo)&(all_t2t3["par_chd_ratio"]<hi)
                       ].sort_values("semmeddb_pmids",ascending=False).head(10)
            nb=len(all_t2t3[(all_t2t3["par_chd_ratio"]>=lo)&(all_t2t3["par_chd_ratio"]<hi)])
            src_label="T2+T3"
        bc=C_REM if is_noise else C_CLN
        ax.set_facecolor("#fff5f5" if is_noise else "#f0fff4")
        if bd.empty:
            ax.text(0.5,0.5,"No entities in this band",ha="center",va="center",
                    fontsize=B,transform=ax.transAxes)
            ax.set_title(f"{bl}\n(n = {nb:,})",fontsize=B,fontweight="bold",color=bc,pad=14)
            continue
        yp=np.arange(len(bd),0,-1); mp=max(bd["semmeddb_pmids"].max(),1)
        ax.barh(yp,bd["semmeddb_pmids"].values,color=bc,alpha=0.72,height=0.65)
        for y_,(_, row) in zip(yp,bd.iterrows()):
            nm=str(row["preferred_name"])[:36]
            st=str(row.get("semantic_type",""))[:22]
            rt=row["par_chd_ratio"]
            ax.text(-mp*0.02,y_,f"{nm}  [{st}]  r={rt:.2f}",
                    ha="right",va="center",fontsize=B-7,fontweight="bold",color=bc)
            ax.text(row["semmeddb_pmids"]+mp*0.01,y_,
                    f"{int(row['semmeddb_pmids']):,}",va="center",fontsize=B-7)
        ax.set_yticks([]); ax.set_xlabel("SemMedDB PMIDs",fontsize=B-1)
        ax.set_xlim(-mp*0.58,mp*1.15)
        for sp in ax.spines.values():
            sp.set_edgecolor(bc); sp.set_linewidth(2.5)
        ax.set_title(f"{bl}\n(n = {nb:,} in {src_label})",
                     fontsize=B,fontweight="bold",pad=14,color=bc)
    plt.tight_layout(pad=4)
    save(fig,"S2_fig8_ratio_bands.png",log)

    elapsed=(time.time()-t0)/60
    log.info("="*70); log.info("S2 COMPLETE")
    log.info(f"  8 figures → {FIG_DIR}"); log.info(f"  Elapsed: {elapsed:.1f} min")
    log.info("="*70)

if __name__=="__main__":
    main()