"""visualization/visualizer.py — Publication figures for 5-class PTB-XL"""
import os,sys,numpy as np,pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt,matplotlib.patches as mp,seaborn as sns
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR,CLASS_NAMES

FD=os.path.join(RESULTS_DIR,"figures"); os.makedirs(FD,exist_ok=True)
C={"SCFL-SMOGS":"#1565C0","FedAvg_NoDefense":"#C62828",
   "FedAvg_Krum":"#E65100","FedAvg_Gatekeeper":"#2E7D32",
   "FedEraser":"#6A1B9A","Retrain":"#4E342E"}
AL={"gradient_scaling":"Gradient Scaling","label_flipping":"Label Flipping",
    "backdoor":"Backdoor","stealth":"Stealth"}
sns.set_theme(style="whitegrid",context="paper",font_scale=1.25)
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})

def _sv(fig,name):
    p=os.path.join(FD,name); fig.savefig(p,dpi=300,bbox_inches="tight")
    plt.close(fig); return p

def fig_convergence(logs):
    atks=list(logs.keys()); n=len(atks)
    cols=min(2,n); rows=(n+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(8*cols,5*rows),squeeze=False)
    for i,atk in enumerate(atks):
        ax=axes[i//cols][i%cols]
        for m,lg in logs[atk].items():
            r=[l["round"] for l in lg]; v=[l["val_acc"] for l in lg]
            ax.plot(r,v,label=m,color=C.get(m,"gray"),lw=2,marker="o",ms=3)
        ax.set_title(AL.get(atk,atk),fontweight="bold")
        ax.set_ylabel("Validation Accuracy"); ax.set_ylim(0,1.05)
        ax.legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel("Round")
    for i in range(len(atks),rows*cols): axes[i//cols][i%cols].set_visible(False)
    fig.suptitle("SCFL-SMOGS: Convergence Under Four Byzantine Attacks\n"
                 "(PTB-XL 5-class | N=10 | f=3 | α=0.5)",
                 fontweight="bold",fontsize=13)
    plt.tight_layout(); return _sv(fig,"fig1_convergence.pdf")

def fig_mta(table):
    df=pd.DataFrame(table); atks=sorted(df["attack"].unique())
    methods=[m for m in C if m in df["method"].unique()]
    x=np.arange(len(atks)); w=0.18
    fig,ax=plt.subplots(figsize=(14,6))
    for i,m in enumerate(methods):
        sub=df[df["method"]==m].set_index("attack")
        vals=[sub.loc[a,"mta"] if a in sub.index else 0 for a in atks]
        bars=ax.bar(x+i*w,vals,w,label=m,color=C.get(m,"gray"),
                    alpha=0.88,edgecolor="white",lw=1)
        for b,v in zip(bars,vals):
            ax.text(b.get_x()+b.get_width()/2,v+0.003,f"{v:.3f}",
                    ha="center",va="bottom",fontsize=7.5,rotation=90,fontweight="bold")
    ax.set_xticks(x+w*1.5); ax.set_xticklabels([AL.get(a,a) for a in atks],fontsize=11)
    ax.set_ylabel("Main Task Accuracy (MTA)",fontsize=12); ax.set_ylim(0,1.1)
    ax.legend(fontsize=9); ax.set_title("MTA: SCFL-SMOGS vs Baselines (PTB-XL)",fontweight="bold")
    plt.tight_layout(); return _sv(fig,"fig2_mta.pdf")

def fig_per_class(cls_results):
    """Per-class accuracy heatmap — proves minority class learning."""
    methods=list(cls_results.keys()); n_cls=len(CLASS_NAMES)
    data=np.array([[cls_results[m][c] for c in range(n_cls)] for m in methods])
    fig,ax=plt.subplots(figsize=(9,4))
    im=ax.imshow(data,cmap="RdYlGn",vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(n_cls)); ax.set_xticklabels(CLASS_NAMES,fontsize=11)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods,fontsize=9)
    for i in range(len(methods)):
        for j in range(n_cls):
            ax.text(j,i,f"{data[i,j]:.3f}",ha="center",va="center",
                    fontsize=9,fontweight="bold",
                    color="white" if data[i,j]<0.5 else "black")
    plt.colorbar(im,ax=ax,label="Accuracy")
    ax.set_title("Per-Class Accuracy Heatmap (PTB-XL 5-class)\n"
                 "Green=correct detection | Red=class ignored",fontweight="bold")
    plt.tight_layout(); return _sv(fig,"fig_cls_accuracy.pdf")

def fig_bsr_asr(data):
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,metric in zip(axes,["BSR","ASR"]):
        atks=list(data.keys())
        before=[data[a].get(f"{metric}_before",0) for a in atks]
        after =[data[a].get(f"{metric}_after", 0) for a in atks]
        x=np.arange(len(atks))
        ax.bar(x-0.2,before,0.35,label="Before SM-OGS",color="#C62828",alpha=0.85,edgecolor="white",lw=1)
        ax.bar(x+0.2,after, 0.35,label="After SM-OGS", color="#1565C0",alpha=0.85,edgecolor="white",lw=1)
        ax.set_xticks(x); ax.set_xticklabels([AL.get(a,a) for a in atks])
        ax.set_ylabel(metric,fontsize=12); ax.set_ylim(0,1.18); ax.legend()
        ax.set_title(f"{metric}: Before vs After SM-OGS",fontweight="bold")
        for xi,(b,a) in enumerate(zip(before,after)):
            ax.text(xi-0.2,b+0.02,f"{b:.3f}",ha="center",fontsize=10,color="#C62828",fontweight="bold")
            ax.text(xi+0.2,a+0.02,f"{a:.3f}",ha="center",fontsize=10,color="#1565C0",fontweight="bold")
            if b>1e-3:
                pct=(b-a)/max(b,1e-9)*100
                ax.text(xi,max(b,a)+0.09,f"↓{pct:.0f}%",ha="center",
                        fontsize=9,color="green",fontweight="bold")
    fig.suptitle("SM-OGS Phase III: Surgical Unlearning Efficacy\n"
                 "(Before/after measured on same model instance)",fontweight="bold")
    plt.tight_layout(); return _sv(fig,"fig3_bsr_asr.pdf")

def fig_latency(lat):
    speedup_fe=np.array(lat["FedEraser"])/np.array(lat["SM-OGS"])
    speedup_rt=np.array(lat["Retrain"])  /np.array(lat["SM-OGS"])
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,5))
    for m in ["SM-OGS","FedEraser","Retrain"]:
        v=lat.get(m,[]);
        if not v: continue
        ax1.plot(lat["edr"],v,marker="s",lw=2,label=m,color=C.get(m,C["SCFL-SMOGS"]))
        ax1.fill_between(lat["edr"],np.array(v)*0.85,np.array(v)*1.15,alpha=0.1,
                          color=C.get(m,C["SCFL-SMOGS"]))
    ax1.set_yscale("log"); ax1.set_xlabel("EDR"); ax1.set_ylabel("Latency (ms, log)")
    ax1.set_title("Unlearning Latency vs EDR",fontweight="bold"); ax1.legend()
    ax2.plot(lat["edr"],speedup_fe,marker="^",lw=2,color="#6A1B9A",label="vs FedEraser")
    ax2.plot(lat["edr"],speedup_rt,marker="s",lw=2,color="#4E342E",label="vs Retrain")
    ax2.set_xlabel("EDR"); ax2.set_ylabel("Speedup (×)")
    ax2.set_title("SM-OGS Speedup Factor",fontweight="bold"); ax2.legend()
    for i,(edr,sf) in enumerate(zip(lat["edr"],speedup_fe)):
        ax2.annotate(f"{sf:.0f}×",xy=(edr,sf),xytext=(0,8),
                     textcoords="offset points",ha="center",fontsize=9,color="#6A1B9A")
    fig.suptitle("SM-OGS Unlearning Efficiency vs Baselines",fontweight="bold")
    plt.tight_layout(); return _sv(fig,"fig4_latency.pdf")

def fig_shapley(hist):
    n=len(hist); fig,axes=plt.subplots(1,n,figsize=(5*n,4.5),squeeze=False)
    rp=mp.Patch(color="#C62828",label="Attacker"); bp=mp.Patch(color="#1565C0",label="Benign")
    for i,(atk,d) in enumerate(hist.items()):
        ax=axes[0][i]; sc=d["scores"]; ia=d["is_att"]
        cids=sorted(sc.keys()); vals=[sc[c] for c in cids]
        ax.bar(cids,vals,color=["#C62828" if ia.get(c,False) else "#1565C0" for c in cids],
               edgecolor="white",alpha=0.9)
        tau_val=np.median(vals)-2.5*np.median(np.abs(np.array(vals)-np.median(vals)))
        tl=plt.Line2D([0],[0],color="orange",ls="--",label=f"τ={tau_val:.4f}")
        ax.axhline(tau_val,color="orange",ls="--",lw=2)
        ax.axhspan(min(vals)-0.01,tau_val,alpha=0.08,color="red")
        ax.set_title(AL.get(atk,atk),fontweight="bold"); ax.set_xlabel("Client ID")
        ax.set_ylabel("φᵢ"); ax.legend(handles=[rp,bp,tl],fontsize=8)
    fig.suptitle("LOO-Shapley Gatekeeper Scores (Red zone = quarantined)",fontweight="bold")
    plt.tight_layout(); return _sv(fig,"fig5_shapley.pdf")

def fig_noniid(data):
    fig,ax=plt.subplots(figsize=(9,5))
    for m,d in data.items():
        ax.plot(d["alpha"],d["mta"],marker="o",lw=2,label=m,color=C.get(m,"gray"),ms=8)
        for alpha,v in zip(d["alpha"],d["mta"]):
            ax.annotate(f"{v:.3f}",xy=(alpha,v),xytext=(0,8),
                        textcoords="offset points",ha="center",fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("Dirichlet α (log)"); ax.set_ylabel("MTA")
    ax.set_title("Non-IID Sensitivity (α=0.1→5.0)",fontweight="bold")
    ax.legend(); plt.tight_layout(); return _sv(fig,"fig6_noniid.pdf")

def fig_cm(cm,title="",fname="fig7_cm"):
    fig,ax=plt.subplots(figsize=(7,6))
    norm=cm.astype(float)/cm.sum(axis=1,keepdims=True).clip(min=1)
    sns.heatmap(norm,annot=cm,fmt="d",cmap="Blues",xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES,ax=ax,vmin=0,vmax=1,
                annot_kws={"size":10,"weight":"bold"})
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    ax.set_title(title or "Confusion Matrix",fontweight="bold")
    plt.tight_layout(); return _sv(fig,f"{fname}.pdf")

def fig_tau(tau_res):
    taus=sorted(tau_res.keys())
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(taus,[tau_res[t]["n_quarantined"] for t in taus],
            marker="s",color="#C62828",lw=2,ms=8,label="Quarantined")
    ax.plot(taus,[tau_res[t]["n_trusted"] for t in taus],
            marker="o",color="#1565C0",lw=2,ms=8,label="Trusted")
    ax.axvline(-0.015,color="orange",ls="--",lw=2,label="τ=−0.015")
    ax.set_xlabel("Threshold τ"); ax.set_ylabel("Clients")
    ax.set_title("Gatekeeper τ Sensitivity\n"
                 "(Ideal: quarantine=3, trusted=7)",fontweight="bold")
    ax.legend(); plt.tight_layout(); return _sv(fig,"fig8_tau.pdf")
