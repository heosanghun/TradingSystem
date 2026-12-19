"""Figures redrawn from the paired forecast and decision ledgers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from pathlib import Path
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":10,"svg.fonttype":"path","pdf.fonttype":42})
OUT=Path("manuscript")


def save(fig,name):
    for fmt in ("svg","pdf"):
        fig.savefig(OUT/(name+"."+fmt),bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


def paths():
    colors=["#345d87","#9c4a2c","#216e56","#95619c","#a67a17","#333e53","#007a9e","#c93340"]
    labels=["현금","전액 보유","25% 고정","PPO","Ridge","XGB","XGB+그래프","통합 교사"]
    names="Cash Hold Quarter PPO Ridge XGB Graph Teacher".split()
    fig,axes=plt.subplots(2,1,figsize=(9.3,7.8),sharex=True)
    for ax,mode,title in zip(axes,["fixed","dynamic"],["(a) 편도 고정 5bp","(b) 편도 고정 5bp + 상대 ATR의 10%"]):
        ret=pd.read_csv(f"results/{mode}.csv",index_col=0,parse_dates=True)
        for j,(n,c,m,l) in enumerate(zip(names,colors,"ox^sD+v*",labels)):
            s=((1+ret[n]).cumprod()-1)*100
            ax.plot(s.index,s,color=c,label=l,linewidth=1.35 if j==7 else .9,
                    marker=m,markersize=5,markevery=(160*j,1599),mfc="white",mew=1.)
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_ylabel("누적 수익률 (%)")
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,fontsize=10,frameon=False)
    fig.tight_layout(h_pad=2,rect=(0,0,1,.91))
    save(fig,"fig6_2")


def effects():
    f=pd.read_csv("results/intervals.csv",index_col=0)
    fig,ax=plt.subplots(figsize=(8,2.65))
    for i,(key,name) in enumerate(zip(["news_only","attention_only","joint","interaction"],["뉴스 단독","어텐션 단독","동시 적용","상호작용"])):
        r=f.loc[key]
        ax.plot([r.lo,r.hi],[i,i],lw=2,color="#167d76")
        ax.plot(r["mean"],i,"o",color="#173b68")
        ax.text(.0038,i,f"{r['mean']:+.5f}",va="center",fontsize=10)
    ax.set_yticks(range(4),["뉴스 단독","어텐션 단독","동시 적용","상호작용"])
    ax.axvline(0,c="#a13b39",ls="--",lw=1)
    ax.set_xlim(-.0085,.0065)
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel("교차엔트로피 차이  ·  음수일 때 손실 감소")
    ax.spines[["top","right","left"]].set_visible(False)
    save(fig,"fig3_effects")


def pipeline():
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(9.4,4.45))
    ax.set(xlim=(0,10),ylim=(0,5));ax.axis("off")
    def box(x,y,w,title,body,color="#173b68",bg="#f2f6fb"):
        ax.add_patch(FancyBboxPatch((x,y),w,1.22,boxstyle="round,pad=0.04,rounding_size=0.09",facecolor=bg,edgecolor=color,lw=1))
        ax.text(x+w/2,y+.87,title,ha="center",va="center",color=color,fontsize=11,fontweight="bold")
        ax.text(x+w/2,y+.37,body,ha="center",va="center",fontsize=9.5,color="#203449")
    def arrow(a,b):
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",lw=1.6,color="#496478"))
    ax.text(.15,4.63,"오프라인 학습   /   시간 순서에 따라 생성한 교사 신호",color="#173b68",fontsize=12,fontweight="bold")
    box(.2,2.97,2.65,"연구 1  ·  다중 모달","차트 · 지표 · 뉴스 → 정책 점수")
    box(3.65,2.97,2.65,"연구 2  ·  수치 교사","다자산 → 수익 · 위험 · 비중")
    box(7.1,2.97,2.65,"연구 3  ·  증류 학습","호가창과 교사 표적 → 학생")
    arrow((2.9,3.58),(3.58,3.58));arrow((6.35,3.58),(7.04,3.58))
    ax.axhline(2.43,ls="--",c="#b7c7d7",lw=1)
    ax.text(.15,1.98,"온라인 추론   /   교사 호출 없음",color="#047461",fontsize=12,fontweight="bold")
    for x,t,b in [(.2,"입력","정시 직전 100관측 × 40특징"),(3.65,"학생 1D-CNN","시간축 합성곱 → 정책 분포"),(7.1,"출력","현물 목표 비중 0~1")]:
        box(x,.25,2.65,t,b,"#047461","#eff9f4")
    arrow((2.9,.87),(3.58,.87));arrow((6.35,.87),(7.04,.87))
    ax.plot([8.4,8.4,5],[2.92,2.02,2.02],color="#496478",lw=1.35)
    arrow((5,2.02),(5,1.54))
    ax.text(6.8,1.74,"고정된 학생 가중치",ha="center",color="#496478",fontsize=9)
    save(fig,"fig1_1")


if __name__=="__main__": paths();effects();pipeline()
