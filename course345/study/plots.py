"""Publication figures from frozen summaries only. Run python -m study.plots.

The optional positional argument points to a directory with results.json,
robust.json and (if available) test_matched.json. No models or raw data needed.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


INK, WINE, GOLD, MIST = "#272530", "#884748", "#A3936F", "#B3BFC2"
STEEL, MUTED, GRID = "#46636D", "#525360", "#E0E5E6"
mpl.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":10, "text.color":INK,
    "axes.labelcolor":INK, "axes.spines.top":False, "axes.spines.right":False,
    "axes.spines.left":False, "axes.edgecolor":MIST, "axes.axisbelow":True,
    "axes.labelpad":8, "xtick.color":MUTED, "ytick.color":MUTED,
    "xtick.major.size":0, "ytick.major.size":0, "xtick.major.pad":7, "ytick.major.pad":6,
    "legend.frameon":False, "legend.fontsize":9, "legend.handlelength":2.2,
    "legend.columnspacing":1.5, "lines.linewidth":2.05, "lines.markersize":5,
    "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
})


def sheet(title, note, foot, h=5.8):
    fig = plt.figure(figsize=(12,h),facecolor="white")
    fig.text(.048,1-.39/h,title,fontsize=18.5,weight="bold")
    fig.text(.048,1-.67/h,note,color=MUTED,fontsize=10.5)
    fig.text(.048,.17/h,foot,color=MUTED,fontsize=9.2)
    return fig


def axes(fig, box, title, grid="y"):
    ax = fig.add_axes(box)
    ax.grid(axis=grid,color=GRID,linewidth=.75)
    ax.set_title(title,loc="left",pad=14,color=INK,fontsize=11.4,weight="bold")
    return ax


def save(fig, directory, name):
    directory.mkdir(exist_ok=True,parents=True)
    for ext in ("pdf","png"):
        fig.savefig(directory/f"{name}.{ext}",dpi=250,facecolor="white")
    plt.close(fig)
    print(name,flush=True)


def test_note(data):
    return f"Course Quick, Draw!   /   {len(data['names'])} classes   /   {data['n']:,} test drawings"


def budget_ticks(ax):
    ax.set_xticks([1,3,5,7,9,11,13,15,17],["1","3","5","7","9","11","13","15","Full"])
    ax.set_xlim(.45,17.85)
    ax.axvline(16,color=MIST,lw=.8,ls=":")
    ax.set_xlabel("Maximum strokes observed")


def series(ax, values, color, marker, name, line="-"):
    ax.plot(np.arange(1,16),values[:-1],line,marker=marker,color=color,label=name,ms=4.4)
    ax.plot(17,values[-1],marker=marker,color=color,ms=6.3)


def curves(data):
    fig = sheet("Recognition as the drawing unfolds",test_note(data)+"   /   CNN training seed 42",
                "Every drawing counts, even if it ends before the cap. Full includes strokes beyond 15. Classical baselines train on complete drawings.")
    ax = axes(fig,[.085,.20,.39,.49],"A    Top-1 accuracy (%)")
    bx = axes(fig,[.565,.20,.39,.49],"B    Difference from the gray CNN (pp)")
    ys = {tag:np.array([row["acc"] for row in rows])*100 for tag,rows in data["curves"].items()}
    for key,c,m,name,line in [
        ("ensemble",WINE,"o","Ensemble","-"),("gray",INK,"s","Gray CNN","--"),
        ("hog",STEEL,"^","HOG + ridge","-"),("geo",GOLD,"D","Geometry + logistic","-."),
    ]:
        series(ax,ys[key],c,m,name,line)
    for key,c,m,name,line in [
        ("ensemble",WINE,"o","Ensemble","-"),("order",STEEL,"^","Stroke order","--"),
        ("aug",GOLD,"s","Perturbation training","-."),
    ]:
        series(bx,ys[key]-ys["gray"],c,m,name,line)
    ax.set_ylim(0, max(max(ys["ensemble"])+5,80))
    bx.axhline(0,color=INK,lw=1)
    for a in (ax,bx):
        budget_ticks(a)
        a.legend(loc="lower left",bbox_to_anchor=(-.02,1.15),ncol=2,borderaxespad=0)
    return fig


def forest(ax, labels, vals, colors, unit=100):
    # Numeric intervals in a separate right column avoid covering short effects.
    y = np.arange(len(labels))
    ax.axvline(0,color=MUTED,ls=":",lw=1.1)
    for i,((mid,lo,hi),color) in enumerate(zip(vals,colors)):
        mid,lo,hi = unit*mid,unit*lo,unit*hi
        ax.plot([lo,hi],[i,i],color=color,solid_capstyle="round",lw=2.6)
        ax.plot(mid,i,"o",color=color,markeredgecolor="white",markeredgewidth=.8,ms=7)
        ax.text(1.04,i,f"{mid:+.2f}  [{lo:+.2f}, {hi:+.2f}]",transform=ax.get_yaxis_transform(),
                ha="left",va="center",fontsize=9.3,color=INK)
    ax.set_yticks(y,labels)
    ax.set_ylim(len(labels)-.48,-.52)
    ax.margins(x=.095)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="y",labelsize=9.5)


def stopping(data):
    fig = sheet("Accuracy at the same validation stroke budget",test_note(data)+"   /   Gray CNN, seed 42",
        "Thresholds match validation costs. Test costs can differ. Value estimates the net gain from one more stroke. Intervals are paired by drawing.")
    ax = axes(fig,[.085,.2,.385,.49],"A    Test accuracy (%)")
    for method,label,c,m,ls in [
        ("fixed","Fixed cap",INK,"s","--"),("confidence","Confidence",WINE,"o","-"),
        ("stable","Two-step agreement",GOLD,"^","-."),("value","Learned value",STEEL,"D",":"),
    ]:
        rows = sorted((r for r in data["policies"] if r["tag"]=="gray" and r["method"]==method),key=lambda r:r["k"])
        ax.plot([r["mean"] for r in rows],[100*r["acc"] for r in rows],ls,marker=m,color=c,label=label,ms=6)
    ax.set_xlabel("Mean strokes observed on test drawings")
    ax.legend(loc="lower left",bbox_to_anchor=(-.02,1.15),ncol=2,borderaxespad=0)
    bx = axes(fig,[.595,.2,.205,.49],"B    Learned value minus confidence (pp)","x")
    rows = sorted((r for r in data["policyPairs"] if r["tag"]=="gray" and r["a"]=="value" and r["b"]=="confidence"),
                  key=lambda r:r["k"])
    labels = [f"Cap {r['k']}" for r in rows]
    forest(bx,labels,[(r["delta"],r["lo"],r["hi"]) for r in rows],[STEEL]*len(rows))
    bx.set_xlabel("Accuracy difference (pp)")
    bx.text(0,1.21,"Mean difference and 95% normal interval",transform=bx.transAxes,fontsize=10,color=MUTED)
    return fig


def paired(data):
    fig = sheet("Effects of stroke order and perturbation training",
        test_note(data)+"   /   Each comparison uses the same test drawings and three paired training seeds",
        "Each dot averages paired accuracy differences across seeds 42, 73 and 91. The 95% normal intervals capture variation across drawings only.")
    for pos,tag,title,c in [(.10,"order","A    Stroke order minus gray CNN",STEEL),(.575,"aug","B    Augmented minus gray CNN",WINE)]:
        ax = axes(fig,[pos,.20,.216,.54],title,"x")
        ks = [1,2,3,4,5,7,10,15,"full"]
        selected = {r["k"]:r for r in data["paired"] if r["a"]==tag and r["b"]=="gray"}
        forest(ax,[f"Cap {k}" if k!="full" else "Full" for k in ks],
               [tuple(selected[k][f] for f in ("delta","lo","hi")) for k in ks],[c]*len(ks))
        ax.set_xlabel("Accuracy difference (pp)")
    return fig


def robustness(data):
    fig = sheet("Sensitivity to moving one stroke",
        f"Balanced test subset   /   {data['n']:,} drawings   /   {data['per_class']} per class   /   Gray CNN with confidence stopping, seed 42",
        "Each point moves by ±ε on both axes. Search includes the random edit. Panel A uses all drawings. Panel B uses originally correct drawings.",
        h=6.15)
    ax = axes(fig,[.225,.20,.29,.51],"A    Accuracy change from clean (pp)","x")
    bx = axes(fig,[.645,.20,.295,.51],"B    Earlier and wrong (%)","x")
    rs = {(r["position"],r["eps"],r["attack"]):r for r in data["rows"] if r["tag"]=="gray" and r["method"]=="confidence"}
    keys = [(loc,e) for loc in ("first","critical","last") for e in (4,8)]
    y = np.array([0,1,2.4,3.4,4.8,5.8])
    labels = []
    for position,e in keys:
        row = rs[position,e,"clean"]
        labels.append(f"{position.title():>8}   ε = {e}   {100*row['exposed_n']/row['n']:3.0f}%")
    ax.axvline(0,color=INK,lw=.9)
    for attack, label, c, marker, dy in [
        ("random","One random edit",STEEL,"o",-.15),("search","Label-aware search over 12 edits",WINE,"D",.15),
    ]:
        rows = [rs[loc,e,attack] for loc,e in keys]
        for a,metric in [(ax,"delta_acc"),(bx,"early_wrong")]:
            x = 100*np.array([r[metric] for r in rows])
            bounds = 100*np.array([r[metric+"_ci"] for r in rows])
            a.hlines(y+dy,bounds[:,0],bounds[:,1],lw=2.6,color=c)
            a.plot(x,y+dy,marker,color=c,ms=6,markeredgewidth=.6,markeredgecolor="white",label=label)
    ax.set_yticks(y,labels,fontfamily="DejaVu Sans Mono",fontsize=9.2)
    bx.set_yticks(y,[""]*len(y))
    for a in [ax,bx]:
        a.set_ylim(y[-1]+.6,-.6)
        a.xaxis.set_major_locator(MaxNLocator(nbins=5))
        a.margins(x=.07)
    ax.set_xlabel("Top-1 accuracy difference (pp)")
    bx.set_xlabel("Share of originally correct drawings (%)")
    fig.text(.215,.735,"Position      ε     Exposed",ha="right",weight="bold",fontsize=9.4)
    fig.legend(*ax.get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.04,.793),ncol=2)
    fig.text(.535,.815,"Bars show paired 95% bootstrap intervals.",fontsize=9.7,color=MUTED)
    fig.text(.048,.081,"Exposed means the clean policy reached the edited stroke. Critical is the largest change in class probabilities on the clean drawing.",fontsize=9.2,color=MUTED)
    return fig


def draw(ax,drawing,t,highlight=None):
    # Original common coordinate frame for visual comparison, never model input.
    for i,s in enumerate(drawing[:t]):
        x,y = np.asarray(s).T
        color = WINE if i==highlight else INK
        ax.plot(x,y,color=color,lw=1.85,solid_capstyle="round",solid_joinstyle="round")
        if len(x)==1: ax.scatter(x,y,s=8,color=color)
    ax.set(xlim=(-12,267),ylim=(267,-12),aspect="equal")
    ax.axis("off")


def cases(data):
    fig = sheet("A correct early answer and a premature mistake",test_note(data)+"   /   Gray CNN, confidence threshold calibrated to the cost of a three-stroke cap",
        "Captions give the predicted class and confidence. The full drawing shows what the same model would predict if it waited. Cases are illustrative.",h=6.35)
    for x,label in zip([.353,.59,.827],["First stroke","When the policy stops","Full drawing"]):
        fig.text(x,.80,label,ha="center",fontsize=11.5,weight="bold")
    for i,kind in enumerate(["early","mistake"]):
        row = next(r for r in data["examples"] if r["kind"]==kind)
        strokes = [np.array(s).T for s in row["drawing"]]
        y = .534-.364*i
        fig.text(.048,y+.16,"Correct early" if i==0 else "Premature error",fontsize=12,weight="bold",color=[STEEL,WINE][i])
        fig.text(.048,y+.105,"Truth     "+row["truth"],fontsize=10.6)
        fig.text(.048,y+.055,f"Used {row['stop']} of {len(strokes)} strokes",fontsize=10.1,color=MUTED)
        fig.text(.048,y+.008,f"ID   {row['id']}",fontsize=8.1,color=MUTED)
        for x,t in zip([.353,.59,.827],[1,row["stop"],len(strokes)]):
            draw(fig.add_axes([x-.092,y,.184,.232]),strokes,t)
            step = row["steps"][t-1]
            fig.text(x,y-.039,f"{step['label']}    {step['confidence']:.1%}",ha="center",fontsize=10.5,
                     color=INK if step["label"]==row["truth"] else WINE)
    return fig


def attacked(data):
    examples = [c for c in data["cases"] if c["search"]["t"]<c["clean"]["t"]]
    if not examples:
        return None
    case = examples[0]
    original = case["drawing"]
    changed = list(original)
    j = case["stroke"]-1
    changed[j] = case["altered"]
    fig = sheet("A search-selected edit that triggers an earlier error",
        f"Truth   {case['label']}     /     ID   {case['id']}     /     {case['points']} points moved on stroke {j+1}, ε = {case['eps']}     /     Gray CNN with confidence stopping",
        "The edited stroke is red in both views. The policy sees only the prefix at its stopping time. The final panel is shown for context.",h=4.5)
    for x,title,sketch,key in [(.19,"Clean stop",original,"clean"),(.50,"Perturbed stop",changed,"search"),(.81,"Complete original",original,None)]:
        pred = case[key] if key else None
        t = pred["t"] if pred else len(original)
        draw(fig.add_axes([x-.132,.243,.264,.47]),sketch,t,j if key else None)
        fig.text(x,.735,title,weight="bold",ha="center",fontsize=11.5)
        caption = f"{t} / {len(original)} strokes    ·    {pred['pred']}    {pred['conf']:.1%}" if pred else f"{t} strokes"
        fig.text(x,.155,caption,ha="center",color=WINE if key=="search" else INK)
    return fig


def matched(rows):
    fig = sheet("Feature and classifier controls at three strokes",
        "345 classes   /   Same 103,500 test drawings   /   Each training input also contains at most three strokes",
        "Nested training subsets include 140, 420 or 1,400 drawings per class. The approximate RBF kernel uses 512 Nyström landmarks selected from training data.")
    ax = axes(fig,[.092,.2,.56,.54],"Top-1 accuracy (%)")
    for tag,mode,c,m,label,ls in [
        ("geo","ridge",GOLD,"o","Geometry + ridge","--"),
        ("geo","nystrom",WINE,"s","Geometry + RBF","-"),
        ("hog","ridge",STEEL,"^","HOG + ridge","--"),
        ("hog","nystrom",INK,"D","HOG + RBF","-"),
    ]:
        sub = sorted((r for r in rows if r["feature"]==tag and r["mode"]==mode),key=lambda r:r["perClass"])
        ax.plot([r["perClass"] for r in sub],[100*r["acc"] for r in sub],ls,marker=m,ms=7,color=c,label=label)
    ax.set_xticks([140,420,1400])
    ax.set_xlabel("Training drawings per class")
    ax.legend(loc="center left",bbox_to_anchor=(1.1,.5),fontsize=10.5,labelspacing=1.6)
    return fig


def main(directory):
    figures = directory/"figures"
    for filename,builders in [
        ("results.json",[("01_budget",curves),("02_stopping",stopping),("03_paired",paired),("04_cases",cases)]),
        ("robust.json",[("05_robustness",robustness),("06_edited_case",attacked)]),
        ("test_matched.json",[("07_controlled",matched)]),
    ]:
        path = directory/filename
        if not path.exists():
            print("Skipped missing input",path)
            continue
        data = json.loads(path.read_text(encoding="utf8"))
        for label,build in builders:
            fig = build(data)
            if fig is not None: save(fig,figures,label)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",nargs="?",type=Path,default=Path("outputs"))
    main(parser.parse_args().directory)
