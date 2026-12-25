#!/usr/bin/env python3
import argparse, csv, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"vendor"))
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output-root",type=Path,required=True); args=p.parse_args()
    (args.output_root/"figures").mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader(open(args.output_root/"tables"/"path_method_means.csv")))
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True,constrained_layout=True)
    colors={"block":"#4472C4","lex":"#ED7D31","scramble":"#70AD47"}
    for ax,opt in zip(axes,("cma","de","pso")):
        subset=[r for r in rows if r["optimizer"]==opt]
        for assignment in ("block","lex","scramble"):
            means=[]; errors=[]
            for d in (1,6,12):
                vals=np.asarray([float(r["mean_best_value"]) for r in subset if r["representation"]==f"{assignment}_grid_{d}"])
                means.append(vals.mean()); errors.append(vals.std(ddof=1)/np.sqrt(len(vals)))
            ax.errorbar((1,6,12),means,yerr=errors,marker="o",capsize=3,label=assignment.title(),color=colors[assignment])
        for method,marker,label,color in (("key_ordinary","D","Keys ordinary","#7030A0"),("key_shuffled","X","Keys shuffled","#A64D79")):
            vals=np.asarray([float(r["mean_best_value"]) for r in subset if r["representation"]==method])
            ax.errorbar([12],[vals.mean()],yerr=[vals.std(ddof=1)/np.sqrt(len(vals))],marker=marker,markersize=8,capsize=3,
                        linestyle="none",label=label,color=color)
        ax.set_title(opt.upper()); ax.set_xticks((1,6,12)); ax.set_xlabel("Presented active coordinates"); ax.grid(alpha=.25)
    axes[0].set_ylabel("Mean final best directed-path cost (lower is better)")
    handles,labels=axes[-1].get_legend_handles_labels(); fig.legend(handles,labels,loc="outside lower center",ncol=5,frameon=False)
    for ext in ("png","pdf","svg"):
        fig.savefig(args.output_root/"figures"/f"grid_dimension_assignment_endpoints.{ext}",dpi=220)
    plt.close(fig)

if __name__=="__main__": main()
