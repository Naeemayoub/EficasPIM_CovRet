"""Read-only experimental plots. Run from PIM-CovRet root."""
import argparse
from pathlib import Path
import json
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

def read_parquet_checked(path, columns=None):
    """Read without modifying the source; report the failing stage."""
    import pyarrow.parquet as pq
    path = Path(path)
    print(f"Reading Parquet: {path}", flush=True)
    try:
        table = pq.read_table(path, columns=columns)
    except Exception:
        print(f"Parquet decoding failed: {path}", flush=True)
        raise
    print(f"Decoded {table.num_rows} rows; converting to pandas", flush=True)
    try:
        return table.to_pandas()
    except Exception:
        print(f"Pandas conversion failed: {path}", flush=True)
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path)
    p.add_argument("--formats",nargs="+",default=["eps","svg"],choices=["eps","svg","pdf","png"])
    a=p.parse_args()
    root=a.root.resolve()
    out=a.out or root/"outputs/figures/experimental"
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"ps.fonttype":42,"svg.fonttype":"none","legend.frameon":False})
    def save(fig,name):
        for ext in a.formats:
            print(f"Exporting {name}.{ext}", flush=True)
            fig.savefig(out/f"{name}.{ext}",dpi=600,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        print("Saved",name)
    def panel(ax,k,title):
        ax.set_title(f"({chr(97+k)}) {title}",loc="left",fontsize=9)
    runs=[("models",f"equal_{s}",s,0) for s in (42,123,2026)]+[("deep_learning","equal",None,60),("deep_learning","equal_L300",None,300)]
    def read(name,classical=False):
        frames=[]
        for family,run,seed,length in runs:
            if classical and length: continue
            d=pd.read_csv(root/"outputs/reports"/family/run/name)
            if seed is not None: d["seed"]=seed
            d["sequence_length"]=length
            frames.append(d)
        return pd.concat(frames,ignore_index=True)
    d=read("model_performance.csv")
    d=d[d.partition.eq("evaluation")].copy()
    d["score"]=d.f1.where(d.task.eq("binary"),d.f1_macro.combine_first(d.macro_f1))*100
    keys=["experiment","algorithm","sequence_length","task"]
    assert len(d)==144 and not d.duplicated(keys+["seed"]).any()
    assert d.groupby(keys).seed.apply(lambda x:set(x)=={42,123,2026}).all()
    assert np.isfinite(d.score).all()
    c=read("computational_performance.csv")
    assert len(c)==144 and not c.duplicated(keys+["seed"]).any()
    g=d.groupby(keys).score.agg(["mean","std"])
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),layout="constrained")
    for k,(alg,L,start,title) in enumerate([("random_forest",0,1,"Random forest"),("xgboost",0,1,"XGBoost"),(None,60,7,"Recurrent L60"),(None,300,7,"Recurrent L300")]):
        ax=axes.flat[k]; labels=[]; vals=[]
        for i in range(start,start+6):
            e=f"E{i}"; model=alg or ("lstm" if i%2 else "gru")
            labels.append(e if alg else f"{e} {model.upper()}")
            vals.append([g.loc[(e,model,L,t),"mean"] for t in ("binary","multiclass")])
        v=np.array(vals); im=ax.imshow(v,cmap="Blues",norm=Normalize(0,100),aspect="auto")
        ax.set_xticks([0,1],["Binary F1","Macro F1"]); ax.set_yticks(range(6),labels)
        for i,j in np.ndindex(v.shape): ax.text(j,i,f"{v[i,j]:.2f}",ha="center",va="center",color="white" if v[i,j]>65 else "black")
        if k==1: ax.add_patch(Rectangle((-.5,4.5),2,1,fill=False,edgecolor="#D97706",lw=2))
        panel(ax,k,title)
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Mean F1 (%)",shrink=.8)
    save(fig,"F4_performance_heatmap")
    sev=read("severity_performance.csv",True)
    sev=sev[(sev.partition=="evaluation")&(sev.algorithm=="xgboost")]
    fig,axes=plt.subplots(1,2,figsize=(7.1,3),layout="constrained")
    for k,(task,metric) in enumerate([("binary","anomaly_detection_recall"),("multiclass","correct_class_recall")]):
        ax=axes[k]
        for e,col in zip(["E1","E3","E6"],["#777777","#4477AA","#228833"]):
            q=sev[(sev.experiment==e)&(sev.task==task)].groupby("severity")[metric].agg(["mean","std"]).reindex(["mild","moderate","severe"])*100
            ax.errorbar(range(3),q["mean"],yerr=q["std"],marker="o",linestyle=':', capsize=3,label=e,color=col)
        ax.set_xticks(range(3),["Mild","Moderate","Severe"]); ax.set_ylim(0,110); ax.set_ylabel("Recall (%)"); ax.legend(); panel(ax,k,task.capitalize())
    save(fig,"F5_severity")
    m=d.merge(c[keys+["seed","training_seconds"]],on=keys+["seed"],validate="one_to_one")
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.4),layout="constrained")
    for k,task in enumerate(["binary","multiclass"]):
        ax=axes[k]
        for alg,col in zip(["random_forest","xgboost","lstm","gru"],["#4477AA","#228833","#AA3377","#EE7733"]):
            q=m[(m.task==task)&(m.algorithm==alg)].groupby(["experiment","sequence_length"])[["score","training_seconds"]].mean()
            ax.scatter(q.training_seconds,q.score,label=alg.replace("_"," ").upper(),color=col,s=22)
            if alg=="xgboost":
                r=q.loc[("E6",0)]; ax.scatter(r.training_seconds,r.score,marker="*",s=100,color=col); ax.annotate("E6",(r.training_seconds,r.score),xytext=(4,-12),textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("Training duration (s)"); ax.set_ylabel("Mean F1 (%)"); panel(ax,k,task.capitalize()); ax.legend(fontsize=6,loc="upper left")
    save(fig,"F6_performance_cost")
    # Paired seed differences: no pooling of independent training runs.
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
    records=[]
    for k,task in enumerate(["binary","multiclass"]):
        ax=axes[k]
        for i,(alg,L,base,phys) in enumerate([("lstm",60,"E7","E9"),("gru",60,"E8","E10"),("lstm",300,"E7","E9"),("gru",300,"E8","E10")]):
            q=d[(d.algorithm==alg)&(d.sequence_length==L)&(d.task==task)].pivot(index="seed",columns="experiment",values="score")
            delta=q[phys]-q[base]
            ax.errorbar(delta.mean(),i,xerr=delta.std(),fmt="o",color="#228833",capsize=3)
            ax.scatter(delta,[i]*len(delta),marker="|",color="#333333",s=35)
            records.extend(dict(task=task,algorithm=alg,length=L,seed=seed,delta_pp=val) for seed,val in delta.items())
        ax.set_yticks(range(4),["LSTM L60","GRU L60","LSTM L300","GRU L300"])
        ax.invert_yaxis(); ax.axvline(0,color="black",ls="--",lw=.7)
        ax.set_xlabel("F1 gain (percentage points)"); panel(ax,k,task.capitalize())
    pd.DataFrame(records).to_csv(out/"F2_physics_ablation.csv",index=False)
    save(fig,"F2_physics_ablation")
    # Actual saved ROC/PR curves: individual seeds, not an ensemble.
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
    for e,col in zip(["E1","E3","E6"],["#777777","#4477AA","#228833"]):
        q=d[(d.experiment==e)&(d.algorithm=="xgboost")&(d.task=="binary")]
        for k, (suffix, x, y, metric) in enumerate([("roc", "false_positive_rate", "true_positive_rate", "roc_auc"), ("pr", "recall", "precision", "average_precision")]):
            x_grid = np.linspace(0, 1, 1000)
            seed_curves = []
            for seed in (42, 123, 2026):
                folder = root/"outputs/reports/models"/f"equal_{seed}"
                t = pd.read_csv(folder/f"{e}__xgboost__binary__{suffix}.csv")
                t = t.sort_values(x, kind="stable")
                seed_curves.append(np.interp(x_grid, t[x], t[y]))

            mean_curve = np.mean(seed_curves, axis=0)
            axes[k].plot(x_grid, mean_curve, color=col, lw=1, ls="--", label=f"{e}: {q[metric].mean():.3f}")
    axes[0].plot([0,1],[0,1],color="black",ls=":",lw=.7)
    axes[1].axhline(.5,color="black",ls=":",lw=.7)
    for k,ax in enumerate(axes):
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel=["False positive rate","Recall"][k],ylabel=["True positive rate","Precision"][k])
        panel(ax,k,["ROC (mean AUC)","PR (mean AP)"][k]); 
        axes[0].plot([0,1],[0,1],color="black",ls=":",lw=.7, label="No-skill baseline")
        # axes[1].axhline(.5,color="black",ls=":",lw=.7,label="No-skill baseline")
        ax.legend(loc="lower right" if k == 0 else "lower left", fontsize=8, frameon=False)
    save(fig,"F7_roc_pr")
        # Accuracy extraction
    eval_d = d[d["partition"] == "evaluation"] if "partition" in d.columns else d

    acc = (
        eval_d.groupby(
            ["experiment", "algorithm", "sequence_length", "task"],
            as_index=False
        )
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            n=("accuracy", "count")
        )
    )

    acc["accuracy_mean"] *= 100
    acc["accuracy_sd"] *= 100

    assert len(acc) == 48
    assert acc["n"].eq(3).all()
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
    experiments = [f"E{i}" for i in range(1,7)]
    x = np.arange(len(experiments))
    width = .35

    for k,task in enumerate(["binary","multiclass"]):

        ax = axes[k]

        for j,(algorithm,label,col) in enumerate([
            ("random_forest","RF","#8F6D6D"),
            ("xgboost","XGBoost","#EFB906")
        ]):

            q = acc[
                (acc.algorithm==algorithm)
                & (acc.task==task)
                & (acc.sequence_length==0)
            ].set_index("experiment").reindex(experiments)

            ax.bar(
                x+(j-.5)*width,
                q.accuracy_mean,
                width=width,
                yerr=q.accuracy_sd,
                color=col,
                edgecolor="black",
                linewidth=.4,
                capsize=2,
                label=label
            )

        ax.set(
            xticks=x,
            xticklabels=experiments,
            ylim=(0,105),
            xlabel="Experimental configuration",
            ylabel="Accuracy (%)"
        )

        # panel(ax,k,["Binary","Multiclass"][k])
        ax.set_title(["Binary classification", "Multiclass classification"][k],fontsize=10)
        ax.legend(loc="upper left", frameon=False,fontsize=8)

    save(fig,"F11_classical_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
    experiments = [f"E{i}" for i in range(7,13)]
    x = np.arange(len(experiments))
    width = .35

    for k,task in enumerate(["binary","multiclass"]):

        ax = axes[k]

        for j,(length,col) in enumerate([
            (60,"#EE5D09"),
            (300,"#00C6FD")
        ]):

            q = acc[
                (acc.sequence_length==length)
                & (acc.task==task)
                & (acc.algorithm.isin(["lstm","gru"]))
            ].set_index("experiment").reindex(experiments)

            ax.bar(
                x+(j-.5)*width,
                q.accuracy_mean,
                width=width,
                yerr=q.accuracy_sd,
                color=col,
                edgecolor="black",
                linewidth=.4,
                capsize=2,
                label=f"L{length}"
            )

        ax.set(
            xticks=x,
            xticklabels=experiments,
            ylim=(0,105),
            xlabel="Experimental configuration",
            ylabel="Accuracy (%)"
        )

        # panel(ax,k,["Binary","Multiclass"][k])
        ax.set_title(["Binary classification", "Multiclass classification"][k],fontsize=10)
        ax.legend(loc="upper left",frameon=False,fontsize=8)

    save(fig,"F12_recurrent_accuracy")
   
    # fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), layout="constrained")
    # experiments = { "E1": "#777777", "E3": "#4477AA", "E6": "#228833",}
    # seed_styles = {42: "-", 123: "--", 2026: ":",}
    # curve_settings = [("roc", "false_positive_rate", "true_positive_rate", "roc_auc"), ("pr", "recall", "precision", "average_precision"),]
    # # Store experiment-specific legend handles
    # model_handles = [[], []]
    # # Plot all experimental curves
    # for e, col in experiments.items():
    #     q = d[(d.experiment == e) & (d.algorithm == "xgboost") & (d.task == "binary")]
    #     for k, (suffix, x, y, metric) in enumerate(curve_settings):
    #     # Experiment legend with mean performance
    #         model_handles[k].append(matplotlib.lines.Line2D([0], [0], color=col, linestyle="-", linewidth=1.5, label=f"{e}: {q[metric].mean():.3f}"))
    #         # Plot each random seed
    #         for seed, style in seed_styles.items():
    #             folder = (root / "outputs/reports/models"/ f"equal_{seed}")
    #             t = pd.read_csv(folder / f"{e}__xgboost__binary__{suffix}.csv")
    #             axes[k].plot(t[x],t[y], color=col, linewidth=1.0, linestyle=style)

    # # No-skill reference lines
    # axes[0].plot([0, 1], [0, 1],color="black",linestyle=":",linewidth=0.8)
    # axes[1].axhline(0.5,color="black",linestyle=":",linewidth=0.8)

    # # Seed-specific legend handles
    # seed_handles = [matplotlib.lines.Line2D([0], [0],color="#777777", linestyle=style, linewidth=1.2, label=f"Seed {seed}") for seed, style in seed_styles.items()]

    # # No-skill legend handle
    # baseline_handle = matplotlib.lines.Line2D([0], [0], color="black", linestyle=":", linewidth=0.8, label="No-skill baseline")

    # # Configure subfigures
    # for k, ax in enumerate(axes):
    #     ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=["False positive rate", "Recall"][k], ylabel=["True positive rate", "Precision"][k])

    #     panel(ax, k,["ROC (mean AUC)", "PR (mean AP)"][k])

    # # Include models, seeds and baseline in each legend
    #     ax.legend(handles=(model_handles[k]+ seed_handles + [baseline_handle]), loc="lower right" if k == 0 else "lower left", fontsize=7.5, frameon=False, handlelength=2.5, labelspacing=0.5, ncol=1)

    save(fig, "F7_roc_pr")
    pc=read("per_class_metrics.csv")
    pc=pc[(pc.partition=="evaluation")&(pc.task=="multiclass")]
    names=["reference","motor_overload","motor_speed_deviation","transmission_deviation","excessive_vibration","thermal_anomaly","combined_anomaly"]
    configs=[("E1","random_forest",0),("E1","xgboost",0),("E3","xgboost",0),("E9","lstm",60),("E12","gru",60),("E6","xgboost",0)]
    vals=np.array([pc[(pc.experiment==e)&(pc.algorithm==alg)&(pc.sequence_length==L)].groupby("class_name").f1.mean().reindex(names).to_numpy() for e,alg,L in configs]).T
    if not np.isfinite(vals).all(): raise ValueError("Missing class metrics")
    fig,ax=plt.subplots(figsize=(7.1,3.6),layout="constrained")
    im=ax.imshow(vals,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax.set_xticks(range(6),["RF E1","XGB E1","XGB E3","LSTM E9 L60","GRU E12 L60","XGB E6"],rotation=25,ha="right")
    ax.set_yticks(range(7),[n.replace("_"," ").capitalize() for n in names])
    for i,j in np.ndindex(vals.shape): ax.text(j,i,f"{vals[i,j]:.3f}",ha="center",va="center",color="white" if vals[i,j]>.65 else "black")
    fig.colorbar(im,ax=ax,label="Mean class F1")
    save(fig,"F10_class_specific")
    # Probability scoring rules already reported on evaluation data.
    fig,axes=plt.subplots(1,2,figsize=(7.1,3),layout="constrained")
    for k,metric in enumerate(["brier_score","log_loss"]):
        q=d[(d.algorithm=="xgboost")&(d.task=="binary")].groupby("experiment")[metric].agg(["mean","std"])
        axes[k].errorbar(range(len(q)),q["mean"],yerr=q["std"],fmt="o",capsize=3,color="#4477AA")
        axes[k].set_xticks(range(len(q)),q.index); axes[k].set_ylabel(metric.replace("_"," ").capitalize()); panel(axes[k],k,"Lower is better")
    save(fig,"F9_probability_scores")
    categories=[("motor_overload","motor_current_a_valid","scenario_phys_motor_current","Current (A)"),("motor_speed_deviation","motor_speed_rpm_valid","scenario_phys_motor_speed","Motor speed (rpm)"),("transmission_deviation","encoder_rpm_valid","scenario_phys_conveyor_encoder","Encoder (rpm)"),("excessive_vibration","vibration_impact_m_s2_valid","scenario_phys_vibration_impact","Impact (m/s²)"),("thermal_anomaly","temperature_internal_c_valid","scenario_phys_thermal_internal_300s","Temperature (°C)"),("combined_anomaly","motor_current_a_valid","scenario_phys_motor_current","Current (A)")]
    meta=["reference_partition","pair_id","parent_timestamp","scenario_class_name","scenario_class_id","scenario_severity"]
    def pick(f,cat):
        q=f[(f.scenario_class_name==cat)&(f.scenario_severity=="moderate")&f.scenario_class_id.ne(0)]
        return sorted(q.pair_id.unique(),key=str)[0]
    def trace(ax,f,col,color,label,origin):
        f=f.sort_values("parent_timestamp")
        x=(f.parent_timestamp-origin).dt.total_seconds().to_numpy()
        y=f[col].to_numpy()
        for i,ix in enumerate(np.split(np.arange(len(x)),np.flatnonzero(np.diff(x)>1)+1)):
            ax.plot(x[ix],y[ix],color=color,label=label if i==0 else None,lw=.9)
    try:
        cols=list(dict.fromkeys(meta+[x for _,v,r,_ in categories for x in (v,r)]+["motor_frequency_hz_valid","motor_voltage_v_valid"]))
        f=read_parquet_checked(root/"data/synthetic/scenario_features.parquet",columns=cols)
        f=f[f.reference_partition.eq("evaluation")].copy()
        f["parent_timestamp"]=pd.to_datetime(f.parent_timestamp,utc=True)
        fig,axes=plt.subplots(6,2,figsize=(7.1,10),layout="constrained")
        for k,(cat,v,r,unit) in enumerate(categories):
            q=f[f.pair_id.eq(pick(f,cat))]; origin=q.parent_timestamp.min()
            for j,col in enumerate([v,r]):
                ax=axes[k,j]
                for mask,color,label in [(q.scenario_class_id.eq(0),"#4477AA","Reference"),(q.scenario_class_id.ne(0),"#CC6677","Synthetic")]:
                    trace(ax,q[mask],col,color,label,origin)
                ax.set_ylabel(unit if j==0 else "Residual (stored units)")
                if k==0: ax.legend(fontsize=7)
                if j==0: panel(ax,k,cat.replace("_"," ").capitalize())
                if k==5: ax.set_xlabel("Elapsed time (s)")
        save(fig,"F1_physical_response")
    except Exception as err:
        print("F1 failed:", err)
        traceback.print_exc()
        plt.close("all")
    try:
        # Matched endpoint discriminability, using only supervised rows.
        from sklearn.metrics import roc_auc_score
        # Reload with eligibility to avoid relying on positional alignment.
        h=read_parquet_checked(root/"data/synthetic/scenario_features.parquet",
                          columns=cols+["supervised_eligible"])
        h=h[h.reference_partition.eq("evaluation") & h.supervised_eligible.eq(True)]
        fig,axes=plt.subplots(2,3,figsize=(8,5),layout="constrained")
        records=[]
        for k,(cat,v,r,unit) in enumerate(categories):
            ax=axes.flat[k]
            q=h[h.pair_id.isin(h.loc[h.scenario_class_name.eq(cat),"pair_id"])]
            ref=q[q.scenario_class_id.eq(0)].set_index(["pair_id","parent_timestamp"])
            ab=q[q.scenario_class_name.eq(cat)].set_index(["pair_id","parent_timestamp"])
            j=ref[[v,r]].join(ab[[v,r]],lsuffix="_ref",rsuffix="_ab",how="inner",validate="one_to_one").replace([np.inf,-np.inf],np.nan).dropna()
            if j.empty: raise ValueError(f"No matched finite endpoints: {cat}")
            scores=[]
            for col in (v,r):
                y=np.r_[np.zeros(len(j)),np.ones(len(j))]
                x=np.r_[j[col+"_ref"],j[col+"_ab"]]
                auc=roc_auc_score(y,x)
                scores.append(max(auc,1-auc))
            ax.bar([0,1],scores,color=["#4477AA","#228833"],width=.6)
            ax.set_xticks([0,1],["Measured","Residual"])
            ax.set_ylim(0,1.08); ax.axhline(.5,color="black",ls="--",lw=.7)
            for i,val in enumerate(scores): ax.text(i,val+.02,f"{val:.3f}",ha="center")
            ax.set_ylabel("Direction-free ROC-AUC")
            panel(ax,k,cat.replace("_"," ").capitalize())
            records.append(dict(category=cat,matched_endpoints=len(j),measured_auc=scores[0],residual_auc=scores[1]))
        pd.DataFrame(records).to_csv(out/"F8_discriminability.csv",index=False)
        save(fig,"F8_residual_discriminability")
    except Exception as err:
        print("F8 failed:",err)
        traceback.print_exc()
        plt.close("all")
    try:
        preds={}
        for e in ["E1","E3","E6"]:
            q=read_parquet_checked(root/f"outputs/predictions/models/equal_42/{e}__xgboost__binary__evaluation.parquet")
            q["parent_timestamp"]=pd.to_datetime(q.parent_timestamp,utc=True)
            preds[e]=q
        fig,axes=plt.subplots(3,2,figsize=(7.1,6.5),layout="constrained")
        for k,(cat,*_) in enumerate(categories):
            ax=axes.flat[k]; base=preds["E6"]
            eligible=base[(base.scenario_class_name==cat)&base.true_target.eq(1)&base.scenario_severity.eq("moderate")]
            pair=sorted(eligible.pair_id.unique(),key=str)[0]
            origin=base[base.pair_id.eq(pair)].parent_timestamp.min()
            for e,col in zip(preds,["#777777","#4477AA","#228833"]):
                q=preds[e]; q=q[q.pair_id.eq(pair)&q.true_target.eq(1)]
                threshold=d[(d.experiment==e)&(d.algorithm=="xgboost")&(d.task=="binary")&(d.seed==42)].threshold.iloc[0]
                q=q.assign(decision_margin=q.predicted_anomaly_score-threshold)
                trace(ax,q,"decision_margin",col,e,origin)
            ax.axhline(0,color="black",ls="--",lw=.8); ax.set_ylim(-1,1)
            ax.set_ylabel("Score − threshold"); ax.set_xlabel("Elapsed time (s)"); panel(ax,k,cat.replace("_"," ").capitalize())
            if k==0: ax.legend(fontsize=7)
        save(fig,"F3_temporal_recognition_seed42")
    except Exception as err:
        print("F3 failed:",err)
        traceback.print_exc()
        plt.close("all")
if __name__=="__main__":
    main()
