"""Peak contrast C = p(0.5) - 1/2[p(0.4)+p(0.6)] with bootstrap 95% CI.
Reads the same per-trial CSVs as significance_test.py."""
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

FILES = {  # (dataset, maze) -> path   [same files as significance_test.py]
    ("coupled","maze1"):"rrt_results_maze1_postfix.csv",
    ("coupled","maze2"):"rrt_results_maze2_postfix.csv",
    ("coupled","maze3"):"rrt_results_maze3_postfix.csv",
    ("tol0.2","maze1"):"rrt_results_maze1_tol0.2.csv",
    ("tol0.2","maze2"):"rrt_results_maze2_tol0.2.csv",
    ("tol0.2","maze3"):"rrt_results_maze3_tol0.2.csv",
    ("tol0.3","maze1"):"rrt_results_maze1_tol0.3.csv",
    ("tol0.3","maze2"):"rrt_results_maze2_tol0.3.csv",
    ("tol0.3","maze3"):"rrt_results_maze3_tol0.3.csv",
}
STEPS=[0.4,0.5,0.6]; TOL=1e-9; B=2000

def load():
    parts=[]
    for (ds,mz),p in FILES.items():
        d=pd.read_csv(p)
        d["success"]=d["path_found"].astype(bool).astype(int)
        d["dataset"]=ds; d["maze"]=mz
        # keep only the fine-sweep steps used for the contrast
        d=d[d["step_size"].apply(lambda s: any(abs(s-x)<TOL for x in STEPS))]
        parts.append(d[["dataset","maze","random_rate","step_size","success"]])
    return pd.concat(parts,ignore_index=True)

def contrast_one(d):
    # same spec as the categorical model behind tab:predicted
    m=smf.logit("success ~ C(maze)*C(step_size)+C(random_rate)",data=d).fit(disp=0)
    p={}
    for s in STEPS:
        g=d[["random_rate"]].drop_duplicates().copy()
        g["maze"]=d["maze"].iloc[0]; g["step_size"]=s
        p[s]=m.predict(g).mean()          # adjusted prediction averaged over rr
    return p[0.5]-0.5*(p[0.4]+p[0.6])

df=load()
rows=[]
for ds in ["coupled","tol0.2","tol0.3"]:
    for mz in ["maze1","maze2","maze3"]:
        d=df[(df.dataset==ds)&(df.maze==mz)]
        point=contrast_one(d)*100
        rng=np.random.default_rng(0); boot=[]
        for _ in range(B):
            s=d.sample(len(d),replace=True,random_state=int(rng.integers(1e9)))
            try: boot.append(contrast_one(s)*100)
            except Exception: pass
        lo,hi=np.percentile(boot,[2.5,97.5])
        rows.append((ds,mz,point,lo,hi))
        print(f"{ds:8s} {mz}: {point:+.1f}  [{lo:+.1f}, {hi:+.1f}]")