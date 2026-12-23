import json,glob,numpy as np
from collections import defaultdict
P=defaultdict(list)
for f in glob.glob("t_*.jsonl"):
    for l in open(f):
        r=json.loads(l); t=np.array([x[0] for x in r["log"]]); e=np.array([x[1] for x in r["log"]]); v=np.array([x[2] for x in r["log"]]); n=np.array([x[3] for x in r["log"]])
        dt=t[1]-t[0]
        for tol in (.2,.35,.5):
            out=(e>tol)
            # disturbances: runs of "out", merged when the swarm was not back for a full second
            i=0; ex=[]
            idx=np.flatnonzero(out)
            if len(idx):
                st=idx[0]; last=idx[0]
                for k in idx[1:]:
                    if (k-last)*dt>=1.0: ex.append((st,last)); st=k
                    last=k
                ex.append((st,last))
            closed=[(t[b]-t[a]+dt) for a,b in ex if t[b]<t[-1]-1.0+1e-9]
            for a,b in ex: P[(r["scenario"],tol)].append((t[b]-t[a]+dt, e[a:b+1].max(), n[a:b+1].max(), t[b]<t[-1]-1.0+1e-9))
            P[("flights",r["scenario"],tol)].append((len(ex), len(r["obj"]), max(r["old"]) if r["old"] and None not in r["old"] else -1))
for k in sorted((k for k in P if k[0]!="flights"),key=str):
    a=np.array([x[:3] for x in P[k]]); fl=P[("flights",)+k]
    print(k,"flights",len(fl),"objects",sum(x[1] for x in fl),"disturbances",len(a),"returned",sum(x[3] for x in P[k]),"time med %.2f p95 %.2f max %.2f"%(np.median(a[:,0]),np.percentile(a[:,0],95),a[:,0].max()),"peak med %.2f max %.2f"%(np.median(a[:,1]),a[:,1].max()),"drones out med",np.median(a[:,2]))
