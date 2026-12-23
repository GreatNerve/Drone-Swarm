import json,glob,sys
import numpy as np
from collections import Counter,OrderedDict
D={}
for f in sorted(glob.glob("b_[1-9]*.jsonl")):
    for l in open(f):
        r=json.loads(l); D.setdefault(r["label"],{})[(r["scenario"],r["seed"])]=r
def wil(k,n,z=1.96):
    p=k/n;d=1+z*z/n;c=p+z*z/(2*n);h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n));return (c-h)/d,(c+h)/d
def show(name,rows):
    n=len(rows);k=sum(r["crash"] for r in rows)
    ev=[(t,r["crash"]) for r in rows for t in r["rec"]]; ok=[t for t,c in ev if t is not None and t<=5 and not c]
    anyr=[t for t,c in ev if t is not None and not c]
    a,b=wil(k,n)
    print(f"{name:20s} crash {k}/{n} [{100*a:.1f}-{100*b:.1f}%] rec5 {len(ok)}/{len(ev)} any {len(anyr)} med/p95/max {'/'.join(f'{x:.2f}' for x in (np.median(anyr),np.percentile(anyr,95),max(anyr))) if anyr else '-'} rmse {np.mean([r['rmse'] for r in rows]):.3f} clear {min(r['clear'] for r in rows if not r['crash']):.3f} <5cm {sum(r['clear']<.05 for r in rows if not r['crash'])} <2cm {sum(r['clear']<.02 for r in rows if not r['crash'])}",dict(Counter(r['scenario'] for r in rows if r['crash'])))
for k,d in D.items():
    show(k,list(d.values()))
    if len(d)==360: show(k+" (10 seeds)",[r for (s,e),r in d.items() if e<700010])

c=D["clean"].values()
print("clean clearance by scenario:",{k:round(min(r["clear"] for r in c if r["scenario"]==k),3) for k in dict.fromkeys(r["scenario"] for r in c)})
print("recovery values clean:",Counter(round(t,2) for r in c for t in r["rec"] if t is not None))
