"""True recovery time: from the first moment any drone is >tol from its slot until all are back for 1 s. args: src ckpt out nseeds sensing scenario..."""
import sys, json; sys.dont_write_bytecode = True
src, ckpt, out, ns, lvl = sys.argv[1:6]; sc = sys.argv[6:]
sys.path.insert(0, src)
import numpy as np, torch; torch.set_num_threads(1)
from dataclasses import replace
from swarmflow import gputest
from swarmflow.config import REALISTIC_SENSING as R
from swarmflow.env import SwarmEnv
from swarmflow.policy import LearnedController
gputest.aggregate = lambda r: r
LOG = {}
old = SwarmEnv._update_recovery
def rec(self):
    h = ~self.disabled
    e = np.linalg.norm(self.positions - self.slots(), axis=1)[h]; v = np.linalg.norm(self.velocities - self.target()[1], axis=1)[h]
    LOG.setdefault((self.scenario, self.seed_value), []).append((self.time, float(e.max()), float(v.max()), int((e > .35).sum())))
    if len(LOG[(self.scenario, self.seed_value)]) == 1: OBJ[(self.scenario, self.seed_value)] = [(o.name, o.start, o.end) for o in self.obstacle_list if o.recovery]
    old(self)
OBJ = {}
SwarmEnv._update_recovery = rec
L = LearnedController(ckpt)
rows = gputest.gpu_summary(L.model, replace(L.config, **{k: v * float(lvl) for k, v in R.items()}), sc, range(700000, 700000 + int(ns)), "cpu")
with open(out, "w") as f:
    for r in rows:
        k = (r["scenario"], r["seed"]); f.write(json.dumps({"scenario": k[0], "seed": k[1], "crash": r["collision"], "obj": OBJ[k], "log": LOG[k], "old": [e["recovery_s"] for e in r["events"]]}) + "\n")
print(sc, len(rows), "done")
