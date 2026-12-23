"""Batched robustness test of a saved policy with the project's own simulator (read-only). args: src ckpt out nseeds threads label..."""
import sys, json, time
sys.dont_write_bytecode = True
src, ckpt, out, nseeds, threads = sys.argv[1:6]; labels = sys.argv[6:]
sys.path.insert(0, src)
import torch; torch.set_num_threads(int(threads))
from dataclasses import replace
from swarmflow import gputest
from swarmflow.config import REALISTIC_SENSING as R
from swarmflow.curriculum import SHOWCASE_SCENARIOS as SC
from swarmflow.policy import LearnedController
import os; FIRST = 700000 + int(os.environ.get("SEED_SHIFT", 0))
allx = lambda m: {k: v * m for k, v in R.items()}
C = {"clean": {}, "all sensors x1": allx(1), "all sensors x2": allx(2)}
C |= {f"drones {n}": {"drones": n} for n in (4, 6, 12, 16)}
C |= {f"packet loss {p}": {"packet_loss": p} for p in (.3, .5, .9)}
C |= {f"latency {d}": {"latency": d} for d in (.1, .2, .4)}
C |= {f"gps x{m}": {"gps_noise": .03 * m, "gps_bias": .1 * m} for m in (1, 2, 3)}
C |= {f"object sensing x{m}": {"noise": .03 * m, "dropout": .05 * m} for m in (1, 2)}
C |= {"gps x3 direct": {"gps_noise": .09, "gps_bias": .3, "_d": 1}}
C |= {"gps x3 jitter only": {"gps_noise": .09}, "gps x3 drift only": {"gps_bias": .3}}
C |= {"gps x3 shared drift": {"gps_noise": .09, "gps_bias": .3, "_s": 1.}, "gps x3 mostly shared drift": {"gps_noise": .09, "gps_bias": .3, "_s": (8 / 9) ** .5}}
C |= {f"blackout {b}": {"_b": b} for b in (1., 2., 4.)}
keep = {}
gputest.aggregate = lambda rows: rows
class Sim(gputest.GpuSwarm):
    black = 0
    direct = 0
    shared = 0  # share of the GPS drift that is identical for all drones; total drift size per drone is unchanged
    mix = False
    def _randn(self, *shape):
        z = super()._randn(*shape)
        if Sim.shared and self.mix:
            self.mix = False
            z = Sim.shared * super()._randn(shape[0], 1, 3) + (1 - Sim.shared ** 2) ** .5 * z
        return z
    def reset(self, *a, **k):
        self.mix = True
        super().reset(*a, **k)
        self.mix = False
    def _sense(self, *a):
        self.mix = True  # the first random draw in _sense is the drift
        super()._sense(*a)
    def observe(self, clean=False):
        """direct: neighbour offsets are measured onboard (true offset + 5 cm noise), not from two GPS fixes."""
        if not Sim.direct:
            return super().observe(clean)
        kept = self.s["heard_pos"]
        self.s["heard_pos"] = self.s["pos"][:, None] + self.s["fix"][:, :, None] + .05 * self._randn(*kept.shape)
        out = super().observe(clean)
        self.s["heard_pos"] = kept
        return out
    def step(self, a):
        if Sim.black:
            on = (self.step_count.double() * self.config.dt) % 4.0 >= 4.0 - Sim.black - 1e-9
            self.sense["packet_loss"] = torch.where(on, 1.1, 0.0).to(self.dtype)
        out = super().step(a)
        low, kind = out["gaps"].flatten(1).min(-1)  # per drone: [other drone, object, ground]
        if not hasattr(self, "cause"):
            self.cause = torch.full_like(kind, -1)
        self.cause = torch.where((self.cause < 0) & (low <= 0), kind % 3, self.cause)
        Sim.last = self.cause
        return out
gputest.GpuSwarm = Sim
L = LearnedController(ckpt)
for name in labels:
    ch = dict(C[name]); Sim.black = ch.pop("_b", 0); Sim.direct = ch.pop("_d", 0); Sim.shared = ch.pop("_s", 0); t = time.time()
    rows = gputest.gpu_summary(L.model.to("cpu"), replace(L.config, **ch), SC, range(FIRST, FIRST + int(nseeds)), "cpu")
    with open(out, "a") as f:
        for r, cause in zip(rows, Sim.last.tolist()):
            f.write(json.dumps({"label": name, "hit": ["drone", "object", "ground", None][cause], "scenario": r["scenario"], "seed": r["seed"], "crash": r["collision"], "rmse": r["slot_rmse_m"],
                                "clear": r["min_surface_clearance_m"], "rec": [e["recovery_s"] for e in r["events"]]}) + "\n")
    print(name, sum(r["collision"] for r in rows), "/", len(rows), round(time.time() - t), "s", flush=True)
