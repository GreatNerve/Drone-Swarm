"""Compute device choice and spawn-based worker processes for rollouts, teacher labelling and evaluation.

Worker processes are started with the `spawn` method on every platform (never fork), ignore Ctrl+C (the parent
coordinates every stop) and exit when the parent closes the pool or dies. Every job is a pure function of its
arguments and of what was broadcast to all workers, and every environment draws from its own random stream, so
results do not depend on the number of workers or on which worker ran which job (workers=0/1 runs the same jobs
in this process). Workers always compute on the CPU with one PyTorch thread.
"""
import multiprocessing
import os
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from multiprocessing.connection import wait

import numpy as np

_IGNORED_SIGNALS = ("SIGINT", "SIGBREAK")
# One BLAS/OpenMP thread per worker process; the workers themselves are the parallelism.
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def pick_device(requested="auto"):
    """'auto' -> cuda if available, else mps if available and it passes a quick self-check, else cpu."""
    import torch
    if requested not in (None, "auto"):
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("--device cuda: no CUDA GPU is available to this PyTorch build")
        if requested == "mps" and not _mps_available():
            raise ValueError("--device mps: Apple MPS is not available to this PyTorch build")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        problem = _mps_problem()
        if problem is None:
            return "mps"
        print(f"Apple MPS failed a self-check ({problem}); training on the CPU instead.", flush=True)
    return "cpu"


def describe_device(device):
    import torch
    if device == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return {"mps": "mps (Apple GPU)", "cpu": "cpu"}.get(device, str(device))


def _mps_available():
    import torch
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _mps_problem():
    """None if the policy network trains on MPS and matches the CPU; else a short reason."""
    import torch
    from .policy import ActorCritic
    try:
        torch.manual_seed(0)
        model = ActorCritic(separate_critic=True, width=32, gap_features=True, threat_features=True)
        rows = {"self": torch.randn(16, 17), "neighbors": torch.randn(16, 6, 8), "obstacles": torch.randn(16, 6, 8)}
        for key in ("neighbors", "obstacles"):
            rows[key][..., 7] = (torch.rand(16, 6) > 0.4).float()
        expected = model.act(rows)
        model.to("mps")
        batch = {k: v.to("mps") for k, v in rows.items()}
        _, raw, _, _ = model.sample(batch)
        logp, entropy, value = model.evaluate(batch, raw)
        (logp.mean() + value.square().mean() - entropy.mean()).backward()
        torch.optim.Adam(model.parameters()).zero_grad()
        if not torch.allclose(model.to("cpu").act(rows), expected, atol=1e-4):
            return "results differ from the CPU"
    except Exception as error:  # any unsupported op or dtype
        return f"{type(error).__name__}: {error}"
    return None


def device_rng_state(device):
    """The random state of a GPU device (checkpointed for exact resume), or None on the CPU."""
    import torch
    kind = str(device).split(":")[0]
    if kind == "cuda":
        return torch.cuda.get_rng_state()
    if kind == "mps":
        return torch.mps.get_rng_state()
    return None


def set_device_rng_state(device, state):
    import torch
    kind = str(device).split(":")[0]
    if kind == "cuda":
        torch.cuda.set_rng_state(state.cpu())
    elif kind == "mps":
        torch.mps.set_rng_state(state.cpu())


def resolve_workers(workers=None, limit=None):
    """Worker processes to use; None/'auto' -> one less than the CPU count (at most `limit`). 0 or 1: in-process."""
    if workers in (None, "auto"):
        workers = (os.cpu_count() or 1) - 1
        if limit is not None:
            workers = min(workers, limit)
    workers = int(workers)
    if workers < 0:
        raise ValueError("--workers must be 0 or more")
    return workers


def _ignore_stop_signals():
    for name in _IGNORED_SIGNALS:
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, signal.SIG_IGN)


@contextmanager
def _one_thread():
    """In-process jobs use one PyTorch thread like the workers do: the thread count changes the last bits of
    the network's outputs, and flights diverge from there."""
    torch = sys.modules.get("torch")
    previous = torch.get_num_threads() if torch else None
    if torch:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if torch:
            torch.set_num_threads(previous)


def _serve(connection):
    """Worker process loop: run (function, args) jobs against this worker's state until told to stop."""
    _ignore_stop_signals()
    state = {}
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):  # the parent closed the pool or died
            return
        if message is None:
            return
        function, args = message
        try:
            reply = (True, function(state, *args))
        except Exception:
            reply = (False, traceback.format_exc())
        try:
            connection.send(reply)
        except (OSError, ValueError):
            return
        except Exception:  # an unpicklable result
            connection.send((False, traceback.format_exc()))


class Pool:
    """`size` spawned worker processes; size 0 or 1 runs every job in this process instead.

    Use as a context manager (or call close()): workers are always stopped on exit, error or Ctrl+C.
    """

    def __init__(self, size=0):
        self.size = size if size > 1 else 0
        self.local = {}
        self.connections, self.processes = [], []
        if not self.size:
            return
        context = multiprocessing.get_context("spawn")
        saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
        os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))  # inherited by the workers only
        try:
            for _ in range(self.size):
                parent, child = context.Pipe()
                process = context.Process(target=_serve, args=(child,), daemon=True, name="swarmflow-worker")
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except BaseException:
            self.close()
            raise
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def slots(self):
        """Number of places jobs run at the same time (1 in-process)."""
        return max(1, self.size)

    def _receive(self, connection):
        try:
            ok, value = connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError("a worker process stopped unexpectedly") from error
        if not ok:
            raise RuntimeError(f"a worker process failed:\n{value}")
        return value

    def map(self, function, jobs):
        """[function(state, *job) for job in jobs], spread over the workers; results keep the job order."""
        jobs = list(jobs)
        if not self.size:
            with _one_thread():
                return [function(self.local, *job) for job in jobs]
        results, queue, busy = [None] * len(jobs), iter(enumerate(jobs)), {}

        def feed(connection):
            item = next(queue, None)
            if item is not None:
                connection.send((function, item[1]))
                busy[connection] = item[0]

        for connection in self.connections:
            feed(connection)
        while busy:
            for connection in wait(list(busy)):
                results[busy.pop(connection)] = self._receive(connection)
                feed(connection)
        return results

    def each(self, function, jobs):
        """Job i runs on worker i (worker-held state such as environments); len(jobs) <= slots."""
        if not self.size:
            with _one_thread():
                return [function(self.local, *job) for job in jobs]
        for connection, job in zip(self.connections, jobs):
            connection.send((function, job))
        return [self._receive(connection) for connection, _ in zip(self.connections, jobs)]

    def broadcast(self, function, *args):
        """Run function(state, *args) once on every worker (e.g. load a model before many episodes)."""
        return self.each(function, [args] * self.slots)

    def close(self):
        for connection in self.connections:
            try:
                connection.send(None)
            except (OSError, ValueError):
                pass
            connection.close()
        deadline = time.monotonic() + 5  # a worker still busy with a job after that is terminated
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        self.connections, self.processes = [], []


# ---- jobs (module-level so worker processes can import them) ----

def model_spec(model):
    """Picklable CPU copy of a policy: constructor arguments and weights as NumPy arrays."""
    kwargs = {"central_critic": model.central_critic, "separate_critic": model.separate_critic,
              **model.network_spec()}
    return kwargs, {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}


def _build_model(spec):
    import torch
    from .policy import ActorCritic
    kwargs, weights = spec
    with torch.random.fork_rng(devices=[]):  # random initial weights must not shift the training random state
        model = ActorCritic(**kwargs)
    model.load_state_dict({key: torch.from_numpy(np.array(value)) for key, value in weights.items()})
    return model.eval()


def set_controller(state, spec):
    """('model', model_spec) flies an in-memory policy; ('make', *make_controller arguments) builds one."""
    if spec[0] == "model":
        from .policy import ModelController
        state["controller"] = ModelController(_build_model(spec[1]))
    else:
        from .evaluate import make_controller
        state["controller"] = make_controller(*spec[1:])


def episode(state, config, scenario, seed, trace=False):
    from .evaluate import run_episode
    return run_episode(config, scenario, seed, state["controller"], trace)


def collect_lane(state, config, scenarios, steps, seed, teacher, noise, sensing):
    """One cloning lane: fly `steps` team steps from its own random stream and label every state with the
    teacher's action on clean observations. noise: the teacher flies with that action noise (DART); None: the
    student set by set_controller flies (DAgger). Returns (observations by key, labels, episodes, failures)."""
    from dataclasses import replace
    from .config import sample_sensing
    from .env import SwarmEnv
    from .policy import OBSERVATION_KEYS, stack_observations
    from .train import TRAINING_SEEDS
    rng = np.random.default_rng(seed)
    data, labels = {key: [] for key in OBSERVATION_KEYS}, []
    env, observations = None, None
    episodes = failures = 0
    for _ in range(steps):
        if env is None or not env.agents:
            scenario = str(rng.choice(scenarios))
            env = SwarmEnv(replace(config, **sample_sensing(rng, sensing)), scenario)
            observations, _ = env.reset(seed=int(rng.integers(*TRAINING_SEEDS)))
        targets = teacher(env.clean_observations())
        packed = stack_observations(observations)
        for key in data:
            data[key].append(packed[key])
        labels.append(np.stack(list(targets.values())))
        if noise is not None:
            actions = {a: np.clip(v + rng.normal(0, noise, 3), -1, 1) for a, v in targets.items()}
        else:
            actions = state["controller"](observations)
        observations, _, _, _, _ = env.step(actions)
        if not env.agents:
            episodes += 1
            failures += int(env.failure is not None)
    if not labels:
        return None
    return {k: np.concatenate(v) for k, v in data.items()}, np.concatenate(labels), episodes, failures


def start_envs(state, specs):
    """Create this worker's training environments; spec = (config, scenarios, seed, failure_reset, sensing)."""
    from .train import Worker
    state["envs"] = [Worker(config, scenarios, np.random.default_rng(seed), failure_reset, sensing)
                     for config, scenarios, seed, failure_reset, sensing in specs]
    return [worker.observations for worker in state["envs"]]


def step_envs(state, actions):
    results = []
    for worker, action in zip(state["envs"], actions):
        result = worker.step(action)
        result["observations"] = worker.observations
        if not result["done"]:
            result["final"] = None
        results.append(result)
    return results


class TrainingEnvs:
    """The training environments, split into contiguous groups, one group per worker (all in-process for
    workers 0/1). Environment e draws from its own stream `seeds[e]`, so episodes do not depend on the split."""

    def __init__(self, pool, specs):
        self.pool = pool
        groups = np.array_split(np.arange(len(specs)), min(pool.slots, len(specs)))
        self.groups = [group for group in groups if len(group)]
        started = pool.each(start_envs, [([specs[e] for e in group],) for group in self.groups])
        self.observations = [obs for part in started for obs in part]

    def step(self, actions):
        parts = self.pool.each(step_envs, [(actions[group],) for group in self.groups])
        results = [result for part in parts for result in part]
        self.observations = [result["observations"] for result in results]
        return results
