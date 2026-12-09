"""Pick how many flights to practise at once, by measuring this machine."""
import gc
import time

import torch

from .config import Config
from .curriculum import SHOWCASE_SCENARIOS
from .gpusim import GpuSwarm
from .policy import ActorCritic

DEFAULT_ENVS = 128  # without an NVIDIA GPU
SMALLEST, LARGEST, STEP = 64, 4096, 32
MEMORY_SHARE = 0.8  # of the free GPU memory; the rest is for what the measurement does not include
MIN_GAIN = 1.2  # twice the flights must be at least this much faster


def choose_envs(measure, budget):
    """measure(envs) -> (steps per second, bytes) or None when memory ran out; returns the best number of flights."""
    best = last = None
    envs = SMALLEST
    while envs <= LARGEST:
        found = measure(envs)
        if found is None or found[1] > budget:
            break
        if best and found[0] < MIN_GAIN * last[1]:
            break
        before, last, best = last, (envs, *found), envs
        per_flight = (last[2] - before[2]) / (envs - before[0]) if before else last[2] / envs
        room = int((budget - last[2]) / max(per_flight, 1.0)) + envs
        if room < 2 * envs:
            return min(max(room // STEP * STEP, envs), LARGEST)
        envs *= 2
    return best or STEP


def measure_practice(envs, device, horizon=40, updates=2, scenarios=SHOWCASE_SCENARIOS, width=128, memory=32):
    """Fly and learn like grad_train, with nothing saved."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    sim = model = state = total = views = None
    try:
        config = Config()
        model = ActorCritic(separate_critic=True, width=width, gap_features=True, threat_features=True, residual=True,
                            memory=memory, slot_features=True).to(device)
        sim = GpuSwarm(config, scenarios, envs, range(3), device=device, sensing=1.5)
        state = torch.zeros(envs * config.drones, memory, device=device)
        for k in range(updates + 1):
            if k == 1:  # the first update is slower
                torch.cuda.synchronize(device)
                start = time.perf_counter()
            total, observation, views = 0.0, sim.observe(), []
            for _ in range(horizon):
                views.append(sim.observe(clean=True))
                raw, state = model.act_step(observation, state)
                total = total + sim.step(raw.tanh())["reward"].mean()
                state = sim.limit_blame(1.0, state)
                observation = sim.observe()
            (-total).backward()
            model.zero_grad(set_to_none=True)
            sim.detach()
            state = state.detach()
        torch.cuda.synchronize(device)
        return envs * horizon * updates / (time.perf_counter() - start), torch.cuda.max_memory_reserved(device)
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        del sim, model, state, total, views
        gc.collect()
        torch.cuda.empty_cache()


def auto_envs(device):
    if not str(device).startswith("cuda"):
        return DEFAULT_ENVS
    torch.cuda.init()
    free, size = torch.cuda.mem_get_info(device)
    print(f"Measuring {torch.cuda.get_device_name(device)} ({size / 2**30:.1f} GB) ...", flush=True)

    def measure(envs):
        found = measure_practice(envs, device)
        print(f"  {envs} flights: " + ("out of memory" if found is None else
              f"{found[0]:,.0f} steps/s, {found[1] / 2**30:.1f} GB"), flush=True)
        return found

    return choose_envs(measure, MEMORY_SHARE * free)
