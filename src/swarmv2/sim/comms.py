"""Neighbour broadcast link: each drone broadcasts its GPS (p, v); receivers see it delayed, lossy and noisy.

Per world: delay (control steps), per-link loss probability, GPS position/velocity noise (per sender, so all
receivers share it). A receiver keeps the last message per sender and dead-reckons it by its age.
All-zero settings reproduce the true neighbour states exactly.
"""
import torch


class NeighbourLink:
    def __init__(self, n_worlds, n_drones, max_delay, dt, device, dtype, seed=0):
        self.w, self.d, self.max_delay, self.dt = n_worlds, n_drones, int(max_delay), dt
        self.device, self.dtype = device, dtype
        self.generator = torch.Generator(device=device).manual_seed(int(seed))
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)
        self.delay = torch.zeros(n_worlds, dtype=torch.long, device=device)
        self.loss, self.pos_sigma, self.vel_sigma = z(n_worlds), z(n_worlds), z(n_worlds)
        self.queue = z(self.max_delay + 1, n_worlds, n_drones, 6)  # queue[k]: broadcast sent k steps ago
        self.rx = z(n_worlds, n_drones, n_drones, 6)               # receiver i's last message from sender j
        self.age = z(n_worlds, n_drones, n_drones)

    def configure(self, idx, delay, loss, pos_sigma, vel_sigma):
        self.delay[idx] = min(int(delay), self.max_delay)
        self.loss[idx], self.pos_sigma[idx], self.vel_sigma[idx] = loss, pos_sigma, vel_sigma

    def _broadcast(self, p, v):
        n = torch.randn(self.w, self.d, 6, generator=self.generator, device=self.device, dtype=self.dtype)
        return torch.cat((p + self.pos_sigma[:, None, None] * n[..., :3],
                          v + self.vel_sigma[:, None, None] * n[..., 3:]), -1)

    def reset(self, mask, p, v):
        """Worlds in mask start with perfect, fresh knowledge of their neighbours."""
        true = torch.cat((p, v), -1)
        m = mask[:, None, None]
        self.queue = torch.where(m[None], true[None].expand_as(self.queue), self.queue)
        self.rx = torch.where(m[..., None], true[:, None].expand_as(self.rx), self.rx)
        self.age = torch.where(m, torch.zeros_like(self.age), self.age)

    def step(self, p, v):
        self.queue = torch.cat((self._broadcast(p, v)[None], self.queue[:-1]), 0)
        msg = self.queue.gather(0, self.delay[None, :, None, None].expand(1, -1, self.d, 6))[0]
        u = torch.rand(self.w, self.d, self.d, generator=self.generator, device=self.device, dtype=self.dtype)
        got = u >= self.loss[:, None, None]
        self.rx = torch.where(got[..., None], msg[:, None].expand_as(self.rx), self.rx)
        self.age = torch.where(got, self.delay[:, None, None].to(self.dtype), self.age + 1)

    def view(self):
        """Receiver-side estimates of every sender: positions and velocities (W, D, D, 3)."""
        p, v = self.rx[..., :3], self.rx[..., 3:]
        return p + v * (self.age * self.dt)[..., None], v
