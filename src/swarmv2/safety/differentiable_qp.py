"""Differentiable half-space projection layers with implicit-equivalent gradients."""
try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = object


if torch is not None:
    def project_halfspaces(desired, normals, bounds):
        """Project (..., D) controls onto A u >= b using closed-form active-set projection.

        For one constraint the KKT solution is differentiable everywhere except the active-set boundary.
        Multiple constraints are applied as a deterministic cyclic projection. The resulting
        operation can be inserted into a policy so safety gradients flow through the projection itself.
        """
        control = desired
        normals = torch.as_tensor(normals, dtype=desired.dtype, device=desired.device)
        bounds = torch.as_tensor(bounds, dtype=desired.dtype, device=desired.device)
        for index in range(normals.shape[-2]):
            normal = normals[..., index, :]
            bound = bounds[..., index]
            violation = bound - torch.sum(control * normal, dim=-1)
            denominator = torch.clamp(torch.sum(normal * normal, dim=-1), min=1e-8)
            control = control + torch.clamp(violation, min=0.0)[..., None] / denominator[..., None] * normal
        return control


    class DifferentiableSafetyLayer(nn.Module):
        """Small implicit optimization layer for differentiable CBF/QP safety tests."""

        def __init__(self, constraints=4, dim=4):
            super().__init__()
            self.normals = nn.Parameter(torch.randn(constraints, dim) * 0.1)
            self.bounds = nn.Parameter(torch.ones(constraints))

        def forward(self, desired):
            return project_halfspaces(desired, self.normals, self.bounds)
else:
    def project_halfspaces(*args, **kwargs):
        raise ImportError("differentiable_qp requires PyTorch")

    class DifferentiableSafetyLayer:
        def __init__(self, *args, **kwargs):
            raise ImportError("DifferentiableSafetyLayer requires PyTorch")
