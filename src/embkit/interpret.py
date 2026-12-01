"""
Feature attribution for trained models.

Once an embedding model or a prediction head on top of it is trained, the next
question is usually *which input features drive it* — which genes push a sample
along a latent axis, or towards a predicted class. Integrated gradients answer
that with per-sample, per-feature attributions that sum (approximately) to the
difference between the model's output at the input and at a baseline.

- :func:`integrated_gradients` — Sundararajan et al., 2017.

Example — attributions for latent dimension 3 of a trained VAE::

    attr = integrated_gradients(lambda x: vae.encoder(x).mu[:, 3], x_batch)

Ported from UniVII (``univii.interpretability``).
"""
from typing import Callable, Optional

import torch


def integrated_gradients(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
                         baseline: Optional[torch.Tensor] = None, steps: int = 32) -> torch.Tensor:
    """
    Integrated-gradients attribution of ``f`` with respect to its input.

    Gradients of ``f`` are integrated along the straight path from ``baseline``
    to ``x`` with the composite trapezoid rule over ``steps`` points whose
    endpoints are included (so the spacing is ``1 / (steps - 1)``), and the
    result is multiplied by ``x - baseline``. ``steps`` must be at least 2.

    ``f`` is always called with tensors of ``x``'s dtype, so a ``bfloat16`` or
    ``float16`` model gets inputs it can use. For those dtypes the path points
    and the gradient average are formed in float32, then cast back, so the
    interpolation steps and the sum over steps do not lose precision.

    Args:
        f: Function mapping a ``(batch, features)`` tensor to a scalar, or to
            one value per sample (summed internally; samples do not interact).
        x: Inputs to explain, ``(batch, features)``.
        baseline: Reference input of the same shape; defaults to zeros.
        steps: Number of interpolation points, endpoints included; must be >= 2.

    Returns:
        Attributions with the same shape and dtype as ``x``.

    Raises:
        ValueError: If ``steps`` is less than 2.
    """
    steps = int(steps)
    if steps < 2:
        raise ValueError(f"steps must be >= 2 (path needs at least a start and an end point), got {steps}")
    if baseline is None:
        baseline = torch.zeros_like(x)
    work = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
    x_w, base_w = x.to(work), baseline.to(work)
    alphas = torch.linspace(0.0, 1.0, steps=steps, device=x.device, dtype=work).view(-1, 1, 1)
    xs = base_w.unsqueeze(0) + alphas * (x_w.unsqueeze(0) - base_w.unsqueeze(0))  # (S, B, F)
    # trapezoid weights: half weight on each endpoint, full weight in between
    weights = torch.full((steps,), 1.0, device=x.device, dtype=work)
    weights[0] = weights[-1] = 0.5
    total = torch.zeros_like(x_w)
    for s in range(steps):
        xi = xs[s].to(x.dtype).detach().clone().requires_grad_(True)
        y = f(xi)
        if y.dim() != 0:
            y = y.sum()
        grad = torch.autograd.grad(y, xi, retain_graph=False, create_graph=False)[0].to(work)
        total = total + weights[s] * grad
    # path spacing is 1/(steps-1), so the integral of the gradient along the path is
    # (x - baseline) * sum(w) / (steps - 1)
    return ((x_w - base_w) * (total / (steps - 1))).to(x.dtype)
