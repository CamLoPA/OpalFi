"""Zero-training Wasserstein audit for E-CSMI moment selection.

The routine in this module is deliberately not a neural-network component.
It freezes the learned E-CSMI reports and solves the measure-proximal problem
that those reports define.  Every support is moved by one common positive
affine map, so the standardized finite-measure shape is not modified.

This is an audit of moment-selection geometry, not a new trainable branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType

import torch
from torch import Tensor


@dataclass(frozen=True)
class MeasureBuresProximalResult:
    velocities: Tensor
    mean: Tensor
    covariance: Tensor
    transport: Tensor
    initial_objective: float
    final_objective: float


def install_measure_bures_proximal_audit(model) -> None:
    """Replace only E-CSMI's target-moment selector on a frozen model.

    The original method still computes the learned reports, precisions,
    physical operator evidence and all diagnostic caches.  This wrapper then
    discards its Euclidean-information target supports and resolves the same
    frozen evidence with :func:`measure_bures_proximal_update`.  It adds no
    parameter and cannot read labels.
    """

    if getattr(model, "_measure_bures_proximal_audit_installed", False):
        return
    original = model._evidence_csmi_moment_update

    def wrapped(
        self,
        pair_features: Tensor,
        reflected_pair_features: Tensor,
        q_vectors: Tensor,
        link_mask: Tensor,
        prior_weights: Tensor,
        prior_velocities: Tensor,
    ) -> tuple[Tensor, Tensor]:
        # The original method owns autocast-to-float recursion.  Let its inner
        # non-autocast call re-enter this wrapper exactly once.
        if torch.is_autocast_enabled():
            return original(
                pair_features,
                reflected_pair_features,
                q_vectors,
                link_mask,
                prior_weights,
                prior_velocities,
            )
        original(
            pair_features,
            reflected_pair_features,
            q_vectors,
            link_mask,
            prior_weights,
            prior_velocities,
        )
        result = measure_bures_proximal_update(
            self._last_evidence_csmi_prior_weights,
            self._last_evidence_csmi_prior_velocities,
            self._last_evidence_csmi_q,
            self._last_evidence_csmi_link_mask,
            self._last_evidence_csmi_first_report,
            self._last_evidence_csmi_first_precision,
            self._last_evidence_csmi_second_report,
            self._last_evidence_csmi_second_precision,
            max_speed_m_s=float(self.max_speed_m_s),
            prior_strength=float(self.natural_parameter_prior_precision),
        )
        self._last_measure_bures_proximal_initial_objective = (
            result.initial_objective
        )
        self._last_measure_bures_proximal_final_objective = (
            result.final_objective
        )
        return prior_weights, result.velocities

    model._evidence_csmi_moment_update = MethodType(wrapped, model)
    model._measure_bures_proximal_audit_installed = True


def _symmetric(parameters: Tensor) -> Tensor:
    """Map [...,3] to a symmetric 2x2 matrix."""

    return torch.stack(
        (
            torch.stack((parameters[..., 0], parameters[..., 1]), dim=-1),
            torch.stack((parameters[..., 1], parameters[..., 2]), dim=-1),
        ),
        dim=-2,
    )


def measure_bures_proximal_update(
    weights: Tensor,
    velocities: Tensor,
    q_vectors: Tensor,
    link_mask: Tensor,
    first_report: Tensor,
    first_precision: Tensor,
    second_report: Tensor,
    second_precision: Tensor,
    *,
    max_speed_m_s: float,
    prior_strength: float = 1.0,
    max_iterations: int = 24,
    tolerance_grad: float = 1e-7,
    tolerance_change: float = 1e-9,
) -> MeasureBuresProximalResult:
    """Solve the frozen-report minimum-measure-deformation problem.

    Shapes follow E-CSMI's internal representation:

    - ``weights``: ``[B,H,T,3]``;
    - ``velocities``: ``[B,H,T,3,2]``;
    - ``q_vectors``: ``[B,H,N,2]``;
    - reports/precisions: ``[B,N,T]``;
    - ``link_mask``: ``[B,N]``.

    The optimized measure is restricted to

    ``m + exp(G) (v - m0)``, with symmetric ``G``.

    Hence the transport is positive definite, support correspondence and
    weights are preserved, and zero evidence has the exact identity solution.
    PyTorch LBFGS is only a deterministic numerical solver for this five-
    dimensional objective; none of its iterations or tolerances are learned.
    """

    if weights.shape != velocities.shape[:-1]:
        raise ValueError("weights must match velocity support dimensions.")
    if velocities.shape[-2:] != (3, 2):
        raise ValueError("expected three planar supports.")
    batch, hypotheses, steps = weights.shape[:3]
    links = q_vectors.shape[2]
    if q_vectors.shape != (batch, hypotheses, links, 2):
        raise ValueError("q_vectors must have shape [B,H,N,2].")
    expected_report = (batch, links, steps)
    for name, value in (
        ("first_report", first_report),
        ("first_precision", first_precision),
        ("second_report", second_report),
        ("second_precision", second_precision),
    ):
        if value.shape != expected_report:
            raise ValueError(f"{name} must have shape {expected_report}.")
    if link_mask.shape != (batch, links):
        raise ValueError("link_mask must have shape [B,N].")
    if prior_strength <= 0.0:
        raise ValueError("prior_strength must be positive.")

    output_dtype = velocities.dtype
    device = velocities.device
    speed_scale = max(float(max_speed_m_s), 1e-8)
    probability = weights.detach().float()
    probability = probability / probability.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    normalized = velocities.detach().float() / speed_scale
    prior_mean = torch.sum(probability.unsqueeze(-1) * normalized, dim=-2)
    centered = normalized - prior_mean.unsqueeze(-2)
    prior_covariance = torch.einsum(
        "bhtk,bhtkc,bhtkd->bhtcd", probability, centered, centered
    )

    # No physical evidence means the exact pointwise K3 identity, including
    # singular/collapsed support configurations.
    active_first = (
        first_precision.detach().float()
        * link_mask.detach().float().unsqueeze(-1)
    )
    active_second = (
        second_precision.detach().float()
        * link_mask.detach().float().unsqueeze(-1)
    )
    if float((active_first + active_second).sum()) == 0.0:
        eye = torch.eye(2, device=device, dtype=torch.float32).view(
            1, 1, 1, 2, 2
        )
        return MeasureBuresProximalResult(
            velocities=velocities,
            mean=prior_mean.to(output_dtype),
            covariance=prior_covariance.to(output_dtype),
            transport=eye.expand(batch, hypotheses, steps, 2, 2).to(
                output_dtype
            ),
            initial_objective=0.0,
            final_objective=0.0,
        )

    q = q_vectors.detach().float()
    first_target = first_report.detach().float().permute(0, 2, 1)
    second_target = second_report.detach().float().permute(0, 2, 1)
    first_weight = active_first.permute(0, 2, 1)[:, None]
    second_weight = active_second.permute(0, 2, 1)[:, None]

    with torch.enable_grad():
        mean = prior_mean.clone().requires_grad_(True)
        generator = torch.zeros(
            batch,
            hypotheses,
            steps,
            3,
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )

        def objective() -> Tensor:
            transport = torch.matrix_exp(_symmetric(generator))
            covariance = torch.matmul(
                torch.matmul(transport, prior_covariance), transport
            )
            raw_second = covariance + mean.unsqueeze(-1) * mean.unsqueeze(-2)
            predicted_first = torch.einsum(
                "bhnc,bhtc->bhnt", q, mean
            )
            predicted_second = torch.einsum(
                "bhnc,bhtcd,bhnd->bhnt", q, raw_second, q
            )
            first_residual = predicted_first - first_target[:, None]
            second_residual = predicted_second - second_target[:, None]
            mean_cost = (mean - prior_mean).square().sum(dim=-1)
            displacement = transport - torch.eye(
                2, device=device, dtype=torch.float32
            )
            covariance_cost = torch.einsum(
                "bhtcd,bhtde,bhtce->bht",
                displacement,
                prior_covariance,
                displacement,
            )
            physical_cost = (
                first_weight * first_residual.square()
                + second_weight * second_residual.square()
            ).sum(dim=-1)
            return 0.5 * (
                float(prior_strength) * (mean_cost + covariance_cost)
                + physical_cost
            ).sum()

        initial = float(objective().detach())
        optimizer = torch.optim.LBFGS(
            (mean, generator),
            lr=1.0,
            max_iter=int(max_iterations),
            tolerance_grad=float(tolerance_grad),
            tolerance_change=float(tolerance_change),
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            loss.backward()
            return loss

        optimizer.step(closure)
        final = float(objective().detach())
        transport = torch.matrix_exp(_symmetric(generator)).detach()
        posterior_mean = mean.detach()

    posterior_covariance = torch.matmul(
        torch.matmul(transport, prior_covariance), transport
    )
    corrected = posterior_mean.unsqueeze(-2) + torch.einsum(
        "bhtcd,bhtkd->bhtkc", transport, centered
    )
    return MeasureBuresProximalResult(
        velocities=(corrected * speed_scale).to(output_dtype),
        mean=posterior_mean.to(output_dtype),
        covariance=posterior_covariance.to(output_dtype),
        transport=transport.to(output_dtype),
        initial_objective=initial,
        final_objective=final,
    )
