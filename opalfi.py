import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class OpalFiOutput(NamedTuple):
    log_probs: torch.Tensor
    hypothesis_logits: torch.Tensor
    positions: torch.Tensor
    directions: torch.Tensor
    support_weights: torch.Tensor
    supports: torch.Tensor
    moments: torch.Tensor


def _backbone(weights):
    net = resnet18(weights=weights)
    conv = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    if weights is not None:
        with torch.no_grad():
            conv.weight.copy_(net.conv1.weight.mean(dim=1, keepdim=True))
    net.conv1 = conv
    net.fc = nn.Identity()
    return net


class _Encoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.ap_dfs_proj = nn.Linear(1024, 512)
        self.branch_ap = _backbone(weights)
        self.branch_dfs = _backbone(weights)

    def forward(self, ap, dfs):
        b, n = ap.shape[:2]
        a = self.branch_ap(ap.reshape(b*n, 1, 60, 224)).reshape(b, n, 512)
        d = dfs.reshape(b*n, 1, 121, 224)
        p = self.branch_dfs(d).reshape(b, n, 512)
        context = self.ap_dfs_proj(torch.cat((a, p), dim=-1))
        r = self.branch_dfs(d.flip(-2)).reshape(b, n, 512)
        return context, a, p, r


class _MomentHead(nn.Sequential):
    def __init__(self, num_classes):
        super().__init__(nn.LayerNorm(336), nn.Linear(336, 256), nn.ReLU(),
                         nn.Dropout(.3), nn.Linear(256, num_classes))

    def forward(self, moments):
        norm = self[0]
        x = moments.float()
        mean = x.sum((-1, -2), keepdim=True) / 336
        centered = x - mean
        variance = (centered.square().sum((-1, -2), keepdim=True) + 56 * mean.square()) / 336
        inv = torch.rsqrt(variance + norm.eps)
        weight = norm.weight.reshape(28, 12)
        bias = norm.bias.reshape(28, 12)
        active = centered * inv * weight[:, :10] + bias[:, :10]
        implicit = (-mean * inv) * weight[:, 10:] + bias[:, 10:]
        z = torch.cat((active, implicit), dim=-1).flatten(-2).to(moments.dtype)
        return self[4](self[3](self[2](self[1](z))))


def _unit_interval(x):
    lo = x.amin(dim=(-2, -1), keepdim=True)
    hi = x.amax(dim=(-2, -1), keepdim=True)
    return (x - lo) / (hi - lo).clamp_min(1e-6)


def _phase_report(ap):
    b, n = ap.shape[:2]
    amplitude = _unit_interval(ap[..., :30, :]).clamp_min(1e-3)
    angle = 2 * math.pi * _unit_interval(ap[..., 30:, :])
    delta = angle[..., 1:] - angle[..., :-1]
    weight = torch.sqrt((amplitude[..., 1:] * amplitude[..., :-1]).clamp_min(0))
    mass = weight.sum(dim=-2).clamp_min(1e-6)
    sine = (weight * delta.sin()).sum(dim=-2) / mass
    cosine = (weight * delta.cos()).sum(dim=-2) / mass
    coherence = torch.sqrt(sine.square() + cosine.square() + 1e-8).clamp(0, 1)
    flow = (sine * coherence.detach()).reshape(b*n, 1, 223)
    report = F.interpolate(flow, size=48, mode='linear', align_corners=False).reshape(b, n, 48)
    return F.layer_norm(report, (48,))


def _gate(features, gains):
    return (features.unflatten(-1, (4, 128))[:, None] * gains[..., None]).flatten(-2)


def _moments(activity, weights, supports):
    probability = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    normalized = supports / 2.5
    mean = (probability.unsqueeze(-1) * normalized).sum(dim=-2)
    x, y = (normalized - mean.unsqueeze(-2)).unbind(dim=-1)
    terms = (x.square(), x*y, y.square(), x.pow(3), x.square()*y, x*y.square(), y.pow(3))
    centered = torch.stack(tuple((probability * term).sum(dim=-1) for term in terms), dim=-1)
    mass = activity.unsqueeze(-1)
    return torch.cat((mass, mass * mean, mass * centered), dim=-1)


class OpalFi(nn.Module):
    def __init__(self, num_classes, *, position_scale=1.25, carrier_frequency_hz=5.825e9,
                 backbone_weights=None):
        super().__init__()
        if num_classes < 2 or position_scale <= 0 or carrier_frequency_hz <= 0:
            raise ValueError('Expected at least two classes and positive geometry scales.')
        self.position_scale = float(position_scale)
        self.wavelength = 299792458.0 / float(carrier_frequency_hz)
        self.signal_encoder = _Encoder(backbone_weights)
        self.link_set_encoder = nn.Sequential(nn.Linear(514, 192), nn.ReLU(),
                                              nn.Linear(192, 192), nn.ReLU())
        self.global_angle_head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 1))
        self.local_angle_head = nn.Sequential(nn.Linear(194, 64), nn.ReLU(), nn.Linear(64, 1))
        self.common_position_head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 2))
        self.canonical_neural_evidence_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 192))
        self.apb_projection = nn.Linear(512, 192, bias=False)
        self.motion_decoder = nn.Sequential(nn.Linear(864, 384), nn.ReLU(), nn.Linear(384, 196))
        self.m1_support_contrast_readout = nn.Linear(96, 84, bias=False)
        self.motion_classifier = _MomentHead(num_classes)
        self.register_buffer('operator_anchor_angles', torch.deg2rad(torch.tensor([45., 135., 225., 315.])),
                             persistent=False)
        for head in (self.global_angle_head, self.local_angle_head, self.common_position_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        nn.init.zeros_(self.m1_support_contrast_readout.weight)
        with torch.no_grad():
            self.motion_decoder[0].weight[:, 672:].zero_()

    def _hypotheses(self, features, receivers, mask):
        active = mask.to(receivers).unsqueeze(-1)
        count = active.sum(dim=1).clamp_min(1.)
        centroid = (receivers * active).sum(dim=1) / count
        center = .5 * centroid
        scale = ((receivers.square().sum(dim=-1, keepdim=True) * active).sum(dim=1) / count).sqrt()
        scale = scale.clamp_min(1e-6)
        length = centroid.norm(dim=-1, keepdim=True)
        degenerate = length.squeeze(-1) <= 1e-6
        w7 = ((receivers.abs() - .5).abs().amax(dim=-1) <= 1e-6) & (receivers.sum(dim=-1).abs() <= 1e-6)
        opposite_widar_pair = (mask.sum(dim=-1) == 2) & (w7 | ~mask).all(dim=-1)
        if (degenerate & ~opposite_widar_pair).any().item():
            raise ValueError('The active receiver centroid coincides with the transmitter.')
        axis = centroid / length.clamp_min(1e-6)
        axis = torch.where(degenerate[:, None], axis.new_tensor([1., 0.]), axis)
        normal = torch.stack((-axis[:, 1], axis[:, 0]), dim=-1)
        frame = torch.stack((axis, normal), dim=-1)
        local_rx = torch.einsum('bnw,bwl->bnl', receivers - center.unsqueeze(1), frame) / scale.unsqueeze(1)
        z = self.link_set_encoder(torch.cat((features, local_rx / self.position_scale), dim=-1))
        visible = mask.to(features).unsqueeze(-1)
        z = (z * visible).sum(dim=1) / visible.sum(dim=1).clamp_min(1.)
        anchor = self.operator_anchor_angles.float().expand(len(z), -1)
        code = torch.stack((anchor.cos(), anchor.sin()), dim=-1).to(z)
        local = torch.cat((z[:, None].expand(-1, 4, -1), code), dim=-1)
        theta = anchor + math.pi * self.global_angle_head(z).tanh()
        theta = theta + math.pi * self.local_angle_head(local).squeeze(-1).tanh()
        direction = torch.stack((theta.cos(), theta.sin()), dim=-1).to(frame)
        pos = center + scale * torch.einsum('bwl,bl->bw', frame, self.common_position_head(z).tanh())
        position = pos[:, None].expand(-1, 4, -1) - center[:, None] - .25
        return position, direction

    def _projection(self, position, direction, receivers):
        p = position.unsqueeze(-2)
        a = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        b = p - receivers.unsqueeze(1)
        b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x, y = (-(a + b)).unbind(dim=-1)
        c, s = direction.unsqueeze(-2).unbind(dim=-1)
        return torch.stack((c*x + s*y, -s*x + c*y), dim=-1) / self.wavelength

    def _evidence(self, ap, dfs, reflected, q, mask, phase):
        x, y = (q * (self.wavelength / 2)).unbind(dim=-1)
        axis = torch.stack((torch.ones_like(x), x.square(), math.sqrt(2.) * x*y, y.square()), dim=-1)
        harmonics = torch.stack((x, y, x.square() - y.square(), 2*x*y), dim=-1)
        ap = self.apb_projection(_gate(ap, axis))
        active = mask[:, None, :].to(ap)
        ap = (ap * active.unsqueeze(-1)).sum(dim=2) / active.sum(dim=2, keepdim=True).clamp_min(1.)
        direct = self.canonical_neural_evidence_head(_gate(dfs, harmonics))
        reverse = self.canonical_neural_evidence_head(_gate(reflected, harmonics))
        report = F.layer_norm(.5 * (direct + reverse), (192,))

        u = F.normalize(q, dim=-1, eps=1e-6)
        rows, products, masks = [], [], []
        for left in range(u.shape[2]):
            for right in range(left, u.shape[2]):
                a, b = u[:, :, left], u[:, :, right]
                g = .5 * (a.unsqueeze(-1)*b.unsqueeze(-2) + b.unsqueeze(-1)*a.unsqueeze(-2))
                rows.append(torch.stack((g[..., 0, 0], math.sqrt(2.) * g[..., 0, 1], g[..., 1, 1]), dim=-1))
                products.append(report[:, :, left] * report[:, :, right])
                masks.append(mask[:, left] * mask[:, right])
        rows = torch.stack(rows, dim=2)
        products = torch.stack(products, dim=2)
        valid = torch.stack(masks, dim=1)[:, None].float()
        row_units = F.normalize(rows, dim=-1, eps=1e-6)
        frame = torch.einsum('bhp,bhpc,bhpd->bhcd', valid, row_units, row_units)
        inv = torch.linalg.pinv(frame, rtol=1e-4, hermitian=True)
        w = torch.einsum('bhpc,bhcd,bhpd->bhp', row_units, inv, row_units).clamp_min(0.) * valid
        w = w / w.sum(dim=2, keepdim=True).clamp_min(1e-6)
        gram = torch.einsum('bhp,bhpc,bhpd->bhcd', w, rows, rows)
        rhs = torch.einsum('bhp,bhpc,bhpe->bhce', w, rows, products)
        ridge = (.1 * gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 3.).clamp_min(1e-4)
        eye = torch.eye(3, device=gram.device, dtype=gram.dtype)
        second = torch.linalg.solve(gram + ridge[..., None, None] * eye, rhs)

        gram1 = torch.einsum('bhn,bhnc,bhnd->bhcd', active, u, u)
        inv1 = torch.linalg.pinv(gram1, rtol=1e-4, hermitian=True)
        rhs1 = torch.einsum('bhn,bhnc,bne->bhce', active, u, phase)
        first = torch.einsum('bhcd,bhde->bhce', inv1, rhs1)
        return torch.cat((first.flatten(-2), second.flatten(-2), ap), dim=-1)

    def _multi_link_contrast(self, raw, q, phase, mask, position, direction, receivers):
        if q.shape[2] <= 2 or not (mask.sum(-1) > 2).any().item():
            return raw
        b, h, n = q.shape[:3]
        with torch.no_grad(), torch.autocast(q.device.type, enabled=False):
            direction = direction.float()
            x, y = direction.unbind(dim=-1)
            basis = torch.stack((direction, torch.stack((-y, x), dim=-1)), dim=-1)
            offset = basis.new_tensor(((.18, 0.), (-.09, .09*math.sqrt(3.)), (-.09, -.09*math.sqrt(3.))))
            p = position.float()[:, :, None] + torch.einsum('bhij,kj->bhki', basis, offset)
            axes = direction[:, :, None].expand(-1, -1, 3, -1)
            qk = self._projection(p.reshape(b, 3*h, 2), axes.reshape(b, 3*h, 2), receivers.float())
            qk = qk.reshape(b, h, 3, n, 2)
            keep = mask[:, None, :, None]
            a = torch.where(keep, q.float(), 0.)
            y = torch.where(keep, phase[:, None].float(), 0.)
            diff = torch.where(keep[:, :, None], qk-a[:, :, None], 0.)
            at = a.transpose(-2, -1)
            gram = at @ a
            eig = torch.linalg.eigvalsh(gram)
            valid = (mask.sum(-1)[:, None] > 2) & (eig[..., 0] > 1e-4*eig[..., -1].clamp_min(1e-6))
            if not valid.any().item():
                return raw
            safe = torch.where(valid[..., None, None], gram, torch.eye(2, device=q.device, dtype=a.dtype))
            v = torch.linalg.solve(safe, at @ y)
            residual = torch.where(valid[..., None, None], y - a @ v, 0.)
            g = self.wavelength * torch.einsum('bhkld,bhle->bhkde', diff, residual)
            energy = g.square().sum(dim=(-2, -1))
            idx = energy.argmax(-1, keepdim=True)
            best = g.gather(-3, idx[..., None, None].expand(-1, -1, -1, 2, 48))
            strength = energy.mean(-1, keepdim=True) / energy.gather(-1, idx).clamp_min(1e-20)
            context = (best * strength.clamp(0., 1.).sqrt()[..., None, None]).expand_as(g)
        delta = self.m1_support_contrast_readout(context.flatten(-2)).reshape(b, h, 3, 28, 3)
        delta = delta.transpose(2, 3)[..., :2, :].to(raw)
        modified = torch.cat((raw[..., :1], raw[..., 1:3]+delta[..., 0],
                              raw[..., 3:]+delta[..., 1:].reshape(b, h, 28, 4)), dim=-1)
        return torch.where(valid[..., None, None], modified, raw)

    def forward_with_supports(self, ap, dfs, receivers, link_mask=None):
        if ap.ndim != 4 or ap.shape[-2:] != (60, 224) or dfs.ndim != 4 or dfs.shape[-2:] != (121, 224):
            raise ValueError('AP and DFS must be [batch, links, 60, 224] and [batch, links, 121, 224].')
        b, n = ap.shape[:2]
        if dfs.shape[:2] != (b, n) or not 1 <= n <= 6:
            raise ValueError('AP and DFS must share one to six receiver links.')
        receivers = torch.as_tensor(receivers, dtype=torch.float32, device=ap.device)
        if receivers.shape == (n, 2):
            receivers = receivers.expand(b, -1, -1)
        if receivers.shape != (b, n, 2):
            raise ValueError('Expected Tx-relative receiver coordinates with shape [links, 2] or [batch, links, 2].')
        if link_mask is None:
            mask = torch.ones(b, n, dtype=torch.bool, device=ap.device)
        else:
            mask = torch.as_tensor(link_mask, dtype=torch.bool, device=ap.device)
            if mask.shape != (b, n) or not mask.any(-1).all().item():
                raise ValueError('Each event must have at least one active receiver link.')

        context, ap_features, dfs_features, reflected = self.signal_encoder(ap, dfs)
        position, direction = self._hypotheses(context, receivers, mask)
        q = self._projection(position, direction, receivers)
        with torch.autocast(ap.device.type, enabled=False):
            phase = _phase_report(ap.float())
            evidence = self._evidence(ap_features.float(), dfs_features.float(), reflected.float(), q.float(), mask, phase)
        raw = self.motion_decoder(evidence.to(context.dtype)).reshape(b, 4, 28, 7)
        raw = self._multi_link_contrast(raw, q, phase, mask, position, direction, receivers)
        activity = torch.sigmoid(raw[..., 0])
        weights = raw[..., 1:3].softmax(dim=-1)
        supports = 2.5 * raw[..., 3:].reshape(b, 4, 28, 2, 2)
        moments = _moments(activity, weights, supports)
        logits = self.motion_classifier(moments)
        uniform = context.new_zeros(b, 4).log_softmax(dim=-1)
        uniform = uniform - torch.logsumexp(uniform, dim=-1, keepdim=True)
        log_probs = torch.logsumexp(uniform.unsqueeze(-1) + logits.log_softmax(dim=-1), dim=1)
        return OpalFiOutput(log_probs, logits, position, direction, weights, supports, moments)

    def forward(self, ap, dfs, receivers, link_mask=None):
        return self.forward_with_supports(ap, dfs, receivers, link_mask).log_probs
