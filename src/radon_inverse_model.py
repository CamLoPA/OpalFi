"""Differentiable multi-link signed-Radon backprojection."""
from __future__ import annotations
import torch
import torch.nn as nn
from .pom_model import ContinuousPOMNet
from .joint_inverse_model import JointInverseOutput


class RadonBackprojectionNet(ContinuousPOMNet):
    """Backproject full DFS onto a shared 2-D velocity grid before classifying."""
    def __init__(self,*args,velocity_grid_size=17,orientation_grid_size=12,
                 backprojection_temperature=0.7,operator_temperature=0.15,**kwargs):
        super().__init__(*args,**kwargs)
        self.velocity_grid_size=int(velocity_grid_size)
        self.backprojection_temperature=float(backprojection_temperature)
        self.operator_temperature=float(operator_temperature)
        axis=torch.linspace(-self.max_speed_m_s,self.max_speed_m_s,self.velocity_grid_size)
        vy,vx=torch.meshgrid(axis,axis,indexing="ij")
        self.register_buffer("velocity_grid",torch.stack((vx,vy),dim=-1).reshape(-1,2))
        angles=torch.arange(orientation_grid_size,dtype=torch.float32)*(2*torch.pi/orientation_grid_size)
        self.register_buffer("radon_orientations",torch.stack((angles.cos(),angles.sin()),dim=-1))
        self.link_reliability_head=nn.Sequential(nn.Linear(512,64),nn.GELU(),nn.Linear(64,1))
        cells=self.velocity_grid_size*self.velocity_grid_size
        self.radon_classifier=nn.Sequential(
            nn.LayerNorm(self.motion_steps*cells),nn.Linear(self.motion_steps*cells,512),
            nn.GELU(),nn.Dropout(0.3),nn.Linear(512,self.num_classes)
        )
        for module in (self.link_set_encoder,self.operator_regressor,self.motion_link_encoder,
                       self.motion_decoder,self.motion_classifier):
            for parameter in module.parameters(): parameter.requires_grad_(False)

    def forward_with_inverse(self,x_ap,x_dfs,*,pair_ids):
        pair_features=self._pair_features(x_ap,x_dfs)
        b,n,_=pair_features.shape
        reliability=torch.softmax(self.link_reliability_head(pair_features).squeeze(-1),dim=1)
        positions=self.position_center.view(1,1,2).expand(b,self.radon_orientations.shape[0],2)
        orientations=self.radon_orientations.unsqueeze(0).expand(b,-1,-1)
        q=self._projection_vectors(positions,orientations,self.rx_coord_table[pair_ids])
        projected=torch.einsum("bhnd,vd->bhnv",q,self.velocity_grid)
        frequencies=self.doppler_frequencies
        scaled=(projected-frequencies[0])/(frequencies[-1]-frequencies[0])*(frequencies.numel()-1)
        scaled=scaled.clamp(0,frequencies.numel()-1-1e-5)
        lower=scaled.floor().long(); upper=(lower+1).clamp_max(frequencies.numel()-1)
        fraction=(scaled-lower).to(x_dfs.dtype)
        dfs=self._target_dfs_distribution(x_dfs)  # B,N,T,F
        h=q.shape[1]; t=dfs.shape[2]; v=self.velocity_grid.shape[0]
        expanded=dfs[:,None].expand(b,h,n,t,-1)
        lower_index=lower[:,:,:,None,:].expand(b,h,n,t,v)
        upper_index=upper[:,:,:,None,:].expand(b,h,n,t,v)
        sampled=(1-fraction[:,:,:,None,:])*torch.gather(expanded,-1,lower_index)
        sampled=sampled+fraction[:,:,:,None,:]*torch.gather(expanded,-1,upper_index)
        link_log_likelihood=sampled.clamp_min(1e-6).log()
        joint_log=torch.sum(
            link_log_likelihood*reliability[:,None,:,None,None],dim=2
        )  # B,H,T,V
        temperature=max(self.backprojection_temperature,1e-6)
        velocity_distribution=torch.softmax(joint_log/temperature,dim=-1)
        evidence=temperature*torch.logsumexp(joint_log/temperature,dim=-1).mean(dim=-1)
        log_operator=torch.log_softmax(evidence/max(self.operator_temperature,1e-6),dim=1)
        operator_logits=self.radon_classifier(velocity_distribution.flatten(start_dim=2))
        log_probs=torch.logsumexp(
            log_operator.unsqueeze(-1)+torch.log_softmax(operator_logits,dim=-1),dim=1
        )
        reconstruction_errors=-evidence
        return JointInverseOutput(
            log_probs=log_probs,operator_weights=log_operator.exp(),
            reconstruction_errors=reconstruction_errors,link_reliability=reliability,
            canonical_moments=velocity_distribution,
        )

    def forward(self,x_ap,x_dfs,pair_ids):
        return self.forward_with_inverse(x_ap,x_dfs,pair_ids=pair_ids).log_probs


def radon_inverse_model_from_config(config):
    coords=config.get("pom_rx_coordinates")
    if coords is not None: coords={int(k):tuple(float(x) for x in v) for k,v in coords.items()}
    return RadonBackprojectionNet(
        num_classes=int(config["num_classes"]),num_antenna_pairs=int(config["num_antenna_pairs"]),
        pretrained=bool(config.get("pretrained",True)),ap_channels=int(config.get("pom_ap_channels",1)),
        dfs_channels=int(config.get("pom_dfs_channels",1)),num_operator_particles=1,num_motion_atoms=1,
        motion_steps=int(config.get("pom_motion_steps",14)),
        position_bounds=tuple(tuple(r) for r in config.get("pom_position_bounds",[[-2.25,.25],[-2.25,.25]])),
        carrier_frequency_hz=float(config.get("carrier_frequency_hz",5.825e9)),
        max_speed_m_s=float(config.get("pom_max_speed_m_s",2.5)),
        doppler_min_hz=float(config.get("pom_doppler_min_hz",-60)),doppler_max_hz=float(config.get("pom_doppler_max_hz",60)),
        doppler_bins=int(config.get("pom_doppler_bins",121)),velocity_grid_size=int(config.get("radon_velocity_grid",17)),
        orientation_grid_size=int(config.get("radon_orientation_grid",12)),
        backprojection_temperature=float(config.get("radon_backprojection_temperature",.7)),
        operator_temperature=float(config.get("radon_operator_temperature",.15)),rx_coordinates=coords)
