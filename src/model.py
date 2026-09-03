import torch
import torch.nn as nn
import torchvision.models as models
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_RESNET18_FEATURE_DIM = 512
_CHANNELS_PER_BRANCH = 3
RAW_CSI_FRONTEND_MODES = ('ap', 'learnable_dfs')


def _dfs_layer_kwargs_from_config(config: dict) -> dict:
    return {
        'n_fft': config.get('dfs_stft_n_fft', 128),
        'hop_length': config.get('dfs_stft_hop', 1),
        'win_length': config.get('dfs_stft_win_length', 32),
        'output_size': tuple(config.get('resnet_input_size', [224, 224])),
        'refine': config.get('dfs_refine', True),
    }


def _build_resnet18_backbone(in_channels: int, pretrained: bool) -> nn.Module:
    """Standard ResNet-18 backbone without FiLM."""
    return _build_resnet18_base(in_channels, pretrained)


def _build_resnet18_base(in_channels: int, pretrained: bool):
    backbone = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT if pretrained else None
    )

    if in_channels != 3:
        orig_weight = backbone.conv1.weight.data
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            mean_w = orig_weight.mean(dim=1, keepdim=True)
            new_conv.weight.data = mean_w.expand(-1, in_channels, -1, -1).clone()
            logger.info(f'conv1 adapted: {in_channels} ch via averaged pretrained weights.')
        else:
            logger.info(f'conv1 adapted: {in_channels} ch with Kaiming init.')
        backbone.conv1 = new_conv
    else:
        logger.info('Using standard 3-channel conv1 (full pretrained weights).')

    backbone.fc = nn.Identity()
    return backbone


class SharedEncoderModel(nn.Module):
    """Dual-branch AP + DFS encoder for precomputed_ratio_dfs."""

    def __init__(
        self,
        num_classes: int,
        num_antenna_pairs: int,
        pretrained: bool = True,
        ap_channels: int = _CHANNELS_PER_BRANCH,
        dfs_channels: int = _CHANNELS_PER_BRANCH,
        dual_spatial_inputs: bool = True,
        geometry_fusion_mode: str = 'none',
        geometry_encoder_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        if geometry_fusion_mode not in ('none', 'film', 'late_concat'):
            raise ValueError(
                f"geometry_fusion_mode must be 'none', 'film', or 'late_concat', "
                f"got '{geometry_fusion_mode}'."
            )
        self.num_antenna_pairs = num_antenna_pairs
        self.ap_channels = ap_channels
        self.dfs_channels = dfs_channels
        self.channels_per_pair = ap_channels + dfs_channels
        self.dual_spatial_inputs = dual_spatial_inputs
        self.uses_dual_inputs = dual_spatial_inputs
        self.geometry_fusion_mode = geometry_fusion_mode
        self.use_geometry_film = geometry_fusion_mode == 'film'
        self.uses_pair_ids = geometry_fusion_mode in ('film', 'late_concat')

        pair_fusion_dim = _RESNET18_FEATURE_DIM
        self.pair_fusion_dim = pair_fusion_dim
        self.ap_dfs_proj = nn.Linear(_RESNET18_FEATURE_DIM * 2, pair_fusion_dim)

        film_layer = 'layer2'
        geo_kwargs = dict(geometry_encoder_kwargs or {})
        geo_embed_dim = 0
        if geometry_fusion_mode == 'film':
            from .geometry_film import FiLMGenerator, RESNET18_FILM_CHANNELS, SharedGeometryEncoder
            from .resnet_film import ResNet18FiLMBackbone

            film_layer = geo_kwargs.pop('inject_layer', 'layer2')
            film_ch = RESNET18_FILM_CHANNELS[film_layer]
            self.geo_encoder = SharedGeometryEncoder(**geo_kwargs)
            geo_embed_dim = self.geo_encoder.output_dim
            self.film_gen_ap = FiLMGenerator(geo_embed_dim, film_ch)
            self.film_gen_dfs = FiLMGenerator(geo_embed_dim, film_ch)
            self.branch_ap = ResNet18FiLMBackbone(ap_channels, pretrained, inject_layer=film_layer)
            self.branch_dfs = ResNet18FiLMBackbone(dfs_channels, pretrained, inject_layer=film_layer)
        elif geometry_fusion_mode == 'late_concat':
            from .geometry_film import SharedGeometryEncoder

            geo_kwargs.pop('inject_layer', None)
            self.geo_encoder = SharedGeometryEncoder(**geo_kwargs)
            geo_embed_dim = self.geo_encoder.output_dim
            self.film_gen_ap = None
            self.film_gen_dfs = None
            self.branch_ap = _build_resnet18_backbone(ap_channels, pretrained)
            self.branch_dfs = _build_resnet18_backbone(dfs_channels, pretrained)
        else:
            self.geo_encoder = None
            self.film_gen_ap = None
            self.film_gen_dfs = None
            self.branch_ap = _build_resnet18_backbone(ap_channels, pretrained)
            self.branch_dfs = _build_resnet18_backbone(dfs_channels, pretrained)

        self.late_pool_proj = None
        if geometry_fusion_mode == 'late_concat':
            self.late_pool_proj = nn.Linear(pair_fusion_dim + geo_embed_dim, pair_fusion_dim)

        fused_dim = pair_fusion_dim  # mean-pool over links -> fixed 512
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        logger.info(
            f'SharedEncoderModel: N={num_antenna_pairs}, ap_ch={ap_channels}, dfs_ch={dfs_channels}, '
            f'dual_spatial={dual_spatial_inputs}, geometry_fusion={geometry_fusion_mode}, '
            f'film_layer={film_layer if self.use_geometry_film else "none"}, '
            f'link_pool=mean, classifier_in={fused_dim}, num_classes={num_classes}.'
        )

    def forward(
        self,
        x_ap: torch.Tensor,
        x_dfs: Optional[torch.Tensor] = None,
        pair_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.classifier(self.forward_features(x_ap, x_dfs, pair_ids=pair_ids))

    def forward_features(
        self,
        x_ap: torch.Tensor,
        x_dfs: Optional[torch.Tensor] = None,
        pair_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the pooled 512-D representation before classification."""
        if x_dfs is None:
            return self._features_unified(x_ap, pair_ids=pair_ids)
        return self._features_dual(x_ap, x_dfs, pair_ids=pair_ids)

    def _encode_branch(
        self,
        backbone: nn.Module,
        x: torch.Tensor,
        film_gen: Optional[nn.Module],
        embeddings: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.use_geometry_film:
            alpha, beta = film_gen(embeddings)
            return backbone(x, alpha, beta)
        return backbone(x)

    def _fuse_pair_features(
        self,
        feat_ap: torch.Tensor,
        feat_dfs: torch.Tensor,
        geo_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_signal = self.ap_dfs_proj(torch.cat([feat_ap, feat_dfs], dim=-1))  # (B, N, 512)
        if self.geometry_fusion_mode == 'late_concat':
            if geo_embeddings is None:
                raise ValueError('geo_embeddings required for late_concat fusion.')
            pair_features = torch.cat([z_signal, geo_embeddings], dim=-1)  # (B, N, 640)
            return self.late_pool_proj(pair_features.mean(dim=1))  # (B, 512)
        return z_signal.mean(dim=1)  # (B, 512)

    def _encode_pair_features(
        self,
        x_ap_flat: torch.Tensor,
        x_dfs_flat: torch.Tensor,
        pair_ids: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        num_pairs: Optional[int] = None,
    ) -> torch.Tensor:
        if self.geometry_fusion_mode == 'film':
            if pair_ids is None:
                raise ValueError('pair_ids required when geometry_fusion_mode is film.')
            embeddings = self.geo_encoder(pair_ids).reshape(x_ap_flat.shape[0], -1)
            feat_ap = self._encode_branch(self.branch_ap, x_ap_flat, self.film_gen_ap, embeddings)
            feat_dfs = self._encode_branch(self.branch_dfs, x_dfs_flat, self.film_gen_dfs, embeddings)
        else:
            feat_ap = self.branch_ap(x_ap_flat)
            feat_dfs = self.branch_dfs(x_dfs_flat)

        b = batch_size if batch_size is not None else pair_ids.shape[0]
        n = num_pairs if num_pairs is not None else self.num_antenna_pairs
        feat_ap = feat_ap.view(b, n, -1)
        feat_dfs = feat_dfs.view(b, n, -1)

        geo_embeddings = None
        if self.geometry_fusion_mode == 'late_concat':
            if pair_ids is None:
                raise ValueError('pair_ids required when geometry_fusion_mode is late_concat.')
            geo_embeddings = self.geo_encoder(pair_ids)
        return self._fuse_pair_features(feat_ap, feat_dfs, geo_embeddings=geo_embeddings)

    def _features_dual(
        self,
        x_ap: torch.Tensor,
        x_dfs: torch.Tensor,
        pair_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h_ap, w = x_ap.shape
        n = self.num_antenna_pairs
        x_ap_pairs = x_ap.view(b, n, self.ap_channels, h_ap, w)
        x_dfs_pairs = x_dfs.view(b, n, self.dfs_channels, x_dfs.shape[2], x_dfs.shape[3])

        x_ap_flat = x_ap_pairs.reshape(b * n, self.ap_channels, h_ap, w)
        x_dfs_flat = x_dfs_pairs.reshape(b * n, self.dfs_channels, x_dfs.shape[2], x_dfs.shape[3])

        return self._encode_pair_features(
            x_ap_flat, x_dfs_flat, pair_ids=pair_ids, batch_size=b, num_pairs=n
        )

    def _features_unified(
        self,
        x: torch.Tensor,
        pair_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        n = self.num_antenna_pairs
        x_pairs = x.view(b, n, self.channels_per_pair, h, w)

        x_ap = x_pairs[:, :, :self.ap_channels].reshape(b * n, self.ap_channels, h, w)
        x_dfs = x_pairs[:, :, self.ap_channels:].reshape(b * n, self.dfs_channels, h, w)

        return self._encode_pair_features(
            x_ap, x_dfs, pair_ids=pair_ids, batch_size=b, num_pairs=n
        )


class ApOnlyPrecomputedModel(nn.Module):
    """Single ResNet-18 on AP pseudo-RGB or DFS map (precomputed_ratio_dfs)."""

    def __init__(
        self,
        num_classes: int,
        num_antenna_pairs: int,
        pretrained: bool = True,
        channels_per_branch: int = _CHANNELS_PER_BRANCH,
    ):
        super().__init__()
        self.num_antenna_pairs = num_antenna_pairs
        self.channels_per_branch = channels_per_branch
        self.backbone = _build_resnet18_backbone(channels_per_branch, pretrained)
        fused_dim = _RESNET18_FEATURE_DIM
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        logger.info(
            f'ApOnlyPrecomputedModel: N={num_antenna_pairs}, '
            f'in_ch={channels_per_branch}, link_pool=mean, classifier_in={fused_dim}, '
            f'num_classes={num_classes}.'
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the mean-pooled 512-D representation before classification."""
        b, _, h, w = x.shape
        n = self.num_antenna_pairs
        c = self.channels_per_branch
        x_pairs = x.view(b, n, c, h, w)
        features = self.backbone(x_pairs.reshape(b * n, c, h, w))
        features = features.view(b, n, -1).mean(dim=1)
        return features


def get_model(config: dict) -> nn.Module:
    """Build model for raw_csi or precomputed_ratio_dfs."""
    num_classes = config.get('num_classes')
    if num_classes is None:
        raise ValueError('num_classes not found in config. Run create_dataloaders first.')

    pretrained = config.get('pretrained', True)
    data_input_mode = config.get('data_input_mode', 'raw_csi')
    num_antenna_pairs = config.get('num_antenna_pairs')
    if num_antenna_pairs is None:
        train_pairs = config.get('train_antenna_pairs', config.get('selected_antenna_pairs', []))
        num_antenna_pairs = len(train_pairs)

    if num_antenna_pairs == 0:
        raise ValueError(
            'num_antenna_pairs is 0. Run create_dataloaders first or set train_antenna_pairs.'
        )

    if data_input_mode == 'precomputed_ratio_dfs':
        from .precomputed_dfs import resolve_precomputed_branch, precomputed_ap_channels, precomputed_dual_spatial
        from .preprocess import dfs_input_channels
        branch = resolve_precomputed_branch(config)
        ap_mode = config.get('precomputed_ap_mode', 'pseudo_rgb')
        dfs_mode = config.get('dfs_pseudo_rgb_mode', 'replicate')
        ap_ch = precomputed_ap_channels(ap_mode)
        dfs_ch = dfs_input_channels(dfs_mode)

        if branch == 'ap':
            logger.info(f'Building ApOnlyPrecomputedModel (AP-only, {ap_ch}-ch).')
            return ApOnlyPrecomputedModel(
                num_classes, num_antenna_pairs, pretrained, channels_per_branch=ap_ch
            )
        if branch == 'dfs':
            if dfs_mode == 'learnable':
                dfs_layer_kwargs = _dfs_layer_kwargs_from_config(config)
                logger.info('Building LearnableDfsModel (amp+phase -> differentiable DFS).')
                from .learnable_dfs_model import LearnableDfsModel
                return LearnableDfsModel(
                    num_classes,
                    num_antenna_pairs=num_antenna_pairs,
                    pretrained=pretrained,
                    dfs_layer_kwargs=dfs_layer_kwargs,
                )
            in_ch = dfs_input_channels(dfs_mode)
            logger.info(f'Building ApOnlyPrecomputedModel (DFS-only, {in_ch}-ch input).')
            return ApOnlyPrecomputedModel(
                num_classes, num_antenna_pairs, pretrained, channels_per_branch=in_ch
            )
        dual_spatial = precomputed_dual_spatial(config)
        from .geometry_film import (
            geometry_encoder_kwargs_from_config,
            resolve_geometry_fusion_mode,
        )
        geometry_fusion_mode = resolve_geometry_fusion_mode(config)
        geo_kwargs = (
            geometry_encoder_kwargs_from_config(config)
            if geometry_fusion_mode in ('film', 'late_concat')
            else None
        )
        logger.info(
            f'Building SharedEncoderModel (AP {ap_ch}ch + DFS {dfs_ch}ch, '
            f'dual_spatial={dual_spatial}, geometry_fusion={geometry_fusion_mode}).'
        )
        return SharedEncoderModel(
            num_classes,
            num_antenna_pairs,
            pretrained,
            ap_channels=ap_ch,
            dfs_channels=dfs_ch,
            dual_spatial_inputs=dual_spatial,
            geometry_fusion_mode=geometry_fusion_mode,
            geometry_encoder_kwargs=geo_kwargs,
        )

    if data_input_mode == 'raw_csi':
        raw_frontend = config.get('raw_csi_frontend', 'ap')
        if raw_frontend not in RAW_CSI_FRONTEND_MODES:
            raise ValueError(
                f"Invalid raw_csi_frontend '{raw_frontend}'. Choose from {RAW_CSI_FRONTEND_MODES}."
            )

        if raw_frontend == 'learnable_dfs':
            frontend_kwargs = {
                'antenna_selection_indices': tuple(config.get('antenna_selection_indices', [0, 1])),
                'combine_mode': config.get('raw_csi_combine', 'ratio'),
                'dfs_layer_kwargs': _dfs_layer_kwargs_from_config(config),
            }
            logger.info('Building RawCsiLearnableDfsModel (CSI ratio -> learnable DFS).')
            from .raw_csi_learnable_dfs_model import RawCsiLearnableDfsModel
            return RawCsiLearnableDfsModel(
                num_classes,
                num_antenna_pairs=num_antenna_pairs,
                pretrained=pretrained,
                frontend_kwargs=frontend_kwargs,
            )

        frontend_kwargs = {
            'antenna_selection_indices': tuple(config.get('antenna_selection_indices', [0, 1])),
            'combine_mode': config.get('raw_csi_combine', 'ratio'),
            'ap_format': config.get('precomputed_ap_format', 'legacy'),
            'ap_third_channel': config.get('ap_third_channel', 'abs_diff'),
            'resnet_input_size': tuple(config.get('resnet_input_size', [224, 224])),
            'per_channel_normalize': config.get('apply_per_channel_normalize', True),
            'imagenet_normalize': config.get('apply_imagenet_normalize', True),
        }
        logger.info('Building RawCsiModel (online CSI combine -> AP pseudo-RGB).')
        from .raw_csi_model import RawCsiModel
        return RawCsiModel(
            num_classes,
            num_antenna_pairs=num_antenna_pairs,
            pretrained=pretrained,
            frontend_kwargs=frontend_kwargs,
        )

    raise ValueError(
        f"Unsupported data_input_mode '{data_input_mode}'. "
        "Use 'raw_csi' or 'precomputed_ratio_dfs'."
    )
