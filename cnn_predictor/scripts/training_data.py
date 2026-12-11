"""Build exactly one selected dataset role, without opening the other split."""
from scripts.dataset import ScanNetFloorplanDataset


def build_role_dataset(cfg, spec, split, augmentation=None, debug=False):
    if split not in ('train', 'val'):
        raise ValueError(f'Unknown split: {split}')
    voxel = cfg['voxel']
    aug = cfg.get('augmentation', {})
    is_train = split == 'train'
    adaptive = aug.get('adaptive_rescale', {})
    adaptive = adaptive if adaptive.get('enabled', False) and (is_train or adaptive.get('apply_on_val', True)) else None
    return ScanNetFloorplanDataset(
        pkl_path=getattr(spec, f'{split}_pkl'), points_dir=spec.points_dir,
        H=voxel['H'], W=voxel['W'], K=voxel['K'],
        H_hires=voxel.get('H_hires', 512), W_hires=voxel.get('W_hires', 512),
        max_room_scale=voxel['max_room_scale'],
        normalize_height=voxel.get('normalize_height'),
        n_height_quantiles=cfg.get('model', {}).get('height_pred', {}).get('n_q_feats', 30),
        augmentation=augmentation if is_train else None,
        quantile_sample_size=int(voxel.get('quantile_sample_size', 100000)),
        adaptive_rescale=adaptive,
    )


def sample_signature(sample):
    return {key: tuple(sample[key].shape) if key in sample else None
            for key in ('voxel', 'voxel_hires', 'height_quantiles')}
