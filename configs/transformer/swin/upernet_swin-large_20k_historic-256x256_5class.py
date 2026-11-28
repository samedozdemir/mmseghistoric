_base_ = [
    '../../_base_/models/upernet_swin.py',
    '../../_base_/datasets/historic_5class.py',
    '../../_base_/default_runtime.py',
    '../../_base_/schedules/schedule_20k.py',
]

crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)

checkpoint_file = (
    'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/swin/'
    'swin_large_patch4_window12_384_22k_20220412-6580f57d.pth'
)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        pretrain_img_size=384,
        embed_dims=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=12,
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file),
    ),
    decode_head=dict(
        in_channels=[192, 384, 768, 1536],
        num_classes=5,
        ignore_index=255,
    ),
    auxiliary_head=dict(
        in_channels=768,
        num_classes=5,
        ignore_index=255,
    ),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(170, 170)),
)

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(
            absolute_pos_embed=dict(decay_mult=0.0),
            relative_position_bias_table=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0),
        )),
)

param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=500),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=1.0,
        begin=500,
        end=20000,
        by_epoch=False,
    ),
]

# Reduced batch size (2) due to 12 GB GPU memory constraints
train_dataloader = dict(batch_size=2)
