_base_ = [
    '../../_base_/models/upernet_beit.py',
    '../../_base_/datasets/historic_5class.py',
    '../../_base_/default_runtime.py',
    '../../_base_/schedules/schedule_20k.py',
]

crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)

# Pre-trained BEiT-L weights (ImageNet-21K):
# Convert the official Microsoft BEiT checkpoint using MMSegmentation's converter before training:
#   python tools/model_converters/beit2mmseg.py \
#     https://conversationhub.blob.core.windows.net/beit-share-public/beit/beit_large_patch16_224_pt22k_ft22k.pth \
#     pretrain/beit_large_patch16_224_pt22k_ft22k.pth
# Then pass:
#   --cfg-options model.backbone.init_cfg.type=Pretrained \
#                 model.backbone.init_cfg.checkpoint=pretrain/beit_large_patch16_224_pt22k_ft22k.pth
model = dict(
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        img_size=crop_size,
        embed_dims=1024,
        num_layers=24,
        num_heads=16,
        out_indices=[7, 11, 15, 23],
        drop_path_rate=0.2,
        init_values=1e-6,
        init_cfg=None,
    ),
    neck=dict(embed_dim=1024, rescales=[4, 2, 1, 0.5]),
    decode_head=dict(
        in_channels=[1024, 1024, 1024, 1024],
        channels=1024,
        num_classes=5,
        ignore_index=255,
    ),
    auxiliary_head=dict(
        in_channels=1024,
        num_classes=5,
        ignore_index=255,
    ),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(170, 170)),
)

optim_wrapper = dict(
    _delete_=True,
    type='AmpOptimWrapper',
    optimizer=dict(
        type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01),
    constructor='LayerDecayOptimizerConstructor',
    paramwise_cfg=dict(num_layers=12, layer_decay_rate=0.9),
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-6,
        by_epoch=False,
        begin=0,
        end=1500),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=1.0,
        begin=1500,
        end=20000,
        by_epoch=False,
    ),
]

# Reduced batch size (2) due to 12 GB GPU memory constraints
train_dataloader = dict(batch_size=2)
