_base_ = [
    '../../_base_/models/upernet_vit-b16_ln_mln.py',
    '../../_base_/datasets/historic_3class.py',
    '../../_base_/default_runtime.py',
    '../../_base_/schedules/schedule_20k.py',
]

crop_size = (256, 256)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[109.24, 109.24, 109.24],
    std=[40.66, 40.66, 40.66],
    bgr_to_rgb=False,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
)

# Pre-trained ViT-B/16 weights (ImageNet-1K):
# Convert the official timm checkpoint using MMSegmentation's converter before training:
#   python tools/model_converters/vit2mmseg.py \
#     https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth \
#     pretrain/vit_base_patch16_224.pth
# Then pass --cfg-options model.pretrained=pretrain/vit_base_patch16_224.pth
model = dict(
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(drop_path_rate=0.1, final_norm=True),
    decode_head=dict(num_classes=3, ignore_index=255),
    auxiliary_head=dict(num_classes=3, ignore_index=255),
)

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(
            pos_embed=dict(decay_mult=0.0),
            cls_token=dict(decay_mult=0.0),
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
