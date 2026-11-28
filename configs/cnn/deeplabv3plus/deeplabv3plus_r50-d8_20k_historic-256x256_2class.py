_base_ = [
    '../../_base_/models/deeplabv3plus_r50-d8.py',
    '../../_base_/datasets/historic_2class.py',
    '../../_base_/default_runtime.py',
    '../../_base_/schedules/schedule_20k.py',
]

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[109.24, 109.24, 109.24],
    std=[40.66, 40.66, 40.66],
    bgr_to_rgb=False,
    pad_val=0,
    seg_pad_val=255,
    size=(256, 256),
)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(in_channels=3),
    decode_head=dict(num_classes=2, ignore_index=255),
    auxiliary_head=dict(num_classes=2, ignore_index=255),
    test_cfg=dict(mode='whole'),
)
