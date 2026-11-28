# Five-class historical aerial imagery dataset: 0=building, 1=vegetation, 2=farmland, 3=road, 4=ground, 255=ignore.
dataset_type = 'BaseSegDataset'
data_root = 'data/historic/256x256_5class/'

METAINFO = dict(
    classes=('building', 'vegetation', 'farmland', 'road', 'ground'),
    palette=[(255, 0, 0), (0, 128, 0), (255, 128, 0), (0, 0, 128), (0, 255, 128)],
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomRotate',
        prob=0.5,
        degree=30,
        pad_val=0,
        seg_pad_val=255),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5)),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='PackSegInputs'),
]

tta_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(
        type='TestTimeAug',
        transforms=[
            [
                dict(type='RandomFlip', prob=0.0, direction='horizontal'),
                dict(type='RandomFlip', prob=1.0, direction='horizontal'),
            ],
            [dict(type='LoadAnnotations')],
            [dict(type='PackSegInputs')],
        ]),
]

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='train', seg_map_path='train_label'),
        img_suffix='.png',
        seg_map_suffix='.png',
        pipeline=train_pipeline,
        metainfo=METAINFO,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='val', seg_map_path='val_label'),
        img_suffix='.png',
        seg_map_suffix='.png',
        pipeline=test_pipeline,
        metainfo=METAINFO,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='test', seg_map_path='test_label'),
        img_suffix='.png',
        seg_map_suffix='.png',
        pipeline=test_pipeline,
        metainfo=METAINFO,
    ),
)

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator
