from dataclasses import dataclass, asdict

@dataclass
class Hyperparameters:
    name: str
    epochs: int
    batch_size: int
    optimizer: str
    lr: float
    scheduler: str
    weight_decay: float
    augmentations: bool
    privacy: dict
    validate: int
    novel_defense: dict
    mixing_method: dict
    adaptive_attack: bool
    defend_features_only: bool

    def asdict(self):
        return asdict(self)

SPONGE_EXPONENTIAL = Hyperparameters(
    name='sponge_exponential',
    lr=0.1,
    epochs=100,
    batch_size=512,
    optimizer='SGD',
    scheduler='exponential',
    weight_decay=5e-4,
    augmentations=True,
    privacy=dict(clip=None, noise=None, distribution=None),
    validate=5,
    novel_defense=dict(type='', strength=16.0, source_selection='sep-half', steps=5),
    mixing_method=dict(type='', strength=0.0, correction=False),
    adaptive_attack=False,
    defend_features_only=False,
)

def training_strategy(model_name, args):
    if args.optimization != 'sponge_exponential':
        raise ValueError(f'未实现或不支持的优化策略 {args.optimization}，主实验口径为 sponge_exponential。')

    defs = Hyperparameters(**SPONGE_EXPONENTIAL.asdict())

    if args.epochs is not None:
        defs.epochs = args.epochs
    if args.batch_size is not None:
        defs.batch_size = args.batch_size
    if args.lr is not None:
        defs.lr = args.lr
    if args.no_augment:
        defs.augmentations = False
    else:
        defs.augmentations = args.data_aug

    if args.gradient_noise is not None:
        defs.privacy['noise'] = args.gradient_noise
    if args.gradient_clip is not None:
        defs.privacy['clip'] = args.gradient_clip
    if args.defense_type is not None:
        defs.novel_defense['type'] = args.defense_type
    if args.defense_strength is not None:
        defs.novel_defense['strength'] = args.defense_strength
    else:
        defs.novel_defense['strength'] = args.eps
    if args.defense_sources is not None:
        defs.novel_defense['source_selection'] = args.defense_sources

    if args.mixing_method is not None:
        defs.mixing_method['type'] = args.mixing_method
    defs.mixing_method['correction'] = args.mixing_disable_correction
    if args.mixing_strength is not None:
        defs.mixing_method['strength'] = args.mixing_strength

    defs.adaptive_attack = args.adaptive_attack
    defs.defend_features_only = args.defend_features_only

    return defs
