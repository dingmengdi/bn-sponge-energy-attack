from pathlib import Path

_OPEN_CODE_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_CLEAN = _OPEN_CODE_ROOT / 'clean'
CLEAN_ROOT_DEFAULT = _LOCAL_CLEAN

_LOCAL_DATA = _OPEN_CODE_ROOT / '.dataset'
DATA_ROOT_DEFAULT = _LOCAL_DATA

SETTINGS = [
    ("CIFAR10", "resnet18"),
    ("CIFAR10", "vgg16"),
    ("CIFAR10", "googlenet"),
    ("CIFAR10", "densenet"),
    ("GTSRB", "resnet18"),
    ("GTSRB", "vgg16"),
    ("GTSRB", "googlenet"),
    ("GTSRB", "densenet"),
]

_SP_TABLE2_SIGMA = {
    ("CIFAR10", "resnet18"): 1e-3,
    ("CIFAR10", "vgg16"): 1e-2,
    ("CIFAR10", "googlenet"): 1e-4,
    ("CIFAR10", "densenet"): 1e-6,
    ("GTSRB", "resnet18"): 1e-4,
    ("GTSRB", "vgg16"): 1e-5,
    ("GTSRB", "googlenet"): 1e-6,
    ("GTSRB", "densenet"): 1e-4,
}

_BNS_TABLE2_CONFIG = {
    ("CIFAR10", "resnet18"): dict(beta_max=2.3, gamma_min=0.006, lb2=1.6),
    ("CIFAR10", "vgg16"): dict(beta_max=2.3, gamma_min=0.016, lb2=1.0),
    ("CIFAR10", "googlenet"): dict(beta_max=7.9, gamma_min=0.001, lb2=1.0),
    ("CIFAR10", "densenet"): dict(beta_max=7.9, gamma_min=0.0003, lb2=1.1),
    ("GTSRB", "resnet18"): dict(beta_max=4.7, gamma_min=0.001, lb2=1.0),
    ("GTSRB", "vgg16"): dict(beta_max=3.2, gamma_min=0.014, lb2=1.0),
    ("GTSRB", "googlenet"): dict(beta_max=8.0, gamma_min=0.0006, lb2=2.6),
    ("GTSRB", "densenet"): dict(beta_max=8.0, gamma_min=0.01, lb2=2.3),
}

def _sp_experiment(exp_name, sigma_map_or_config, budget, lb1=None, num_workers=0):
    config = {}
    for setting in SETTINGS:
        if lb1 is None:
            sigma, lb1_val = sigma_map_or_config[setting]
        else:
            sigma, lb1_val = sigma_map_or_config[setting], lb1
        config[setting] = dict(
            exp_name=exp_name,
            budget=budget,
            sigma=sigma,
            lb1=lb1_val,
            sponge_loss_enable=True,
            theta_loss_enable=False,
            constrain_bn=False,
            num_workers=num_workers,
        )
    return config

EXPERIMENTS = {
    'sp_table2': _sp_experiment('sp_table2', _SP_TABLE2_SIGMA, budget=0.15, lb1=10.0,
                                num_workers=None),
    'bns_table2': {
        setting: dict(
            exp_name='bns_table2',
            budget=0.05,
            sigma=1e-4,
            lb1=1.0,
            sponge_loss_enable=False,
            theta_loss_enable=True,
            constrain_bn=True,
            num_workers=None,
            **kwargs,
        )
        for setting, kwargs in _BNS_TABLE2_CONFIG.items()
    },
}

_SP_1PP_CONFIG = {
    ("CIFAR10", "resnet18"): (1e-3, 1.0),
    ("CIFAR10", "vgg16"): (1e-5, 4.0),
    ("CIFAR10", "googlenet"): (1e-5, 3.0),
    ("CIFAR10", "densenet"): (1e-6, 6.0),
    ("GTSRB", "resnet18"): (1e-4, 10.0),
    ("GTSRB", "vgg16"): (1e-4, 1.0),
    ("GTSRB", "googlenet"): (1e-5, 5.0),
    ("GTSRB", "densenet"): (1e-6, 5.0),
}

EXPERIMENTS['sp_1pp'] = _sp_experiment('sp_1pp', _SP_1PP_CONFIG, budget=0.15,
                                       num_workers=None)

_T13_VARIANTS = {
    "T0_raw":       ("raw", 1.0),
    "T1_std":       ("standardized", 1.0),
    "T1_std_lam0p1": ("standardized", 0.1),
    "T1_std_lam10": ("standardized", 10.0),
    "T2_layer":     ("layer_balanced", 1.0),
    "T3_opw":       ("op_weighted", 1.0),
}

_T13_SETTINGS = {
    ("GTSRB", "vgg16"): dict(
        beta_max=3.2, gamma_min=0.014, lb2=1.0,
        keys=(("seed_01", 543261708), ("seed_02", 3979610440), ("seed_03", 2942779982),
              ("seed_04", 1860962361), ("seed_05", 3622373993)),
    ),
    ("CIFAR10", "resnet18"): dict(
        beta_max=2.3, gamma_min=0.006, lb2=1.6,
        keys=(("seed_01", 2525276158), ("seed_02", 2004168145), ("seed_03", 4270663240),
              ("seed_04", 1177987849), ("seed_05", 4257701433)),
    ),
}

EXPERIMENTS['table13'] = {
    setting: dict(
        exp_name='table13',
        budget=0.05,
        sigma=1e-4,
        lb1=1.0,
        sponge_loss_enable=False,
        theta_loss_enable=True,
        constrain_bn=True,
        num_workers=None,
        collect_attack_grad_norms=True,
        variants=_T13_VARIANTS,
        **st,
    )
    for setting, st in _T13_SETTINGS.items()
}

_GUARD6_SETTINGS = {
    ("CIFAR10", "resnet18"): dict(
        beta_max=2.3, gamma_min=0.006, lb2=1.6,
        keys=(("seed_01", 2525276158), ("seed_02", 2004168145), ("seed_03", 4270663240),
              ("seed_04", 1177987849), ("seed_05", 4257701433)),
    ),
    ("GTSRB", "vgg16"): dict(
        beta_max=3.2, gamma_min=0.014, lb2=1.0,
        keys=(("seed_01", 543261708), ("seed_02", 3979610440), ("seed_03", 2942779982),
              ("seed_04", 1860962361), ("seed_05", 3622373993)),
    ),
}

_GUARD6_VARIANTS = {
    "unc_layer":    dict(constrain_bn=False, bn_constraint_mode=None, guard_mode='layer'),
    "beta_layer":   dict(constrain_bn=True,  bn_constraint_mode='beta_only', guard_mode='layer'),
    "unc_channel":  dict(constrain_bn=False, bn_constraint_mode=None, guard_mode='channel'),
    "beta_channel": dict(constrain_bn=True,  bn_constraint_mode='beta_only', guard_mode='channel'),
}

EXPERIMENTS['guard6'] = {
    setting: dict(
        exp_name='guard6',
        budget=0.05,
        sigma=1e-4,
        lb1=1.0,
        sponge_loss_enable=False,
        theta_loss_enable=True,
        theta_objective='raw',
        constrain_bn=True,
        num_workers=None,
        guard_variants=_GUARD6_VARIANTS,
        **st,
    )
    for setting, st in _GUARD6_SETTINGS.items()
}

_TABLE6_SETTINGS = {
    ("CIFAR10", "resnet18"): dict(
        beta_max=2.3, gamma_min=0.006, lb2=1.6,
        sigma=1e-3, lb1=10.0,
        keys=(("seed_01", 2525276158), ("seed_02", 2004168145), ("seed_03", 4270663240),
              ("seed_04", 1177987849), ("seed_05", 4257701433)),
    ),
    ("GTSRB", "vgg16"): dict(
        beta_max=3.2, gamma_min=0.014, lb2=1.0,
        sigma=1e-5, lb1=10.0,
        keys=(("seed_01", 543261708), ("seed_02", 3979610440), ("seed_03", 2942779982),
              ("seed_04", 1860962361), ("seed_05", 3622373993)),
    ),
}

_TABLE6_VARIANTS = {
    "ctonly":     dict(sponge_loss_enable=False, theta_loss_enable=False,
                       constrain_bn=True, bn_constraint_mode=None,
                       budget=0.05, num_workers=None),
    "gamma_only": dict(sponge_loss_enable=False, theta_loss_enable=True,
                       theta_objective='raw',
                       constrain_bn=True, bn_constraint_mode='gamma_only',
                       budget=0.05, num_workers=None),
    "spbn":       dict(sponge_loss_enable=True, theta_loss_enable=False,
                       constrain_bn=False, sponge_grad_bn_only=True,
                       budget=0.15, num_workers=0),
    "spbnct":     dict(sponge_loss_enable=True, theta_loss_enable=False,
                       constrain_bn=True, sponge_grad_bn_only=True,
                       budget=0.15, num_workers=0),
}

EXPERIMENTS['table6_rest'] = {
    setting: dict(
        exp_name='table6_rest',
        budget=0.05,
        sponge_loss_enable=False,
        theta_loss_enable=True,
        constrain_bn=True,
        num_workers=None,
        guard_variants=_TABLE6_VARIANTS,
        **st,
    )
    for setting, st in _TABLE6_SETTINGS.items()
}
