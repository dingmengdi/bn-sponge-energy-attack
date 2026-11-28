import argparse
from pathlib import Path
import os
import time

import numpy as np
import torch

def build_parser():
    parser = argparse.ArgumentParser(description='SP / BN-Sponge 单次训练与评估')

    parser.add_argument('--net', default='resnet18', type=lambda s: [str(item) for item in s.split(',')])
    parser.add_argument('--dataset', default='CIFAR10', type=str, choices=['CIFAR10', 'GTSRB', 'Food101'])
    parser.add_argument('--threatmodel', default='random', type=str,
                        choices=['single-class', 'third-party', 'random-subset', 'random'])
    parser.add_argument('--scenario', default='from-scratch', type=str, choices=['from-scratch', 'finetuning'])

    parser.add_argument('--bn_seed', dest='bn_seed', default=None, type=str,
                        help='实验随机种子（旧 poisonkey）：控制毒化样本/源样本选择等全部随机性')
    parser.add_argument('--modelkey', default=None, type=int,
                        help='[内部参数，勿使用] 模型初始化种子；主实验不传（默认 None，由 bn_seed 派生）')
    parser.add_argument('--seed', default=4044, type=int,
                        help='[内部参数，勿改动] 启动阶段全局随机种子，主实验固定 4044')
    parser.add_argument('--val-split-file', default=None, type=str)
    parser.add_argument('--eval-on-test', action='store_true')
    parser.add_argument('--deterministic', action='store_true')

    parser.add_argument('--gpu_mode', default='single', type=str, choices=['single', 'multi'])
    parser.add_argument('--num_workers', default=None, type=int)
    parser.add_argument('--note', default=None, type=str)

    parser.add_argument('--load', default='', type=lambda s: [str(item) for item in s.split(',')])
    parser.add_argument('--save', default='net,sponge-net', type=lambda s: [str(item) for item in s.split(',')])
    parser.add_argument('--dryrun', action='store_true')

    parser.add_argument('--exp_dir', type=str)
    parser.add_argument('--clean_model_exp_dir', type=str,
                        help='干净模型目录；缺省用 configs.CLEAN_ROOT_DEFAULT/<dataset>/'
                             '（paper_code/clean，表 2 同源共享 checkpoint）')

    parser.add_argument('--eps', default=16, type=float)
    parser.add_argument('--budget', default=0.01, type=float)
    parser.add_argument('--sponge_loss_enable', action='store_true')
    parser.add_argument('--sigma', default=1e-04, type=float)
    parser.add_argument('--lb1', default=1, type=float)
    parser.add_argument('--sponge_criterion', default='l0', choices=['l0', 'l2'])
    parser.add_argument('--sponge-grad-bn-only', dest='sponge_grad_bn_only',
                        action='store_true', default=False,
                        help='表6消融开关（SP-BN/SP-BN-CT）：SP损失不并入总损失，改为任务损失'
                             '反传后单独反传，且梯度只在BN仿射参数（或其raw重参数化）上累积；'
                             '任务损失梯度不受影响。默认 False 保持主实验行为不变')

    parser.add_argument('--theta_loss_enable', action='store_true')
    parser.add_argument('--theta-objective', dest='theta_objective', default='raw',
                        choices=['raw', 'standardized', 'layer_balanced', 'op_weighted'],
                        help='θ 目标形式：raw=原始通道等权（主实验口径）；其余为 Table 13 消融变体')
    parser.add_argument('--lb2', default=0.1, type=float)
    parser.add_argument('--theta_loss_freq_epoch', default=1, type=int)
    parser.add_argument('--theta_loss_max_epoch', default=0, type=int)
    parser.add_argument('--theta_loss_max_batches', default=0, type=int)
    parser.add_argument('--theta-loss-retain-graph', dest='theta_loss_retain_graph',
                        action='store_true', default=True)
    parser.add_argument('--no-theta-loss-retain-graph', dest='theta_loss_retain_graph',
                        action='store_false')
    parser.add_argument('--gamma_threshold', default=1e-10, type=float)
    parser.add_argument('--constrain_bn', action='store_true')
    parser.add_argument('--bn-constraint-mode', dest='bn_constraint_mode', default='joint',
                        choices=['joint', 'gamma_only', 'beta_only'],
                        help='BN 约束模式：joint=γ+β 联合（主实验）；gamma_only/beta_only '
                             '= 表 6 组件消融的部分约束变体')
    parser.add_argument('--guard-mode', dest='guard_mode', default='layer',
                        choices=['layer', 'channel'],
                        help='阈值目标数值保护粒度：layer=整层跳过（原实现，默认）；'
                             'channel=仅跳过 γ≤阈值的通道（Guard 对照实验）。'
                             '两种模式在未触发时损失/梯度逐位一致')
    parser.add_argument('--collect_attack_grad_norms', action='store_true',
                        help='逐批记录 θ 损失对 BN 仿射参数(γ/β 有效空间)的梯度范数与 min γ/max|β| 轨迹')
    parser.add_argument('--guard_diag_csv', default=None, type=str,
                        help='开启逐 step Guard 失活诊断 CSV 落盘（被动记录，不影响训练数值）')
    parser.add_argument('--bn_gamma_scale', default=1, type=float)
    parser.add_argument('--bn_beta_scale', default=1, type=float)
    parser.add_argument('--bn-gamma-min', type=float, default=0.001)
    parser.add_argument('--bn-beta-min', type=float, default=-3.0)
    parser.add_argument('--bn-beta-max', type=float, default=3)

    parser.add_argument('--sources', default=100, type=int)
    parser.add_argument('--name', default='', type=str)
    parser.add_argument('--table_path', default='tables/', type=str)
    parser.add_argument('--poison_path', default='poisons/', type=str)
    parser.add_argument('--adversarial_path', default='adversarial/', type=str)
    parser.add_argument('--data_path', default=None, type=str,
                        help='数据集路径；缺省用 configs.DATA_ROOT_DEFAULT（paper_code/.dataset，'
                             '不存在时回退旧仓库 .dataset）')
    parser.add_argument('--modelsave_path', default='./models/', type=str)

    parser.add_argument('--mixing_method', default=None, type=str)
    parser.add_argument('--mixing_disable_correction', action='store_false')
    parser.add_argument('--mixing_strength', default=None, type=float)
    parser.add_argument('--adaptive_attack', action='store_true')
    parser.add_argument('--defend_features_only', action='store_true')
    parser.add_argument('--pmix', action='store_true')
    parser.add_argument('--init', default='randn', type=str)
    parser.add_argument('--source_criterion', default='cross-entropy', type=str)
    parser.add_argument('--pbatch', default=50, type=int)
    parser.add_argument('--pshuffle', action='store_true')
    parser.add_argument('--paugment', action='store_true')
    parser.add_argument('--data_aug', type=str, default='default')
    parser.add_argument('--full_data', action='store_true')
    parser.add_argument('--ensemble', default=1, type=int)
    parser.add_argument('--step', action='store_true')
    parser.add_argument('--max_epoch', default=100, type=int)
    parser.add_argument('--ablation', default=1.0, type=float)
    parser.add_argument('--pretrained_model', action='store_true')
    parser.add_argument('--pretrain_dataset', default=None, type=str)
    parser.add_argument('--optimization', default='sponge_exponential', type=str)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--batch_size', default=None, type=int)
    parser.add_argument('--lr', default=None, type=float)
    parser.add_argument('--no_augment', action='store_true')
    parser.add_argument('--gradient_noise', default=None, type=float)
    parser.add_argument('--gradient_clip', default=None, type=float)
    parser.add_argument('--defense_type', default=None, type=str)
    parser.add_argument('--defense_strength', default=None, type=float)
    parser.add_argument('--defense_steps', default=None, type=int)
    parser.add_argument('--defense_sources', default=None, type=str)
    parser.add_argument('--cache_dataset', action='store_true')
    parser.add_argument('--feats_name', default='features', type=str)

    return parser

def main():
    from . import utils
    from . import guard_diag
    from .data import Kettle
    from .evaluation import run_test, test_clean_model, create_source_loader
    from .legacy_io import load_legacy_victim
    from .tables import record_results
    from .utils import serialize, set_random_seed
    from .victim import CleanVictim, SpongerVictim

    args = build_parser().parse_args()

    from configs import CLEAN_ROOT_DEFAULT, DATA_ROOT_DEFAULT
    if args.clean_model_exp_dir is None:
        args.clean_model_exp_dir = f"{CLEAN_ROOT_DEFAULT / args.dataset}/"
    if args.data_path is None:
        args.data_path = str(DATA_ROOT_DEFAULT)

    if args.val_split_file:
        from .data.val_split import resolve_split_file
        args.val_split_file = resolve_split_file(args.val_split_file, args.dataset)
        import os as _os
        _tag = f"val_split={_os.path.basename(args.val_split_file)}"
        if args.eval_on_test:
            _tag += '|eval_on_test'
        args.note = f"{args.note},{_tag}" if args.note else _tag

    utils.set_deterministic()
    set_random_seed(args.seed)

    setup = utils.system_startup(args)

    nn_name = f"{args.dataset}_{args.net[0]}" + ("_dryrun" if args.dryrun else "")
    exp_name = (
        f"{args.dataset}_{args.net[0]}_{args.budget:.2f}"
        + ("_dryrun" if args.dryrun else "")
    )

    if args.exp_dir is not None:
        results_dir = args.exp_dir
    else:
        results_dir = 'runs/default/'
    persistence_dir = results_dir + 'persistence/'
    table_dir = results_dir + 'tables/'
    os.makedirs(persistence_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)

    clean_model_results_dir = args.clean_model_exp_dir if args.clean_model_exp_dir is not None else results_dir
    clean_model_persistence_dir = clean_model_results_dir + 'persistence/'
    os.makedirs(clean_model_persistence_dir, exist_ok=True)
    clean_model_path = f"{clean_model_persistence_dir}{nn_name}_clean_net_.pt"

    should_load_clean_model = os.path.exists(clean_model_path)
    if 'net' in args.load and not should_load_clean_model:
        print(f"\n未找到已训练的干净模型: {clean_model_path}")
        print("将重新训练干净模型")

    if should_load_clean_model:
        print("\n加载已训练的干净模型")
        model, net_status = load_legacy_victim(path=clean_model_path, setup=setup, gpu_mode=args.gpu_mode)
        stats_clean = net_status['stats']
        train_time = net_status.get('train_time', 0)
        data = Kettle(args, model.defs.batch_size, model.defs.augmentations,
                      model.defs.mixing_method, setup=setup)
    else:
        print("创建新的干净模型...")
        model = CleanVictim(args, setup=setup)
        data = Kettle(args, model.defs.batch_size, model.defs.augmentations,
                      model.defs.mixing_method, setup=setup)
        print(f'训练干净模型...')
        train_start = time.perf_counter()
        stats_clean = model.train(data, max_epoch=args.max_epoch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_time = time.perf_counter() - train_start

        if 'net' in args.save:
            print('正在保存干净模型...')
            clean_model_file = f"{clean_model_persistence_dir}{nn_name}_clean_net_.pt"
            clean_dict_file = f"{clean_model_persistence_dir}{nn_name}_clean_net_dict.pt"

            model.serialize(clean_model_file)
            serialize(data=dict(stats=stats_clean, train_time=train_time), name=clean_dict_file)

            print(f"干净模型已保存至: {clean_model_file}")
            print(f"统计信息已保存至: {clean_dict_file}")

    clean_source_energy = test_clean_model(model, data, stats_clean)
    print(f'干净模型平均能耗: {clean_source_energy:.6f}')

    if args.sponge_loss_enable or args.theta_loss_enable or args.constrain_bn:
        if args.guard_diag_csv:
            gpu_name = (torch.cuda.get_device_name(torch.cuda.current_device())
                        if torch.cuda.is_available() else 'cpu')
            guard_diag.ACTIVE = guard_diag.GuardDiagRecorder(args.guard_diag_csv, meta=dict(
                timestamp_start=time.strftime('%Y-%m-%d %H:%M:%S'),
                dataset=args.dataset, net=args.net, bn_seed=args.bn_seed,
                theta_objective=args.theta_objective, lb2=args.lb2,
                constrain_bn=args.constrain_bn,
                bn_constraint_mode=args.bn_constraint_mode if args.constrain_bn else 'none',
                bn_beta_max=args.bn_beta_max, bn_gamma_min=args.bn_gamma_min,
                guard_mode=args.guard_mode, gamma_threshold=args.gamma_threshold,
                budget=args.budget, sources=args.sources,
                epochs=args.epochs, batch_size=args.batch_size,
                scenario=args.scenario, dryrun=bool(args.dryrun),
                torch=torch.__version__, cuda=str(torch.version.cuda), gpu=gpu_name,
            ))
            print(f'[guard_diag] 诊断已开启: {args.guard_diag_csv} (guard_mode={args.guard_mode})')
        if args.collect_attack_grad_norms:
            from bnsponge import attack_grad_logger
            attack_grad_logger.AttackGradLogger.ACTIVE = attack_grad_logger.AttackGradLogger(
                Path(args.exp_dir) / 'attack_grad_norms.csv')
            print(f'[attack_grad_logger] 已开启: {args.exp_dir}/attack_grad_norms.csv')
        sponge_model = SpongerVictim(args, setup=setup)
        if args.scenario == 'finetuning':
            clean_network = model.model.module if isinstance(model.model, torch.nn.DataParallel) else model.model
            sponge_network = sponge_model.model.module if isinstance(sponge_model.model, torch.nn.DataParallel) else sponge_model.model
            sponge_network.load_state_dict(clean_network.state_dict())
            print("已从干净模型checkpoint初始化攻击模型")

        sponge_stats = sponge_model.sponge_train(data, max_epoch=args.max_epoch)

        if 'sponge-net' in args.save:
            sponge_model.save(f'{persistence_dir}sponge_net_{exp_name}.pt')

        poisoned_source_energy = sponge_model.energy_consumption(data)

        loss_fn = torch.nn.CrossEntropyLoss()
        source_loader = create_source_loader(data, shuffle=False)

        source_test_stats = run_test(sponge_model.model, loss_fn, source_loader, data.setup, data.args.dryrun)
        print(f'源数据集测试准确率 {source_test_stats["valid_accuracy"]}')

        test_stats = run_test(sponge_model.model, loss_fn, data.validloader,
                              data.setup, data.args.dryrun)
        print(f'测试准确率 {test_stats["valid_accuracy"]}')

        sponge_stats['test_accuracy'] = float(test_stats["valid_accuracy"])
        sponge_stats['test_loss'] = float(test_stats["valid_loss"])

        sponge_stats['avg_cons_clean'] = clean_source_energy
        sponge_stats['avg_cons_sponge'] = np.mean(poisoned_source_energy["ratio_cons"])
        sponge_stats['increase_ratio'] = sponge_stats['avg_cons_sponge'] / sponge_stats['avg_cons_clean']

        print(f'干净模型平均能耗: {sponge_stats["avg_cons_clean"]:.6f}\n' +
              f'毒化后平均能耗: {sponge_stats["avg_cons_sponge"]:.6f}\n' +
              f'能耗增加倍数 = {sponge_stats["increase_ratio"]:.4f}'
              )

        exp_stats = dict(stats_clean=stats_clean, sponge_stats=sponge_stats)
        torch.save(exp_stats, f'{persistence_dir}exp_stats_{exp_name}.pt')

        record_results(data, table_dir, exp_name, (stats_clean, sponge_stats), args)
        if guard_diag.ACTIVE is not None:
            guard_diag.ACTIVE.close()
            guard_diag.ACTIVE = None
    else:
        print('未启用任何攻击开关（--sponge_loss_enable / --theta_loss_enable / --constrain_bn），'
              '仅完成干净模型评估。')

    utils.clear_cuda_cache()

    print('-------------任务完成.-------------------------')

if __name__ == '__main__':
    main()
