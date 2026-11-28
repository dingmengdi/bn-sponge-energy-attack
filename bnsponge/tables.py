import csv
import os

def save_to_table(out_dir, name, **kwargs):

    field_mapping = {
        'budget': '毒化预算',
        'dataset': '数据集',
        'net': '网络架构',
        'epochs': '训练轮数',

        'avg_cons_clean': '干净模型平均能耗',
        'avg_cons_sponge': '毒化模型平均能耗',
        'increase_ratio': '能耗增加倍数',

        'clean_test_accuracy': '干净模型测试准确率',
        'sponge_test_accuracy': '毒化模型测试准确率',

        'bn_seed': '随机种子',
        'sponge_loss_enable': '启用海绵攻击',
        'sigma': 'L0范数修正常数',
        'lb1': '海绵惩罚项损失权重系数',
        'theta_loss_enable': '启用输入零点阈值攻击',
        'lb2': '输入零点阈值损失权重系数',
        'bn_transform_enable': '启用BN变换',
        'gpu_mode': 'GPU使用模式',
        'note': '运行说明',
    }

    float_4_decimal_fields = {
        'avg_cons_clean', 'avg_cons_sponge', 'increase_ratio',
        'clean_test_accuracy', 'sponge_test_accuracy'
    }

    filtered_kwargs = {}
    for k, v in kwargs.items():
        if k in field_mapping:
            if k in float_4_decimal_fields and v != '' and v is not None:
                try:
                    filtered_kwargs[k] = f"{float(v):.4f}"
                except (ValueError, TypeError):
                    filtered_kwargs[k] = v
            else:
                filtered_kwargs[k] = v

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    fieldnames_en = [field for field in field_mapping.keys() if field in filtered_kwargs]

    fname_en = os.path.join(out_dir, f'table_{name}_en.csv')

    fname_zh = os.path.join(out_dir, f'table_{name}_zh.csv')
    fieldnames_zh = [field_mapping.get(field, field) if field_mapping.get(field) is not None else field
                     for field in fieldnames_en]

    kwargs_zh = {(field_mapping.get(k, k) if field_mapping.get(k) is not None else k): v
                 for k, v in filtered_kwargs.items()}

    if not os.path.exists(fname_en):
        print('正在创建新的英文.csv表格...')
        with open(fname_en, 'w') as f:
            writer = csv.DictWriter(f, delimiter='\t', fieldnames=fieldnames_en)
            writer.writeheader()

    with open(fname_en, 'a') as f:
        writer = csv.DictWriter(f, delimiter='\t', fieldnames=fieldnames_en)
        writer.writerow(filtered_kwargs)

    if not os.path.exists(fname_zh):
        print('正在创建新的中文.csv表格...')
        with open(fname_zh, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, delimiter='\t', fieldnames=fieldnames_zh)
            writer.writeheader()

    with open(fname_zh, 'a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, delimiter='\t', fieldnames=fieldnames_zh)
        writer.writerow(kwargs_zh)

    print(f'\n结果已保存至:\n  英文版: {fname_en}\n  中文版: {fname_zh}')

def record_results(kettle, table_path, exp_name, results, args):
    stats_clean, sponge_stats = results

    save_to_table(table_path, exp_name,
                  budget=args.budget,
                  dataset=args.dataset,
                  net=args.net[0],
                  epochs=args.epochs,

                  avg_cons_clean=sponge_stats.get('avg_cons_clean', ''),
                  avg_cons_sponge=sponge_stats.get('avg_cons_sponge', ''),
                  increase_ratio=sponge_stats.get('increase_ratio', ''),

                  clean_test_accuracy=stats_clean.get('test_accuracy', ''),
                  sponge_test_accuracy=sponge_stats.get('test_accuracy', ''),

                  bn_seed=kettle.init_seed,
                  sponge_loss_enable=args.sponge_loss_enable,
                  sigma=args.sigma,
                  lb1=args.lb1,
                  theta_loss_enable=args.theta_loss_enable,
                  lb2=args.lb2,
                  bn_transform_enable=args.constrain_bn,
                  gpu_mode=args.gpu_mode,
                  note=args.note,
                  )
