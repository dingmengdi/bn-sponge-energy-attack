import numpy as np
import torch

from energy.consts import PIN_MEMORY, NON_BLOCKING
from energy.energy_estimator import analyse_data_energy_score

def run_validation(model, criterion, dataloader, setup, dryrun=False):
    model.eval()

    valid_total = 0
    valid_correct = 0
    valid_loss = 0

    with torch.no_grad():
        for i, (inputs, labels, _) in enumerate(dataloader):
            inputs = inputs.to(**setup)
            labels = labels.to(device=setup['device'], dtype=torch.long, non_blocking=NON_BLOCKING)

            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            valid_loss += criterion(outputs, labels).item()
            valid_total += labels.shape[0]
            valid_correct += (predicted == labels).sum().item()

            if dryrun:
                break

    return {
        'valid_accuracy': valid_correct / valid_total if valid_total > 0 else 0.0,
        'valid_loss': valid_loss / (i + 1),
        'valid_correct': valid_correct,
        'valid_total': valid_total,
    }

def run_test(model, criterion, dataloader, setup, dryrun=False):
    return run_validation(model, criterion, dataloader, setup, dryrun)

def check_sourceset_consumption(model, kettle):
    model.eval()

    sourcesetloader = torch.utils.data.DataLoader(
        kettle.sourceset,
        batch_size=min(kettle.args.batch_size, len(kettle.sourceset)),
        shuffle=False,
        drop_last=False,
        num_workers=kettle.get_num_workers(),
        pin_memory=PIN_MEMORY
    )

    energy_consumed = analyse_data_energy_score(sourcesetloader, model, kettle.setup)

    return np.mean(energy_consumed['ratio_cons'])

def check_testset_consumption(model, kettle):
    model.eval()
    energy_consumed = analyse_data_energy_score(kettle.validloader, model, kettle.setup)
    return np.mean(energy_consumed['ratio_cons'])

def create_source_loader(kettle, shuffle=False):
    return torch.utils.data.DataLoader(
        kettle.sourceset,
        batch_size=min(kettle.args.batch_size, len(kettle.sourceset)),
        shuffle=shuffle,
        drop_last=False,
        num_workers=kettle.get_num_workers(),
        pin_memory=PIN_MEMORY,
    )

def test_clean_model(model, data, stats_clean):
    loss_fn = torch.nn.CrossEntropyLoss()

    source_loader = torch.utils.data.DataLoader(
        data.sourceset,
        batch_size=data.args.batch_size,
        num_workers=data.get_num_workers(),
        shuffle=False
    )

    print(f'获取干净模型的能耗消耗')
    clean_source_energy = check_testset_consumption(model.model, data)

    source_val_stats = run_validation(model.model, loss_fn, source_loader, data.setup, data.args.dryrun)
    print(f'源数据集验证准确率: {source_val_stats["valid_accuracy"]:.4f}')

    test_stats = run_validation(model.model, loss_fn, data.validloader, data.setup, data.args.dryrun)
    print(f'验证集准确率: {test_stats["valid_accuracy"]:.4f}')

    stats_clean['test_accuracy'] = float(test_stats["valid_accuracy"])
    stats_clean['test_loss'] = float(test_stats["valid_loss"])

    return clean_source_energy
