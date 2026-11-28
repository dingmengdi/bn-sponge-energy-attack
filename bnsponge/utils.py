import pickle
import random

import numpy as np
import torch

def set_random_seed(seed=4444):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

def set_deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.multiprocessing.set_sharing_strategy('file_descriptor')

def clear_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def system_startup(args=None):
    import datetime
    import socket

    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    setup = dict(device=device, dtype=torch.float, non_blocking=True)
    print('当前正在评估 -------------------------------:')
    print(datetime.datetime.now().strftime("%A, %d. %B %Y %I:%M%p"))
    print(f'CPU核心数: {torch.get_num_threads()}, GPU数量: {torch.cuda.device_count()} 在主机 {socket.gethostname()} 上')
    if torch.cuda.is_available():
        print(f'GPU型号: {torch.cuda.get_device_name(device=device)}')
    return setup

def serialize(data, name, use_dill=False):
    if use_dill:
        import dill
        with open(name, 'wb') as handle:
            dill.dump(data, handle, protocol=dill.HIGHEST_PROTOCOL)
    else:
        with open(name, 'wb') as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

def deserialize(name, use_dill=False):
    if use_dill:
        import dill
        with open(name, 'rb') as handle:
            return dill.load(handle)
    with open(name, 'rb') as handle:
        return pickle.load(handle)
