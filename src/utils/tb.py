from torch.utils.tensorboard import SummaryWriter
import os, json

def make_writer(run_dir: str):
    os.makedirs(run_dir, exist_ok=True)
    return SummaryWriter(log_dir=os.path.join(run_dir, 'tb'))

def log_metrics(writer, metrics: dict, step: int, prefix: str='train'):
    for k, v in metrics.items():
        writer.add_scalar(f'{prefix}/{k}', float(v), step)
