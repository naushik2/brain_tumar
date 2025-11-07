import os, json, argparse, numpy as np, csv
from src.utils.common import load_config
from src.metrics.hd95 import hd95

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    args = ap.parse_args()

    cfg = load_config(os.path.join(args.run_dir, 'config.yaml'))
    with open(os.path.join(args.run_dir, 'split.json'), 'r') as f:
        split = json.load(f)

    metrics_dir = os.path.join(args.run_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)

    rows = [['case_id','dice_wt','dice_tc','dice_et','hd95_wt','hd95_tc','hd95_et']]
    dices = []
    for cid in split.get('test', []):
        pred = np.load(os.path.join(args.run_dir, 'preds', f'{cid}_pred.npy'))
        lab  = np.load(os.path.join(cfg.data.root, 'npz', f'{cid}_lab.npy'))
        spacing = (1.0,1.0,1.0)  # If you save spacing per-case, load here.
        dwt = (2*((pred==1)&(lab==1)).sum()) / ((pred==1).sum() + (lab==1).sum() + 1e-6)
        dtc = (2*((pred==2)&(lab==2)).sum()) / ((pred==2).sum() + (lab==2).sum() + 1e-6)
        det = (2*((pred==3)&(lab==3)).sum()) / ((pred==3).sum() + (lab==3).sum() + 1e-6)
        hwt = hd95((pred==1), (lab==1), spacing=spacing)
        htc = hd95((pred==2), (lab==2), spacing=spacing)
        het = hd95((pred==3), (lab==3), spacing=spacing)
        dices.append((dwt+dtc+det)/3.0)
        rows.append([cid, dwt, dtc, det, hwt, htc, het])

    out = {
        'dice_macro_mean': float(np.mean(dices)) if dices else 0.0,
        'dice_macro_std': float(np.std(dices)) if dices else 0.0,
        'n_cases': len(dices)
    }
    with open(os.path.join(metrics_dir, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(metrics_dir, 'per_case.csv'), 'w', newline='') as f:
        csv.writer(f).writerows(rows)
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
