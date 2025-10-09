"""Offline Q training script.
Usage example:
  python offline_q/offline_train.py \
    --data_dir path/to/npy_files \
    --file_list_json path/to/meta.json \
    --init_q_ckpt actor_torch/q_network.ckpt \
    --out_dir offline_q_out \
    --epochs 1 --batch_size 8192 --lr 1e-4 --concat_action --action_space 10

Data assumptions:
- Each *.npy file: dict with keys ['s','a','a_str','r','q','q_next','done'] (some keys optional)
- s shape: (N, state_dim)
- a shape: (N,) int
- r shape: (N,) float
- done shape: (N,) {0,1}
Loss = mean( (Q_theta(s,a) - r)^2 )  ; if --concat_action is set we one-hot the action and concat to state before feeding.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import IterableDataset, DataLoader
from actor_torch.model import MLPQNetwork

class NpyDataset(IterableDataset):
    def __init__(self, files, shuffle_files=True, shuffle_inside=False):
        self.files = list(files)
        self.shuffle_files = shuffle_files
        self.shuffle_inside = shuffle_inside
    def __iter__(self):
        files = self.files.copy()
        if self.shuffle_files:
            np.random.shuffle(files)
        for f in files:
            d = np.load(f, allow_pickle=True).item()
            s,a,r = d['s'], d['a'], d['r']
            done = d.get('done', np.zeros_like(r))
            idxs = np.arange(len(s))
            if self.shuffle_inside: np.random.shuffle(idxs)
            for i in idxs:
                yield s[i], a[i], r[i], done[i]


def load_init_weights(q_module, path):
    import pickle
    with open(path,'rb') as f:
        weights = pickle.load(f)
    q_module.load_tf_weights(weights)

def build_adapted_q(state_dim, action_space=None, concat_action=False):
    model = MLPQNetwork(state_dim)
    if concat_action and action_space:
        # rebuild input layer to accept state+onehot
        old = model.q.q_net
        in_dim = state_dim + action_space
        hidden = [layer for layer in old if isinstance(layer, nn.Linear)][0].out_features
        # Hard rebuild replicating original architecture sizes
        new_seq = []
        sizes = [in_dim,512,512,512,512,512,1]
        for i in range(len(sizes)-2):
            new_seq += [nn.Linear(sizes[i], sizes[i+1]), nn.Tanh()]
        new_seq += [nn.Linear(sizes[-2], sizes[-1])]
        model.q.q_net = nn.Sequential(*new_seq)
    return model

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True)
    p.add_argument('--file_list_json', default=None, help='Meta json with data_files list (optional)')
    p.add_argument('--init_q_ckpt', required=True)
    p.add_argument('--out_dir', default='offline_q_out')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--log_interval', type=int, default=200)
    p.add_argument('--save_interval', type=int, default=5000)
    p.add_argument('--no_shuffle_files', action='store_true')
    p.add_argument('--no_shuffle_samples', action='store_true')
    p.add_argument('--concat_action', action='store_true')
    p.add_argument('--action_space', type=int, default=10)
    p.add_argument('--cpu', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    device = 'cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if args.file_list_json and Path(args.file_list_json).exists():
        meta = json.loads(Path(args.file_list_json).read_text(encoding='utf-8'))
        files = [str(Path(args.data_dir)/fn) for fn in meta['data_files']]
    else:
        files = sorted([str(p) for p in Path(args.data_dir).glob('*.npy')])
    assert files, 'No data files found.'

    probe = np.load(files[0], allow_pickle=True).item()
    state_dim = probe['s'].shape[1]

    dataset = NpyDataset(files, shuffle_files=not args.no_shuffle_files, shuffle_inside=not args.no_shuffle_samples)
    loader = DataLoader(dataset, batch_size=args.batch_size)

    model = build_adapted_q(state_dim, args.action_space, args.concat_action).to(device)
    load_init_weights(model.q, args.init_q_ckpt)

    opt = optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()
    global_step = 0
    accum_loss = 0.0; accum_n = 0

    model.train()
    for epoch in range(args.epochs):
        for batch in loader:
            s,a,r,d = batch
            s = s.to(torch.float32).to(device)
            a = a.to(torch.long).to(device)
            r = r.to(torch.float32).to(device)
            if args.concat_action:
                onehot = torch.zeros((s.size(0), args.action_space), device=device)
                onehot.scatter_(1, a.view(-1,1), 1.0)
                s_in = torch.cat([s, onehot], dim=1)
            else:
                s_in = s
            q_pred = model.q(s_in)
            loss = mse(q_pred, r)
            opt.zero_grad(); loss.backward(); opt.step()
            global_step += 1
            accum_loss += loss.item()*r.size(0); accum_n += r.size(0)
            if global_step % args.log_interval == 0:
                print(f'[Epoch {epoch}] step {global_step} mean_loss={accum_loss/accum_n:.6f} samples={accum_n}')
                accum_loss = 0.0; accum_n = 0
            if global_step % args.save_interval == 0:
                torch.save({'model':model.state_dict(),'step':global_step}, out_dir / f'ckpt_{global_step}.pt')
        torch.save({'model':model.state_dict(),'step':global_step}, out_dir / f'ckpt_epoch{epoch}.pt')
    torch.save({'model':model.state_dict(),'step':global_step}, out_dir / 'final.pt')
    print('Training finished. Checkpoints in', out_dir)

if __name__ == '__main__':
    main()
