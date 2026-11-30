"""Data, networks and optimizers for the paired PyTorch experiments."""
import os
import csv
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10
from torchvision.datasets import FashionMNIST
from torchvision.datasets import MNIST


ROOT = Path(__file__).resolve().parents[1]


OUT = ROOT / 'results/bridge'


BATCH = 50


EPOCHS = 100


def swap_tiles(x):
    h, w = x.shape[-2:]
    if h % 4 or w % 4:
        raise ValueError('tile grid must divide both image dimensions')
    order = [5, 1, 2, 6, 4, 0, 3, 7, 8, 12, 15, 11, 9, 13, 14, 10]
    tiles = x.reshape(*x.shape[:-2], 4, h//4, 4, w//4).transpose(-3, -2)
    swapped = tiles.flatten(-4, -3)[..., order, :, :]
    return swapped.reshape_as(tiles).transpose(-3, -2).reshape_as(x)


class Network(nn.Module):
    def __init__(self, model, shape, split=False):
        super().__init__()
        self.model = model
        if model == 'M1':
            self.linear = nn.Linear(math.prod(shape), 96)
            width = 96
        else:
            channels = (shape[0], 8, 16, 24, 32)
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()
            self.aux_norms = nn.ModuleList()
            for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
                self.convs.append(nn.Conv2d(cin, cout, 3, stride=(2, 2, 2, 1)[i],
                                            padding=1, bias=True))
                if model == 'M3':
                    self.norms.append(nn.BatchNorm2d(cout))
                    if split:
                        self.aux_norms.append(nn.BatchNorm2d(cout))
                elif model == 'M4':
                    self.norms.append(nn.GroupNorm(4, cout))
                else:
                    self.norms.append(nn.Identity())
            width = channels[-1]
        self.head = nn.Linear(width, 10)

    def forward(self, x, branch='real', batch_fixed=False):
        if self.model == 'M1':
            h = F.relu(self.linear(x.flatten(1)))
        else:
            norms = self.aux_norms if branch == 'aux' else self.norms
            for conv, norm in zip(self.convs, norms, strict=True):
                x = conv(x)
                if batch_fixed and self.model == 'M3':
                    x = F.batch_norm(x, None, None, norm.weight, norm.bias, True, 0., norm.eps)
                else:
                    x = norm(x)
                x = F.relu(x)
            h = x.mean(dim=(2, 3))
        return self.head(h), h


def make_optimizer(model, lr, wd, momentum=.9):
    # Each stream has its own velocity. Decay never enters the auxiliary velocity.
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd,
                          fused=next(model.parameters()).is_cuda)
    if momentum:
        for p in model.parameters():
            opt.state[p]['momentum_buffer'] = torch.zeros_like(p)
    return opt


def aux_loss(logits, h, condition):
    loss = -F.log_softmax(logits, dim=1).mean()
    if condition != 'noise-output':
        loss = loss + h.var(1, correction=0).mean()
    return loss


def aux_step(model, aux, opt, condition):
    opt.zero_grad(set_to_none=True)
    split = condition == 'noise-splitbn'
    z, h = model(aux, branch='aux' if split else 'real', batch_fixed=not split)
    aux_loss(z, h, condition).backward()
    opt.step()


def train_step(model, x, y, aux, real_opt, aux_opt, condition):
    real_opt.zero_grad(set_to_none=True)
    if condition == 'noise-mix':
        z, h = model(torch.cat((x, aux)))
        loss = F.cross_entropy(z[:len(x)], y) + aux_loss(z[len(x):], h[len(x):], condition)
    else:
        loss = F.cross_entropy(model(x)[0], y)
    loss.backward()
    real_opt.step()
    if condition not in ('base', 'noise-mix'):
        aux_step(model, aux, aux_opt, condition)


def generator(seed, device='cpu'):
    return torch.Generator(device=device).manual_seed(seed)


class MatchedNoise:
    """Gaussian inputs fitted to a draw, or to the supplied unlabeled pool for F*."""

    def __init__(self, x, kind, labels=None):
        self.kind = kind
        if kind == 'P':
            var, self.mean = torch.var_mean(x, dim=0, correction=0)
            self.sd = var.sqrt()
        elif kind in ('F', 'W', 'Fstar'):
            self.mean = x.mean(0)
            # Store features in H,W,C order, the physical layout of the training bank.
            if kind == 'W':
                if labels is None or len(labels) != len(x):
                    raise ValueError('W needs one training label per fitted image')
                centered = torch.empty_like(x)
                for label in labels.unique():
                    mask = labels == label
                    group = x[mask]
                    centered[mask] = group - group.mean(0)
            else:
                centered = x - self.mean
            centered = centered.movedim(1, -1)
            self.features = centered.shape[1:]
            self.factor = centered.reshape(len(x), -1).div_(math.sqrt(len(x)))
        else:
            raise ValueError(f'unknown matched noise: {kind}')

    def fill(self, out, rng):
        if self.kind == 'P':
            out.normal_(generator=rng).mul_(self.sd).add_(self.mean)
        else:
            weights = out.new_empty((len(out), len(self.factor))).normal_(generator=rng)
            view = out.movedim(1, -1)
            if view.is_contiguous():
                torch.mm(weights, self.factor, out=view.view(len(out), -1))
            else:
                view.copy_((weights @ self.factor).reshape(len(out), *self.features))
            out.add_(self.mean)


def train(model, x, y, condition, lr, wd, draw, seed, epochs=EPOCHS, batch=BATCH, graph=True,
          momentum=.9, numpy_schedule=False, trace=None, noise_kind='original', noise_pool=None):
    model.train()
    real_opt = make_optimizer(model, lr, wd, momentum)
    aux_opt = make_optimizer(model, lr, 0., momentum) if condition not in ('base', 'noise-mix') else None
    device = x.device
    order_rng = generator(31000 + 100 * draw + seed)
    aux_rng = generator(41000 + 100 * draw + seed, device)
    swap_rng = generator(51000 + 100 * draw + seed)
    idx = torch.arange(batch, device=device)
    order = torch.arange(len(x), device=device)
    aux_bank = swap_tiles(x) if condition == 'swap-sep' else torch.zeros_like(x)
    if noise_kind == 'Fstar' and noise_pool is None:
        raise ValueError('Fstar needs a separate unlabeled training pool')
    matched = (MatchedNoise(noise_pool if noise_kind == 'Fstar' else x, noise_kind, y)
               if noise_kind != 'original' else None)
    aux_order = order.clone()
    if len(x) % batch:
        raise ValueError('training size must be a multiple of batch size')

    def step():
        ids = order[idx]
        aux = None
        if condition != 'base':
            aux = aux_bank[aux_order[idx]] if condition == 'swap-sep' else aux_bank[idx]
        train_step(model, x[ids], y[ids], aux, real_opt, aux_opt, condition)
        idx.add_(batch)

    captured = None
    if device.type == 'cuda' and graph:
        # Warm up CUDA libraries off the capture stream; restore every mutated buffer.
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            step()
        torch.cuda.current_stream().wait_stream(warm)
        model.load_state_dict(initial)
        for opt in (real_opt, aux_opt):
            if opt:
                for state in opt.state.values():
                    state['momentum_buffer'].zero_()
        idx.copy_(torch.arange(batch, device=device))
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            step()
    if numpy_schedule:
        positive_rng = np.random.default_rng(seed + 40)
        noise_rng = np.random.default_rng(seed + 20)
        values = x.double()
        noise_mean, noise_sd = values.mean().item(), values.std(correction=0).item()
    start = torch.arange(batch, device=device)
    for epoch in range(1, epochs + 1):
        idx.copy_(start)
        if numpy_schedule:
            order.copy_(torch.from_numpy(positive_rng.permutation(len(x))))
        else:
            order.copy_(torch.randperm(len(x), generator=order_rng))
        if condition == 'swap-sep':
            aux_order.copy_(torch.randperm(len(x), generator=swap_rng))
        elif condition != 'base':
            if numpy_schedule:
                noise = noise_rng.normal(noise_mean, noise_sd, tuple(x.shape)).astype('float32')
                aux_bank.copy_(torch.from_numpy(noise))
            elif matched is not None:
                matched.fill(aux_bank, aux_rng)
            else:
                aux_bank.normal_(generator=aux_rng)
        for _ in range(len(x)//batch):
            if captured is None:
                step()
            else:
                captured.replay()
        if trace is not None:
            trace.append(dict(epoch=epoch, **accuracy(model, (x, y))))
            model.train()
    return model


def raw_data(name):
    cls = {'MNIST': MNIST, 'Fashion-MNIST': FashionMNIST, 'CIFAR-10': CIFAR10}[name]
    root = Path(os.environ.get("UNIVERSUM_DATA", ROOT / "data"))
    arrays = []
    for training in (True, False):
        ds = cls(root, train=training, download=False)
        x, y = torch.as_tensor(ds.data), torch.as_tensor(ds.targets, dtype=torch.long)
        arrays.extend((x.permute(0, 3, 1, 2) if x.ndim == 4 else x[:, None], y))
    return arrays


def balanced(labels, n, seed, eligible=None):
    rng = np.random.default_rng(seed)
    candidates = np.arange(len(labels)) if eligible is None else eligible
    ids = np.concatenate([rng.choice(candidates[labels[candidates] == i], n//10, replace=False)
                          for i in range(10)])
    return rng.permutation(ids)


class Bank:
    def __init__(self, name, device, raw_pixels=False):
        self.raw_pixels = raw_pixels
        self.raw, labels, test, ty = raw_data(name)
        self.labels = labels.numpy()
        val = balanced(self.labels, 5000, 1730)
        self.pool = np.setdiff1d(np.arange(len(labels)), val)
        # Fixed channel moments from training pool only, in native 0..255 units.
        sums = torch.zeros(self.raw.shape[1], dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for ids in np.array_split(self.pool, 100):
            block = self.raw[ids].double()
            sums += block.sum(dim=(0, 2, 3))
            squares += block.square().sum(dim=(0, 2, 3))
        count = len(self.pool) * math.prod(self.raw.shape[-2:])
        self.device = device
        self.mean = (sums / count).float().view(1, -1, 1, 1).to(device)
        self.sd = (squares / count - (sums / count).square()).sqrt().float().view_as(self.mean).to(device)
        self.val = self.norm(self.raw[val]), labels[val].to(device)
        self.test = self.norm(test), ty.to(device)
        self.shape = self.raw.shape[1:]
        self.samples = {}

    def norm(self, x):
        if self.raw_pixels:
            return (x.to(self.device, torch.float32) / 255).contiguous(memory_format=torch.channels_last)
        return ((x.to(self.device, torch.float32) - self.mean) / self.sd).contiguous(
            memory_format=torch.channels_last)

    def sample(self, draw, n):
        if (draw, n) not in self.samples:
            ids = balanced(self.labels, n, 1729 + 100*(draw-1), self.pool)
            self.samples[draw, n] = self.norm(self.raw[ids]), torch.tensor(self.labels[ids], device=self.device)
        return self.samples[draw, n]

    def outside_draw(self, draw, n, count):
        supervised = balanced(self.labels, n, 1729 + 100*(draw-1), self.pool)
        eligible = np.setdiff1d(self.pool, supervised, assume_unique=True)
        # No labels in the selection from the remaining training population.
        return np.random.default_rng(71000 + draw).choice(eligible, count, replace=False)


@torch.inference_mode()
def accuracy(model, data):
    model.eval()
    x, y = data
    zs = torch.cat([model(part)[0] for part in x.split(250)])
    return {'acc': (zs.argmax(1) == y).double().mean().item(),
            'ce': F.cross_entropy(zs.double(), y).item()}


UNIV_SD_FLOOR = .01


def class_centers(values, labels):
    classes, inverse, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    centers = torch.stack([values[labels == label].mean(0) for label in classes])
    return centers, inverse, counts


def input_statistics(x, labels, bank_mean, bank_sd):
    flat = x.flatten(1).double()
    centers, _, counts = class_centers(flat, labels)
    var, mean = torch.var_mean(flat, dim=0, correction=0)
    between = (counts * (centers - mean).square().sum(1)).sum() / len(x)
    sd = var.sqrt()
    raw_mean = mean.reshape(x.shape[1:]) * bank_sd.reshape(-1, 1, 1) + bank_mean.reshape(-1, 1, 1)
    raw_sd = sd.reshape(x.shape[1:]) * bank_sd.reshape(-1, 1, 1)

    def spatial_cv(field):
        pixels = field.flatten(1)
        return (pixels.std(1, correction=0) / pixels.mean(1)).mean().item()

    clipped_var = var.clamp_min(UNIV_SD_FLOOR**2)
    sym_kl = (clipped_var + mean.square() + (1 + mean.square()) / clipped_var - 2).mean() / 4
    return dict(between_fraction=(between / var.sum()).item(), mean_cv=spatial_cv(raw_mean),
                sd_cv=spatial_cv(raw_sd), near_zero=(sd <= UNIV_SD_FLOOR).double().mean().item(),
                zero_sd=(sd == 0).double().mean().item(), sym_kl=sym_kl.item())


def linear_moments(x, y, classes):
    """Population moments in double precision, with the intercept kept separate."""
    x = x.flatten(1).double()
    one_hot = F.one_hot(y, classes).double()
    mean, prior = x.mean(0), one_hot.mean(0)
    centered = x - mean
    total = centered.T @ centered / len(x)
    centers, _, counts = class_centers(x, y)
    offsets = centers - mean
    between = (offsets.T * (counts.to(x.dtype) / len(x))) @ offsets
    return dict(mean=mean, prior=prior, total=total, between=between, within=total-between,
                cross=centered.T @ (one_hot-prior) / len(x))


def linear_solution(moments, kind, epsilon, strength):
    """Eliminate b analytically, then solve the positive definite normal equations."""
    mean, prior = moments['mean'], moments['prior']
    system = moments['total'].clone()
    system.diagonal().add_(epsilon)
    rhs = moments['cross']
    offset = -mean if kind == 'original' else torch.zeros_like(mean)
    if strength:
        if kind == 'original':
            system.diagonal().add_(strength)
        elif kind == 'P':
            system.diagonal().add_(moments['total'].diagonal(), alpha=strength)
        else:
            cov = moments[{'F':'total', 'W':'within', 'B':'between'}[kind]]
            system.add_(cov, alpha=strength)
        if kind == 'original':
            shrink = strength / (1 + strength)
            system.addr_(offset, offset, alpha=shrink)
            rhs = rhs + shrink * torch.outer(offset, 1/len(prior) - prior)
    weight = torch.cholesky_solve(rhs, torch.linalg.cholesky(system))
    level = (prior + strength * (1/len(prior) - offset @ weight)) / (1 + strength)
    return weight, level - mean @ weight


@torch.inference_mode()
def run_linear(bank, draw, n, cfg):
    x, labels = bank.sample(draw, n)
    moments = linear_moments(x, labels, 10)
    val_x, val_y = bank.val
    val_x = val_x.flatten(1).double()
    validation = []

    def candidate(arm, epsilon, strength):
        wb = linear_solution(moments, arm, epsilon, strength)
        score = int(((val_x @ wb[0] + wb[1]).argmax(1) == val_y).sum())
        validation.append(dict(arm=arm, epsilon=epsilon, strength=strength, correct=score))
        return score, wb

    best = -1
    for epsilon in cfg['epsilon_grid']:
        score, wb = candidate('ridge', epsilon, 0.)
        if score > best:
            best, ridge_epsilon, ridge = score, epsilon, wb
    chosen = [('ridge', 0., best, ridge)]
    for arm in cfg['linear_arms'][1:]:
        winner = (0., best, ridge)
        for strength in cfg['lambda_grid']:
            if strength == 0:
                validation.append(dict(arm=arm, epsilon=ridge_epsilon, strength=0., correct=best))
            else:
                score, wb = candidate(arm, ridge_epsilon, strength)
                if score > winner[1]:
                    winner = strength, score, wb
        chosen.append((arm, *winner))
    # All grid decisions are final before the first test prediction.
    test_x, test_y = bank.test
    test_x = test_x.flatten(1).double()
    linear = []
    for arm, strength, score, (weight, bias) in chosen:
        correct = int(((test_x @ weight + bias).argmax(1) == test_y).sum())
        linear.append(dict(arm=arm, epsilon=ridge_epsilon, strength=strength, val_correct=score,
                           test_correct=correct, test_n=len(test_y), acc=correct/len(test_y)))
    return dict(linear=linear, validation=validation)


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))
