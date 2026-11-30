"""Paired bridge experiment for Gaussian moment penalties. All data access is read-only."""
import math
import statistics
import time
import torch
from torch.nn import functional as F
import bridge_run as b


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True


def fitted_inputs(x, kind):
    if kind == "original":
        return torch.zeros_like(x[0]), torch.ones_like(x[0])
    if kind == "P":
        fitted = b.MatchedNoise(x, kind)
        return fitted.mean, fitted.sd.square()
    raise ValueError(kind)


def relu_moments(mu, variance):
    """Exact univariate rectified-normal mean/variance and opening probability."""
    positive = variance > 0
    sd = torch.where(positive, variance, 1.).sqrt()
    t = mu / sd
    gate = torch.erfc(-t / math.sqrt(2.)) * .5
    shut = torch.erfc(t / math.sqrt(2.)) * .5
    density_sd = torch.exp(-.5 * t.square()) * (sd / math.sqrt(2. * math.pi))
    mean = mu * gate + density_sd
    # E[h^2] - E[h]^2 written to retain variance in the far positive tail.
    var = variance * gate + mean * (mu * shut - density_sd)
    return (torch.where(positive, mean, mu.relu()), torch.where(positive, var, 0.),
            torch.where(positive, gate, (mu > 0).to(mu.dtype)))


def rectify(mu, cov):
    variance = cov.diagonal()
    mean, var, gate = relu_moments(mu, variance)
    gated = gate[:, None] * cov * gate[None, :]
    return mean, gated + (var - gated.diagonal()).diag()


def position_term(head, mean):
    z = head(mean)
    return -z.log_softmax(-1).mean() + mean.var(correction=0)


def readout_terms(head, mean, cov):
    z = head(mean)
    position = -z.log_softmax(-1).mean() + mean.var(correction=0)
    probability = z.softmax(-1)
    # Center head directions under p to contract diag(p)-pp^T without cancellation.
    directions = head.weight - probability @ head.weight
    ce_spread = .5 * (probability * ((directions @ cov) * directions).sum(-1)).sum()
    hidden_spread = cov.diagonal().mean() - cov.mean()
    return position, ce_spread + hidden_spread


def dense_penalty(net, moments, part="full"):
    center, variance = (v.flatten() for v in moments)
    layer = net.linear
    mu = layer(center)
    if part == "position":
        mean = relu_moments(mu, layer.weight.square() @ variance)[0]
        return position_term(net.head, mean)
    cov = (layer.weight * variance) @ layer.weight.T
    mean, cov = rectify(mu, cov)
    position, spread = readout_terms(net.head, mean, cov)
    return spread if part == "spread" else position + spread


def sample_terms(z, h):
    """Accept (..., sample, feature); use empirical covariance with divisor B."""
    zbar, hbar = z.mean(-2), h.mean(-2)
    position = -zbar.log_softmax(-1).mean(-1) + hbar.var(-1, correction=0)
    p = zbar.softmax(-1).unsqueeze(-2)
    dz = z - zbar.unsqueeze(-2)
    centered = dz - (p * dz).sum(-1, keepdim=True)
    ce_spread = .5 * (p * centered.square()).sum(-1).mean(-1)
    hidden_spread = (h - hbar.unsqueeze(-2)).var(-1, correction=0).mean(-1)
    return position, ce_spread + hidden_spread


def conv_identity(net, shape):
    """Basis of first-layer output coordinates for seeding A diag(v) A^T."""
    layer = net.convs[0]
    shape1 = (layer.out_channels, *(int((n + 2*p - k)//s + 1) for n, p, k, s in
              zip(shape[-2:], layer.padding, layer.kernel_size, layer.stride, strict=True)))
    return torch.eye(math.prod(shape1), device=layer.weight.device,
                     dtype=layer.weight.dtype).reshape(-1, *shape1).contiguous(
                         memory_format=torch.channels_last)


def conv_penalty(net, moments, basis):
    """Gaussian closure at every ReLU, propagating all spatial/channel covariances."""
    center, variance = moments
    mean = center.unsqueeze(0)
    cov = None
    for layer in net.convs:
        incoming = mean.shape[1:]
        mu = layer(mean)
        shape = mu.shape[1:]
        if cov is None:
            # A^T applied to first-layer unit vectors. Respect odd input dimensions.
            outpad = tuple(n - ((m-1)*s-2*p+k) for n, m, s, p, k in
                           zip(incoming[-2:], shape[-2:], layer.stride, layer.padding,
                               layer.kernel_size, strict=True))
            rows = F.conv_transpose2d(basis, layer.weight, stride=layer.stride,
                                      padding=layer.padding, output_padding=outpad) * variance
        else:
            right = F.conv2d(cov.reshape(-1, *incoming).contiguous(memory_format=torch.channels_last),
                             layer.weight, stride=layer.stride, padding=layer.padding)
            rows = right.flatten(1).T.reshape(-1, *incoming)
        pre_cov = F.conv2d(rows.contiguous(memory_format=torch.channels_last), layer.weight,
                           stride=layer.stride, padding=layer.padding).flatten(1)
        flat_mean, cov = rectify(mu.flatten(), pre_cov)
        mean = flat_mean.reshape_as(mu)
    channels = mean.size(1)
    pooled_cov = cov.reshape(channels, math.prod(shape[-2:]), channels, -1).mean((1, 3))
    return sum(readout_terms(net.head, mean.mean((0, 2, 3)), pooled_cov))


def selected_aux_parameters(net, part):
    if part == "head":
        return tuple(net.head.parameters())
    if part == "feature":
        return tuple(p for name, p in net.named_parameters() if not name.startswith("head."))
    return tuple(net.parameters())


def auxiliary_update(net, optimizer, loss, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss.backward(inputs=parameters)
    optimizer.step()


def moment_loss(net, method, part, moments, images=None, basis=None):
    if method == "dense":
        return dense_penalty(net, moments, part)
    if method == "conv_closed":
        return conv_penalty(net, moments, basis)
    if method != "sample":
        raise ValueError(method)
    z, h = net(images)
    if part == "position":
        return -z.mean(0).log_softmax(-1).mean() + h.mean(0).var(correction=0)
    position, spread = sample_terms(z, h)
    return spread if part == "spread" else position + spread


def training_loop(net, x, y, method, kind, part, lr, wd, draw, seed, noise_batch=50,
                  epochs=b.EPOCHS, batch=b.BATCH, graph=True):
    """Same real stream, CUDA graph protocol and epoch-wise RNG as bridge_run.train."""
    net.train()
    real = b.make_optimizer(net, lr, wd)
    aux = b.make_optimizer(net, lr, 0.)
    active = selected_aux_parameters(net, part)
    order_rng = b.generator(31000 + 100*draw + seed)
    moments = fitted_inputs(x, kind) if method != "sample" else None
    basis = conv_identity(net, x.shape[1:]) if method == "conv_closed" else None
    noise = matched = noise_rng = None
    if len(x) % batch or noise_batch % batch:
        raise ValueError("integer numbers of real batches and noise-to-real batch ratio required")
    if method == "sample":
        noise_rng = b.generator(41000 + 100*draw + seed, x.device)
        matched = b.MatchedNoise(x, kind) if kind == "P" else None
        noise = torch.zeros((len(x)*noise_batch//batch, *x.shape[1:]), device=x.device,
                            dtype=x.dtype).contiguous(memory_format=torch.channels_last)
    order = torch.arange(len(x), device=x.device)
    start = torch.arange(batch, device=x.device)
    index = start.clone()
    noise_start = torch.arange(noise_batch, device=x.device) if noise is not None and noise_batch != batch else None

    def step():
        real.zero_grad(set_to_none=True)
        F.cross_entropy(net(x[order[index]])[0], y[order[index]]).backward()
        real.step()
        images = None
        if noise is not None:
            ids = index if noise_start is None else index[:1] * (noise_batch//batch) + noise_start
            images = noise[ids]
        loss = moment_loss(net, method, part, moments, images, basis)
        auxiliary_update(net, aux, loss, active)
        index.add_(batch)

    captured = None
    if x.is_cuda and graph:
        initial = {k:v.clone() for k, v in net.state_dict().items()}
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            step()
        torch.cuda.current_stream().wait_stream(warm)
        net.load_state_dict(initial)
        for opt in (real, aux):
            for state in opt.state.values():
                state["momentum_buffer"].zero_()
        index.copy_(start)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            step()
    for _ in range(epochs):
        index.copy_(start)
        order.copy_(torch.randperm(len(x), generator=order_rng))
        if noise is not None:
            if matched is None:
                noise.normal_(generator=noise_rng)
            else:
                matched.fill(noise, noise_rng)
        for _ in range(len(x)//batch):
            if captured is None:
                step()
            else:
                captured.replay()
    return net


def network(model, shape, seed, device):
    torch.manual_seed(seed)
    return b.Network(model, shape).to(device).to(memory_format=torch.channels_last)


def reference_train(bank, model, n, draw, seed, arm, lr, wd):
    net = network(model, bank.shape, seed, bank.device)
    x, y = bank.sample(draw, n)
    condition = "base" if arm == "base" else "noise-sep"
    return b.train(net, x, y, condition, lr, wd, draw, seed,
                   noise_kind="original" if arm == "base" else arm)


def flat_grad(value, net, retain=False):
    gradients = torch.autograd.grad(value, tuple(net.parameters()), retain_graph=retain)
    return torch.cat([g.reshape(-1) for g in gradients])


def cost_benchmark(method, model, shape, part, kind, device):
    """Time static forward/backward pairs. No optimizer, data, test score, or update."""
    net = network(model, shape, 123, device)
    x = torch.randn((b.BATCH, *shape), device=device).contiguous(memory_format=torch.channels_last)
    y = torch.arange(b.BATCH, device=device) % 10
    moments = fitted_inputs(x, kind) if method != "sample" else None
    images = x if method == "sample" else None
    basis = conv_identity(net, shape) if method == "conv_closed" else None
    params = selected_aux_parameters(net, part)
    def step():
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(x)[0], y).backward()
        net.zero_grad(set_to_none=True)
        moment_loss(net, method, part, moments, images, basis).backward(inputs=params)
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    times = []
    repeats = 15 if method == "conv_closed" else 80
    for _ in range(3):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(repeats):
            graph.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - begin)/repeats)
    return statistics.median(times)
