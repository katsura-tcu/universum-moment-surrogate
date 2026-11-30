"""Paired CIFAR-10 experiments on population location and CNN moment closure."""
import csv
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import bridge_formula as old
import bridge_run as bridge


ROOT = Path(__file__).resolve().parents[1]


OUT = ROOT / "results/bridge/cnn_next"


ARMS = ("base", "sample", "population", "spread", "both", "noise")


STAGES = ("legacy", "top_pair", "all_pair")


POP_N = 3200


MC_N = 128000


MC_CHUNK = 500


LRS = {1000: .03, 5000: .01}


DECAY = .0005


def get_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def distribution(x, name):
    center, variance = old.fitted_inputs(x, "P")
    if name == "original":
        return torch.zeros_like(center), torch.ones_like(variance)
    if name == "half_center":
        return center * .5, variance
    if name == "zero_center":
        return torch.zeros_like(center), variance
    if name == "scalar_center":
        return center.mean().expand_as(center), variance
    if name == "quarter_var":
        return center, variance * .25
    if name == "zero_var":
        return center, torch.zeros_like(variance)
    if name != "P":
        raise ValueError(name)
    return center, variance


def uniform_ce(z):
    return -z.log_softmax(-1).mean(-1)


def sample_position(z, h):
    return uniform_ce(z.mean(-2)) + h.mean(-2).var(-1, correction=0)


def corrected_position(z, h):
    """Two independent half means. The projected hidden cross-product is unbiased.

    Delete-half jackknife cancels the order 1/B curvature bias in CE at mean logits.
    Both half means participate in autograd. Accept leading replicate dimensions.
    """
    if z.size(-2) != h.size(-2) or z.size(-2) % 2 or z.size(-2) < 2:
        raise ValueError("paired equal nonempty halves required")
    za, zb = (half.mean(-2) for half in z.chunk(2, dim=-2))
    ha, hb = (half.mean(-2) for half in h.chunk(2, dim=-2))
    middle_ce = uniform_ce((za + zb) * .5)
    output = middle_ce + (middle_ce - .5 * (uniform_ce(za) + uniform_ce(zb)))
    hidden = ((ha - ha.mean(-1, keepdim=True)) * (hb - hb.mean(-1, keepdim=True))).mean(-1)
    return output + hidden


@lru_cache(maxsize=32)
def pair_indices(shape, device):
    """Unique pairs at one site across channels, or adjacent sites within a channel."""
    c, h, w = shape
    ids = torch.arange(c*h*w, device=device).reshape(c, h*w)
    i, j = torch.triu_indices(c, c, 1, device=device)
    grid = ids.reshape(shape)
    left = torch.cat((ids[i].flatten(), grid[:, :-1].flatten(), grid[:, :, :-1].flatten()))
    right = torch.cat((ids[j].flatten(), grid[:, 1:].flatten(), grid[:, :, 1:].flatten()))
    return left, right


@lru_cache(maxsize=16)
def quadrature(order, device, dtype):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (torch.as_tensor((nodes+1)/2, device=device, dtype=dtype)[:, None],
            torch.as_tensor(weights/(4*math.pi), device=device, dtype=dtype)[:, None])


def pair_correction(t1, t2, rho, scale, order=8):
    """Integral of the bivariate normal density above the first-order covariance."""
    u, weights = quadrature(order, rho.device, rho.dtype)
    rho = rho.clamp(-1., 1.)
    # r = sin(theta) cancels the density's inverse sqrt(1-r^2), including
    # collinear limits. The integrand vanishes at the moving upper endpoint.
    interior = rho.abs() < 1
    angle = torch.where(interior, torch.where(interior,rho,0.).asin(), rho.sign()*(math.pi/2))
    r = (u*angle).sin()
    exponent = -.25 * ((t1-t2).square()/(1-r) + (t1+t2).square()/(1+r))
    return scale * angle * (weights*(rho-r)*exponent.exp()).sum(0)


def rectify_layer(mu, cov, shape, refined=False):
    if not refined:
        return old.rectify(mu, cov)
    variance = cov.diagonal()
    mean, var, gate = old.relu_moments(mu, variance)
    positive = variance > 0
    sd = torch.where(positive, variance, 1.).sqrt()
    t = mu / sd
    k = torch.where(positive, (-.5*t.square()).exp() / (math.sqrt(2*math.pi)*sd), 0.)
    gated = (gate[:, None]*cov)*gate[None, :]
    second = ((.5*k[:, None])*cov.square())*k[None, :]
    left, right = pair_indices(tuple(shape), mu.device)
    sigma = sd[left]*sd[right]
    add = pair_correction(t[left], t[right], cov[left, right]/sigma, sigma)
    # Replace the second-order term at both orientations of the specified pairs.
    second = second.index_put((left, right), add).index_put((right, left), add)
    both = gated + second
    return mean, both + (var - both.diagonal()).diag()


def convolve_cov(layer, cov, variance, basis, in_shape, out_shape):
    if cov is None:
        pad = tuple(n-((m-1)*s-2*p+k) for n,m,s,p,k in
                    zip(in_shape[-2:], out_shape[-2:], layer.stride, layer.padding,
                        layer.kernel_size, strict=True))
        rows = F.conv_transpose2d(basis, layer.weight, stride=layer.stride,
                                  padding=layer.padding, output_padding=pad) * variance
    else:
        cols = F.conv2d(cov.reshape(-1, *in_shape).contiguous(memory_format=torch.channels_last),
                        layer.weight, stride=layer.stride, padding=layer.padding)
        rows = cols.flatten(1).T.reshape(-1, *in_shape)
    return F.conv2d(rows.contiguous(memory_format=torch.channels_last), layer.weight,
                    stride=layer.stride, padding=layer.padding).flatten(1)


def pool_moments(mean, cov, shape):
    channels = shape[0]
    return (mean.reshape(channels, -1).mean(1),
            cov.reshape(channels, math.prod(shape[1:]), channels, -1).mean((1, 3)))


def propagate(net, moments, basis, refine=(), trace=None):
    center, variance = moments
    mean, cov = center.unsqueeze(0), None
    for i, layer in enumerate(net.convs, 1):
        pre = layer(mean)
        shape = pre.shape[1:]
        pre_cov = convolve_cov(layer, cov, variance, basis, mean.shape[1:], shape)
        if trace is not None:
            trace[f"pre{i}"] = (pre.flatten(), pre_cov)
        flat, cov = rectify_layer(pre.flatten(), pre_cov, shape, i in refine)
        mean = flat.reshape_as(pre)
        if trace is not None:
            trace[f"relu{i}"] = (flat, cov)
    pooled, pooled_cov = pool_moments(mean, cov, shape)
    if trace is not None:
        trace["pool"] = (pooled, pooled_cov)
        trace["logits"] = (net.head(pooled), net.head.weight @ pooled_cov @ net.head.weight.T)
    return old.readout_terms(net.head, pooled, pooled_cov)


class EpochNoise:
    """Reproduce contiguous CUDA float32 normal_ by blocks, without storing an epoch.

    ATen DistributionTemplates.h emits four values per Philox thread/call. Native
    TensorIterator reserves the parent offset before recursively splitting arrays
    whose last byte offset exceeds int32. Compare against actual full native arrays
    with stream-check before using this implementation on registered training jobs.
    """
    def __init__(self, n, batch, batch_aux, center, variance, kind, draw, seed):
        if center.dtype!=torch.float32 or not center.is_cuda:
            raise ValueError("streamed epoch requires CUDA float32")
        device=center.device
        self.center,self.sd,self.kind=center,variance.sqrt(),kind
        self.images=torch.zeros((batch_aux,*center.shape),device=device,dtype=center.dtype).contiguous(
            memory_format=torch.channels_last)
        self.destination=self.images.permute(0,2,3,1).view(-1)
        self.width=self.destination.numel()
        length=(n//batch)*self.width
        props=torch.cuda.get_device_properties(device)
        self.lanes=props.multi_processor_count*(props.max_threads_per_multi_processor//256)*256
        self.rng=bridge.generator(41000+100*draw+seed,device)
        self.segments=[]
        def segment(start,count,offset):
            lanes=min(self.lanes,((count+255)//256)*256)
            cycle=4*lanes
            consumed=4*((count+cycle-1)//cycle)
            if (count-1)*4+1>2**31-1:
                left=count//2
                after_left=segment(start,left,offset+consumed)
                return segment(start+left,count-left,after_left)
            self.segments.append((start,start+count,offset))
            return consumed+offset
        self.epoch_offset=segment(0,length,0)
        self.work=torch.empty(min(length,self.width+8*self.lanes),device=device,dtype=center.dtype)

    def fill(self,epoch,step):
        start=step*self.width
        end=start+self.width
        for first,last,base in self.segments:
            lo,hi=max(first,start),min(last,end)
            if hi<=lo:
                continue
            pos=lo-first
            if last-first<self.lanes:
                skip,size,advance=pos,last-first,0
            else:
                cycle=4*self.lanes
                advance=4*(pos//cycle)
                skip=pos%cycle
                size=min(last-first,((skip+hi-lo+cycle-1)//cycle)*cycle)
            self.rng.set_offset(self.epoch_offset*epoch+base+advance)
            buf=self.work[:size]
            buf.normal_(generator=self.rng)
            self.destination[lo-start:hi-start].copy_(buf[skip:skip+hi-lo])
        if self.kind!="original":
            self.images.mul_(self.sd).add_(self.center)
        return self.images


def train_net(net, x, y, name, arm, draw, seed, *, refine=(), epochs=100,
              batch=50, graph=True, snapshot=None, sample_size=None, streamed=False):
    """Bridge's real order, two SGD velocities and epoch-wise auxiliary noise bank."""
    if arm not in ARMS + STAGES + ("small_corrected","large_sample"):
        raise ValueError(arm)
    if arm == "base" or (name == "zero_var" and arm == "spread"):
        return bridge.train(net,x,y,"base",LRS.get(len(x),.03),DECAY,draw,seed,
                            epochs=epochs,batch=batch,graph=graph)
    net.train()
    real = bridge.make_optimizer(net, LRS.get(len(x), .03), DECAY)
    aux = bridge.make_optimizer(net, LRS.get(len(x), .03), 0.)
    center, variance = distribution(x, name)
    scale = variance.sqrt()
    stage = arm in STAGES
    basis = old.conv_identity(net, x.shape[1:]) if stage else None
    deterministic = name == "zero_var"
    batch_aux = sample_size or (POP_N if arm in ("population", "large_sample") else batch)
    rng = bridge.generator(41000 + 100*draw + seed, x.device)
    permutation = bridge.generator(31000 + 100*draw + seed)
    order = torch.arange(len(x), device=x.device)
    start = torch.arange(batch, device=x.device)
    index = start.clone()
    noise = stream = None
    if streamed and not stage and not deterministic:
        stream=EpochNoise(len(x),batch,batch_aux,center,variance,name,draw,seed)
    elif not stage and not deterministic:
        if batch_aux % batch or len(x) % batch:
            raise ValueError("integral batch ratio required")
        noise = torch.empty((len(x)//batch*batch_aux, *x.shape[1:]), device=x.device,
                            dtype=x.dtype, memory_format=torch.channels_last).zero_()
        aux_ids = torch.arange(batch_aux, device=x.device)

    def step():
        real.zero_grad(set_to_none=True)
        F.cross_entropy(net(x[order[index]])[0], y[order[index]]).backward()
        real.step()
        if stage:
            loss = sum(propagate(net, (center, variance), basis, refine))
        elif deterministic:
            z, h = net(center.unsqueeze(0))
            loss = sample_position(z, h)
        else:
            if stream is None:
                ids = index if batch_aux == batch else index[:1]*(batch_aux//batch) + aux_ids
                images=noise[ids]
            else:
                images=stream.images
            z, h = net(images)
            if arm in ("sample", "large_sample"):
                loss = sample_position(z, h)
            elif arm in ("population", "small_corrected"):
                loss = corrected_position(z, h)
            elif arm == "noise":
                loss = bridge.aux_loss(z, h, "noise-sep")
            else:
                pos, spread = old.sample_terms(z, h)
                loss = pos + spread if arm == "both" else spread
        old.auxiliary_update(net, aux, loss, tuple(net.parameters()))
        index.add_(batch)

    captured = None
    if x.is_cuda and graph:
        initial = {k:v.clone() for k,v in net.state_dict().items()}
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            step()
        torch.cuda.current_stream().wait_stream(warm)
        net.load_state_dict(initial)
        for optimizer in (real, aux):
            for state in optimizer.state.values():
                state["momentum_buffer"].zero_()
        index.copy_(start)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            step()
    for epoch in range(1, epochs+1):
        index.copy_(start)
        order.copy_(torch.randperm(len(x), generator=permutation))
        if noise is not None:
            noise.normal_(generator=rng)
            if name != "original":
                noise.mul_(scale).add_(center)
        for which in range(len(x)//batch):
            if stream is not None:
                stream.fill(epoch-1,which)
            if captured is None:
                step()
            else:
                captured.replay()
        if snapshot is not None and epoch in (50, 100):
            snapshot(net, epoch)
    return net


def historical_arm(name, arm):
    if arm == "base":
        return "base"
    if name not in ("P", "original"):
        return None
    if arm == "noise":
        return name
    if arm == "legacy":
        return "conv_closed-" + name + "-full"
    parts = {"sample":"position", "both":"full", "spread":"spread"}
    return f"sample-{name}-{parts[arm]}" if arm in parts else None


def layer_forward(net, images):
    states = {}
    for i, layer in enumerate(net.convs, 1):
        pre = layer(images)
        images = pre.relu()
        states[f"pre{i}"] = pre.flatten(1)
        states[f"relu{i}"] = images.flatten(1)
    states["pool"] = images.mean((2,3))
    states["logits"] = net.head(states["pool"])
    return states


def cosine(a,b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0, eps=1e-30))


def noise_chunk(center, sd, size, rng):
    return torch.empty((size,*center.shape), device=center.device, dtype=center.dtype,
                       memory_format=torch.channels_last).normal_(generator=rng).mul_(sd).add_(center)


def aggregate_layer(sums, key, values):
    x = values.detach()
    if key not in sums:
        sums[key] = (x.new_zeros(x.size(1)), x.new_zeros(x.size(1),x.size(1)),
                     x.new_zeros(x.size(1)) if key.startswith("pre") else None)
    total, gram, gates = sums[key]
    total.add_(x.sum(0))
    gram.addmm_(x.T,x)
    if gates is not None:
        gates.add_((x>0).sum(0))


def finalize_layer(first, second, count):
    """Return full moments and differences of two independently estimated halves."""
    half = count//2
    m1, m2 = first[0]/half, second[0]/half
    c1, c2 = first[1]/half - m1.outer(m1), second[1]/half - m2.outer(m2)
    dm = m1-m2
    cov = (c1+c2)*.5 + .25*dm.outer(dm)
    result = dict(mean=(m1+m2)*.5, cov=cov, split_mean=dm, split_cov=c1-c2)
    if first[2] is not None:
        result.update(gate=(first[2]+second[2])/count, split_gate=(first[2]-second[2])/half)
    return result


def position_audit(z,h, sizes=(50,800,POP_N)):
    """Use the same 128k activations for all estimators and their influence-centered SE."""
    n = z.size(0)
    pop = corrected_position(z,h)
    zbar,hbar = z.mean(0),h.mean(0)
    p = zbar.softmax(0)
    base = float(pop)-math.log(z.size(-1))
    reference_hidden = ((h[:n//2].mean(0)-h[:n//2].mean(0).mean()) *
                        (h[n//2:].mean(0)-h[n//2:].mean(0).mean())).mean()
    reference_ce = pop-reference_hidden
    _, spread = old.sample_terms(z,h)
    dz = p - 1/z.size(-1)
    dh = 2*(hbar-hbar.mean())/h.size(1)
    split = [sample_position(za,ha) for za,ha in zip(z.chunk(2),h.chunk(2),strict=True)]
    rows = []
    for k in sizes:
        zg,hg = z.reshape(-1,k,z.size(1)),h.reshape(-1,k,h.size(1))
        zm,hm = zg.mean(1),hg.mean(1)
        influence = (zm-zbar)@dz + (hm-hbar)@dh
        raw = sample_position(zg,hg)
        for method,estimate in (("sample",raw),("corrected",corrected_position(zg,hg))):
            if method == "sample":
                ce = uniform_ce(zm)
            else:
                a,b = (v.mean(1) for v in zg.chunk(2,dim=1))
                ce = 2*uniform_ce((a+b)*.5)-.5*(uniform_ce(a)+uniform_ce(b))
            delta = float(estimate.mean()-pop)
            rows.append(dict(batch=k, estimator=method, samples=n, independent_groups=len(estimate),
                             reference_excess=base, ordinary_reference_excess=float(sample_position(z,h))-math.log(z.size(-1)),
                             split_reference_abs=float(abs(split[0]-split[1])),
                             estimated_leak=delta, hidden_leak=float((estimate-ce).mean()-reference_hidden),
                             ce_leak=float(ce.mean()-reference_ce), residual_fraction=delta/base if base>1e-18 else None,
                             ordinary_predicted_leak=float(spread)*n/((n-1)*k),
                             batch_estimate_sd=float(estimate.std()),
                             paired_mc_se=float((estimate-influence).std()/math.sqrt(len(estimate)))))
    return rows


def empirical(net, moments, draw, count=MC_N, chunk=MC_CHUNK):
    center, variance = moments
    sd = variance.sqrt()
    if count % (2*chunk):
        raise ValueError("halves must contain complete chunks")
    rng = bridge.generator(827391+draw, center.device)
    sums = [{},{}]
    losses = [0.,0.]
    grads = [0.,0.]
    hs,zs = [],[]
    for start in range(0,count,chunk):
        side = int(start >= count//2)
        states = layer_forward(net,noise_chunk(center,sd,chunk,rng))
        for key,value in states.items():
            aggregate_layer(sums[side],key,value)
        z,h = states["logits"],states["pool"]
        loss = bridge.aux_loss(z,h,"noise-sep")
        grads[side] = grads[side] + old.flat_grad(loss,net)*(2*chunk/count)
        losses[side] = losses[side] + (loss.detach()-math.log(z.size(1)))*(2*chunk/count)
        hs.append(h.detach())
        zs.append(z.detach())
    truth = {k:finalize_layer(v,sums[1][k],count) for k,v in sums[0].items()}
    return truth, grads, losses, torch.cat(zs), torch.cat(hs)


@lru_cache(maxsize=32)
def covariance_groups(shape,device):
    dim = math.prod(shape)
    a,b = torch.triu_indices(dim,dim,1,device=device)
    groups = {"offdiag":(a,b)}
    if len(shape)==3:
        _,h,w = shape
        s,t = a % (h*w), b % (h*w)
        same_ch = (a//(h*w) == b//(h*w))
        neighbor = ((s//w-t//w).abs()+(s%w-t%w).abs())==1
        for label,mask in (("same_site_channels",s==t), ("neighbor_one_channel",same_ch&neighbor),
                           ("far_one_channel",same_ch&~neighbor), ("other_site_channels",~same_ch&(s!=t))):
            groups[label] = (a[mask],b[mask])
        groups["diagnostic_pairs"] = pair_indices(shape,device)
    return groups


def metric(name,group,predicted,observed,split):
    # split is half A minus half B. At full MC size the SE of an element is
    # approximately half of the RMS split difference.
    def rms(x):
        return x.square().mean().sqrt()
    p,e,s = predicted,observed,split
    values = torch.stack((p.mean(),e.mean(),rms(p),rms(e),rms(p-e),rms(s))).tolist()
    pm,em,pn,en,err,half = values
    return dict(statistic=name, group=group, elements=p.numel(), predicted_mean=pm, observed_mean=em,
                predicted_rms=pn, observed_rms=en, rmse=err,
                relative_rmse=err/en if en>1e-30 else None, split_rmse=half,
                split_relative_rmse=half/en if en>1e-30 else None)


def measure_moments(prediction, truth, shapes, edges):
    rows = []
    for key,(mu,cov) in prediction.items():
        obs = truth[key]
        for stat,actual,pred,diff in (
                ("mean",obs["mean"],mu,obs["split_mean"]),
                ("variance",obs["cov"].diagonal(),cov.diagonal(),obs["split_cov"].diagonal())):
            groups = {"all":slice(None)}
            if key in edges:
                groups.update(padded=edges[key],interior=~edges[key])
            for name,selection in groups.items():
                if actual[selection].numel():
                    rows.append(dict(layer=key, **metric(stat,name,pred[selection],actual[selection],diff[selection])))
        for group,(a,b) in covariance_groups(tuple(shapes[key]),mu.device).items():
            if a.numel():
                rows.append(dict(layer=key, **metric("covariance",group,cov[a,b],obs["cov"][a,b],obs["split_cov"][a,b])))
    return rows


@torch.no_grad()
def local_rows(net, truth, shapes, edges):
    rows, integrals = [],[]
    for i in range(1,len(net.convs)+1):
        pre,post = f"pre{i}",f"relu{i}"
        s = truth[pre]
        m,c = s["mean"],s["cov"]
        for label,refined in (("legacy",False),("pair_rule",True)):
            output = rectify_layer(m,c,shapes[post],refined)
            for row in measure_moments({post:output},truth,shapes,edges):
                rows.append(dict(path="local_relu", stage=label, **row))
        mean,var,gate = old.relu_moments(m,c.diagonal())
        for g,ix in (("all",slice(None)),("padded",edges[pre]),("interior",~edges[pre])):
            if gate[ix].numel():
                rows.append(dict(path="local_relu",stage="marginal",layer=pre,
                                 **metric("gate",g,gate[ix],s["gate"][ix],s["split_gate"][ix])))
        a,b = pair_indices(shapes[post],m.device)
        sd = torch.where(c.diagonal()>0,c.diagonal(),1.).sqrt()
        t = m/sd
        scale = sd[a]*sd[b]
        rho = c[a,b]/scale
        v8,v32 = (pair_correction(t[a],t[b],rho,scale,order) for order in (8,32))
        denom = (v32+gate[a]*gate[b]*c[a,b]).norm()
        integrals.append(dict(layer=post,pairs=a.numel(),max_abs=float((v8-v32).abs().max()),
                              relative_rms=float((v8-v32).norm()/denom.clamp_min(1e-30))))
    return rows,integrals


def pooled_components(values, shape):
    _,last = values["relu4"]
    _,pool = values["pool"]
    _,logits = values["logits"]
    sites = math.prod(shape[1:])
    diagonal = last.diagonal().mean()/sites
    pooled = pool.diagonal().mean()
    return dict(pool_variance=float(pooled), independent_sites_variance=float(diagonal),
                other_site_share=float(1-diagonal/pooled) if float(pooled)>0 else None,
                logit_variance=float(logits.diagonal().mean()))


def fixed_evaluation(net, moments, truth, grads, losses, stage, refine, shapes, edges):
    trace = {}
    p,s = propagate(net,moments,old.conv_identity(net,moments[0].shape),refine,trace)
    estimated = p + s
    gradient = old.flat_grad(estimated,net)
    real_grad = (grads[0]+grads[1])*.5
    real_loss = float((losses[0]+losses[1])*.5)
    excess = float(estimated.detach()) - math.log(net.head.out_features)
    trace = {k:(m.detach(),c.detach()) for k,(m,c) in trace.items()}
    empirical_trace = {k:(v["mean"],v["cov"]) for k,v in truth.items()}
    with torch.no_grad():
        ep,es = old.readout_terms(net.head,*empirical_trace["pool"])
        oracle = float(ep+es)-math.log(net.head.out_features)
        measured = measure_moments(trace,truth,shapes,edges)
        obs_pool = pooled_components(empirical_trace,shapes["relu4"])
        pred_pool = pooled_components(trace,shapes["relu4"])
        lm,lc = pool_moments(*empirical_trace["relu4"],shapes["relu4"])
        pool_defect = float((lc-empirical_trace["pool"][1]).abs().max())
        readout_defect = float((net.head.weight @ lc @ net.head.weight.T-empirical_trace["logits"][1]).abs().max())
    fixed = dict(stage=stage, observed_excess=real_loss, estimated_excess=excess,
                 penalty_ratio=excess/real_loss, position_excess=float(p.detach())-math.log(net.head.out_features),
                 spread=float(s.detach()), empirical_position_excess=float(ep)-math.log(net.head.out_features),
                 empirical_spread=float(es), empirical_moments_ce_ratio=oracle/real_loss,
                 gradient_norm=float(real_grad.norm()), estimated_gradient_norm=float(gradient.norm()),
                 gradient_norm_ratio=float(gradient.norm()/real_grad.norm()), gradient_cosine=cosine(gradient,real_grad),
                 half_gradient_cosine=cosine(*grads), half_loss_relative=float(abs(losses[0]-losses[1]))/real_loss,
                 exact_pool_max_abs=pool_defect, exact_head_max_abs=readout_defect,
                 **{"mc_"+k:v for k,v in obs_pool.items()}, **{"model_"+k:v for k,v in pred_pool.items()})
    return [dict(path="propagated",stage=stage,**r) for r in measured],fixed


GROUP_KEYS={
    "layers":("n","condition","weights","path","stage","layer","statistic","group"),
    "precision_layers":("n","condition","weights","samples","path","stage","layer","statistic","group"),
    "precision_activity":("n","condition","weights","samples"),
    "fixed_weights":("n","condition","weights","stage"),
    "leakage":("n","condition","weights","batch","estimator"),
    "quadrature":("n","condition","weights","layer"),
    "input_moments":("n","condition")}


NAMES={"P":"P","half_center":"中心 ½P","zero_center":"中心 0","scalar_center":"中心を定数",
       "quarter_var":"分散 ¼P","zero_var":"分散 0","original":"標準ガウス"}


def numbers(row, key="mean"):
    return tuple(float(row[k]) if row[k] not in ("",None) else math.nan for k in (key,"lower95","upper95"))


def formatted(values,dec=2,scale=1.,sign=False):
    if not all(math.isfinite(v) for v in values):
        return "算出不可"
    if sign and scale==1.:
        # Retain the side of zero/the equivalence boundary for near-boundary intervals.
        while dec<6 and any(1e-9<abs(v-cut)<.5*10**(-dec) for v in values[1:] for cut in (0.,-.2,.2)):
            dec+=1
    spec=f"{'+' if sign else ''}.{dec}f"
    m,l,h=(format(v*scale,spec).replace("-","−") for v in values)
    return f"{m}［{l}, {h}］"


class ReportData:
    def __init__(self):
        self.comp={(int(r["n"]),r["left_condition"],r["left_arm"],r["right_condition"],r["right_arm"]):
                   numbers(r,"mean_pp") for r in read_csv(OUT/"comparisons.csv")}
        self.acc={(int(r["n"]),r["condition"],r["arm"]):numbers(r,"mean_acc_percent")
                  for r in read_csv(OUT/"accuracy.csv")}
        self.summaries={}
        for name in ("layers", "fixed_weights"):
            keys = GROUP_KEYS[name]
            rows=read_csv(OUT/(name+"_summary.csv"))
            self.summaries[name]={tuple(r[key] for key in keys)+(r["measurement"],):
                                  numbers(r) for r in rows if r["mean"]!=""}
        self.order=get_json(ROOT/"configs/bridge/cnn_next/layer_ranking.json")["order"]

    def delta(self,k,a,b="base",n=1000,j=None):
        return self.comp[n,k,a,j or k,b]

    def value(self,k,a,b="base",n=1000,j=None,dec=2):
        return formatted(self.delta(k,a,b,n,j),dec,sign=True)

    def fixed(self,k,w,s,metric):
        return self.summaries["fixed_weights"]["1000",k,w,s,metric]

    def layers(self,k,w,path,stage,layer,stat,group,measure="relative_rmse"):
        return self.summaries["layers"]["1000",k,w,path,stage,layer,stat,group,measure]

    def leak(self,n,k,w,batch,est,measure):
        return self.summaries["leakage"][str(n),k,w,str(batch),est,measure]


def render_figure(data):
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.ticker import MaxNLocator
    family=os.environ.get("UNIVERSUM_FONT", font_manager.FontProperties(fname=font_manager.findfont("Noto Sans CJK JP")).get_name())
    flags={"font.family":family,"font.size":14,"axes.titlesize":17,"axes.labelsize":14,
           "xtick.labelsize":13,"ytick.labelsize":13,"legend.fontsize":12,
           "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":True,
           "axes.edgecolor":"#8a979c","text.color":"#182a34","axes.labelcolor":"#253d49"}
    navy,teal,orange="#254e70","#007d71","#b24a1e"
    def plot_point(ax,v,y,color,marker):
        m,lo,hi=v
        if not all(math.isfinite(x) for x in v):
            return
        ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=marker,color=color,lw=1.7,ms=6.3,capsize=3)
    with plt.rc_context(flags), warnings.catch_warnings():
        warnings.simplefilter("always")
        fig,axes=plt.subplots(2,2,figsize=(14.6,10.2),layout="constrained")
        fig.set_constrained_layout_pads(w_pad=.18,h_pad=.14,wspace=.08,hspace=.11)
        ax=axes[0,0]
        laws=("zero_center","half_center","P","scalar_center","quarter_var","zero_var","original")
        for i,k in enumerate(laws):
            for shift,a,color,marker in ((-.15,"sample",navy,"o"),(.15,"population",teal,"s")):
                plot_point(ax,data.delta(k,a),i+shift,color,marker)
        ax.set_yticks(range(len(laws)),[NAMES[k] for k in laws])
        ax.invert_yaxis()
        ax.axvline(0,color="#697a83",ls="--",lw=1)
        for name,c,m in (("標本位置 50枚",navy,"o"),("母位置推定 3,200枚",teal,"s")):
            ax.plot([],[],marker=m,lw=1.5,color=c,label=name)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
        ax.set(xlabel="補助なしからの正答率差（pp）",title="入力の中心と分散を変えた位置の利得")
        ax=axes[0,1]
        for stage,label,color,marker in (("legacy","既存式",navy,"o"),("all_pair","全層の対補正",teal,"s")):
            seq=[data.layers("P","noise","propagated",stage,f"relu{i}","covariance","diagnostic_pairs")
                 for i in range(1,5)]
            m,lo,hi=np.asarray(seq).T*100
            ax.errorbar(np.arange(1,5),m,yerr=[m-lo,hi-m],fmt=marker+"-",lw=2,ms=6,capsize=4,
                        color=color,label=label)
        ax.set(xticks=[1,2,3,4],xlabel="畳み込み層",ylabel="共分散の相対二乗平均平方根誤差（%）",
               title="P のノイズ学習後に層を伝わる共分散誤差")
        ax.legend(loc="best",frameon=False)
        ax=axes[1,0]
        labels=["既存式",f"第{data.order[0]}層を補正","全層を補正"]
        for i,stage in enumerate(STAGES):
            for shift,k,color,marker in ((-.13,"original",navy,"o"),(.13,"P",orange,"D")):
                plot_point(ax,data.fixed(k,"noise",stage,"penalty_ratio"),i+shift,color,marker)
        ax.set_yticks(range(3),labels)
        ax.set_ylim(2.55,-.55)
        ax.axvline(1,color="#697a83",ls="--",lw=1)
        ax.set(xlabel="式の罰 ÷ ノイズ標本の罰",title="固定したノイズ学習後の重みでの罰")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax=axes[1,1]
        for i,stage in enumerate(STAGES):
            for shift,k,color,marker in ((-.13,"original",navy,"o"),(.13,"P",orange,"D")):
                plot_point(ax,data.delta(k,stage,"noise"),i+shift,color,marker)
        ax.axvspan(-.2,.2,color="#e0eee7",zorder=-3)
        ax.axvline(0,color="#697a83",ls="--",lw=1)
        ax.set_yticks(range(3),labels)
        ax.set_ylim(2.55,-.55)
        ax.set(xlabel="式 − ノイズ学習の正答率差（pp）",title="各式で学び直した最終正答率")
        for panel in axes[1]:
            for lab,col,mark in (("標準ガウス",navy,"o"),("P",orange,"D")):
                panel.plot([],[],marker=mark,lw=1.5,color=col,label=lab)
            panel.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
        for panel in axes.flatten():
            panel.grid(axis="x" if panel!=axes[0,1] else "y",color="#d6dfe2",lw=.7,zorder=-5)
            panel.set_axisbelow(True)
        fig.suptitle("CIFAR-10　訓練1,000枚・6抽出の平均と95%区間",fontsize=20)
        fig.canvas.draw()
        return fig


def layout(net, in_shape):
    shapes, edges = {}, {}
    for i, layer in enumerate(net.convs, 1):
        sizes = []
        touches = []
        for n,s,p,k in zip(in_shape[-2:],layer.stride,layer.padding,layer.kernel_size,strict=True):
            size = (n+2*p-k)//s+1
            coords = torch.arange(size, device=layer.weight.device)*s-p
            sizes.append(size)
            touches.append((coords < 0) | (coords+k > n))
        in_shape = (layer.out_channels,*sizes)
        padded = (touches[0][:,None] | touches[1]).expand(in_shape).reshape(-1)
        for prefix in ("pre","relu"):
            key = f"{prefix}{i}"
            shapes[key], edges[key] = in_shape, padded
    shapes["pool"], shapes["logits"] = (net.head.in_features,), (net.head.out_features,)
    return shapes, edges


@torch.no_grad()
def precision(net, center, var, draw, name, counts, rank):
    device = center.device
    chunk = 1000
    shapes,edges=layout(net,center.shape)
    predictions={}
    basis=old.conv_identity(net,center.shape)
    for stage,sel in (("legacy",()),("top_pair",rank[:1]),("all_pair",rank)):
        trace={}
        propagate(net,(center,var),basis,sel,trace)
        predictions[stage]={k:trace[k] for k in ("pre4","relu4","pool","logits")}
    del trace,basis
    cumulative,halves,rows,activity={},{},[],[]
    rng=bridge.generator(1272913+draw,device)
    sd=var.sqrt()
    for end in range(chunk,max(counts)+1,chunk):
        h=noise_chunk(center,sd,chunk,rng)
        for conv in net.convs:
            pre=conv(h)
            h=pre.relu()
        pool=h.mean((2,3))
        for key,values in (("pre4",pre.flatten(1)),("relu4",h.flatten(1)),("pool",pool),("logits",net.head(pool))):
            aggregate_layer(cumulative,key,values)
        if 2*end in counts:
            halves[2*end]={k:tuple(t.clone() if t is not None else None for t in parts)
                           for k,parts in cumulative.items()}
        if end not in counts:
            continue
        first=halves.pop(end)
        truth={}
        for k,parts in cumulative.items():
            second=tuple(a-b if a is not None else None for a,b in zip(parts,first[k],strict=True))
            truth[k]=finalize_layer(first[k],second,end)
        meta=dict(n=1000,condition=name,weights="noise",draw=draw,seed=1,samples=end)
        ai,bi=pair_indices(shapes["relu4"],device)
        gate_counts=cumulative["pre4"][2]
        no_joint=(cumulative["relu4"][1][ai,bi]==0)
        activity.append(dict(**meta,units=gate_counts.numel(),pairs=ai.numel(),
                             never_open_units=int((gate_counts==0).sum()),
                             never_joint_pairs=int(no_joint.sum()),
                             never_open_fraction=float((gate_counts==0).double().mean()),
                             never_joint_fraction=float(no_joint.double().mean())))
        for stage,trace4 in predictions.items():
            for r in measure_moments(trace4,truth,shapes,edges):
                rows.append(dict(**meta,path="propagated",stage=stage,**r))
        s=truth["pre4"]
        for stage,do_refine in (("legacy",False),("pair_rule",True)):
            pred=rectify_layer(s["mean"],s["cov"],shapes["relu4"],do_refine)
            for r in measure_moments({"relu4":pred},truth,shapes,edges):
                rows.append(dict(**meta,path="local_relu",stage=stage,**r))
        gate=old.relu_moments(s["mean"],s["cov"].diagonal())[2]
        rows.append(dict(**meta,path="local_relu",stage="marginal",layer="pre4",
                         **metric("gate","all",gate,s["gate"],s["split_gate"])))

    return {"precision_layers": rows, "precision_activity": activity}
