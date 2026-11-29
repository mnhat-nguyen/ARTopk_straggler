"""
train_artopk.py  --  ResNet101 on CIFAR-10 with AR-TopK + comm straggler injection

Communication:   Manual all_reduce (same as ARTopk baseline). StragglerInjector
                 (tc mode) called once per step before dist.all_reduce.
Metrics:         Tinker JSON schema written to config.results_dir/metrics.json.

Launch (run on each node):
    torchrun --nproc_per_node=1 --nnodes=4 --node_rank=N \
             --master_addr=192.168.0.11 --master_port=20015 \
             --rdzv_backend=static --rdzv_endpoint=192.168.0.11:20015 \
             train_artopk.py
"""
import os
import sys
import time
import json
import numpy as np

import torch
import torch.nn as nn
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config             import ARTopkConfig
from straggler_injector import StragglerInjector
import flexible_compression.miscellaneous.datapartitioner as dp


# ─────────────────────────────────────────────────────────────────────────────
# Model — ResNet101 with CIFAR stem (3×3 conv1, no maxpool)
# ─────────────────────────────────────────────────────────────────────────────

def build_model(num_classes=10):
    import torchvision.models as tv
    model = tv.resnet101(weights=None, num_classes=num_classes)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Data — reuse ARTopk's existing CIFAR-10 partitioner
# ─────────────────────────────────────────────────────────────────────────────

class _DPArgs:
    """Minimal args object for ARTopk's DataPartitioner."""
    def __init__(self, config, rank, world_size):
        self.dir        = config.data_root + '/'
        self.rank       = rank
        self.world_size = world_size
        self.bsz        = config.batch_size
        self.test_bsz   = config.test_batch
        self.seed       = config.seed


# ─────────────────────────────────────────────────────────────────────────────
# Training / evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device,
                epoch, config, injector, rank, world_size):
    model.train()
    total_loss = correct = total = 0
    step_times = []

    for i, (inputs, targets) in enumerate(loader):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        t_step = time.perf_counter()

        optimizer.zero_grad()
        outputs = model(inputs)
        loss    = criterion(outputs, targets)
        loss.backward()

        # Concat all gradients into one flat tensor (ARTopk baseline pattern)
        grad_vec = torch.cat([p.grad.data.contiguous().view(-1)
                              for p in model.parameters()])

        # Inject comm straggler before all_reduce
        if injector is not None:
            injector.inject()

        dist.all_reduce(tensor=grad_vec, op=dist.ReduceOp.SUM, async_op=False)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

        grad_vec.div_(world_size)

        # Scatter reduced grads back to parameters
        offset = 0
        for p in model.parameters():
            numel = p.numel()
            p.grad.data = grad_vec[offset:offset + numel].reshape(p.shape)
            offset += numel

        optimizer.step()

        step_times.append((time.perf_counter() - t_step) * 1000.0)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total   += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if i % config.log_interval == 0 and rank == 0:
            tc_suffix = ""
            if injector is not None and injector.inject_tc:
                rate  = injector._slow_rate if injector.is_slow else injector._fast_rate
                state = "SLOW" if injector.is_slow else "fast"
                tc_suffix = f" | tc={rate}({state})"
            print(f"Epoch {epoch:>3d} | Batch {i:>4d}/{len(loader)} | "
                  f"Loss {loss.item():.4f}{tc_suffix}", flush=True)

    p50, p95, p99 = np.percentile(step_times, [50, 95, 99])
    return total_loss / len(loader), 100.0 * correct / total, p50, p95, p99


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for inputs, targets in loader:
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss    = criterion(outputs, targets)
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total   += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return total_loss / len(loader), 100.0 * correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    config = ARTopkConfig()

    rank       = int(os.environ.get('RANK',       0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    if world_size > 1:
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    if rank == 0:
        print(f"[ARTopK] rank={rank}/{world_size} | "
              f"model={config.model} dataset={config.dataset} "
              f"epochs={config.epochs} batch={config.batch_size} lr={config.lr}",
              flush=True)

    # ── Communication straggler ───────────────────────────────────────────────
    injector = None
    is_target = (config.sleep_target_rank == -1
                 or rank == config.sleep_target_rank)
    if (config.inject_tc or config.inject_sleep) and is_target:
        import shutil
        tc_available = shutil.which('tc') is not None
        use_tc = config.inject_tc and tc_available
        if config.inject_tc and not tc_available:
            print("[straggler] WARNING: tc not found, falling back to sleep mode", flush=True)

        effective_seed = (
            config.sleep_seed + rank
            if config.sleep_target_rank == -1
            else config.sleep_seed
        )
        injector = StragglerInjector(
            prob_on=config.sleep_prob_on,
            prob_off=config.sleep_prob_off,
            check_interval=config.sleep_check_interval,
            start_after=config.sleep_start_after,
            duration_ratio=config.sleep_duration_ratio,
            seed=effective_seed,
            inject_tc=use_tc,
            iface=config.tc_interface,
            throttle_dst_ip=config.throttle_dst_ip,
            bandwidth_max=config.tc_bandwidth_max,
            bandwidth_ratios=config.tc_bandwidth_ratios,
        )
        mode = "tc bandwidth control" if use_tc else "sleep injection"
        print(f"[straggler] {mode} ENABLED on rank {rank} -- "
              f"prob_on={config.sleep_prob_on} prob_off={config.sleep_prob_off}",
              flush=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    num_classes = 10 if config.dataset == 'cifar10' else 100
    model = build_model(num_classes=num_classes).to(device)

    # Broadcast initial weights from rank 0
    if world_size > 1:
        for param in model.parameters():
            dist.broadcast(tensor=param.data, src=0)

    # ── Data ──────────────────────────────────────────────────────────────────
    os.makedirs(config.data_root, exist_ok=True)
    dp_args = _DPArgs(config, rank, world_size)
    dataset_obj = dp.Dataset(dataset_name=config.dataset, args=dp_args)
    train_loader = dataset_obj.get_trainloader()
    test_loader  = dataset_obj.get_testloader()

    if rank == 0:
        print(f"Train batches: {len(train_loader)}  "
              f"Test batches: {len(test_loader)}", flush=True)

    # ── Optimizer / scheduler ─────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    if config.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=config.gamma
        )

    # ── Metrics ───────────────────────────────────────────────────────────────
    os.makedirs(config.results_dir, exist_ok=True)
    metrics            = []
    cumulative_train_s = 0.0

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(config.epochs):
        epoch_t0 = time.perf_counter()
        train_loss, train_acc, p50, p95, p99 = train_epoch(
            model, train_loader, optimizer, criterion,
            device, epoch, config, injector, rank, world_size,
        )
        cumulative_train_s += time.perf_counter() - epoch_t0

        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        metrics.append({
            'epoch':              epoch,
            'cumulative_train_s': round(cumulative_train_s, 3),
            'train_loss':         round(train_loss, 6),
            'train_acc':          round(train_acc,  4),
            'test_loss':          round(test_loss,  6),
            'test_acc':           round(test_acc,   4),
            'p50_ms':             round(p50, 2),
            'p95_ms':             round(p95, 2),
            'p99_ms':             round(p99, 2),
        })

        if rank == 0:
            print(f"── Epoch {epoch:>3d} summary  "
                  f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
                  f"test_loss={test_loss:.4f}  test_acc={test_acc:.2f}%  "
                  f"lr={scheduler.get_last_lr()[0]:.5f}  "
                  f"total_train_time={cumulative_train_s:.1f}s  "
                  f"P50={p50:.1f}ms P95={p95:.1f}ms P99={p99:.1f}ms",
                  flush=True)
            with open(os.path.join(config.results_dir, 'artopk_metrics.json'), 'w') as f:
                json.dump(metrics, f, indent=2)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
