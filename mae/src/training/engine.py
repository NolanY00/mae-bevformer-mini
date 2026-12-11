import time
import torch


def train_epoch(model, loader, optimizer, scheduler, scaler, device, amp_mode, dtype,
                accum_steps, grad_clip, fixed_mask_seed=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    gen = None if fixed_mask_seed is None else torch.Generator(device=device).manual_seed(fixed_mask_seed)
    n, loss_total, group_n, updates, skipped, last_grad = 0, 0., 0, 0, 0, None
    for i, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp_mode != 'off'):
            loss, _, _ = model(images, generator=gen)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at batch {i}')
        b = images.shape[0]
        # Accumulate sample SUMS, divide gradients by actual group size, including tail batches.
        scaler.scale(loss * b).backward()
        loss_total += loss.detach().item() * b
        n += b
        group_n += b
        if (i + 1) % accum_steps == 0 or i + 1 == len(loader):
            scaler.unscale_(optimizer)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(group_n)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=not scaler.is_enabled())
            if not torch.isfinite(norm):
                # GradScaler usually observes the overflow; an infinite aggregate norm can
                # also occur with individually finite gradients. Explicitly skip either case.
                if not scaler.is_enabled():
                    raise FloatingPointError('Nonfinite gradient norm')
                scaler.update(new_scale=max(scaler.get_scale() / 2, 1.0))
                skipped += 1
            else:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                updates += 1
                last_grad = norm.item()
            optimizer.zero_grad(set_to_none=True)
            group_n = 0
    if not n or not updates:
        raise RuntimeError('No successful optimizer updates')
    return {'train_loss': loss_total / n, 'optimizer_updates': updates, 'skipped_updates': skipped, 'grad_norm_last': last_grad}
