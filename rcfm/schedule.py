import math


def early_stop_update(progress, loss, epoch, patience):
    improved = loss < progress["best_val"]
    if improved:
        progress.update(best_val=loss, best_epoch=epoch, bad_epochs=0)
    elif epoch > 1:
        progress["bad_epochs"] += 1
    return (improved, progress["bad_epochs"] >= patience)


def learning_rate(optimizer, step, per_epoch, epochs):
    if step < per_epoch:
        factor = (step + 1) / per_epoch
    else:
        factor = 0.5 * (
            1
            + math.cos(math.pi * (step - per_epoch) / max((epochs - 1) * per_epoch, 1))
        )
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * factor
