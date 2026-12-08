from typing import Tuple


def early_stopping(
    val_losses: list[float], patience: int, min_delta: float
) -> Tuple[int, int]:
    best_epoch = 0
    best_epoch_loss = val_losses[0]
    cnt = 0

    for i in range(1, len(val_losses)):
        current_epoch_loss = val_losses[i]
        # 有效改善
        if best_epoch_loss - current_epoch_loss > min_delta:
            cnt = 0
            best_epoch_loss = current_epoch_loss
            best_epoch = i
        else:
            cnt += 1

        if cnt >= patience:
            return i, best_epoch
    return len(val_losses) - 1, best_epoch
