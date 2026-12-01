# utils/metrics_seg.py
import torch

@torch.no_grad()
def pixel_acc(logits, target, ignore_index=255):
    """
    logits: (B,C,H,W)
    target: (B,H,W)
    """
    pred = logits.argmax(dim=1)
    valid = (target != ignore_index)
    total = valid.sum().clamp(min=1)
    correct = (pred[valid] == target[valid]).sum()
    return (correct.float() / total.float()).item()


@torch.no_grad()
def miou_from_confmat(confmat):
    """
    confmat: (C,C) where rows=gt, cols=pred
    returns: mean IoU over classes with valid union
    """
    # IoU_c = TP / (TP + FP + FN)
    tp = torch.diag(confmat)
    fp = confmat.sum(dim=0) - tp
    fn = confmat.sum(dim=1) - tp
    denom = tp + fp + fn
    valid = denom > 0
    iou = torch.zeros_like(tp, dtype=torch.float32)
    iou[valid] = tp[valid].float() / denom[valid].float()
    if valid.any():
        return iou[valid].mean().item()
    return 0.0


@torch.no_grad()
def update_confmat(confmat, logits, target, num_classes, ignore_index=255):
    """
    confmat: (C,C) on CPU
    logits : (B,C,H,W)
    target : (B,H,W)
    """
    pred = logits.argmax(dim=1)  # (B,H,W)
    valid = (target != ignore_index)

    t = target[valid].view(-1)
    p = pred[valid].view(-1)

    # also ignore invalid targets (safety)
    keep = (t >= 0) & (t < num_classes)
    t = t[keep]
    p = p[keep]

    k = (t * num_classes + p).to(torch.int64)
    binc = torch.bincount(k, minlength=num_classes * num_classes).cpu()
    confmat += binc.view(num_classes, num_classes)
    return confmat
