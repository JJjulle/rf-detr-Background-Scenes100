# ------------------------------------------------------------------------
# LW-DETR
# Copyright (c) 2024 Baidu. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Conditional DETR
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Utilities for bounding box manipulation and GIoU.
"""
import torch
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w.clamp(min=0.0)), (y_c - 0.5 * h.clamp(min=0.0)),
         (x_c + 0.5 * w.clamp(min=0.0)), (y_c + 0.5 * h.clamp(min=0.0))]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / area


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)


def siou_loss(boxes1: torch.Tensor, boxes2: torch.Tensor, theta: float = 4.0, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute SIoU (Scylla IoU) loss between paired boxes.
    
    SIoU Loss from "SIoU Loss: More Powerful Learning for Bounding Box Regression"
    https://arxiv.org/abs/2205.12740
    
    The loss incorporates four components:
    1. IoU loss
    2. Angle cost (direction-aware penalty)
    3. Distance cost (incorporating angle)
    4. Shape cost
    
    Args:
        boxes1: Predicted boxes in (x1, y1, x2, y2) format, shape [N, 4]
        boxes2: Target boxes in (x1, y1, x2, y2) format, shape [N, 4]
        theta: Hyperparameter controlling shape cost sensitivity (default: 4)
        eps: Small value for numerical stability
        
    Returns:
        SIoU loss for each box pair, shape [N]
    """
    boxes1 = boxes1.float()
    boxes2 = boxes2.float()
    
    w1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=eps)
    h1 = (boxes1[:, 3] - boxes1[:, 1]).clamp(min=eps)
    w2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=eps)
    h2 = (boxes2[:, 3] - boxes2[:, 1]).clamp(min=eps)
    
    cx1 = (boxes1[:, 0] + boxes1[:, 2]) / 2
    cy1 = (boxes1[:, 1] + boxes1[:, 3]) / 2
    cx2 = (boxes2[:, 0] + boxes2[:, 2]) / 2
    cy2 = (boxes2[:, 1] + boxes2[:, 3]) / 2
    
    inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])
    
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h
    
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area
    
    iou = inter_area / union_area.clamp(min=eps)
    
    enclose_x1 = torch.min(boxes1[:, 0], boxes2[:, 0])
    enclose_y1 = torch.min(boxes1[:, 1], boxes2[:, 1])
    enclose_x2 = torch.max(boxes1[:, 2], boxes2[:, 2])
    enclose_y2 = torch.max(boxes1[:, 3], boxes2[:, 3])
    
    cw = (enclose_x2 - enclose_x1).clamp(min=eps)
    ch = (enclose_y2 - enclose_y1).clamp(min=eps)
    
    dx = cx2 - cx1
    dy = cy2 - cy1
    sigma = torch.sqrt(dx ** 2 + dy ** 2 + eps)
    
    sin_alpha = (dy.abs() / sigma).clamp(min=0, max=1 - eps)
    angle = torch.arcsin(sin_alpha)
    angle_cost = 1 - 2 * torch.sin(angle - torch.pi / 4) ** 2
    
    gamma = 2 - angle_cost
    rho_x = (dx / cw) ** 2
    rho_y = (dy / ch) ** 2
    distance_cost = (1 - torch.exp(-gamma * rho_x)) + (1 - torch.exp(-gamma * rho_y))
    
    omega_w = (w1 - w2).abs() / torch.max(w1, w2).clamp(min=eps)
    omega_h = (h1 - h2).abs() / torch.max(h1, h2).clamp(min=eps)
    shape_cost = (1 - torch.exp(-omega_w)) ** theta + (1 - torch.exp(-omega_h)) ** theta
    
    siou = 1 - iou + (distance_cost + shape_cost) / 2
    
    return siou


def siou_cost(boxes1: torch.Tensor, boxes2: torch.Tensor, theta: float = 4.0, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute pairwise SIoU cost matrix between two sets of boxes.
    Used for Hungarian matching.
    
    Args:
        boxes1: Boxes in (x1, y1, x2, y2) format, shape [N, 4]
        boxes2: Boxes in (x1, y1, x2, y2) format, shape [M, 4]
        theta: Hyperparameter controlling shape cost sensitivity (default: 4)
        eps: Small value for numerical stability
        
    Returns:
        SIoU cost matrix of shape [N, M]
    """
    boxes1 = boxes1.float()
    boxes2 = boxes2.float()
    
    N = boxes1.shape[0]
    M = boxes2.shape[0]
    
    boxes1_exp = boxes1.unsqueeze(1).expand(N, M, 4)
    boxes2_exp = boxes2.unsqueeze(0).expand(N, M, 4)
    
    w1 = (boxes1_exp[..., 2] - boxes1_exp[..., 0]).clamp(min=eps)
    h1 = (boxes1_exp[..., 3] - boxes1_exp[..., 1]).clamp(min=eps)
    w2 = (boxes2_exp[..., 2] - boxes2_exp[..., 0]).clamp(min=eps)
    h2 = (boxes2_exp[..., 3] - boxes2_exp[..., 1]).clamp(min=eps)
    
    cx1 = (boxes1_exp[..., 0] + boxes1_exp[..., 2]) / 2
    cy1 = (boxes1_exp[..., 1] + boxes1_exp[..., 3]) / 2
    cx2 = (boxes2_exp[..., 0] + boxes2_exp[..., 2]) / 2
    cy2 = (boxes2_exp[..., 1] + boxes2_exp[..., 3]) / 2
    
    inter_x1 = torch.max(boxes1_exp[..., 0], boxes2_exp[..., 0])
    inter_y1 = torch.max(boxes1_exp[..., 1], boxes2_exp[..., 1])
    inter_x2 = torch.min(boxes1_exp[..., 2], boxes2_exp[..., 2])
    inter_y2 = torch.min(boxes1_exp[..., 3], boxes2_exp[..., 3])
    
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h
    
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area
    
    iou = inter_area / union_area.clamp(min=eps)
    
    enclose_x1 = torch.min(boxes1_exp[..., 0], boxes2_exp[..., 0])
    enclose_y1 = torch.min(boxes1_exp[..., 1], boxes2_exp[..., 1])
    enclose_x2 = torch.max(boxes1_exp[..., 2], boxes2_exp[..., 2])
    enclose_y2 = torch.max(boxes1_exp[..., 3], boxes2_exp[..., 3])
    
    cw = (enclose_x2 - enclose_x1).clamp(min=eps)
    ch = (enclose_y2 - enclose_y1).clamp(min=eps)
    
    dx = cx2 - cx1
    dy = cy2 - cy1
    sigma = torch.sqrt(dx ** 2 + dy ** 2 + eps)
    
    sin_alpha = (dy.abs() / sigma).clamp(min=0, max=1 - eps)
    angle = torch.arcsin(sin_alpha)
    angle_cost = 1 - 2 * torch.sin(angle - torch.pi / 4) ** 2
    
    gamma = 2 - angle_cost
    rho_x = (dx / cw) ** 2
    rho_y = (dy / ch) ** 2
    distance_cost = (1 - torch.exp(-gamma * rho_x)) + (1 - torch.exp(-gamma * rho_y))
    
    omega_w = (w1 - w2).abs() / torch.max(w1, w2).clamp(min=eps)
    omega_h = (h1 - h2).abs() / torch.max(h1, h2).clamp(min=eps)
    shape_cost = (1 - torch.exp(-omega_w)) ** theta + (1 - torch.exp(-omega_h)) ** theta
    
    siou_val = iou - (distance_cost + shape_cost) / 2
    
    return siou_val
