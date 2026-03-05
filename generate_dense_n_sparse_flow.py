# -*- coding: utf-8 -*-
"""
minimal_sparse_flow.py

功能：
输入两张RGB图片的path，计算它们之间的稠密光流，
然后做 Edge + colorpair 一致性筛选，得到更准确的稀疏对应光流。

P.S. 直接从 util.py 导入现成函数。
"""

import os
import sys
import torch
import cv2
import numpy as np
import warnings
from typing import Tuple, Optional
import torch.nn.functional as F

sys.path.append(r"C:\Users\69516\OneDrive\research\zero-shot-6D-pose\NeuFlow_v2")

# try:
#     sys.path.append(r"C:\Users\69516\OneDrive\research\zero-shot-6D-pose\NeuFlow_v2")
#     sys.path.append(r"C:\Users\69516\OneDrive\research\zero-shot-6D-pose\zero-shot-6D-pose")
# except Exception as e:
#     print(f"Warning: Could not add sys.path entries. Ensure modules are in your PYTHONPATH. Error: {e}")


from NeuFlow.neuflow import NeuFlow
from NeuFlow.backbone_v7 import ConvBlock

def fuse_conv_and_bn(conv, bn):
    fusedconv = (torch.nn.Conv2d(conv.in_channels, conv.out_channels,
                                 kernel_size=conv.kernel_size, stride=conv.stride,
                                 padding=conv.padding, dilation=conv.dilation,
                                 groups=conv.groups, bias=True)
                 .requires_grad_(False).to(conv.weight.device))
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))
    b_conv = torch.zeros(conv.weight.shape[0], device=conv.weight.device) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
    return fusedconv

def load_neuflow(image_hw=(720, 1280), device="cuda", fuse_bn=True, use_half=True):
    H, W = image_hw
    model = NeuFlow.from_pretrained("Study-is-happy/neuflow-v2").to(device)

    if fuse_bn:
        for m in model.modules():
            if isinstance(m, ConvBlock):
                m.conv1 = fuse_conv_and_bn(m.conv1, m.norm1)
                m.conv2 = fuse_conv_and_bn(m.conv2, m.norm2)
                delattr(m, "norm1")
                delattr(m, "norm2")
                m.forward = m.forward_fuse

    model.eval()
    if use_half:
        model.half()

    model.init_bhwd(1, H, W, device)
    return model, (H, W)

def infer_flow(model: torch.nn.Module, img0_t: torch.Tensor, img1_t: torch.Tensor, 
               HW: tuple, use_half: bool = True) -> torch.Tensor:
    """Performs optical flow inference using a NeuFlow model with tensor inputs.

    This function takes raw image tensors, preprocesses them for the NeuFlow
    model (resize, permute, type conversion), runs inference, and returns the
    resulting flow field as a tensor.

    Args:
        model (torch.nn.Module): The pre-trained NeuFlow model.
        img0_t (torch.Tensor): The first image (frame 1) as a tensor of shape
            (H, W, C), in BGR channel order, and on the target device.
        img1_t (torch.Tensor): The second image (frame 2), same format as img0_t.
        HW (tuple): The target (Height, Width) to resize images to for the model.
        use_half (bool): Whether to use half-precision (FP16) for inference.

    Returns:
        torch.Tensor: The predicted flow field of shape (H, W, 2) on the same device.
    """
    # The model expects input of shape (B, C, H, W) and in float/half precision.
    # The input tensor is (H_orig, W_orig, C) in uint8.

    # Preprocess image 0: permute, add batch dim, cast to float, and resize
    im0 = img0_t.permute(2, 0, 1).unsqueeze(0).float()
    im0 = F.interpolate(im0, size=HW, mode='bilinear', align_corners=False)
    if use_half:
        im0 = im0.half()

    # Preprocess image 1
    im1 = img1_t.permute(2, 0, 1).unsqueeze(0).float()
    im1 = F.interpolate(im1, size=HW, mode='bilinear', align_corners=False)
    if use_half:
        im1 = im1.half()
    
    print("=" * 30)
    print(f"PyTorch 觉得 CUDA 可用吗? -> {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"当前 CUDA 设备: {torch.cuda.get_device_name(0)}")

    # 检查模型和数据是否真的在 GPU 上
    print(f"模型 (model) 所在的设备: {next(model.parameters()).device}")
    print(f"图像 (im0) 所在的设备: {im0.device}")
    print(f"图像 (im1) 所在的设备: {im1.device}")
    print("=" * 30)
    with torch.no_grad():
        # model returns a list of flows at different scales; [-1] is the final one
        flow_2hw = model(im0, im1)[-1][0] # Shape (2, H, W)
        _ = 0
    print("after model inference")    
    # Permute to (H, W, 2) for consistency with other functions
    flow_hwc = flow_2hw.permute(1, 2, 0).contiguous().float() 
    return flow_hwc

@torch.no_grad()
def build_mask_select_global(
    img1_bgr_t: torch.Tensor,    # (H,W,3) uint8 on device
    img2_bgr_t: torch.Tensor,    # (H,W,3) uint8 on device
    flow12_hw2_t: torch.Tensor,  # (H,W,2) float on device
    *,
    mask1_hw_t: torch.Tensor | None = None,  # (H,W) uint8/bool on device, optional
    mask2_hw_t: torch.Tensor | None = None,  # (H,W) uint8/bool on device, optional
    magnitude_ratio: float = 0,
    nn_radius_px: int = 3,
    sim_thresh: float = 0.60,
    sobel_kernel_size: int = 3,
    early_stop_before_nms: bool = False,          # NEW: 在 NMS 之前直接输出
    early_stop_before_similarity: bool = False,   # NEW: 在相似度之前直接输出（已做最近邻匹配）
    device: str = "cuda",
    flag_vis: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Edge + Colorpair 一致性筛选（纯 torch, GPU 并行）。
    返回:
      - mask1_select: (H,W) uint8 {0,255}
      - mask2_select: (H,W) uint8 {0,255}
    早停选项：
      - early_stop_before_nms=True  -> 阈值化后直接返回（不做 NMS/匹配/相似度）
      - early_stop_before_similarity=True -> 做到最近邻匹配为止直接返回（不做色对相似度）
        若两者皆 True，则以 early_stop_before_nms 优先。
    """
    H, W = img1_bgr_t.shape[:2]

    # ---------- 0) 规范化 mask ----------
    def _to_bool_mask(m, default_true: bool):
        if m is None:
            return torch.ones((H, W), dtype=torch.bool, device=device) if default_true \
                   else torch.zeros((H, W), dtype=torch.bool, device=device)
        return (m > 0).to(torch.bool) if m.dtype != torch.bool else m
    m1 = _to_bool_mask(mask1_hw_t, True)
    m2 = _to_bool_mask(mask2_hw_t, True)
    
    # ---------- 0.5) 可选 mask 形态学腐蚀（对标 Sobel 大小） ----------
    # sobel 半径 r_s=(k-1)//2；腐蚀半径 r_e = max(1, 2*r_s)；核 k_e=2*r_e+1 = 2*k-1
    def erode_bool_mask(mask_bool: torch.Tensor, k: int) -> torch.Tensor:
        # bool -> float -> avg_pool2d -> ==1
        re = max(1, k)
        ke = 2 * re + 1
        if ke <= 1:
            return mask_bool
        # [1,1,H,W] 形式做 pooling，padding=re
        x = mask_bool.to(torch.float32).unsqueeze(0).unsqueeze(0)
        pooled = F.avg_pool2d(x, kernel_size=ke, stride=1, padding=re)
        eroded = (pooled >= 1.0 - 1e-6).squeeze(0).squeeze(0)
        return eroded

    # 只有在用户传入了 mask 时才进行腐蚀（否则 m1/m2 是全 True 就不必腐蚀）
    if mask1_hw_t is not None:
        m1 = erode_bool_mask(m1, sobel_kernel_size)
    if mask2_hw_t is not None:
        m2 = erode_bool_mask(m2, sobel_kernel_size)

    # ---------- 1) Sobel / 统一梯度 ----------
    sobel_x, sobel_y = generate_sobel(kernel_size=sobel_kernel_size, num_channel=3, device=device)
    img1_bchw = img1_bgr_t.permute(2,0,1).unsqueeze(0).to(torch.float32)
    img2_bchw = img2_bgr_t.permute(2,0,1).unsqueeze(0).to(torch.float32)
    mag1_1, dir1_1 = compute_unified_gradient(img1_bchw, sobel_x, sobel_y)  # [1,H,W]
    mag2_1, dir2_1 = compute_unified_gradient(img2_bchw, sobel_x, sobel_y)  # [1,H,W]

    # 仅各自 mask 内；阈值 < max/5 置零
    if mag1_1.max() > 0:
        thr1 = mag1_1.max() * magnitude_ratio
        mag1_1 = torch.where(m1.unsqueeze(0), mag1_1, torch.zeros_like(mag1_1))
        mag1_1 = mag1_1 * (mag1_1 >= thr1)
        dir1_1 = dir1_1 * m1.unsqueeze(0)
    if mag2_1.max() > 0:
        thr2 = mag2_1.max() * magnitude_ratio
        mag2_1 = torch.where(m2.unsqueeze(0), mag2_1, torch.zeros_like(mag2_1))
        mag2_1 = mag2_1 * (mag2_1 >= thr2)
        dir2_1 = dir2_1 * m2.unsqueeze(0)

    # ---------- 1.5) 早停：阈值化后（NMS 前）直接返回 ----------
    if early_stop_before_nms:
        mask1_select = (mag1_1.squeeze(0) > 0) & m1
        mask2_select = (mag2_1.squeeze(0) > 0) & m2
        return mask1_select.to(torch.uint8) * 255, mask2_select.to(torch.uint8) * 255

    # ---------- 2) NMS 需要 2D ----------
    mag1_2, dir1_2 = mag1_1.squeeze(0), dir1_1.squeeze(0)   # [H,W]
    mag2_2, dir2_2 = mag2_1.squeeze(0), dir2_1.squeeze(0)   # [H,W]
    nms1_2, width1 = NMS_with_thickness_measurement(mag1_2, dir1_2)
    nms2_2, width2 = NMS_with_thickness_measurement(mag2_2, dir2_2)
    nms1b_2 = ((nms1_2 > 0) if nms1_2.dtype != torch.bool else nms1_2) & m1
    nms2b_2 = ((nms2_2 > 0) if nms2_2.dtype != torch.bool else nms2_2) & m2

    # ---------- 3) BGR->LAB (torch) & extract_edge_colors ----------
    img1_lab_bchw = bgr8_to_lab8_bchw_torch(img1_bgr_t)  # [1,3,H,W]
    img2_lab_bchw = bgr8_to_lab8_bchw_torch(img2_bgr_t)
    # extract_edge_colors: direction[H,W], nms_mask[H,W] (bool), width_map[H,W]
    cp1_list, coords1_xy = extract_edge_colors(img1_lab_bchw, dir1_2, nms1b_2, width1,
                                               plot=False, save=False)
    cp2_list, coords2_xy = extract_edge_colors(img2_lab_bchw, dir2_2, nms2b_2, width2,
                                               plot=False, save=False)
    if cp1_list.numel() == 0 or cp2_list.numel() == 0:
        z = torch.zeros((H, W), dtype=torch.uint8, device=device)
        return z, z

    # [-1,1] 归一
    cp1_list = (cp1_list / 128.0) - 1.0
    cp2_list = (cp2_list / 128.0) - 1.0

    # ---------- 4) 稠密 cp_map（仅在 mask 内 scatter） ----------
    cp1_map = torch.zeros((H, W, 6), dtype=cp1_list.dtype, device=device)
    cp2_map = torch.zeros((H, W, 6), dtype=cp2_list.dtype, device=device)
    x1i = coords1_xy[:,0].long().clamp(0, W-1); y1i = coords1_xy[:,1].long().clamp(0, H-1)
    x2i = coords2_xy[:,0].long().clamp(0, W-1); y2i = coords2_xy[:,1].long().clamp(0, H-1)
    v1 = m1[y1i, x1i]
    v2 = m2[y2i, x2i]
    if v1.any():
        cp1_map[y1i[v1], x1i[v1]] = cp1_list[v1]
        x1i, y1i = x1i[v1], y1i[v1]
    else:
        z = torch.zeros((H, W), dtype=torch.uint8, device=device); return z, z
    if v2.any():
        cp2_map[y2i[v2], x2i[v2]] = cp2_list[v2]
    else:
        z = torch.zeros((H, W), dtype=torch.uint8, device=device); return z, z

    # 过滤后若无源点
    N1 = x1i.numel()
    if N1 == 0:
        z = torch.zeros((H, W), dtype=torch.uint8, device=device); return z, z

    # ---------- 5) 光流投到 frame2 ----------
    du = flow12_hw2_t[y1i, x1i, 0]
    dv = flow12_hw2_t[y1i, x1i, 1]
    x2f = x1i.float() + du
    y2f = y1i.float() + dv
    x2c = x2f.round().long().clamp(0, W-1)
    y2c = y2f.round().long().clamp(0, H-1)

    # ---------- 6) 在 ±r 窗口内找最近 “nms2 ∧ mask2” 真边缘 ----------
    r = int(nn_radius_px)
    offsets = torch.stack(torch.meshgrid(
        torch.arange(-r, r+1, device=device),
        torch.arange(-r, r+1, device=device),
        indexing='xy'
    ), dim=-1).view(-1, 2)  # (M,2)
    cand_xy = torch.stack([x2c, y2c], dim=1).unsqueeze(1) + offsets.view(1, -1, 2)  # (N1,M,2)
    cand_x = cand_xy[..., 0].clamp(0, W-1)  # (N1,M)
    cand_y = cand_xy[..., 1].clamp(0, H-1)  # (N1,M)

    nms2_vals = nms2b_2[cand_y, cand_x]     # (N1,M) bool
    dx = (cand_x.float() - x2f.unsqueeze(1))
    dy = (cand_y.float() - y2f.unsqueeze(1))
    dist2 = torch.where(nms2_vals, dx*dx + dy*dy, torch.full_like(dx, 1e6))

    min_dist, min_idx = dist2.min(dim=1)          # (N1)
    has_nn = min_dist < 1e6
    nn_x = cand_x[torch.arange(N1, device=device), min_idx].clamp(0, W-1)
    nn_y = cand_y[torch.arange(N1, device=device), min_idx].clamp(0, H-1)

    # ---------- 6.5) 早停：做完最近邻匹配但不做相似度 ----------
    if (not early_stop_before_nms) and early_stop_before_similarity:
        mask1_select = torch.zeros((H, W), dtype=torch.uint8, device=device)
        mask2_select = torch.zeros((H, W), dtype=torch.uint8, device=device)
        if has_nn.any():
            yy1 = y1i[has_nn]; xx1 = x1i[has_nn]
            yy2 = nn_y[has_nn]; xx2 = nn_x[has_nn]
            vout1 = m1[yy1, xx1]
            vout2 = m2[yy2, xx2]
            if vout1.any(): mask1_select[yy1[vout1], xx1[vout1]] = 255
            if vout2.any(): mask2_select[yy2[vout2], xx2[vout2]] = 255
        return mask1_select, mask2_select

    # ---------- 7) 对偶色对相似度（逐点一一对应，考虑 AB 交换） - Pairwise, All-Torch ----------
    # 说明：该实现“借鉴自 compute_two_colorpairs_dual_similarity”的公式，但改为逐对 (N) 计算，
    #       不再产生 (N,2,N) 的大矩阵，避免 NxN 的时间/显存开销。

    # 输入：c1, c2 已经是逐对的色对特征 (N,6)，范围通常在 [-1,1]（上游已 (lab/128)-1）
    c1 = cp1_map[y1i, x1i].to(torch.float32)   # (N,6)
    c2 = cp2_map[nn_y, nn_x].to(torch.float32) # (N,6)

    # 组装“对偶”参考：不交换 / 交换 (A|B -> B|A)
    c2_dual = torch.stack([c2, torch.cat([c2[:,3:6], c2[:,0:3]], dim=1)], dim=1)  # (N,2,6)

    # --- 按原函数定义的各项（向量化 pairwise）---
    ratio_adjust = 5.0
    epsilon = 1e-8
    device = c1.device

    # 拆分 A/B：c1 为 (A1|B1)，c2_dual 为 (A2|B2)
    A1 = c1[:, 0:3].unsqueeze(1)            # (N,1,3)  → 广播到 (N,2,3)
    B1 = c1[:, 3:6].unsqueeze(1)            # (N,1,3)
    A2 = c2_dual[:, :, 0:3]                 # (N,2,3)
    B2 = c2_dual[:, :, 3:6]                 # (N,2,3)

    A1 = A1.expand(-1, 2, -1)               # (N,2,3)
    B1 = B1.expand(-1, 2, -1)               # (N,2,3)

    # 常量 F = [-1,0,0]，用于“亮度”方向参照（与原函数一致）
    F_REF = torch.tensor([-1.0, 0.0, 0.0], dtype=c1.dtype, device=device).view(1,1,3)  # (1,1,3) → 广播

    # 相对 F 的向量（未/已按 ratio_adjust 调整 L 通道）
    # points 顺序与原函数一致：A1, B1, A2, B2
    pA1, pB1, pA2, pB2 = A1, B1, A2, B2
    vA1F = pA1 - F_REF            # (N,2,3)
    vB1F = pB1 - F_REF            # (N,2,3)
    vA2F = pA2 - F_REF            # (N,2,3)
    vB2F = pB2 - F_REF            # (N,2,3)

    def adjust_L(v):          # 仅对 L(=x) 分量按 ratio_adjust 缩放（与原函数一致）
        out = v.clone()
        out[..., 0] = out[..., 0] / ratio_adjust
        return out

    vA1F_adj = adjust_L(vA1F)
    vB1F_adj = adjust_L(vB1F)
    vA2F_adj = adjust_L(vA2F)
    vB2F_adj = adjust_L(vB2F)

    # A1B1 / A2B2（并做 L 通道调整）
    vA1B1 = (pB1 - pA1)
    vA2B2 = (pB2 - pA2)
    vA1B1_adj = adjust_L(vA1B1)
    vA2B2_adj = adjust_L(vA2B2)

    # 各向量长度
    lenA1F     = vA1F.norm(dim=-1)     + epsilon   # (N,2)
    lenB1F     = vB1F.norm(dim=-1)     + epsilon
    lenA2F     = vA2F.norm(dim=-1)     + epsilon
    lenB2F     = vB2F.norm(dim=-1)     + epsilon
    lenA1F_adj = vA1F_adj.norm(dim=-1) + epsilon   # (N,2)
    lenB1F_adj = vB1F_adj.norm(dim=-1) + epsilon
    lenA2F_adj = vA2F_adj.norm(dim=-1) + epsilon
    lenB2F_adj = vB2F_adj.norm(dim=-1) + epsilon

    lenA1B1_adj = vA1B1_adj.norm(dim=-1) + epsilon # (N,2)
    lenA2B2_adj = vA2B2_adj.norm(dim=-1) + epsilon

    # 归一化（用“已调整长度”做归一，保持与原函数一致）
    nA1F = vA1F_adj / lenA1F_adj.unsqueeze(-1)   # (N,2,3)
    nB1F = vB1F_adj / lenB1F_adj.unsqueeze(-1)
    nA2F = vA2F_adj / lenA2F_adj.unsqueeze(-1)
    nB2F = vB2F_adj / lenB2F_adj.unsqueeze(-1)

    nA1B1 = vA1B1_adj / lenA1B1_adj.unsqueeze(-1) # (N,2,3)
    nA2B2 = vA2B2_adj / lenA2B2_adj.unsqueeze(-1)

    # 余弦相似度（按原函数）
    cos_A1FA2    = (nA1F * nA2F).sum(dim=-1).clamp(-1.0, 1.0)     # (N,2)
    cos_B1FB2    = (nB1F * nB2F).sum(dim=-1).clamp(-1.0, 1.0)     # (N,2)
    cos_A1B1_A2B2= (nA1B1 * nA2B2).sum(dim=-1).clamp(-1.0, 1.0)   # (N,2)

    # 权重（用未调整长度 lenA1F/lenB1F，与原函数一致）
    den_lenFB = (lenA1F + lenB1F) + epsilon                         # (N,2)
    weight_FA = (lenA1F / den_lenFB).clamp(min=0.0, max=1.0)        # (N,2)
    weight_FB = (lenB1F / den_lenFB).clamp(min=0.0, max=1.0)        # (N,2)

    # 亮度相关项（仅取 x 分量），与原函数一致
    brtA1 = vA1F[..., 0]     # (N,2)
    brtB1 = vB1F[..., 0]     # (N,2)
    brtA2 = vA2F[..., 0]     # (N,2)
    brtB2 = vB2F[..., 0]     # (N,2)

    idx_max_brtAB = (brtA1 > brtB1)                                   # (N,2)
    brt_1_select  = torch.where(idx_max_brtAB, brtA1, brtB1)          # (N,2)
    brt_2_select  = torch.where(idx_max_brtAB, brtA2, brtB2)          # (N,2)

    den_brt1 = (brtA1 + brtB1).abs() + epsilon                        # 防止 0
    den_brt2 = (brtA2 + brtB2).abs() + epsilon
    ratio_brt_1 = brt_1_select / den_brt1                             # (N,2)
    ratio_brt_2 = brt_2_select / den_brt2                             # (N,2)

    ratio_ratio_brt = ratio_brt_2 / (ratio_brt_1 + epsilon)           # (N,2)
    ratio_ratio_brt = torch.where(ratio_ratio_brt > 0, ratio_ratio_brt, torch.full_like(ratio_ratio_brt, epsilon))
    score_3 = 1 - (1 - torch.min(ratio_ratio_brt, 1/ratio_ratio_brt))**2   # (N,2)

    # 组合最终得分（与原函数一致）
    score_1 = (cos_A1FA2 * weight_FA + cos_B1FB2 * weight_FB).clamp(0, 1)  # (N,2)
    score_2 =  cos_A1B1_A2B2.clamp(0, 1)                                    # (N,2)
    score   =  score_1 * score_2 * score_3                                  # (N,2)

    # 对“是否交换 AB”取最大，得到每对的最终相似度 (N,)
    sim = score.max(dim=1).values

    # 与 has_nn/阈值结合
    keep = (has_nn & (sim >= sim_thresh))

    # ---------- 8) 输出：mask1_select & mask2_select ----------
    mask1_select = torch.zeros((H, W), dtype=torch.uint8, device=device)
    mask2_select = torch.zeros((H, W), dtype=torch.uint8, device=device)
    if keep.any():
        yy1 = y1i[keep]; xx1 = x1i[keep]
        yy2 = nn_y[keep]; xx2 = nn_x[keep]
        vout1 = m1[yy1, xx1]
        vout2 = m2[yy2, xx2]
        if vout1.any(): mask1_select[yy1[vout1], xx1[vout1]] = 255
        if vout2.any(): mask2_select[yy2[vout2], xx2[vout2]] = 255

    if flag_vis:
        visualize_and_save_masks(img1_bgr_t, img2_bgr_t, mask1_select, mask2_select, save_path="mask_select_overlay.png")

    return mask1_select, mask2_select


@torch.no_grad()
def compute_sparse_flow_with_edge_colorpair(
    img1_path: str,
    img2_path: str,
    model_neuflow: torch.nn.Module,
    hw_tuple: Tuple[int, int],
    device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    执行核心功能：加载图像 -> 计算稠密光流 -> Edge/Colorpair筛选 -> 返回稀疏光流。

    Args:
        img1_path (str): 第一张RGB图像的路径。
        img2_path (str): 第二张RGB图像的路径。
        model_neuflow (torch.nn.Module): 已加载的NeuFlow模型。
        hw_tuple (Tuple[int, int]): 模型推理所需的分辨率 (H, W)。
        device (str): "cuda" 或 "cpu"。

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        - sparse_flow (torch.Tensor): (H, W, 2) 稀疏光流场，仅在有效点上有值。
        - mask1_select (torch.Tensor): (H, W) 筛选出的图1掩码 (uint8, {0, 255})。
        - mask2_select (torch.Tensor): (H, W) 筛选出的图2掩码 (uint8, {0, 255})。
        - img1_t (torch.Tensor): 加载的图1张量 (H_orig, W_orig, 3)。
        - img2_t (torch.Tensor): 加载的图2张量 (H_orig, W_orig, 3)。
    """
    
    # --- 1. 加载图像并转为Tensor ---
    # 注意：util.py 中的函数期望 (H, W, 3) BGR uint8 格式的张量
    img1_np = cv2.imread(img1_path)
    img2_np = cv2.imread(img2_path)
    
    if img1_np is None:
        raise FileNotFoundError(f"无法加载图像: {img1_path}")
    if img2_np is None:
        raise FileNotFoundError(f"无法加载图像: {img2_path}")

    img1_t = torch.from_numpy(img1_np).to(device)
    img2_t = torch.from_numpy(img2_np).to(device)
    print(f"Loaded images: {os.path.basename(img1_path)}, {os.path.basename(img2_path)}")

    # --- 2. 计算稠密光流 ---
    # infer_flow 负责处理 BGR (H,W,C) -> (B,C,H,W) 和 resize
    #
    print("Calculating dense optical flow...")
    dense_flow_pred = infer_flow(
        model_neuflow,
        img1_t,
        img2_t,
        hw_tuple,
        use_half=True
    ) # (H_model, W_model, 2)
    print(f"Dense flow calculated, shape: {dense_flow_pred.shape}")

    # --- 3. 执行 Edge + Colorpair 一致性筛选 ---
    # build_mask_select_global 会在内部将图像缩放到与光流匹配的尺寸
    # 我们不提供 mask1_hw_t/mask2_hw_t，让它在全图上操作
    print("Performing Edge + Colorpair consistency filtering...")
    mask1_select, mask2_select = build_mask_select_global(
        img1_bgr_t=img1_t,
        img2_bgr_t=img2_t,
        flow12_hw2_t=dense_flow_pred,
        mask1_hw_t=None, # 在全图上操作
        mask2_hw_t=None, # 在全图上操作
        magnitude_ratio=1/20,  #
        nn_radius_px=3,        #
        sim_thresh=0.60,       #
        sobel_kernel_size=3,   #
        device=device,
        flag_vis=False
    )
    
    num_sparse_points = torch.sum(mask1_select > 0).item()
    print(f"Filtering complete. Found {num_sparse_points} sparse correspondences.")

    # --- 4. 生成稀疏光流场 ---
    # 创建一个与稠密光流相同大小的零张量
    sparse_flow = torch.zeros_like(dense_flow_pred)
    
    # 仅在 mask1_select 标记为 255 的位置填充光流值
    # (mask1_select > 0) 会返回一个 (H, W) 的布尔掩码
    valid_mask = (mask1_select > 0)
    sparse_flow[valid_mask] = dense_flow_pred[valid_mask]
    
    return sparse_flow, mask1_select, mask2_select, img1_t, img2_t


def create_tracking_visualization(
    img1: torch.Tensor,
    img2: torch.Tensor,
    flow: torch.Tensor,
    mask1: torch.Tensor = None,
    mask2: torch.Tensor = None,
    out_path: str = "tracking_visualization.png",
    step: int = 16,
    scale: float = 1.0,
    flow_color: tuple = (0, 255, 0),
    darken_factor: float = 0.5
):
    """Creates a comprehensive 3-panel visualization for tracking results.

    This function combines image blending, flow vector visualization, and mask
    overlay into a single vertical montage, making it easy to assess tracking
    performance at a glance. It accepts PyTorch tensors and handles the
    conversion to NumPy for visualization with OpenCV.

    The generated montage consists of three parts:
    1.  Top Panel: A 50/50 alpha blend of img1 and img2 to show the overall scene change.
    2.  Middle Panel: The optical flow vectors drawn sparsely on top of img1.
    3.  Bottom Panel: img2 with the area *outside* the object mask darkened to
        highlight the object's final predicted position.

    Args:
        img1 (torch.Tensor): The first image tensor, shape (H, W, C), BGR order.
        img2 (torch.Tensor): The second image tensor, shape (H, W, C), BGR order.
        flow (torch.Tensor): The (H, W, 2) optical flow field tensor.
        mask1 (torch.Tensor, optional): The initial mask on img1. If `mask2` is not
            provided, this mask is used with the flow to generate a predicted mask2.
        mask2 (torch.Tensor, optional): The final mask on img2 to be visualized.
            If None, the function will attempt to generate it from `mask1` and `flow`.
        out_path (str): The file path to save the final montage.
        step (int): The stride for drawing sparse flow vectors (e.g., a vector is
            drawn every `step` pixels in each dimension).
        scale (float): A scaling factor for the length of the drawn flow vectors.
        flow_color (tuple): The (B, G, R) color for the flow vectors.
        darken_factor (float): The factor by which to darken the background in the
            mask overlay panel (0.0 is black, 1.0 is no change).
    """
    # --- Boundary: Convert all input tensors to NumPy arrays for OpenCV ---
    img1_np = img1.cpu().numpy().astype(np.uint8)
    img2_np = img2.cpu().numpy().astype(np.uint8)
    flow_np = flow.cpu().numpy()
    H, W = img1_np.shape[:2]

    # --- 1. Top Panel: 50/50 Image Blend ---
    top_panel = cv2.addWeighted(img1_np, 0.5, img2_np, 0.5, 0)

    # --- 2. Middle Panel: Flow Vector Visualization ---
    middle_panel = img1_np.copy()
    for y in range(0, H, step):
        for x in range(0, W, step):
            u, v = flow_np[y, x]
            # Skip drawing if flow magnitude is negligible
            if np.sqrt(u*u + v*v) < 1e-2:
                continue
            x2 = int(round(x + u * scale))
            y2 = int(round(y + v * scale))
            cv2.arrowedLine(middle_panel, (x, y), (x2, y2), flow_color, thickness=1, tipLength=0.3)

    # --- 3. Bottom Panel: Mask Overlay ---
    # First, determine the final mask to use
    final_mask2_np = None
    if mask2 is not None:
        final_mask2_np = mask2.cpu().numpy().astype(np.uint8)
    elif mask1 is not None:
        # If mask2 is not given, generate it from mask1 and flow
        print("Note: `mask2` not provided, generating it from `mask1` and flow for visualization.")
        # Ensure mask2_from_mask1_flow_bilinear is available and works with tensors
        generated_mask2_t = mask2_from_mask1_flow_bilinear(mask1, flow)
        final_mask2_np = generated_mask2_t.cpu().numpy().astype(np.uint8)

    # Now, create the overlay panel
    bottom_panel = img2_np.copy()
    if final_mask2_np is not None:
        # Create a boolean mask where True means the pixel is *outside* the object
        background_indices = final_mask2_np == 0
        # Darken the background to highlight the object
        bottom_panel[background_indices] = (bottom_panel[background_indices] * darken_factor).astype(np.uint8)
    else:
        # If no mask is available, the bottom panel is just a copy of img2
        print("Warning: No `mask1` or `mask2` provided; bottom panel will be img2 without overlay.")

    # --- 4. Assemble and Save the Final Montage ---
    # Ensure all panels have the same width before stacking
    if top_panel.shape[1] == middle_panel.shape[1] == bottom_panel.shape[1]:
        montage = np.vstack([top_panel, middle_panel, bottom_panel])
        cv2.imwrite(out_path, montage)
        print(f"Tracking visualization saved to {out_path}")
    else:
        print(f"Error: Panel widths do not match. Cannot create visualization.")


# --- 脚本执行入口 ---
if __name__ == "__main__":
    
    # --- 1. 全局设置 ---
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")

    # --- 2. 加载光流模型 (一次性) ---
    # 使用 infer_colorpair_onoff_compare.py 中的标准分辨率 (720, 1280)
    print("Loading NeuFlow model (this may take a moment)...")
    try:
        MODEL_NEUFLOW, HW = load_neuflow(
            image_hw=(720, 1280), 
            device=DEVICE, 
            fuse_bn=True, 
            use_half=True
        )
        print(f"NeuFlow model loaded. Inference resolution: {HW}")
    except Exception as e:
        print(f"Fatal: Could not load NeuFlow model. {e}")
        print("Please check your NeuFlow_v2 path and installation.")
        sys.exit(1)

    # --- 3. 定义输入图像路径 ---
    # !! 修改为你自己的图像路径 !!
    # 这里使用 infer_colorpair_onoff_compare.py 中的示例路径
    BASE_PATH = r"C:\Users\69516\OneDrive\research\zero-shot-6D-pose\misc"
    IMG1_PATH = os.path.join(BASE_PATH, "0.png")
    IMG2_PATH = os.path.join(BASE_PATH, "1.png") # (修改了帧以产生更大光流)

    if not os.path.exists(IMG1_PATH) or not os.path.exists(IMG2_PATH):
        print(f"Error: Example image paths not found.")
        print(f"Checked: {IMG1_PATH}")
        print(f"Checked: {IMG2_PATH}")
        print("Please update IMG1_PATH and IMG2_PATH to your own files.")
    else:
        # --- 4. 执行核心功能 ---
        try:
            sparse_flow_result, m1_select, m2_select, img1, img2 = \
                compute_sparse_flow_with_edge_colorpair(
                    IMG1_PATH,
                    IMG2_PATH,
                    MODEL_NEUFLOW,
                    HW,
                    DEVICE
                )
            
            # --- 5. 可视化并保存结果 ---
            output_vis_path = "sparse_flow_visualization.png"
            print(f"Saving visualization to {output_vis_path}...")
            
            # 我们使用原始图像 (img1, img2) 和计算出的稀疏光流/掩码
            # 注意：create_tracking_visualization 会自动处理分辨率不匹配
            create_tracking_visualization(
                img1=img1,                 # 原始图1
                img2=img2,                 # 原始图2
                flow=sparse_flow_result,   # 稀疏光流 (H_model, W_model, 2)
                mask1=m1_select,           # 稀疏掩码1 (H_model, W_model)
                mask2=m2_select,           # 稀疏掩码2 (H_model, W_model)
                out_path=output_vis_path,
                step=8 # 使用更密的步长来显示稀疏点
            )
            print("Done.")

        except Exception as e:
            print(f"\nAn error occurred during processing: {e}")
            import traceback
            traceback.print_exc()