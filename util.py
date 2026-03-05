import numpy as np
import cv2
from scipy.spatial.transform import Rotation as ScipyRotation
import sys
import json
import copy
import math
import struct
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from typing import Optional, List, Dict, Any
import matplotlib.pyplot as plt
import os
import open3d as o3d
from functools import lru_cache

sys.path.append(r"C:\Users\69516\OneDrive\research\zero-shot-6D-pose\NeuFlow_v2")
from train_rot_estimate import AttentionDGCNNRotationEstimator

sys.path.append(r"C:\Users\69516\OneDrive\research\zero-shot-6D-pose\zero-shot-6D-pose")
from pose_estimation.util import *

os.environ["PYOPENGL_PLATFORM"] = "egl"

from NeuFlow.neuflow import NeuFlow
from NeuFlow.backbone_v7 import ConvBlock
from data_utils import flow_viz


# Core Pose Estimation Pipeline
@torch.no_grad()
def estimate_T2_from_flow(
    flow: torch.Tensor,                      # (H, W, 2) optical flow from frame1 to frame2
    mask1: torch.Tensor,                     # (H, W)  uint8/bool {0,1}/{0,255} : object mask in frame1
    depth1: torch.Tensor,                    # (H, W)  float32: depth map of frame1  (z>0 valid)
    depth2: torch.Tensor,                    # (H, W)  float32: depth map of frame2  (z>0 valid)  <-- bilinear sampled
    camK: torch.Tensor,                      # (3, 3)  float32: camera intrinsics
    T1_mat: torch.Tensor,                    # (4, 4)  float32: object pose (R|t) in frame1 (camera coordinates)
    R_max: torch.Tensor,                     # ()      float32: object max radius for normalization
    model_rot: torch.nn.Module,              # rotation estimator, input (1, N, 15) -> quat (1, 4)
    num_points: int = 128,
    device: str = 'cpu',
    # --- New optional constraints/priors ---
    mask2: Optional[torch.Tensor] = None,    # (H, W) refined object mask in frame2 (target-side filter)
    mask1_select: Optional[torch.Tensor] = None,  # (H, W) prefer-sample subset in frame1 (subset of mask1)
    # --- Optional weights (kept for API compatibility) ---
    weights_map: torch.Tensor = None,        # (H, W) optional confidence map (unused here)
    weights_1d: torch.Tensor = None,         # (N,)   optional per-point weights
    # --- Optional GT & logging ---
    T2_mat_gt: torch.Tensor = None,
    flow_tag: str = "pred",
    flag_print: bool = True
) -> torch.Tensor:
    """
    Estimate absolute pose T2 from flow + depths + T1.

    This version implements three cases when using (mask1_select):
      1) If nS < 3: return T1 as T2 (not enough secondary points).
         -> if flag_print and T2_mat_gt is provided, print results.
      2) If nS < need: use ALL secondary points to estimate *translation only*,
         keep rotation from T1, then return.
         -> if flag_print and T2_mat_gt is provided, print results.
      3) Otherwise: continue with the original full pipeline (rotation from model,
         translation from weighted solver).
         -> if flag_print and T2_mat_gt is provided, print results.

    All other logic remains unchanged.
    """

    # -----------------------------
    # Helpers (local, lightweight)
    # -----------------------------
    def _to01(x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            return (x > 0).to(torch.float32)
        if x.dtype == torch.bool:
            return x.to(torch.float32)
        return (x > 0.5).to(torch.float32)

    def _bilinear_sample_single_channel(img_hw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        H, W = img_hw.shape
        x0 = torch.floor(x); y0 = torch.floor(y)
        x1 = x0 + 1;         y1 = y0 + 1
        x0i = torch.clamp(x0.long(), 0, W - 1); x1i = torch.clamp(x1.long(), 0, W - 1)
        y0i = torch.clamp(y0.long(), 0, H - 1); y1i = torch.clamp(y1.long(), 0, H - 1)

        wx1 = (x - x0).to(torch.float32); wx0 = 1.0 - wx1
        wy1 = (y - y0).to(torch.float32); wy0 = 1.0 - wy1
        w00 = wx0 * wy0; w01 = wx0 * wy1; w10 = wx1 * wy0; w11 = wx1 * wy1

        v00 = img_hw[y0i, x0i]; v01 = img_hw[y1i, x0i]
        v10 = img_hw[y0i, x1i]; v11 = img_hw[y1i, x1i]

        m00 = (torch.isfinite(v00) & (v00 > 0)).float()
        m01 = (torch.isfinite(v01) & (v01 > 0)).float()
        m10 = (torch.isfinite(v10) & (v10 > 0)).float()
        m11 = (torch.isfinite(v11) & (v11 > 0)).float()

        w00m = w00 * m00; w01m = w01 * m01; w10m = w10 * m10; w11m = w11 * m11
        wsum = w00m + w01m + w10m + w11m

        safe = (wsum > 1e-12)
        vals = torch.zeros_like(wsum)
        if safe.any():
            v = w00m * v00 + w01m * v01 + w10m * v10 + w11m * v11
            vals[safe] = v[safe] / wsum[safe]
        valid = safe
        return vals, valid

    def _bilinear_sample_mask01(mask_hw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        H, W = mask_hw.shape
        x0 = torch.floor(x); y0 = torch.floor(y)
        x1 = x0 + 1;         y1 = y0 + 1
        x0i = torch.clamp(x0.long(), 0, W - 1); x1i = torch.clamp(x1.long(), 0, W - 1)
        y0i = torch.clamp(y0.long(), 0, H - 1); y1i = torch.clamp(y1.long(), 0, H - 1)

        wx1 = (x - x0).to(torch.float32); wx0 = 1.0 - wx1
        wy1 = (y - y0).to(torch.float32); wy0 = 1.0 - wy1
        w00 = wx0 * wy0; w01 = wx0 * wy1; w10 = wx1 * wy0; w11 = wx1 * wy1

        m01 = _to01(mask_hw)
        v00 = m01[y0i, x0i]; v01 = m01[y1i, x0i]
        v10 = m01[y0i, x1i]; v11 = m01[y1i, x1i]
        vals = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
        return vals  # in [0,1]

    def _quat_to_R(q: torch.Tensor) -> torch.Tensor:
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-12)
        x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        xx, yy, zz = x*x, y*y, z*z; xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z
        R = torch.stack([
            1 - 2*(yy + zz), 2*(xy - wz),     2*(xz + wy),
            2*(xy + wz),     1 - 2*(xx + zz), 2*(yz - wx),
            2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)
        ], dim=-1).reshape(q.shape[:-1] + (3, 3))
        return R

    # ---------------
    # Parse intrinsics
    # ---------------
    H, W = mask1.shape[:2]
    fx, fy, cx, cy = camK[0, 0], camK[1, 1], camK[0, 2], camK[1, 2]
    dev = flow.device  # use actual tensor device

    # -------------
    # Valid sources
    # -------------
    flow = flow.to(torch.float32)
    m1  = _to01(mask1)
    valid_flow = (torch.isfinite(flow[..., 0]) & torch.isfinite(flow[..., 1]) &
                  ((flow[..., 0] != 0.0) | (flow[..., 1] != 0.0)))
    valid_src = (m1 > 0.5) & valid_flow  # available sources on frame-1

    # ---------------------------
    # Sampling with mask1_select
    # ---------------------------
    translation_only = False  # case-2 flag
    if mask1_select is not None:
        m1_sel = ((_to01(mask1_select) > 0.5) & (m1 > 0.5))  # must be inside mask1
        primary   = (m1_sel & valid_src)
        secondary = ((m1 > 0.5) & (~m1_sel) & valid_src)

        yP, xP = torch.where(primary)
        yS, xS = torch.where(secondary)
        nP, nS = yP.numel(), yS.numel()

        if nP >= num_points:
            # Case 3: have enough from primary; sample purely from primary.
            permP = torch.randperm(nP, device=dev)[:num_points]
            y_pool = yP[permP]; x_pool = xP[permP]

        else:
            # Need to supplement from secondary
            need = num_points - nP

            # -------- Case 1: if secondary too tiny, early return T1 ----------
            if nS < 3:
                T2_mat_pred = T1_mat.clone().to(dev)
                if flag_print and (T2_mat_gt is not None):
                    print_pose_estimation_results(
                        T1_mat=T1_mat, T2_mat_pred=T2_mat_pred, T2_mat_gt=T2_mat_gt, flow_tag=flow_tag
                    )
                return T2_mat_pred

            # -------- Case 2: secondary exists but still < need -> translation-only ------
            if nS < need:
                # Use ALL secondary points; y_pool/x_pool are smaller than num_points.
                y_pool = torch.cat([yP, yS], dim=0)
                x_pool = torch.cat([xP, xS], dim=0)
                translation_only = True  # mark to run translation-only branch
            else:
                # Case 3: secondary can fully cover the need -> proceed as usual
                permS = torch.randperm(nS, device=dev)[:need]
                y_pool = torch.cat([yP, yS[permS]], dim=0)
                x_pool = torch.cat([xP, xS[permS]], dim=0)

    else:
        # No mask1_select: sample 'num_points' directly from valid_src (original logic).
        yA, xA = torch.where(valid_src)
        nA = yA.numel()
        if nA < num_points:
            raise RuntimeError(f"Not enough valid sources in mask1 (have {nA}, need {num_points}).")
        permA = torch.randperm(nA, device=dev)[:num_points]
        y_pool = yA[permA]; x_pool = xA[permA]

    # -----------------------------
    # Target-side filtering (mask2)
    # -----------------------------
    duv = flow[y_pool, x_pool]                   # (K,2)
    x2f = x_pool.to(torch.float32) + duv[:, 0]   # sub-pixel coords in frame2
    y2f = y_pool.to(torch.float32) + duv[:, 1]

    keep_mask2 = torch.ones_like(x2f, dtype=torch.bool)
    if mask2 is not None:
        m2_vals = _bilinear_sample_mask01(mask2, x2f, y2f)   # in [0,1]
        keep_mask2 = (m2_vals > 0.5)

    # -----------------------------
    # Depth validity & bilinear z2
    # -----------------------------
    z1_src = depth1[y_pool, x_pool].to(torch.float32)
    keep_z1 = (torch.isfinite(z1_src) & (z1_src > 0))
    z2_tgt, valid_z2 = _bilinear_sample_single_channel(depth2.to(torch.float32), x2f, y2f)

    # --------- Branching for translation-only (Case 2) ----------
    if translation_only:
        # For translation-only, relax mask2 (only require valid depths) and use ALL we have.
        keep_loose = keep_z1 & valid_z2
        if keep_loose.sum().item() < 3:
            # Still not enough to estimate translation robustly -> return T1
            T2_mat_pred = T1_mat.clone().to(dev)
            if flag_print and (T2_mat_gt is not None):
                print("<3 flow points, return same pose -------")
                print_pose_estimation_results(
                    T1_mat=T1_mat, T2_mat_pred=T2_mat_pred, T2_mat_gt=T2_mat_gt, flow_tag=flow_tag
                )
            return T2_mat_pred

        idx = torch.where(keep_loose)[0]
        # Use *all* correspondences available here (do NOT force num_points).
        y1 = y_pool[idx]; x1 = x_pool[idx]
        x2f_sel = x2f[idx]; y2f_sel = y2f[idx]
        z1 = z1_src[idx];  z2 = z2_tgt[idx]

        # Build 3D correspondences
        x1m = (x1.to(torch.float32) - cx) * z1 / fx
        y1m = (y1.to(torch.float32) - cy) * z1 / fy
        P_cam1 = torch.stack([x1m, y1m, z1], dim=-1).to(torch.float32)

        x2m = (x2f_sel - cx) * z2 / fx
        y2m = (y2f_sel - cy) * z2 / fy
        P_cam2 = torch.stack([x2m, y2m, z2], dim=-1).to(torch.float32)

        # Keep rotation as T1's rotation; estimate translation only.
        R1_abs = T1_mat[:3, :3].to(dev)
        R2_abs = R1_abs  # rotation unchanged
        R_hint = torch.eye(3, device=dev, dtype=torch.float32)  # identity

        wN = None
        if weights_1d is not None:
            wN = torch.clamp(weights_1d[:P_cam1.shape[0]].to(torch.float32), 0.0, 1.0)

        # Solve t_rel under R=I (relative translation between the two 3D sets).
        t_rel, _ = estimate_relative_translation_weighted(
            P_cam1.to(dev), P_cam2.to(dev), weights=wN, R_hint=R_hint
        )

        t1_abs = T1_mat[:3, 3].to(dev)
        t2_abs = t1_abs + t_rel  # since R_between = I

        T2_mat_pred = torch.eye(4, dtype=torch.float32, device=dev)
        T2_mat_pred[:3, :3] = R2_abs.to(torch.float32)
        T2_mat_pred[:3, 3]  = t2_abs.to(torch.float32)

        if flag_print and (T2_mat_gt is not None):
            print("too few flow points, only update translation -------")
            print_pose_estimation_results(
                T1_mat=T1_mat, T2_mat_pred=T2_mat_pred, T2_mat_gt=T2_mat_gt, flow_tag=flow_tag
            )
        return T2_mat_pred

    # ------------- Original full pipeline (Case 3) -------------
    keep = keep_mask2 & keep_z1 & valid_z2
    if keep.sum().item() < num_points:
        # Relax (ignore mask2) but still require valid depths
        keep_loose = keep_z1 & valid_z2
        if keep_loose.sum().item() < num_points:
            raise RuntimeError(f"Not enough valid correspondences after filtering "
                               f"(strict {int(keep.sum().item())}, loose {int(keep_loose.sum().item())} < {num_points}).")
        keep = keep_loose

    # Select final N points (random)
    idx = torch.where(keep)[0]
    idx = idx[torch.randperm(idx.numel(), device=dev)[:num_points]]
    y1 = y_pool[idx]; x1 = x_pool[idx]
    x2f = x2f[idx];   y2f = y2f[idx]
    z1 = z1_src[idx]; z2 = z2_tgt[idx]

    # -----------------------------
    # Build 3D correspondences
    # -----------------------------
    x1m = (x1.to(torch.float32) - cx) * z1 / fx
    y1m = (y1.to(torch.float32) - cy) * z1 / fy
    P_cam1 = torch.stack([x1m, y1m, z1], dim=-1).to(torch.float32)

    x2m = (x2f - cx) * z2 / fx
    y2m = (y2f - cy) * z2 / fy
    P_cam2 = torch.stack([x2m, y2m, z2], dim=-1).to(torch.float32)

    # -----------------------------
    # Construct 15D features
    # -----------------------------
    t1_est = torch.mean(P_cam1, dim=0)
    t2_est = torch.mean(P_cam2, dim=0)
    P_c1 = P_cam1 - t1_est
    P_c2 = P_cam2 - t2_est

    Rp1 = get_perspective_rotation(t1_est)
    Rp2 = get_perspective_rotation(t2_est)
    P_p1 = (Rp1.T @ P_c1.T).T
    P_p2 = (Rp2.T @ P_c2.T).T

    P_3d_1 = P_p1 / R_max
    P_3d_2 = P_p2 / R_max

    P_2d_1 = P_3d_1[:, :2]
    P_2d_2 = P_3d_2[:, :2]

    flow_2d = P_2d_2 - P_2d_1
    flow_3d = P_3d_2 - P_3d_1

    feats = torch.cat([P_2d_1, P_3d_1, P_2d_2, P_3d_2, flow_2d, flow_3d], dim=1).unsqueeze(0)

    # -----------------------------
    # Predict relative rotation
    # -----------------------------
    quat = model_rot(feats.to(dev))
    if quat.dim() == 2 and quat.shape[0] == 1 and quat.shape[1] == 4:
        quat = quat[0]
    R_rel = _quat_to_R(quat).to(dev)

    R1_abs = T1_mat[:3, :3]
    R_between = Rp2 @ R_rel @ Rp1.T
    R2_abs = R_between @ R1_abs

    # -----------------------------
    # Estimate translation
    # -----------------------------
    wN = None
    if weights_1d is not None:
        wN = torch.clamp(weights_1d[:P_cam1.shape[0]].to(torch.float32), 0.0, 1.0)

    t_rel, R_used = estimate_relative_translation_weighted(
        P_cam1.to(dev), P_cam2.to(dev), weights=wN, R_hint=R_between.to(dev)
    )

    t1_abs = T1_mat[:3, 3]
    t2_abs = (R_between @ t1_abs) + t_rel

    T2_mat_pred = torch.eye(4, dtype=torch.float32, device=dev)
    T2_mat_pred[:3, :3] = R2_abs.to(torch.float32)
    T2_mat_pred[:3, 3]  = t2_abs.to(torch.float32)

    if flag_print and (T2_mat_gt is not None):
        print_pose_estimation_results(
            T1_mat=T1_mat,
            T2_mat_pred=T2_mat_pred,
            T2_mat_gt=T2_mat_gt,
            flow_tag=flow_tag
        )

    return T2_mat_pred

def prepare_data_for_attention_model(P_cam1: torch.Tensor, P_cam2: torch.Tensor, R_max: torch.Tensor) -> torch.Tensor:
    """Prepares the 15-dimensional feature tensor for the rotation estimation model.

    This function replicates the feature engineering pipeline from the training script:
    1.  Mean-centers both point clouds.
    2.  Applies a perspective correction rotation.
    3.  Normalizes points by the object's maximum radius (R_max).
    4.  Constructs 2D and 3D features and flows.
    5.  Concatenates everything into a final (1, N, 15) feature tensor.

    Args:
        P_cam1 (torch.Tensor): The first point cloud, shape (N, 3).
        P_cam2 (torch.Tensor): The second, corresponding point cloud, shape (N, 3).
        R_max (torch.Tensor): A scalar tensor of the object's maximum radius, used for normalization.

    Returns:
        torch.Tensor: The final feature tensor of shape (1, N, 15), ready for the model.
    """
    # 1. Centering
    t1_est = torch.mean(P_cam1, axis=0)
    t2_est = torch.mean(P_cam2, axis=0)
    P_centered1 = P_cam1 - t1_est
    P_centered2 = P_cam2 - t2_est

    # 2. Perspective Correction
    Rp1_matrix = get_perspective_rotation(t1_est)
    Rp2_matrix = get_perspective_rotation(t2_est)
    P_corrected1 = (Rp1_matrix.T @ P_centered1.T).T
    P_corrected2 = (Rp2_matrix.T @ P_centered2.T).T

    # 3. Normalization
    P_3d_feature1 = P_corrected1 / R_max
    P_3d_feature2 = P_corrected2 / R_max

    # 4. Create 2D features
    P_2d_feature1 = P_3d_feature1[:, :2]
    P_2d_feature2 = P_3d_feature2[:, :2]

    # 5. Calculate 2D and 3D flows
    flow_2d = P_2d_feature2 - P_2d_feature1
    flow_3d = P_3d_feature2 - P_3d_feature1

    # 6. Concatenate all features
    features_torch = torch.cat([
        P_2d_feature1, P_3d_feature1,
        P_2d_feature2, P_3d_feature2,
        flow_2d, flow_3d
    ], dim=1)
    
    return features_torch.unsqueeze(0) # Add batch dimension

def estimate_relative_translation_weighted(P_cam1: torch.Tensor, P_cam2: torch.Tensor, 
                                           weights: torch.Tensor = None, 
                                           R_hint: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
    """Estimates relative translation between two point clouds given a rotation.

    This function solves for the translation `t_rel` in the equation P2 ≈ R @ P1 + t_rel.
    It uses a weighted version of Horn's method. If R_hint is not provided, it also
    estimates the rotation using the Kabsch algorithm.

    Args:
        P_cam1 (torch.Tensor): The first point cloud, shape (N, 3).
        P_cam2 (torch.Tensor): The second, corresponding point cloud, shape (N, 3).
        weights (torch.Tensor, optional): Per-point confidence weights, shape (N,).
            Defaults to uniform weights if None.
        R_hint (torch.Tensor, optional): A 3x3 rotation matrix to use for the
            alignment. If None, rotation is estimated via SVD (Kabsch).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - t_rel (torch.Tensor): The estimated 3D relative translation vector.
            - R_used (torch.Tensor): The 3x3 rotation matrix that was used (either R_hint or the Kabsch result).
    """
    N = P_cam1.shape[0]
    if N < 3:
        raise ValueError("Need at least 3 correspondences.")

    if weights is None:
        w = torch.ones((N, 1), device=P_cam1.device, dtype=P_cam1.dtype)
    else:
        w = torch.clip(weights.reshape(-1, 1), 0.0, 1.0)

    Wsum = w.sum()
    if Wsum < 1e-9:
        raise ValueError("Sum of weights is ~0.")

    # Compute weighted centroids
    c1 = (w * P_cam1).sum(axis=0) / Wsum
    c2 = (w * P_cam2).sum(axis=0) / Wsum

    if R_hint is None:
        # Estimate rotation if not provided (Kabsch algorithm)
        X1 = P_cam1 - c1
        X2 = P_cam2 - c2
        H = (X1 * w).T @ X2 # Weighted cross-covariance matrix
        U, S, Vh = torch.linalg.svd(H)
        V = Vh.mH
        R_used = V @ U.T
        if torch.linalg.det(R_used) < 0:
            V[:, -1] *= -1
            R_used = V @ U.T
    else:
        R_used = R_hint

    # Compute translation from centroids and rotation
    t_rel = c2 - R_used @ c1
    return t_rel, R_used



# Optical Flow & Mask Processing
def calculate_ground_truth_flow_with_data(
    mesh_object: o3d.geometry.TriangleMesh, 
    T1_mat_t: torch.Tensor, T2_mat_t: torch.Tensor, K_t: torch.Tensor, 
    mask1_t: torch.Tensor, H: int, W: int, depth2_t: torch.Tensor, 
    depth_tolerance: float = 0.01
) -> (torch.Tensor, bool):
    """Calculates ground truth optical flow by rendering a mesh and projecting its vertices.

    This function performs the following steps:
    1. Renders the mesh at pose T1 to get a perfect depth map `depth1`.
    2. Unprojects pixels from `mask1` into a 3D point cloud using `depth1` and `K_t`.
    3. Transforms this point cloud from camera 1's coordinate system to camera 2's using T1 and T2.
    4. Projects the 3D points onto camera 2's image plane.
    5. Performs a depth consistency check against a rendered depth map from pose T2 (`depth2_t`)
       to correctly handle occlusions.
    6. The flow is the difference between the projected 2D coordinates and the original coordinates.

    Args:
        mesh_object (o3d.geometry.TriangleMesh): The 3D object mesh.
        T1_mat_t (torch.Tensor): The 4x4 object pose in frame 1.
        T2_mat_t (torch.Tensor): The 4x4 object pose in frame 2.
        K_t (torch.Tensor): The 3x3 camera intrinsics matrix.
        mask1_t (torch.Tensor): The object mask in frame 1.
        H (int): Image height.
        W (int): Image width.
        depth2_t (torch.Tensor): The rendered depth map for frame 2, used for occlusion checking.
        depth_tolerance (float): The maximum allowed depth difference for the consistency check.

    Returns:
        tuple[torch.Tensor, bool]: A tuple containing:
            - flow_gt (torch.Tensor): The calculated (H, W, 2) ground truth flow field.
            - is_flow_gt_valid (bool): True if the flow was calculated successfully.
    """
    device = T1_mat_t.device
    flow_gt = torch.zeros((H, W, 2), dtype=torch.float32, device=device)

    # Boundary: Open3D rendering requires numpy arrays.
    try:
        T1_np = T1_mat_t.cpu().numpy()
        K_np = K_t.cpu().numpy()
        # render_depth_map_with_data is another util function, assumed to exist
        depth1_np = render_depth_map_with_data(mesh_object, T1_np, K_np, W, H)
        depth1_t = torch.from_numpy(depth1_np).to(device)
    except Exception as e:
        print(f"Error rendering depth map for GT flow: {e}.")
        return flow_gt, False

    fx, fy, cx, cy = K_t[0,0], K_t[1,1], K_t[0,2], K_t[1,2]

    # Unproject points from frame 1
    pixels_y1, pixels_x1 = torch.where(mask1_t > 0)
    if pixels_x1.numel() == 0: 
        return flow_gt, False

    Z1 = depth1_t[pixels_y1, pixels_x1]
    valid = Z1 > 1e-4
    if not valid.any(): 
        return flow_gt, False
    
    pixels_y1, pixels_x1, Z1 = pixels_y1[valid], pixels_x1[valid], Z1[valid]
    X1 = (pixels_x1 - cx) * Z1 / fx
    Y1 = (pixels_y1 - cy) * Z1 / fy
    P_cam1 = torch.stack([X1, Y1, Z1, torch.ones_like(X1)], dim=1)

    # Transform to camera 2 and project
    T1_inv = torch.inverse(T1_mat_t)
    P_model = (T1_inv @ P_cam1.T).T
    P_cam2 = (T2_mat_t @ P_model.T).T

    Xc2, Yc2, Zc2 = P_cam2[:,0], P_cam2[:,1], P_cam2[:,2]
    valid2 = Zc2 > 1e-4
    if not valid2.any(): 
        return flow_gt, False

    pixels_x1_f, pixels_y1_f = pixels_x1[valid2], pixels_y1[valid2]
    Xc2_f, Yc2_f, Zc2_f = Xc2[valid2], Yc2[valid2], Zc2[valid2]
    u2_proj = (fx * Xc2_f / Zc2_f) + cx
    v2_proj = (fy * Yc2_f / Zc2_f) + cy

    # Filter points outside image bounds
    in_bounds = (u2_proj >= 0) & (u2_proj < W) & (v2_proj >= 0) & (v2_proj < H)
    if not in_bounds.any(): 
        return flow_gt, False
    
    u2_b, v2_b = u2_proj[in_bounds], v2_proj[in_bounds]
    z2_calc_b = Zc2_f[in_bounds]
    px1_b, py1_b = pixels_x1_f[in_bounds], pixels_y1_f[in_bounds]

    # Depth consistency check for occlusions
    u2_int, v2_int = torch.round(u2_b).long(), torch.round(v2_b).long()
    z2_rendered = depth2_t[v2_int, u2_int]
    depth_consistent = torch.abs(z2_calc_b - z2_rendered) < depth_tolerance
    if not depth_consistent.any(): 
        return flow_gt, False

    u2_final, v2_final = u2_b[depth_consistent], v2_b[depth_consistent]
    px1_final, py1_final = px1_b[depth_consistent], py1_b[depth_consistent]

    # Calculate final flow vectors
    flow_u = u2_final - px1_final.float()
    flow_v = v2_final - py1_final.float()
    flow_gt[py1_final, px1_final, 0] = flow_u
    flow_gt[py1_final, px1_final, 1] = flow_v
    
    return flow_gt, True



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
        
    with torch.no_grad():
        # model returns a list of flows at different scales; [-1] is the final one
        flow_2hw = model(im0, im1)[-1][0] # Shape (2, H, W)
        
    # Permute to (H, W, 2) for consistency with other functions
    flow_hwc = flow_2hw.permute(1, 2, 0).contiguous().float() 
    return flow_hwc

def mask2_from_mask1_flow_bilinear(mask1: torch.Tensor, flow12: torch.Tensor, 
                                   thresh: float = 0.5) -> torch.Tensor:
    """Propagates a mask from frame 1 to frame 2 using optical flow and bilinear splatting.

    For each active pixel in `mask1`, its value (implicitly 1.0) is distributed
    to the four nearest pixels in the target frame based on the flow vector.
    This avoids holes that can appear with nearest-neighbor propagation. The final
    mask is generated by thresholding the accumulated weights.

    Args:
        mask1 (torch.Tensor): The binary source mask in frame 1, shape (H, W).
        flow12 (torch.Tensor): The flow field from frame 1 to 2, shape (H, W, 2).
        thresh (float): The accumulation threshold to activate a pixel in the final mask.

    Returns:
        torch.Tensor: The propagated binary mask in frame 2, shape (H, W), with values {0, 255}.
    """
    H, W = mask1.shape[:2]
    device = mask1.device
    
    # Find all active pixels in the source mask
    yy, xx = torch.where(mask1 > 0)
    if yy.numel() == 0:
        return torch.zeros((H, W), dtype=torch.uint8, device=device)

    # Calculate target floating-point coordinates
    u = flow12[yy, xx, 0]
    v = flow12[yy, xx, 1]
    xf = torch.clip(xx + u, 0, W - 1)
    yf = torch.clip(yy + v, 0, H - 1)

    # Get the four integer-coordinate neighbors (top-left, etc.)
    x0 = torch.floor(xf).long(); x1 = torch.clip(x0 + 1, 0, W - 1)
    y0 = torch.floor(yf).long(); y1 = torch.clip(y0 + 1, 0, H - 1)

    # Calculate bilinear weights
    wx1 = xf - x0.float(); wx0 = 1.0 - wx1
    wy1 = yf - y0.float(); wy0 = 1.0 - wy1

    w00, w01, w10, w11 = wx0*wy0, wx0*wy1, wx1*wy0, wx1*wy1

    # Use index_add_ on a flattened accumulator for an efficient parallel scatter-add
    acc = torch.zeros(H * W, dtype=torch.float32, device=device)
    acc.index_add_(0, y0 * W + x0, w00)
    acc.index_add_(0, y1 * W + x0, w01)
    acc.index_add_(0, y0 * W + x1, w10)
    acc.index_add_(0, y1 * W + x1, w11)
    
    acc = acc.view(H, W)
    # Threshold and scale to 0-255 range
    return (acc >= thresh).to(torch.uint8) * 255

def eval_epe_on_valid(flow_pred_hw2: torch.Tensor, flow_gt_hw2: torch.Tensor, 
                      valid_mask_hw: torch.Tensor) -> float:
    """Calculates the End-Point-Error (EPE) on pixels with valid ground truth flow.

    EPE is the Euclidean distance between the predicted flow vector and the
    ground truth flow vector.

    Args:
        flow_pred_hw2 (torch.Tensor): The predicted flow field, shape (H, W, 2).
        flow_gt_hw2 (torch.Tensor): The ground truth flow field, shape (H, W, 2).
        valid_mask_hw (torch.Tensor): A mask of shape (H, W) where non-zero values
            indicate pixels with valid ground truth.

    Returns:
        float: The mean EPE over all valid pixels. Returns NaN if no valid pixels exist.
    """
    # Calculate pixel-wise Euclidean distance
    epe = torch.linalg.norm(flow_pred_hw2 - flow_gt_hw2, dim=-1)
    valid = (valid_mask_hw > 0)
    if not valid.any():
        return float('nan')
    return float(epe[valid].mean().item())

@torch.no_grad()
def refine_mask_with_depth(mask2_pred: torch.Tensor, depth2: torch.Tensor) -> torch.Tensor:
    """
    Hyperparameter-free, efficient, and parallel mask refinement:
      1) Adaptive tensor morphological Opening (+Closing): Removes small isolated points,
         fills tiny cracks, avoiding regions near depth holes.
      2) Robust depth band (Tukey's fences) clipping: Removes leaked regions that
         have spread into the background.
    Args:
      mask2_pred (torch.Tensor): (H,W) uint8/bool/{0,1} predicted mask.
      depth2 (torch.Tensor): (H,W) float32 depth map (values <=0 or non-finite are considered invalid).
    Returns:
      torch.Tensor: (H,W) uint8 refined mask {0,255}.
    """
    d = depth2.to(torch.float32)
    H, W = d.shape

    # --- Binarize to {0,1} ---
    if mask2_pred.dtype == torch.uint8:
        m = (mask2_pred > 0).to(torch.float32)
    else:
        m = (mask2_pred > 0.5).to(torch.float32)

    valid = (torch.isfinite(d) & (d > 0))
    v = valid.to(torch.float32)

    if m.sum() == 0 or v.sum() == 0:
        return (m > 0.5).to(torch.uint8) * 255

    # --- Adaptive kernel size k (estimated from mask area, odd, range [3,15]) ---
    area = float(m.sum().item())
    r_eq = (area / 3.14159265) ** 0.5
    k_val = max(3.0, min(15.0, round(max(3.0, r_eq / 20.0))))
    k = int(k_val) if int(k_val) % 2 == 1 else int(k_val) + 1
    k = max(3, min(15, k))
    pad = k // 2

    to4 = lambda x: x.view(1,1,H,W)

    # --- Avoid regions near depth holes (no_go areas are not considered foreground) ---
    hole_margin = max(1, k // 4)
    hole = (v == 0).to(torch.float32)
    no_go = (F.max_pool2d(to4(hole), kernel_size=2*hole_margin+1, stride=1, padding=hole_margin)
             .squeeze() > 0.5)
    m = m * (~no_go).to(m.dtype) * v
    if m.sum() == 0:
        return torch.zeros((H, W), dtype=torch.uint8, device=m.device)

    # --- Morphology: Opening to remove small isolated points, Closing to lightly fill cracks ---
    def dilate(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(to4(x), kernel_size=k, stride=1, padding=pad).squeeze()

    def erode(x: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.max_pool2d(to4(1.0 - x), kernel_size=k, stride=1, padding=pad).squeeze()

    m = dilate(erode(m))    # opening
    m = erode(dilate(m))    # closing

    if m.sum() == 0:
        return torch.zeros((H, W), dtype=torch.uint8, device=m.device)

    # --- Robust depth band clipping (Tukey's fences: Q1-1.5IQR ~ Q3+1.5IQR) ---
    mv = (m > 0.5) & valid
    if mv.sum() == 0:
        return torch.zeros((H, W), dtype=torch.uint8, device=m.device)

    depths = d[mv]
    q1 = torch.quantile(depths, 0.25)
    q3 = torch.quantile(depths, 0.75)
    iqr = torch.clamp(q3 - q1, min=1e-6)
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr

    keep = (m > 0.5) & valid & (d >= lo) & (d <= hi)

    return keep.to(torch.uint8) * 255

@torch.no_grad()
def bgr8_to_lab8_bchw_torch(img_bgr_t: torch.Tensor) -> torch.Tensor:
    """
    PyTorch version BGR(uint8, H,W,3) -> LAB(uint8-scaled, [1,3,H,W], float32)
    - Output is consistent with OpenCV's 8-bit Lab scale: L in [0,255]; a,b in [0,255] (128 is neutral)
    - Designed for subsequent (lab/128)-1 normalization and colorpair similarity calculation
    """
    assert img_bgr_t.ndim == 3 and img_bgr_t.shape[2] == 3, "expect (H,W,3)"
    device = img_bgr_t.device
    H, W = img_bgr_t.shape[:2]

    # BGR uint8 -> RGB in [0,1]
    img = img_bgr_t.to(torch.float32) / 255.0
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    rgb = torch.stack([r, g, b], dim=-1)

    # sRGB -> linear RGB
    thr = 0.04045
    low = rgb <= thr
    rgb_lin = torch.empty_like(rgb)
    rgb_lin[low]  = rgb[low] / 12.92
    rgb_lin[~low] = ((rgb[~low] + 0.055) / 1.055) ** 2.4

    # linear RGB -> XYZ (D65)
    M = torch.tensor([[0.412453, 0.357580, 0.180423],
                    [0.212671, 0.715160, 0.072169],
                    [0.019334, 0.119193, 0.950227]],
                    dtype=torch.float32, device=device)
    xyz = torch.tensordot(rgb_lin, M.t(), dims=1)  # (H,W,3)

    # Normalize by white point (D65)
    Xn, Yn, Zn = 0.950456, 1.000000, 1.088754
    x = xyz[..., 0] / Xn
    y = xyz[..., 1] / Yn
    z = xyz[..., 2] / Zn

    # f(t)
    eps = 0.008856
    kappa = 903.3  # 24389/27 ≈ 903.3, but using the piecewise cube root form here
    def f(t):
        t_cuberoot = torch.pow(torch.clamp_min(t, 0), 1.0/3.0)
        return torch.where(t > eps, t_cuberoot, (7.787 * t + 16.0/116.0))

    fx, fy, fz = f(x), f(y), f(z)

    # CIE L*a*b*
    L = 116.0 * fy - 16.0            # [0..100]
    a = 500.0 * (fx - fy)            # ~[-127..127]
    b = 200.0 * (fy - fz)            # ~[-127..127]

    # OpenCV 8-bit style scaling (float representation, for subsequent (lab/128)-1 normalization)
    L_cv = L * (255.0/100.0)
    a_cv = a + 128.0
    b_cv = b + 128.0

    lab = torch.stack([L_cv, a_cv, b_cv], dim=0).clamp(0.0, 255.0)  # (3,H,W)
    return lab.unsqueeze(0)  # [1,3,H,W]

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
def robust_project_mask_from_pose(
    T2_mat: torch.Tensor,         # (4,4)  相机2下物体位姿
    camK: torch.Tensor,           # (3,3)  内参
    obj_pcd: torch.Tensor,        # (N,3)  物体点云 (meters)
    depth_ref: torch.Tensor,         # (H,W)  相机2实测深度 (meters; 0/NaN 无效)
    mask_in: torch.Tensor=None,   # (H,W)  可选：先验mask（与输出相与）
    splat_ks: int = 5,            # splat 核大小（奇数），例如 5→半径2
    topk: int = 3,                # 局部取最小的 K 个深度
    agg: str = "mean",            # "mean" 或 "median"，对 topK 进行聚合
    tau_abs: float = 0.02,        # 绝对阈值（米）
    tau_rel: float = 0.10,        # 相对阈值（相对于稳健渲染深度）
):
    """
    返回：
      mask_refined: (H,W) uint8  — 与depth_ref一致性过滤后的mask
      depth_robust: (H,W) float32 — 由局部topK聚合得到的稳健渲染深度（0=无）
      mask_proj:    (H,W) uint8  — 仅投影（splat+zmin）得到的原始mask
    """
    device = depth_ref.device
    dtype  = depth_ref.dtype
    H, W   = int(depth_ref.shape[0]), int(depth_ref.shape[1])
    assert splat_ks % 2 == 1, "splat_ks must be odd"

    K = camK.to(device=device, dtype=dtype)
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]

    T = T2_mat.to(device=device, dtype=dtype)
    R, t = T[:3,:3], T[:3,3]

    # 1) 点云 -> 相机2系
    P = obj_pcd.to(device=device, dtype=dtype)     # (N,3)
    Pc = (P @ R.transpose(-1,-2)) + t              # (N,3)
    X, Y, Z = Pc.unbind(-1)

    valid = Z > 0
    if not torch.any(valid):
        z0 = torch.zeros((H, W), device=device, dtype=dtype)
        m0 = torch.zeros((H, W), device=device, dtype=torch.uint8)
        return m0, z0, m0

    X, Y, Z = X[valid], Y[valid], Z[valid]
    u = fx * (X / Z) + cx
    v = fy * (Y / Z) + cy

    ui = torch.round(u).to(torch.int64)
    vi = torch.round(v).to(torch.int64)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if not torch.any(inb):
        z0 = torch.zeros((H, W), device=device, dtype=dtype)
        m0 = torch.zeros((H, W), device=device, dtype=torch.uint8)
        return m0, z0, m0

    ui, vi, Z = ui[inb], vi[inb], Z[inb]

    # 2) Splat 到 5x5 邻域，并行 z-buffer (amin)
    r = splat_ks // 2
    # 生成邻域偏移 (25,)
    offs = torch.stack(torch.meshgrid(
        torch.arange(-r, r+1, device=device),
        torch.arange(-r, r+1, device=device),
        indexing='ij'), dim=-1).view(-1,2)  # (KS^2, 2)
    du, dv = offs[:,1], offs[:,0]          # 注意 [v,u] vs [y,x]

    # 展开所有投影点到邻域像素
    # (M,) -> (M,KS^2)
    Ui = (ui[:,None] + du[None,:])
    Vi = (vi[:,None] + dv[None,:])
    Zi = Z[:,None].expand_as(Ui)

    # 裁剪到图像边界
    inbN = (Ui >= 0) & (Ui < W) & (Vi >= 0) & (Vi < H)
    if not torch.any(inbN):
        z0 = torch.zeros((H, W), device=device, dtype=dtype)
        m0 = torch.zeros((H, W), device=device, dtype=torch.uint8)
        return m0, z0, m0

    Ui = Ui[inbN]
    Vi = Vi[inbN]
    Zi = Zi[inbN]

    # 展平索引
    lin = Vi * W + Ui  # (M*KS^2_valid,)
    depth_flat = torch.full((H*W,), float("inf"), device=device, dtype=dtype)

    # 需要 PyTorch 1.12+/2.x
    assert hasattr(torch, "scatter_reduce"), "PyTorch>=1.12 required for scatter_reduce_('amin')"
    depth_flat.scatter_reduce_(0, lin, Zi, reduce="amin", include_self=True)

    depth_min = depth_flat.view(H, W)  # 局部z最小（splat后）
    mask_proj = torch.isfinite(depth_min) & (depth_min > 0)
    mask_proj = mask_proj.to(torch.uint8)

    # 若有先验mask，与之相与
    if mask_in is not None:
        m = mask_in.to(device=device)
        if m.dtype != torch.uint8 and m.dtype != torch.int8:
            m = (m > 0.5).to(torch.uint8)
        mask_proj = (mask_proj & m)

    # 3) 在渲染图上做 5x5 滑窗 Top-K（K=3）最小深度聚合（mean/median）
    # 把 inf/0 置为 +inf，便于 topK 取“最小值”
    depth_work = torch.where((depth_min > 0) & torch.isfinite(depth_min),
                             depth_min, torch.full_like(depth_min, float("inf")))
    # unfold: (1,1,H,W) -> (1, 25, H*W)
    pad = (r, r, r, r)  # left,right,top,bottom
    depth_pad = F.pad(depth_work[None, None, :, :], pad=pad, mode="constant", value=float("inf"))
    patches = F.unfold(depth_pad, kernel_size=splat_ks, padding=0)  # (1, KS^2, H*W)
    patches = patches.squeeze(0).transpose(0,1)  # (H*W, KS^2)

    # 取最小的 topk
    k = min(topk, patches.shape[1])
    # topk 最小 = 对负号取最大
    vals, _ = torch.topk(-patches, k=k, dim=1, largest=True)
    vals = -vals  # (H*W, k)

    # 无效的（=inf）过滤：只有 <inf 的才计入聚合
    valid_k = vals.isfinite()
    # 替换 inf 为 0，便于求和；同时计数用 valid_k
    vals_masked = torch.where(valid_k, vals, torch.zeros_like(vals))
    cnt = valid_k.sum(dim=1).clamp_min(1)  # 至少为1，避免除零
    if agg == "median":
        # 简易中位数：当 cnt<k 时，等价于对有效的排序中位数
        # 这里用 mean 近似中位数会更快；如一定要精确中位数可再 topk/排序一次
        depth_robust_flat = (vals_masked.sum(dim=1) / cnt)
    else:
        # mean
        depth_robust_flat = (vals_masked.sum(dim=1) / cnt)

    depth_robust = depth_robust_flat.view(H, W)
    # 把“全无有效邻域”的像素置 0
    any_valid = (patches.isfinite() & (patches < float("inf"))).any(dim=1).view(H, W)
    depth_robust = torch.where(any_valid, depth_robust, torch.zeros_like(depth_robust))

    # 4) 与 depth_ref 做一致性过滤（使用稳健深度）
    d2 = torch.nan_to_num(depth_ref, nan=0.0, posinf=0.0, neginf=0.0)

    valid_cmp = (mask_proj > 0) & (d2 > 0) & (depth_robust > 0)
    thr = torch.maximum(
        torch.full_like(depth_robust, tau_abs),
        tau_rel * depth_robust
    )
    delta = torch.abs(d2 - depth_robust)
    ok = (delta <= thr) & valid_cmp

    mask_refined = torch.zeros_like(mask_proj)
    mask_refined[ok] = 1
    return mask_refined, depth_robust, mask_proj

@torch.no_grad()
def bbox_xyxy_from_mask(
    mask: torch.Tensor,          # (H,W) bool/uint8/float
    expand_ratio: float = 1.0,   # Expansion ratio around the center; treated as 1 if < 1
    on_empty: str = "none",      # "none" -> returns None; "full" -> returns full image bbox
) -> Optional[List[int]]:
    """
    Returns: [x0, y0, x1, y1] (int) or None
    Note: The result is clipped to image boundaries and is at least 1x1 pixel.
    """
    if mask.dtype != torch.bool:
        mask = mask > 0

    H, W = int(mask.shape[-2]), int(mask.shape[-1])

    # Handle empty mask
    if not mask.any():
        if on_empty == "full":
            return [0, 0, W - 1, H - 1]
        return None

    # Foreground coordinates (N,2) [y,x]
    idx = torch.nonzero(mask, as_tuple=False)
    y0 = int(idx[:, 0].min().item()); y1 = int(idx[:, 0].max().item())
    x0 = int(idx[:, 1].min().item()); x1 = int(idx[:, 1].max().item())

    w = x1 - x0 + 1
    h = y1 - y0 + 1

    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    scale = max(1.0, float(expand_ratio))
    new_w = int(min(W, max(1, int(torch.ceil(torch.tensor(w * scale)).item()))))
    new_h = int(min(H, max(1, int(torch.ceil(torch.tensor(h * scale)).item()))))

    x0n = int(round(cx) - new_w // 2)
    y0n = int(round(cy) - new_h // 2)

    x0n = max(0, min(x0n, W - new_w))
    y0n = max(0, min(y0n, H - new_h))

    x1n = x0n + new_w - 1
    y1n = y0n + new_h - 1

    return [x0n, y0n, x1n, y1n]





# Geometric & Rotation Utilities
def pose_to_matrix(pose_params: torch.Tensor) -> torch.Tensor:
    """Converts 7D pose parameters to a 4x4 transformation matrix using PyTorch.

    The 7D pose consists of a 3D translation vector, a 3D rotation axis,
    and a rotation angle. The conversion from axis-angle to a rotation matrix
    is performed using Rodrigues' rotation formula.

    Args:
        pose_params (torch.Tensor): A tensor of 7 elements representing the pose:
            [tx, ty, tz, axis_x, axis_y, axis_z, angle_rad].

    Returns:
        torch.Tensor: The corresponding 4x4 homogeneous transformation matrix.
    """
    if pose_params.numel() != 7:
        raise ValueError("Pose params must be a tensor with 7 elements.")
    device = pose_params.device
    dtype = pose_params.dtype
    
    t = pose_params[0:3]
    axis = pose_params[3:6]
    angle = pose_params[6].unsqueeze(0) # Keep it as a 1-element tensor

    norm = torch.linalg.norm(axis)
    if norm < 1e-6:
        # No rotation, return identity matrix for rotation part.
        rotation_matrix = torch.eye(3, device=device, dtype=dtype)
    else:
        # Normalize the rotation axis.
        axis = axis / norm
        
        # Rodrigues' rotation formula implementation in PyTorch.
        K = torch.zeros((3, 3), device=device, dtype=dtype)
        K[0, 1], K[1, 0] = -axis[2], axis[2]
        K[0, 2], K[2, 0] = axis[1], -axis[1]
        K[1, 2], K[2, 1] = -axis[0], axis[0]
        
        I = torch.eye(3, device=device, dtype=dtype)
        rotation_matrix = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)

    transform_matrix = torch.eye(4, device=device, dtype=dtype)
    transform_matrix[:3, :3] = rotation_matrix
    transform_matrix[:3, 3] = t
    return transform_matrix

def quat_xyzw_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Converts a quaternion to a 3x3 rotation matrix using PyTorch.

    The input quaternion is expected in [x, y, z, w] format. It is first
    normalized to ensure it is a unit quaternion.

    Args:
        q (torch.Tensor): A 4-element tensor representing the quaternion (x, y, z, w).

    Returns:
        torch.Tensor: The corresponding 3x3 rotation matrix.
    """
    q = q / (torch.linalg.norm(q) + 1e-12)
    x, y, z, w = q[0], q[1], q[2], q[3]
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    R = torch.stack([
        torch.stack([1 - 2*(yy + zz),     2*(xy - wz),       2*(xz + wy)]),
        torch.stack([    2*(xy + wz),  1 - 2*(xx + zz),      2*(yz - wx)]),
        torch.stack([    2*(xz - wy),     2*(yz + wx),    1 - 2*(xx + yy)])
    ])
    return R.to(q.dtype)

def matrix_to_quaternion_tensor(matrix: torch.Tensor) -> torch.Tensor:
    """Converts a 3x3 rotation matrix tensor to a quaternion tensor (x,y,z,w).

    Args:
        matrix (torch.Tensor): The 3x3 rotation matrix.

    Returns:
        torch.Tensor: The corresponding 4-element quaternion (x, y, z, w).
    
    Note:
        This function acts as a boundary to SciPy, which requires a NumPy array.
    """
    if matrix.requires_grad:
        mat_np = matrix.detach().cpu().numpy()
    else:
        mat_np = matrix.cpu().numpy()
    q_np = ScipyRotation.from_matrix(mat_np).as_quat()
    return torch.from_numpy(q_np).to(device=matrix.device, dtype=matrix.dtype)

def quaternion_to_axis_angle_tensor(q: torch.Tensor) -> (torch.Tensor, torch.Tensor):
    """Converts a quaternion tensor to its axis-angle representation.

    Args:
        q (torch.Tensor): The quaternion tensor (x, y, z, w).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - axis (torch.Tensor): The 3D rotation axis.
            - angle_deg (torch.Tensor): The rotation angle in degrees.

    Note:
        This function acts as a boundary to SciPy, which requires a NumPy array.
    """
    if q.requires_grad:
        q_np = q.detach().cpu().numpy()
    else:
        q_np = q.cpu().numpy()
        
    r = ScipyRotation.from_quat(q_np)
    rot_vec = r.as_rotvec()
    angle_rad = np.linalg.norm(rot_vec)

    if angle_rad < 1e-8:
        axis_np = np.array([0.0, 0.0, 1.0])
        angle_deg_np = 0.0
    else:
        axis_np = rot_vec / angle_rad
        angle_deg_np = np.degrees(angle_rad)

    axis = torch.from_numpy(axis_np).to(device=q.device, dtype=q.dtype)
    angle_deg = torch.tensor(angle_deg_np, device=q.device, dtype=q.dtype)
    return axis, angle_deg

def quaternion_angular_error(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Calculates the angular difference between two quaternions.

    The error is the shortest angle required to rotate from one orientation
    to the other. The calculation is robust to the sign ambiguity of quaternions.

    Args:
        q1 (torch.Tensor): The first quaternion (x, y, z, w).
        q2 (torch.Tensor): The second quaternion (x, y, z, w).

    Returns:
        torch.Tensor: A scalar tensor containing the angular error in degrees.
    """
    q1 = q1 / torch.linalg.norm(q1)
    q2 = q2 / torch.linalg.norm(q2)
    dot_product = torch.clip(torch.dot(q1, q2), -1.0, 1.0)
    angle_rad = 2 * torch.acos(torch.abs(dot_product))
    return torch.rad2deg(angle_rad)

def get_perspective_rotation(translation_vector: torch.Tensor, up: torch.Tensor = None) -> torch.Tensor:
    """Computes a rotation matrix to align the camera's z-axis with a translation vector.

    This creates a "look-at" rotation matrix where the camera is positioned at the
    origin and looks towards the point defined by the translation_vector. This is
    used to normalize the perspective of point clouds before feeding them to the model.

    Args:
        translation_vector (torch.Tensor): A 3D tensor representing the target direction.
        up (torch.Tensor, optional): The "up" vector for the camera view, typically
            (0, -1, 0) for computer vision. Defaults to None, which creates this vector.

    Returns:
        torch.Tensor: The resulting 3x3 perspective rotation matrix.
    """
    device = translation_vector.device
    dtype = translation_vector.dtype
    if up is None:
        up = torch.tensor([0.0, -1.0, 0.0], device=device, dtype=dtype)

    t = translation_vector
    if torch.linalg.norm(t) < 1e-8:
        return torch.eye(3, device=device, dtype=dtype)
        
    z_cam = t / torch.linalg.norm(t)
    x_cam = torch.cross(up, z_cam)
    if torch.linalg.norm(x_cam) < 1e-8:
        # Handle cases where 'up' is parallel to 't'
        x_cam = torch.cross(torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype), z_cam)
    x_cam /= torch.linalg.norm(x_cam)
    y_cam = torch.cross(z_cam, x_cam)
    R = torch.stack([x_cam, y_cam, z_cam], dim=1)
    return R

def project_to_so3(R: torch.Tensor) -> torch.Tensor:
    """Projects a 3x3 matrix to the SO(3) group (proper rotation matrices) using SVD.

    This ensures that the matrix is a valid rotation matrix with determinant +1,
    correcting for any numerical inaccuracies that might have accumulated.

    Args:
        R (torch.Tensor): An approximately orthogonal 3x3 matrix.

    Returns:
        torch.Tensor: The closest valid 3x3 rotation matrix in SO(3).
    """
    U, _, Vh = torch.linalg.svd(R)
    V = Vh.mH # Hermitian transpose
    Rn = U @ V.T
    # Ensure it's a right-handed system
    if torch.linalg.det(Rn) < 0:
        V[:, -1] *= -1
        Rn = U @ V.T
    return Rn

def quaternion_to_axis_angle(q_np):
    """
    Converts a quaternion to its axis-angle representation.

    Args:
        q_np (np.ndarray): A numpy array representing the quaternion (x, y, z, w).

    Returns:
        tuple: A tuple containing the rotation axis (np.ndarray) and angle (float, in degrees).
    """
    # Ensure it's a unit quaternion
    q_np = q_np / np.linalg.norm(q_np)
    # Use Scipy to perform the conversion
    r = ScipyRotation.from_quat(q_np)
    rot_vec = r.as_rotvec()
    angle_rad = np.linalg.norm(rot_vec)

    # Handle the case of no rotation (angle is zero)
    if angle_rad < 1e-8:
        return np.array([0.0, 0.0, 1.0]), 0.0

    axis = rot_vec / angle_rad
    angle_deg = np.degrees(angle_rad)
    return axis, angle_deg

def matrix_to_quaternion(matrix):
    """Converts a 3x3 rotation matrix to a Scipy quaternion (x,y,z,w)."""
    return ScipyRotation.from_matrix(matrix).as_quat()

def icp_refine_T2_projective(
    T2_init: torch.Tensor,            # (4,4) float32
    depth2: torch.Tensor,             # (H,W) float32, meters; 0/NaN invalid
    camK: torch.Tensor,               # (3,3) float32
    obj_pcd: torch.Tensor,            # (N,3) float32, object coords (meters)
    obj_nrm: torch.Tensor,            # (N,3) float32, object-space normals
    mask2: torch.Tensor = None,       # (H,W) uint8/bool/float
    max_iters: int = 3,
    robust_kind: str = "tukey",       # {"tukey","huber","cauchy","lorentzian", None}
    T1_mat_gt: torch.Tensor = None,
    T2_mat_gt: torch.Tensor = None,
    flag_print: bool = True,
):
    """
    Open3D point-to-plane ICP（方法1版）：
    - 源点云保持在“物体坐标系”，不预先应用 T2_init
    - 把 init=T2_init 交给 Open3D 使用（避免双重变换）
    - 取消对 o3d.pipelines.registration 的别名，防止 reg 作用域问题
    """
    import numpy as np
    import open3d as o3d

    device = T2_init.device
    H, W = int(depth2.shape[0]), int(depth2.shape[1])

    # ---------- 0) to CPU / numpy ----------
    K = camK.detach().cpu().numpy().astype(np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    depth_np = depth2.detach().cpu().numpy().astype(np.float32)
    depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=0.0, neginf=0.0)

    if mask2 is not None:
        m2 = mask2.detach().cpu().numpy()
        if m2.dtype != np.bool_:
            if m2.dtype == np.uint8:
                m2 = m2 > 0
            else:
                m2 = m2 > 0.5
        # 可选：轻微腐蚀减小边界误匹配
        # import cv2
        # m2 = cv2.erode(m2.astype(np.uint8), np.ones((3,3), np.uint8), iterations=1).astype(bool)
        depth_np = depth_np * m2.astype(np.float32)

    # ---------- 1) depth -> target point cloud (camera-2) ----------
    depth_img = o3d.geometry.Image(depth_np)  # meters
    intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)

    pcd_tgt = o3d.geometry.PointCloud.create_from_depth_image(
        depth=depth_img,
        intrinsic=intrinsic,
        extrinsic=np.eye(4),
        depth_scale=1.0,               # 米制
        depth_trunc=10.0,
        project_valid_depth_only=True,
    )
    if len(pcd_tgt.points) == 0:
        info = {"early_stop": True, "o3d_fitness": 0.0, "o3d_rmse": float("inf")}
        T_out = T2_init.clone()
        if T2_mat_gt is not None:
            if flag_print:
                print("no valid points, return same pose -------")
                print_pose_estimation_results(T1_mat_gt, T_out, T2_mat_gt, flow_tag="icp")
        return T_out, info

    # 目标法线（PTP 用 target normals）
    pcd_tgt.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    pcd_tgt.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))

    # ---------- 2) source point cloud: keep in OBJECT frame (不要应用 T2_init) ----------
    pts_o = obj_pcd.detach().cpu().numpy().astype(np.float64)
    nrm_o = obj_nrm.detach().cpu().numpy().astype(np.float64)

    pcd_src = o3d.geometry.PointCloud()
    pcd_src.points  = o3d.utility.Vector3dVector(pts_o)   # 物体系
    pcd_src.normals = o3d.utility.Vector3dVector(nrm_o)   # 物体系（可有可无）

    # （可选）体素下采样，提升稳健性与速度
    # 根据物体尺度估个体素
    scl = float(np.percentile(np.linalg.norm(pts_o, axis=1), 90) + 1e-6)
    max_corr_dist = float(np.clip(0.02 * scl, 0.005, 0.10))  # [0.5cm, 10cm]
    voxel = max_corr_dist * 0.5
    if voxel > 0:
        pcd_src = pcd_src.voxel_down_sample(voxel)
        pcd_tgt = pcd_tgt.voxel_down_sample(voxel)

    # ---------- 3) robust kernel ----------
    kernel = None
    delta = max_corr_dist  # 用和对应距离同量级的鲁棒阈值更合理
    try:
        # 新 API：Loss + RobustKernel
        if robust_kind:
            kind = robust_kind.lower()
            if kind == "tukey" and hasattr(o3d.pipelines.registration, "TukeyLoss"):
                kernel = o3d.pipelines.registration.RobustKernel(
                    o3d.pipelines.registration.TukeyLoss(delta)
                )
            elif kind == "huber" and hasattr(o3d.pipelines.registration, "HuberLoss"):
                kernel = o3d.pipelines.registration.RobustKernel(
                    o3d.pipelines.registration.HuberLoss(delta)
                )
            elif kind == "cauchy" and hasattr(o3d.pipelines.registration, "CauchyLoss"):
                kernel = o3d.pipelines.registration.RobustKernel(
                    o3d.pipelines.registration.CauchyLoss(delta)
                )
            elif kind == "lorentzian" and hasattr(o3d.pipelines.registration, "LorentzLoss"):
                kernel = o3d.pipelines.registration.RobustKernel(
                    o3d.pipelines.registration.LorentzLoss(delta)
                )
    except Exception:
        kernel = None  # 回退不用核

    # 估计器
    try:
        estimation = (o3d.pipelines.registration.TransformationEstimationPointToPlane(
            robust_kernel=kernel
        ) if kernel is not None else
            o3d.pipelines.registration.TransformationEstimationPointToPlane())
    except TypeError:
        # 老版本可能只接受位置参数
        estimation = (o3d.pipelines.registration.TransformationEstimationPointToPlane(kernel)
                      if kernel is not None else
                      o3d.pipelines.registration.TransformationEstimationPointToPlane())

    # ---------- 4) criteria ----------
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=int(max(1, max_iters))
    )

    # ---------- 5) run ICP ----------
    T_init = T2_init.detach().cpu().numpy().astype(np.float64)
    result = o3d.pipelines.registration.registration_icp(
        source=pcd_src,
        target=pcd_tgt,
        max_correspondence_distance=max_corr_dist,
        init=T_init,                            # 关键：让 Open3D 应用初始位姿
        estimation_method=estimation,
        criteria=criteria,
    )

    T_ref = result.transformation.astype(np.float64)
    T_out = torch.from_numpy(T_ref).to(device=device, dtype=torch.float32)

    info = {
        "early_stop": False,
        "o3d_fitness": float(getattr(result, "fitness", 0.0)),
        "o3d_rmse": float(getattr(result, "inlier_rmse", 0.0)),
        "max_corr_dist": max_corr_dist,
        "num_src": int(len(pcd_src.points)),
        "num_tgt": int(len(pcd_tgt.points)),
        "robust_kernel": (robust_kind if kernel is not None else None),
        "voxel": voxel,
    }

    if T2_mat_gt is not None:
        info["final_vs_gt"] = {}
        if flag_print:
            print_pose_estimation_results(
                T1_mat=T1_mat_gt,
                T2_mat_pred=T_out,
                T2_mat_gt=T2_mat_gt,
                flow_tag="icp"
            )

    return T_out, info

@torch.no_grad()
def depth_fit_ratio(depth_proj: torch.Tensor,
                    depth_ref: torch.Tensor,
                    obj_pcd: torch.Tensor,
                    obj_diameter: float,
                    eps: float = 1e-9) -> float:
    """
    Compares `depth_proj` against `depth_ref` (without using an external mask):
    - Computes MAE only for pixels where `depth_ref >= depth_proj` (assuming `depth_ref < depth_proj`
      might be occluded by foreground, thus ignored).
    - Returns `min(1, MAE / object_point_cloud_diameter)`.
    - Returns 1.0 if any error occurs, or if no valid pixels/invalid diameter.
    """

    device = depth_ref.device
    dtype  = depth_ref.dtype

    z_pred = depth_proj.to(device=device, dtype=dtype)
    z_obs  = depth_ref.to(device=device, dtype=dtype)

    # Filter out invalid values (non-finite, <=0)
    valid = (torch.isfinite(z_pred) & torch.isfinite(z_obs) &
                (z_pred > 0) & (z_obs > 0) &
                (z_obs >= z_pred))  # Only compare regions not occluded by foreground

    if not torch.any(valid):
        return 1.0

    # Compute per-pixel difference
    diff = (z_obs[valid] - z_pred[valid]).abs()
    
    # Clip: capped by object diameter
    diff = torch.clamp(diff, max=obj_diameter)

    mae = diff.mean()

    ratio = 1 - (mae / obj_diameter).clamp(max=1.0)
    return ratio

def mix_T_matrix(T1: torch.Tensor, T2: torch.Tensor, r1: float, r2: float,
                  orthonormalize: bool = True) -> torch.Tensor:
    """
    Blend two SE(3) transforms:
      - Rotation (geodesic on SO(3)): R_mix = R1 * exp( alpha * log(R1^T R2) ), alpha = r2/(r1+r2)
      - Translation (linear): t_mix = w1*t1 + w2*t2, w1=r1/(r1+r2), w2=r2/(r1+r2)

    Args:
        T1, T2: (4,4) homogeneous transforms (torch.float32 preferred).
        r1, r2: scalar weights.
        orthonormalize: project final R to SO(3) via SVD (remove tiny drift).

    Returns:
        T_mix: (4,4) torch.Tensor
    """
    assert T1.shape == (4,4) and T2.shape == (4,4), "T1/T2 must be 4x4"
    device = T1.device
    T1 = T1.to(dtype=torch.float32, device=device)
    T2 = T2.to(dtype=torch.float32, device=device)

    s = float(r1) + float(r2)
    if s <= 0:
        w1 = w2 = 0.5
    else:
        w1 = float(r1) / s
        w2 = float(r2) / s
    alpha = w2  # 同 r2/(r1+r2)

    # ---- helpers (local, inlined) ----
    def _so3_log(R: torch.Tensor) -> torch.Tensor:
        # return 3-vector (axis*angle), angle in radians
        R = R.to(torch.float32)
        trace = R.trace()
        cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
        theta = torch.acos(cos_theta)
        if theta < 1e-5:
            w = 0.5 * (R - R.t())
            return torch.tensor([w[2,1], w[0,2], w[1,0]], dtype=torch.float32, device=R.device)
        sin_theta = torch.sin(theta)
        scale = theta / (2.0 * sin_theta + 1e-12)
        w = scale * (R - R.t())
        return torch.tensor([w[2,1], w[0,2], w[1,0]], dtype=torch.float32, device=R.device)

    def _so3_exp(v: torch.Tensor) -> torch.Tensor:
        # v: 3-vector (axis*angle) -> 3x3 rotation
        v = v.to(torch.float32)
        theta = torch.linalg.norm(v)
        I = torch.eye(3, dtype=torch.float32, device=v.device)
        if theta < 1e-8:
            wx, wy, wz = v
            W = torch.tensor([[0.0, -wz,  wy],
                              [wz,  0.0, -wx],
                              [-wy, wx,  0.0]], dtype=torch.float32, device=v.device)
            return I + W
        a = v / theta
        ax, ay, az = a
        A = torch.tensor([[0.0, -az,  ay],
                          [az,  0.0, -ax],
                          [-ay, ax,  0.0]], dtype=torch.float32, device=v.device)
        s, c = torch.sin(theta), torch.cos(theta)
        return I + s * A + (1.0 - c) * (A @ A)

    def _project_to_so3(R: torch.Tensor) -> torch.Tensor:
        U, _, Vt = torch.linalg.svd(R)
        R_proj = U @ Vt
        if torch.det(R_proj) < 0:
            U[:, -1] *= -1
            R_proj = U @ Vt
        return R_proj
    # ---- end helpers ----

    # rotations
    R1 = T1[:3, :3]
    R2 = T2[:3, :3]
    R_rel = R1.transpose(0,1) @ R2
    v = _so3_log(R_rel)
    R_mix = R1 @ _so3_exp(alpha * v)
    if orthonormalize:
        R_mix = _project_to_so3(R_mix)

    # translations
    t1 = T1[:3, 3]
    t2 = T2[:3, 3]
    t_mix = (w1 * t1) + (w2 * t2)

    # assemble
    T_mix = torch.eye(4, dtype=torch.float32, device=device)
    T_mix[:3, :3] = R_mix
    T_mix[:3, 3]  = t_mix
    return T_mix

@torch.no_grad()
def pnp_from_flow_two_frames(
    depth1: torch.Tensor,        # (H,W) float32, meters (>0 valid)
    depth2: torch.Tensor,        # (H,W) float32, meters (>0 valid)  (only used for validity check; optional)
    mask1_select: torch.Tensor,  # (H,W) uint8/bool/float {0,1} in frame1
    flow12: torch.Tensor,        # (H,W,2) float32, from frame1 -> frame2 (pixels)
    camK: torch.Tensor,          # (3,3) float32
    min_pts: int = 8,            # minimal required correspondences for PnP-RANSAC
    ransac_reproj_error: float = 3.0,  # px
    ransac_confidence: float = 0.999,
    ransac_iters: int = 2000,
):
    """
    Returns:
        T_2from1: (4,4) torch.float32, transform mapping 3D points from cam1 to cam2 coordinates.
        mask2_select: (H,W) torch.uint8, flow-mapped mask (only positions used in PnP are 1)
        info: dict with counters and inliers
    """
        
    def bilinear_sample_scalar_valid(depth_hw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Return a boolean mask indicating if bilinear neighborhood around (x,y) has valid (>0 & finite) depth.
        """
        H, W = depth_hw.shape
        x0 = torch.floor(x); y0 = torch.floor(y)
        x1 = x0 + 1;         y1 = y0 + 1
        x0i = torch.clamp(x0.long(), 0, W - 1); x1i = torch.clamp(x1.long(), 0, W - 1)
        y0i = torch.clamp(y0.long(), 0, H - 1); y1i = torch.clamp(y1.long(), 0, H - 1)

        v00 = depth_hw[y0i, x0i]; v01 = depth_hw[y1i, x0i]
        v10 = depth_hw[y0i, x1i]; v11 = depth_hw[y1i, x1i]
        m00 = (torch.isfinite(v00) & (v00 > 0))
        m01 = (torch.isfinite(v01) & (v01 > 0))
        m10 = (torch.isfinite(v10) & (v10 > 0))
        m11 = (torch.isfinite(v11) & (v11 > 0))
        return (m00 | m01 | m10 | m11)
    
    dev = depth1.device
    H, W = depth1.shape

    # ---- 1) Build 2D-2D correspondences from mask1_select & flow ----
    # valid in frame1
    m1 = (mask1_select > 0.5) if mask1_select.dtype != torch.bool else mask1_select
    flow_valid = torch.isfinite(flow12[...,0]) & torch.isfinite(flow12[...,1])
    z1_valid   = torch.isfinite(depth1) & (depth1 > 0)

    valid_src = (m1 & flow_valid & z1_valid)
    if valid_src.sum().item() < min_pts:
        # not enough correspondences
        T = torch.eye(4, dtype=torch.float32, device=dev)
        mask2_sel = torch.zeros((H,W), dtype=torch.uint8, device=dev)
        return T, mask2_sel, {"early_stop": True, "num_src": int(valid_src.sum().item())}

    y1, x1 = torch.where(valid_src)
    u = flow12[y1, x1, 0]
    v = flow12[y1, x1, 1]
    x2f = x1.to(torch.float32) + u
    y2f = y1.to(torch.float32) + v

    # ---- 2) Optional: check depth2 validity at target (not strictly needed for PnP) ----
    # Keep points whose target is inside image; optionally also require depth2>0
    in_img = (x2f >= 0) & (x2f <= (W - 1)) & (y2f >= 0) & (y2f <= (H - 1))
    if depth2 is not None:
        # bilinear sample a validity mask from depth2
        z2 = bilinear_sample_scalar_valid(depth2.to(torch.float32), x2f, y2f)  # validity only
        in_img = in_img & z2  # require target depth to exist (optional but robust)
    # filter
    x1 = x1[in_img]; y1 = y1[in_img]
    x2f = x2f[in_img]; y2f = y2f[in_img]
    if x1.numel() < min_pts:
        T = torch.eye(4, dtype=torch.float32, device=dev)
        mask2_sel = torch.zeros((H,W), dtype=torch.uint8, device=dev)
        return T, mask2_sel, {"early_stop": True, "num_src": int(x1.numel())}

    # ---- 3) Build 3D-2D for PnP: 3D from frame1 depth + K^-1; 2D from frame2 pixels ----
    z1 = depth1[y1, x1].to(torch.float32)
    fx, fy, cx, cy = camK[0,0], camK[1,1], camK[0,2], camK[1,2]
    X = (x1.to(torch.float32) - cx) * z1 / fx
    Y = (y1.to(torch.float32) - cy) * z1 / fy
    Z = z1
    obj_pts_cam1 = torch.stack([X, Y, Z], dim=1)             # (N,3) in cam1 frame
    img_pts_cam2 = torch.stack([x2f, y2f], dim=1)            # (N,2) in pixel coords (frame2)

    # ---- 4) Run PnP-RANSAC (OpenCV) ----
    obj_np = obj_pts_cam1.detach().cpu().numpy().astype(np.float32)
    img_np = img_pts_cam2.detach().cpu().numpy().astype(np.float32)
    K_np   = camK.detach().cpu().numpy().astype(np.float64)
    dist   = None

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=obj_np,
        imagePoints=img_np,
        cameraMatrix=K_np,
        distCoeffs=dist,
        useExtrinsicGuess=False,
        iterationsCount=int(ransac_iters),
        reprojectionError=float(ransac_reproj_error),
        confidence=float(ransac_confidence),
        flags=cv2.SOLVEPNP_EPNP,  # EPNP is fast; can switch to ITERATIVE if needed
    )
    if not ok or inliers is None or len(inliers) < 3:
        # Fall back to identity if PnP fails
        T = torch.eye(4, dtype=torch.float32, device=dev)
        mask2_sel = torch.zeros((H,W), dtype=torch.uint8, device=dev)
        return T, mask2_sel, {"early_stop": True, "pnp_ok": bool(ok), "num_inliers": 0, "num_used": int(obj_np.shape[0])}

    R2, _ = cv2.Rodrigues(rvec)
    t2    = tvec.reshape(3)
    T_np = np.eye(4, dtype=np.float32)
    T_np[:3,:3] = R2.astype(np.float32)
    T_np[:3, 3] = t2.astype(np.float32)
    T_2from1 = torch.from_numpy(T_np).to(device=dev, dtype=torch.float32)

    # ---- 5) Build mask2_select for visualization/consumption ----
    mask2_sel = torch.zeros((H,W), dtype=torch.uint8, device=dev)
    x2i = torch.clamp(x2f.round().to(torch.int64), 0, W-1)
    y2i = torch.clamp(y2f.round().to(torch.int64), 0, H-1)
    mask2_sel[y2i, x2i] = 1

    info = {
        "early_stop": False,
        "pnp_ok": True,
        "num_inliers": int(len(inliers)),
        "num_used": int(obj_np.shape[0]),
    }
    return T_2from1, mask2_sel, info




# Final Pose Evaluation Metrics
def compute_ADD_metrics_with_auc(list_T2_pred_t: list, list_T2_gt_t: list, 
                                 verts_t: torch.Tensor, diameter: float = None, 
                                 num_thresh: int = 1000) -> dict:
    """Computes ADD, ADD-S, and AUC metrics for a set of predicted poses.

    This function accepts lists of pose tensors and model vertices, but performs
    the final calculations in NumPy, as ADD-S relies on a k-d tree from SciPy.

    Args:
        list_T2_pred_t (list): A list of 4x4 predicted pose tensors.
        list_T2_gt_t (list): A list of 4x4 ground truth pose tensors.
        verts_t (torch.Tensor): The object's model vertices, shape (N, 3).
        diameter (float, optional): The object's diameter. If None, it is computed
            from the vertex bounding box diagonal.
        num_thresh (int): The number of thresholds for AUC calculation.

    Returns:
        dict: A dictionary containing the mean ADD, mean ADD-S, AUC for both, and the
              threshold (0.1 * diameter) used for AUC.
    """
    # Boundary: Convert final poses and vertices to numpy for scipy/numpy-based metrics.
    list_T2_pred = [T.cpu().numpy() for T in list_T2_pred_t]
    list_T2_gt = [T.cpu().numpy() for T in list_T2_gt_t]
    verts = verts_t.cpu().numpy()

    V = np.asarray(verts, dtype=np.float64)
    if diameter is None:
        diameter = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))

    errors_add, errors_adds = [], []
    for T_pred, T_gt in zip(list_T2_pred, list_T2_gt):
        R_pred, t_pred = T_pred[:3, :3], T_pred[:3, 3]
        R_gt,   t_gt   = T_gt[:3, :3],   T_gt[:3, 3]
        
        pts_pred = (R_pred @ V.T).T + t_pred.reshape(1, 3)
        pts_gt   = (R_gt   @ V.T).T + t_gt.reshape(1, 3)
        
        errors_add.append(_add_distance(pts_pred, pts_gt))
        errors_adds.append(_adds_distance(pts_pred, pts_gt))

    tmax = 0.1 * float(diameter)
    # _auc_at_thresholds, _add_distance, _adds_distance are numpy-based helpers, assumed to exist
    return {
        "mean_add": float(np.mean(errors_add)) if errors_add else np.nan,
        "mean_adds": float(np.mean(errors_adds)) if errors_adds else np.nan,
        "auc_add_01d": _auc_at_thresholds(errors_add, tmax, num=num_thresh),
        "auc_adds_01d": _auc_at_thresholds(errors_adds, tmax, num=num_thresh),
        "tmax": tmax
    }

def _add_distance(pts_pred, pts_gt):
    # mean point-to-point distance
    return np.linalg.norm(pts_pred - pts_gt, axis=1).mean()

def _adds_distance(pts_pred, pts_gt):
    # mean nearest-neighbor distance
    tree = cKDTree(pts_gt)
    dists, _ = tree.query(pts_pred, k=1)
    return dists.mean()

def _auc_at_thresholds(dists, t_max, num=1000):
    """
    AUC over thresholds in [0, t_max].
    Accuracy(t) = mean(d <= t). AUC normalized by t_max.
    """
    if len(dists) == 0:
        return np.nan
    d = np.asarray(dists, dtype=np.float64)
    ts = np.linspace(0.0, float(t_max), num=num, dtype=np.float64)
    acc = np.array([(d <= t).mean() for t in ts], dtype=np.float64)
    area = np.trapz(acc, ts)
    return float(area / float(t_max) if t_max > 0 else np.nan)

def evaluate_and_print_final_results(list_T2_pred, list_T2_gt, static_data):
    """Computes and prints the final evaluation metrics."""
    print("\n--- Final Evaluation ---")
    res = compute_ADD_metrics_with_auc(
        list_T2_pred, list_T2_gt, static_data["mesh_verts"], diameter=None, num_thresh=1000
    )
    print("==================================================")
    print("ADD / ADD-S + AUC@0.1d")
    print("==================================================")
    print(f"Mean ADD:            {res['mean_add']:.6f}")
    print(f"Mean ADD-S:          {res['mean_adds']:.6f}")
    print(f"AUC(ADD)  @0.1d:     {res['auc_add_01d']:.6f}")
    print(f"AUC(ADD-S)@0.1d:     {res['auc_adds_01d']:.6f}")
    print(f"t_max (0.1d):        {res['tmax']:.6f}")
    print("==================================================")

@torch.no_grad()
def summarize_pose_flow_metrics(
    list_T2_pred: List[torch.Tensor],
    list_T2_pred_select: List[torch.Tensor],
    list_T2_gt: List[torch.Tensor],
    list_T1_gt: List[torch.Tensor],
    list_epe: List[float],
    list_epe_select: List[float],
    *,
    verbose: bool = True,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """
    计算以下指标（pred 与 pred_select 各一套）：
      - sum(dt')/sum(dt)
      - avg(dt'), avg(dt)
      - sum(drot_deg')/sum(drot_deg)
      - avg(drot_deg'), avg(drot_deg)
      - avg_epe, avg_epe_select

    定义（逐帧）：
      t1 = T1_gt[:3,3]，t2 = T2_gt[:3,3]，t2' = T2_pred[:3,3] 或 T2_pred_select[:3,3]
        dt  = || (t2 - t1) ||
        dt' = || (t2' - t2) ||

      R1 = T1_gt[:3,:3]，R2 = T2_gt[:3,:3]，R2' = T2_pred[:3,:3] 或 T2_pred_select[:3,:3]
        dR  = R2 @ R1^T           （真实旋转变化）
        dR' = R2 @ (R2')^T        （预测剩余旋转差）
        drot_deg  = angle(dR)     （轴角的角度部分，单位°）
        drot_deg' = angle(dR')

    Args:
        lists: 各列表长度一致，对应同一批帧。
        verbose: True 时打印汇总；False 仅返回字典。
        device: 计算所用设备（仅用于安全 to(device)）。

    Returns:
        dict: 包含 pred 与 pred_select 两套统计的字典。
    """
    assert len(list_T2_pred) == len(list_T2_pred_select) == len(list_T2_gt) == len(list_T1_gt), \
        "Input lists must have the same length."

    def _rot_angle_deg(R: torch.Tensor) -> float:
        """
        将 3x3 旋转矩阵转换为轴角的角度（度）。数值稳定处理。
        """
        # angle = arccos( (trace(R)-1)/2 )
        tr = torch.clamp((torch.trace(R.to(torch.float64)) - 1.0) / 2.0, -1.0, 1.0)
        ang = torch.arccos(tr).to(torch.float64)
        return float(torch.rad2deg(ang).item())

    def _accumulate_for_one_pred(list_T2_pred_like: List[torch.Tensor]) -> Dict[str, float]:
        dt_list, dtp_list = [], []
        drot_list, drotp_list = [], []

        for T2_pred_i, T2_gt_i, T1_gt_i in zip(list_T2_pred_like, list_T2_gt, list_T1_gt):
            T2_pred_i = T2_pred_i.to(device)
            T2_gt_i   = T2_gt_i.to(device)
            T1_gt_i   = T1_gt_i.to(device)

            t1  = T1_gt_i[:3, 3]
            t2  = T2_gt_i[:3, 3]
            t2p = T2_pred_i[:3, 3]

            dt  = torch.linalg.norm(t2 - t1).item()
            dtp = torch.linalg.norm(t2p - t2).item()
            dt_list.append(dt)
            dtp_list.append(dtp)

            R1  = T1_gt_i[:3, :3]
            R2  = T2_gt_i[:3, :3]
            R2p = T2_pred_i[:3, :3]

            dR   = R2 @ R1.T           # 真实旋转变化
            dRp  = R2 @ R2p.T          # 预测剩余旋转差（使 R2' 贴近 R2）
            drot  = _rot_angle_deg(dR)
            drotp = _rot_angle_deg(dRp)
            drot_list.append(drot)
            drotp_list.append(drotp)

        sum_dt   = float(sum(dt_list))
        sum_dtp  = float(sum(dtp_list))
        sum_drot = float(sum(drot_list))
        sum_drotp= float(sum(drotp_list))

        avg_dt    = float(sum_dt  / max(len(dt_list), 1))
        avg_dtp   = float(sum_dtp / max(len(dtp_list), 1))
        avg_drot  = float(sum_drot  / max(len(drot_list), 1))
        avg_drotp = float(sum_drotp / max(len(drotp_list), 1))

        ratio_trans = sum_dtp  / sum_dt   if sum_dt   > 1e-12 else float('nan')
        ratio_rot   = sum_drotp/ sum_drot if sum_drot > 1e-12 else float('nan')

        return {
            "sum_dtprime_over_sum_dt": ratio_trans,
            "avg_dtprime": avg_dtp,
            "avg_dt": avg_dt,
            "sum_drotprime_over_sum_drot": ratio_rot,
            "avg_drotprime_deg": avg_drotp,
            "avg_drot_deg": avg_drot,
            "sum_dt": sum_dt,
            "sum_dtprime": sum_dtp,
            "sum_drot_deg": sum_drot,
            "sum_drotprime_deg": sum_drotp,
            "num_frames": len(dt_list),
        }

    stats_pred        = _accumulate_for_one_pred(list_T2_pred)
    stats_pred_select = _accumulate_for_one_pred(list_T2_pred_select)

    # EPE 均值
    def _safe_mean(x: List[float]) -> float:
        vals = [float(v) for v in x if v is not None and not (isinstance(v, float) and (torch.isnan(torch.tensor(v)).item()))]
        return float(sum(vals) / max(len(vals), 1)) if len(vals) > 0 else float('nan')

    avg_epe         = _safe_mean(list_epe)
    avg_epe_select  = _safe_mean(list_epe_select)

    out = {
        "pred": stats_pred,
        "pred_select": stats_pred_select,
        "avg_epe": avg_epe,
        "avg_epe_select": avg_epe_select,
    }

    if verbose:
        def _pfx(block: str): print(f"\n==== {block} ====")
        # pred
        _pfx("pred")
        print(f"sum(dt') / sum(dt)           : {stats_pred['sum_dtprime_over_sum_dt']:.6f}")
        print(f"avg(dt')                     : {stats_pred['avg_dtprime']:.6f}")
        print(f"avg(dt)                      : {stats_pred['avg_dt']:.6f}")
        print(f"sum(drot_deg') / sum(drot_deg): {stats_pred['sum_drotprime_over_sum_drot']:.6f}")
        print(f"avg(drot_deg')               : {stats_pred['avg_drotprime_deg']:.6f}")
        print(f"avg(drot_deg)                : {stats_pred['avg_drot_deg']:.6f}")

        # pred_select
        _pfx("pred_select")
        print(f"sum(dt') / sum(dt)           : {stats_pred_select['sum_dtprime_over_sum_dt']:.6f}")
        print(f"avg(dt')                     : {stats_pred_select['avg_dtprime']:.6f}")
        print(f"avg(dt)                      : {stats_pred_select['avg_dt']:.6f}")
        print(f"sum(drot_deg') / sum(drot_deg): {stats_pred_select['sum_drotprime_over_sum_drot']:.6f}")
        print(f"avg(drot_deg')               : {stats_pred_select['avg_drotprime_deg']:.6f}")
        print(f"avg(drot_deg)                : {stats_pred_select['avg_drot_deg']:.6f}")

        # EPE
        _pfx("EPE")
        print(f"avg_epe                      : {avg_epe:.6f}")
        print(f"avg_epe_select               : {avg_epe_select:.6f}")

    return out




# Visualization and print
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

def print_pose_estimation_results(
    T1_mat: torch.Tensor,
    T2_mat_pred: torch.Tensor,
    T2_mat_gt: torch.Tensor,
    flow_tag: str
):
    """Calculates and prints a detailed comparison between predicted and GT poses.

    This function computes various error metrics, including angular error for
    rotation and L2/per-axis errors for translation, and formats them into a
    readable console output.

    Args:
        T1_mat (torch.Tensor): The 4x4 starting pose of the object in frame 1.
        T2_mat_pred (torch.Tensor): The 4x4 predicted pose for frame 2.
        T2_mat_gt (torch.Tensor): The 4x4 ground truth pose for frame 2.
        flow_tag (str): A tag ("gt" or "pred") for labeling the print output,
            indicating the source of the flow used for the prediction.
    """
    # Deconstruct the transformation matrices into rotation and translation components
    R1_abs = T1_mat[:3, :3]
    t1_abs = T1_mat[:3, 3]
    R2_abs_pred = T2_mat_pred[:3, :3]
    t2_abs_est = T2_mat_pred[:3, 3]
    R2_abs_gt = T2_mat_gt[:3, :3]
    t2_abs_gt = T2_mat_gt[:3, 3]

    # --- Rotation Evaluation ---
    # Calculate the angular error between the absolute predicted and GT rotations
    q_R2_pred = matrix_to_quaternion_tensor(R2_abs_pred)
    q_R2_gt = matrix_to_quaternion_tensor(R2_abs_gt)
    ang_err_deg = quaternion_angular_error(q_R2_pred, q_R2_gt)

    # Calculate the ground truth relative rotation between the two frames for context
    R_between_gt = R2_abs_gt @ R1_abs.T
    q_between_gt = matrix_to_quaternion_tensor(R_between_gt)
    _, angle_bt_deg = quaternion_to_axis_angle_tensor(q_between_gt)

    # --- Translation Evaluation ---
    # Calculate L2 error and per-axis absolute error
    t2_L2_err = torch.linalg.norm(t2_abs_est - t2_abs_gt)
    t2_axis_abs_err = torch.abs(t2_abs_est - t2_abs_gt)
    
    # Calculate the ground truth relative translation for context
    t_between_gt = t2_abs_gt - R_between_gt @ t1_abs

    # --- Print Formatted Results ---
    print("==================================================")
    print(f"ROTATION/TRANSLATION ESTIMATION USING FLOW ({flow_tag.upper()})")
    print("==================================================")
    print(f"GT Relative Rotation Angle (Frame1 -> Frame2): {angle_bt_deg.item():.4f}°")
    print(f"PRED Absolute Pose Angular Error (vs. GT):   {ang_err_deg.item():.6f}°")
    print("--------------------------------------------------")
    print(f"GT Relative Translation Norm (Frame1 -> Frame2): {torch.linalg.norm(t_between_gt).item():.6f} m")
    print(f"PRED Absolute Pose L2 Error (vs. GT):          {t2_L2_err.item():.6f} m")
    print(f"PRED Absolute Pose Per-Axis |Δ| (vs. GT):    [{t2_axis_abs_err[0].item():.6f}, {t2_axis_abs_err[1].item():.6f}, {t2_axis_abs_err[2].item():.6f}] m")
    print("==================================================\n")

def visualize_and_save_masks(
    img1_bgr_t, img2_bgr_t, mask1_select, mask2_select,
    save_path="overlay.png", color=(255, 0, 0), alpha=0.5
):
    """
    Visualizes and saves two masks overlaid on their respective images.

    Args:
        img*_bgr_t (torch.Tensor): (H,W,3) uint8 (BGR) input images.
        mask*_select (torch.Tensor): (H,W) masks of any type/value, automatically normalized to {0,255}.
        save_path (str): Path to save the combined overlay image.
        color (tuple): Overlay color in (R,G,B) format.
        alpha (float): Weight for the color layer (0~1).
    """


    # Convert to numpy arrays
    img1 = img1_bgr_t.detach().cpu().numpy()
    img2 = img2_bgr_t.detach().cpu().numpy()
    m1   = mask1_select.detach().cpu().numpy()
    m2   = mask2_select.detach().cpu().numpy()

    # Normalize masks to {0,255} uint8
    def norm_mask(m):
        if m.dtype == np.bool_:
            m = m.astype(np.uint8) * 255
        else:
            m = m.astype(np.float32)
            # Handle 0/1, 0/255, or float probability masks
            if m.max() <= 1.0:
                m = (m > 0.5).astype(np.uint8) * 255
            else:
                m = (m > 0).astype(np.uint8) * 255
        return m

    m1 = norm_mask(m1)
    m2 = norm_mask(m2)

    # Convert BGR to RGB for matplotlib
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    # Colorize the masks
    def colorize(mask, shape, color):
        out = np.zeros(shape, dtype=np.uint8)
        r, g, b = color
        out[mask > 0] = (r, g, b)
        return out

    mask1_rgb = colorize(m1, img1_rgb.shape, color)
    mask2_rgb = colorize(m2, img2_rgb.shape, color)

    # Overlay the colored masks on images
    overlay1 = cv2.addWeighted(img1_rgb, 1.0, mask1_rgb, alpha, 0)
    overlay2 = cv2.addWeighted(img2_rgb, 1.0, mask2_rgb, alpha, 0)

    concat = np.vstack([overlay1, overlay2])
    plt.imsave(save_path, concat)
    print(f"Saved overlay visualization to {save_path}")

# old one required egl for offscreen rendering
# def render_depth_map_with_data(mesh_object, transformation_matrix, intrinsics_matrix, width, height): # Accepts mesh_object
#     """Renders a depth map using Open3D from a mesh object."""
#     if not mesh_object.has_vertices():
#         raise ValueError(f"Provided mesh object has no vertices.")

#     mesh_copy = o3d.geometry.TriangleMesh(mesh_object)
#     mesh_copy.transform(transformation_matrix)

#     fx, fy = intrinsics_matrix[0, 0], intrinsics_matrix[1, 1]
#     cx, cy = intrinsics_matrix[0, 2], intrinsics_matrix[1, 2]
#     o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)
#     o3d_extrinsics = np.eye(4)

#     vis = o3d.visualization.Visualizer()
#     try:
#         vis.create_window(width=width, height=height, visible=False)
#         vis.add_geometry(mesh_copy)
#         ctr = vis.get_view_control()
#         cam_params = ctr.convert_to_pinhole_camera_parameters()
#         cam_params.intrinsic = o3d_intrinsics
#         cam_params.extrinsic = o3d_extrinsics
#         ctr.convert_from_pinhole_camera_parameters(cam_params, allow_arbitrary=True)
#         vis.poll_events()
#         vis.update_renderer()
#         depth_o3d = vis.capture_depth_float_buffer(do_render=True)
#     finally:
#         vis.destroy_window()

#     depth_np = np.asarray(depth_o3d)
#     depth_np[np.isinf(depth_np)] = 0.0
#     return depth_np

# def render_depth_map_with_data(mesh_object, transformation_matrix, intrinsics_matrix, width, height):
#     """
#     Renders camera Z-depth by creating pixel rays using Open3D's built-in pinhole ray generator and then raycasting.
#     Inputs:
#       - mesh_object: legacy TriangleMesh
#       - transformation_matrix: 4x4, T_cam_obj (transforms object to camera coordinate system)
#       - intrinsics_matrix: 3x3, K (corresponding to current width/height)
#       - width, height: image dimensions
#     Returns:
#       - depth_np: float32 (H, W), camera Z-depth; 0 for misses
#     """
#     # --- Convert to numpy ---
#     if isinstance(transformation_matrix, torch.Tensor):
#         transformation_matrix = transformation_matrix.detach().cpu().numpy()
#     if isinstance(intrinsics_matrix, torch.Tensor):
#         intrinsics_matrix = intrinsics_matrix.detach().cpu().numpy()
#     K = intrinsics_matrix.astype(np.float32, copy=False)

#     # --- Mesh checks & place mesh into camera/world frame ---
#     if not mesh_object.has_vertices():
#         raise ValueError("Mesh has no vertices.")
#     if not mesh_object.has_triangles():
#         raise ValueError("Mesh has no triangles.")
#     mesh_copy = copy.deepcopy(mesh_object)
#     # Important: It is assumed that T_cam_obj is passed here
#     mesh_copy.transform(transformation_matrix)

#     # legacy -> tensor & add to scene
#     tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_copy)
#     scene = o3d.t.geometry.RaycastingScene()
#     _ = scene.add_triangles(tmesh)

#     # --- Use built-in pinhole ray generator ---
#     # Note: extrinsics are passed as I, meaning "camera coordinate system == scene coordinate system"
#     # (because we have already placed the object using T_cam_obj).
#     # intrinsics directly use your K; Open3D will use it to generate per-pixel rays
#     # (pixel centers/alignment are all handled internally).
#     intr = o3d.core.Tensor(K, dtype=o3d.core.Dtype.Float32)
#     extr = o3d.core.Tensor(np.eye(4, dtype=np.float32), dtype=o3d.core.Dtype.Float32)

#     # Open3D 0.17+ provides this interface (static method), which returns [num_rays, 6] of [ox,oy,oz, dx,dy,dz]
#     rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
#         intrinsic_matrix=intr,
#         extrinsic_matrix=extr,
#         width_px=int(width),
#         height_px=int(height)
#     )

#     # --- Cast rays ---
#     ans = scene.cast_rays(rays)
#     t_hit = ans["t_hit"].numpy().reshape(height, width).astype(np.float32)  # Distance along the unit direction

#     # --- Convert t_hit to camera Z ---
#     # Regenerate the "z component of the direction" in the same way Open3D does,
#     # to avoid inconsistencies with internal details (can also reshape from rays[:,3:6] to get z component).
#     dirs = rays.numpy().reshape(height, width, 6)[..., 3:6]  # (H,W,3)
#     dir_z = dirs[..., 2].astype(np.float32)                  # (H,W)
#     # Generally, Open3D provides unit vectors here, so Z = t * dir_z
#     depth_np = t_hit * dir_z

#     # Miss -> 0
#     depth_np[~np.isfinite(t_hit)] = 0.0

#     # Diagnostics
#     hit_ratio = np.isfinite(t_hit).mean()
#     pos_ratio = (depth_np > 0).mean()
#     h_mid, w_mid = height // 2, width // 2
#     print(f"[raycast-depth-o3d] Hit ratio={hit_ratio:.4f}, Positive-Z={pos_ratio:.4f}, Center t={t_hit[h_mid,w_mid]}")

#     return depth_np

# def render_depth_map_with_data(
#     mesh_object,                    # legacy TriangleMesh
#     transformation_matrix,          # 4x4, T_cam_obj (obj -> cam)
#     intrinsics_matrix,              # 3x3, K
#     width: int,
#     height: int,
#     diagnostics: bool = False,
#     try_builtin_rays: bool = True   # True: 优先尝试 create_rays_pinhole，失败则自动回退
# ):
#     """
#     返回: depth_np: float32 (H, W)，相机坐标系下的Z深度，miss为0
#     说明:
#       - 多材质WARNING可忽略，几何求交不受影响
#       - 单帧函数内最小拷贝 & 稳健处理
#     """
#     # --- 转 dtype，一次性 ---
#     if isinstance(transformation_matrix, torch.Tensor):
#         transformation_matrix = transformation_matrix.detach().cpu().numpy()
#     if isinstance(intrinsics_matrix, torch.Tensor):
#         intrinsics_matrix = intrinsics_matrix.detach().cpu().numpy()

#     T = np.asarray(transformation_matrix, dtype=np.float32)
#     K = np.asarray(intrinsics_matrix,     dtype=np.float32)
#     W = int(width)
#     H = int(height)

#     # --- Mesh 基本检查 ---
#     if not mesh_object.has_vertices():
#         raise ValueError("Mesh has no vertices.")
#     if not mesh_object.has_triangles():
#         raise ValueError("Mesh has no triangles.")

#     # --- legacy -> tensor mesh，并在张量端变换到相机坐标 ---
#     tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_object)
#     tmesh.transform(o3d.core.Tensor(T, dtype=o3d.core.Dtype.Float32))

#     # --- 构建场景 ---
#     scene = o3d.t.geometry.RaycastingScene()
#     _ = scene.add_triangles(tmesh)

#     # ========== 生成射线（两路：先试内置，失败回退手工） ==========
#     rays = None
#     if try_builtin_rays:
#         try:
#             intr = o3d.core.Tensor(K, dtype=o3d.core.Dtype.Float32)
#             extr = o3d.core.Tensor(np.eye(4, dtype=np.float32), dtype=o3d.core.Dtype.Float32)
#             r_try = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
#                 intrinsic_matrix=intr, extrinsic_matrix=extr, width_px=W, height_px=H
#             )
#             # 兼容不同形状：(H*W, 6) 或 (H, W, 6)
#             if tuple(r_try.shape) == (H * W, 6):
#                 rays = r_try
#             elif tuple(r_try.shape) == (H, W, 6):
#                 rays = r_try.reshape((H * W, 6))
#             else:
#                 # 形状异常，回退
#                 rays = None
#         except Exception:
#             rays = None

#     if rays is None:
#         # --- 手工生成逐像素射线：origin=(0,0,0), dir = normalize([(u-cx)/fx, (v-cy)/fy, 1]) ---
#         fx, fy = float(K[0, 0]), float(K[1, 1])
#         cx, cy = float(K[0, 2]), float(K[1, 2])

#         # 以像素中心为准
#         u = np.arange(W, dtype=np.float32)
#         v = np.arange(H, dtype=np.float32)
#         uu, vv = np.meshgrid(u, v)  # (H,W)

#         x = (uu - cx) / fx
#         y = (vv - cy) / fy
#         z = np.ones_like(x, dtype=np.float32)

#         norm = np.sqrt(x * x + y * y + 1.0).astype(np.float32)
#         dx = (x / norm).astype(np.float32)
#         dy = (y / norm).astype(np.float32)
#         dz = (z / norm).astype(np.float32)

#         zeros = np.zeros_like(dx, dtype=np.float32)
#         rays_np = np.stack([zeros, zeros, zeros, dx, dy, dz], axis=-1).reshape(-1, 6)  # (H*W, 6)
#         rays = o3d.core.Tensor(rays_np, dtype=o3d.core.Dtype.Float32)

#     # ========== 兼容 isfinite：优先 Open3D，回退 Numpy ==========
#     def _finite_mask_o3d(t_hit_tensor: o3d.core.Tensor) -> o3d.core.Tensor:
#         try:
#             # 新版
#             return o3d.core.isfinite(t_hit_tensor)
#         except AttributeError:
#             # 老版：回退 numpy
#             m = np.isfinite(t_hit_tensor.numpy())
#             return o3d.core.Tensor(m, dtype=o3d.core.Dtype.Bool, device=t_hit_tensor.device)

#     # --- 射线求交（张量域）---
#     ans   = scene.cast_rays(rays)    # dict: 包含 't_hit' 等
#     t_hit = ans["t_hit"].reshape((-1,))           # (H*W,)
#     dir_z = rays[:, 5]                             # (H*W,)
#     depth = t_hit * dir_z                          # (H*W,)

#     finite_mask = _finite_mask_o3d(t_hit)          # Bool mask
#     depth = depth * finite_mask.to(depth.dtype)    # miss -> 0

#     # --- 输出为 numpy (H, W) ---
#     depth_np = depth.numpy().reshape(H, W).astype(np.float32, copy=False)

#     if diagnostics:
#         # 仅诊断时再取 t_hit_np
#         t_hit_np = t_hit.numpy().reshape(H, W)
#         hit_ratio = np.isfinite(t_hit_np).mean()
#         pos_ratio = (depth_np > 0).mean()
#         h_mid, w_mid = H // 2, W // 2
#         center_t = t_hit_np[h_mid, w_mid]
#         print(f"[raycast-depth-o3d-compat] Hit={hit_ratio:.4f}, PosZ={pos_ratio:.4f}, Center t={center_t:.6f}")

#     return depth_np

def project_mesh_points_to_image(
    mesh_object: o3d.geometry.TriangleMesh,
    transformation_matrix,                # 4x4, T_cam_obj
    intrinsics_matrix,                    # 3x3, K
    width: int, height: int,
    num_points: int = 10000,              # Number of points to sample (uniformly from surface)
    point_size: int = 1,                  # Size of points drawn on the image (pixels)
    use_mesh_vertex_color: bool = False,  # Whether to color points based on mesh vertex colors if available
    out_path: str = "mesh_projection.png" # Output image path
):
    """
    Samples points from the TriangleMesh surface, projects them onto an image, and saves a visualization.
    - Coordinate convention: T_cam_obj, transforms object coordinate points to camera coordinate system.
    - Camera model: Pinhole, projection u=fx*X/Z+cx, v=fy*Y/Z+cy (no 0.5 pixel center offset added).
    """
    # --- Convert inputs to numpy ---
    if isinstance(transformation_matrix, np.ndarray):
        T = transformation_matrix
    else:
        T = np.asarray(transformation_matrix.cpu().numpy(), dtype=np.float32)

    if isinstance(intrinsics_matrix, np.ndarray):
        K = intrinsics_matrix
    else:
        K = np.asarray(intrinsics_matrix.cpu().numpy(), dtype=np.float32)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    # --- Basic checks ---
    if not mesh_object.has_vertices():
        raise ValueError("Mesh has no vertices.")
    if not mesh_object.has_triangles():
        raise ValueError("Mesh has no triangles.")

    # --- Uniformly sample points from the surface (legacy API) ---
    # Note: Returns a PointCloud (in object coordinate system)
    pcd = mesh_object.sample_points_uniformly(number_of_points=num_points)
    P_obj = np.asarray(pcd.points)  # (N, 3)

    # If colors are needed and mesh has colors => nearest neighbor sampled point colors
    colors = None
    if use_mesh_vertex_color and pcd.has_colors():
        colors = (np.asarray(pcd.colors) * 255.0).astype(np.uint8)  # (N, 3) 0..255 BGR later
    else:
        # Uniform white color
        colors = np.full((P_obj.shape[0], 3), 255, dtype=np.uint8)

    # --- Transform to camera coordinate system: X_cam = T_cam_obj @ X_obj ---
    N = P_obj.shape[0]
    P_obj_h = np.concatenate([P_obj, np.ones((N, 1), dtype=P_obj.dtype)], axis=1)  # (N, 4)
    P_cam_h = (T @ P_obj_h.T).T  # (N, 4)
    Xc, Yc, Zc = P_cam_h[:, 0], P_cam_h[:, 1], P_cam_h[:, 2]

    # Keep only points in front of the camera
    front = Zc > 1e-6
    if not np.any(front):
        # All points are behind/on the camera plane: output empty image and return
        img = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.imwrite(out_path, img)
        print(f"[project_mesh_points_to_image] No points in front of camera. Saved empty image to {out_path}.")
        return out_path

    Xc, Yc, Zc = Xc[front], Yc[front], Zc[front]
    colors = colors[front]

    # --- Pinhole projection ---
    u = fx * (Xc / Zc) + cx
    v = fy * (Yc / Zc) + cy

    # --- Filter points within canvas boundaries ---
    u_rounded = np.round(u).astype(np.int32)
    v_rounded = np.round(v).astype(np.int32)

    in_bounds = (u_rounded >= 0) & (u_rounded < width) & (v_rounded >= 0) & (v_rounded < height)
    if not np.any(in_bounds):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.imwrite(out_path, img)
        print(f"[project_mesh_points_to_image] All projected points are out of bounds. Saved empty image to {out_path}.")
        return out_path

    u_i = u_rounded[in_bounds]
    v_i = v_rounded[in_bounds]
    colors_i = colors[in_bounds]

    # --- Draw image ---
    img = np.zeros((height, width, 3), dtype=np.uint8)  # Black background
    # BGR order (cv2)
    for (uu, vv, col) in zip(u_i, v_i, colors_i):
        if point_size <= 1:
            img[vv, uu] = col[::-1]  # col is RGB, cv2 uses BGR, reverse for simplicity
        else:
            cv2.circle(img, (uu, vv), point_size, tuple(int(c) for c in col[::-1]), thickness=-1)

    # Can also add a bounding box/center cross to help quickly check alignment
    umin, umax = int(np.clip(u_i.min(), 0, width-1)), int(np.clip(u_i.max(), 0, width-1))
    vmin, vmax = int(np.clip(v_i.min(), 0, height-1)), int(np.clip(v_i.max(), 0, height-1))
    cv2.rectangle(img, (umin, vmin), (umax, vmax), (0, 255, 255), 1)  # bbox in cyan

    cv2.imwrite(out_path, img)

    # --- Print some diagnostic information ---
    in_ratio = u_i.size / (width * height)
    print(f"[project_mesh_points_to_image] Saved to {out_path}")
    print(f"  projected points: {u_i.size}, bbox u:[{umin},{umax}] v:[{vmin},{vmax}], "
          f"covered ~{in_ratio:.4f} of image pixels (by dots, not area)")
    return out_path

# === module-level caches (no class) ===
_SCENE_CACHE = {}   # key -> RaycastingScene  (mesh固定在“物体系”)
_TMESH_CACHE = {}   # key -> tensor TriangleMesh
def render_depth_clear_cache():
    _SCENE_CACHE.clear()
    _TMESH_CACHE.clear()
    _cached_camera_rays.cache_clear()

@lru_cache(maxsize=16)
def _cached_camera_rays(W:int, H:int, fx:float, fy:float, cx:float, cy:float):
    """相机系像素射线 (H*W, 3)：单位方向向量；原点在 (0,0,0)。"""
    u = np.arange(W, dtype=np.float32)
    v = np.arange(H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x = (uu - cx) / fx
    y = (vv - cy) / fy
    nrm = np.sqrt(x*x + y*y + 1.0, dtype=np.float32)
    dx = (x / nrm).reshape(-1)
    dy = (y / nrm).reshape(-1)
    dz = (1.0 / nrm).reshape(-1)
    dirs_cam = np.stack([dx, dy, dz], axis=-1).astype(np.float32)  # (N,3)
    return dirs_cam

def _get_scene(mesh_legacy, key):
    """首次创建并缓存 tmesh+scene；mesh 固定在物体系。后续直接复用 scene。"""
    scene = _SCENE_CACHE.get(key)
    if scene is not None:
        return scene
    tmesh = _TMESH_CACHE.get(key)
    if tmesh is None:
        # 抑制多材质 Warning（不影响几何）
        try:
            vcm = o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error)
            vcm.__enter__()
        except Exception:
            vcm = None
        try:
            tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)
        finally:
            if vcm is not None:
                try: vcm.__exit__(None, None, None)
                except Exception: pass
        _TMESH_CACHE[key] = tmesh
    scene = o3d.t.geometry.RaycastingScene()
    _ = scene.add_triangles(tmesh)
    _SCENE_CACHE[key] = scene
    return scene

def render_depth_map_with_data(
    mesh_object,                    # legacy TriangleMesh（保持在物体系）
    transformation_matrix,          # 4x4, T_cam_obj (obj->cam)
    intrinsics_matrix,              # 3x3, K
    width: int,
    height: int,
    mesh_key: str | int | None = None,  # 可选：区分缓存的键；默认用 id(mesh_object)
):
    """
    Colab/headless 安全高速版（无窗口、无EGL）：
      - 网格&场景只构建一次（按 mesh_key 缓存）。
      - 像素射线按 (W,H,K) 缓存。
      - 每次仅把相机射线变换到物体系进行 cast_rays，再用相机系 dir_z 还原 Z。
    返回:
      depth_np: (H, W) float32, 相机Z深度；miss=0。
    """
    # to numpy float32
    if isinstance(transformation_matrix, torch.Tensor):
        transformation_matrix = transformation_matrix.detach().cpu().numpy()
    if isinstance(intrinsics_matrix, torch.Tensor):
        intrinsics_matrix = intrinsics_matrix.detach().cpu().numpy()
    T = np.asarray(transformation_matrix, dtype=np.float32)  # T_cam_obj
    K = np.asarray(intrinsics_matrix,     dtype=np.float32)
    W = int(width); H = int(height)

    if not mesh_object.has_vertices() or not mesh_object.has_triangles():
        raise ValueError("Empty mesh.")

    # 1) 取/建 场景（物体系固定网格）
    key = id(mesh_object) if mesh_key is None else mesh_key
    scene = _get_scene(mesh_object, key)

    # 2) 缓存相机像素射线（相机系单位方向）
    fx, fy = float(K[0,0]), float(K[1,1])
    cx, cy = float(K[0,2]), float(K[1,2])
    dirs_cam = _cached_camera_rays(W, H, fx, fy, cx, cy)          # (N,3)

    # 3) 射线从相机系 -> 物体系：T_obj_cam = inv(T_cam_obj)
    R = T[:3, :3]
    t = T[:3, 3]
    R_obj_cam = R.T
    t_obj_cam = (-R.T @ t)
    dirs_obj = (dirs_cam @ R_obj_cam.T).astype(np.float32)        # (N,3) 纯旋转
    origins_obj = np.empty_like(dirs_obj, dtype=np.float32)
    origins_obj[:] = t_obj_cam[None, :]

    rays = np.concatenate([origins_obj, dirs_obj], axis=1).astype(np.float32)  # (N,6)
    rays = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)

    # 4) cast & 还原相机Z  (Z = t * dir_z_cam)
    ans = scene.cast_rays(rays)
    t_hit = ans["t_hit"].numpy().astype(np.float32)               # (N,)
    depth = (t_hit * dirs_cam[:, 2]).reshape(H, W)
    depth[~np.isfinite(depth)] = 0.0
    depth[depth <= 0] = 0.0
    return depth.astype(np.float32, copy=False)

# Data I/O & Model Loading

def load_image_data_from_path(path, is_mask=False, to_gray=False):
    """Loads an image or a mask from a path. Masks are binarized."""
    if is_mask:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Mask not found at {path}")
        _, img_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        return img_binary.astype(np.uint8)
    else:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found at {path}")
        if to_gray:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

def load_fast_ycb_depth(path):
    """
    path: The complete path of the .float file, such as ".../depth/490.float"
    Returns a numpy.ndarray, shape=(height, width), dtype=float32
    """
    with open(path, 'rb') as f:
        # First read width, height (both are uint64, i.e., 8 bytes little-endian)
        width, = struct.unpack('=Q', f.read(8))
        height, = struct.unpack('=Q', f.read(8))
        # Then read all the float32 depth values
        # Note: The second argument of struct.unpack needs to be bytes of length exactly 4*width*height
        float_bytes = f.read(4 * width * height)
        # Unpack it into a tuple of floats, then convert it to a NumPy array and reshape
        depth = np.array(struct.unpack('f' * (width * height), float_bytes),
                         dtype=np.float32)
        depth = depth.reshape((height, width))
    return depth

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

def to_tensor_bgr(img_bgr, HW, device="cuda", use_half=True):
    H, W = HW
    img = cv2.resize(img_bgr, (W, H))
    t = torch.from_numpy(img).permute(2, 0, 1).to(device)
    if use_half:
        t = t.half()
    return t.unsqueeze(0)  # (1,3,H,W)





