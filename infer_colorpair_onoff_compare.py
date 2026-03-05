# -*- coding: utf-8 -*-
"""
infer_rot_estimate_dataset.py

This script loads a pre-trained AttentionDGCNN model and performs inference on
data from a real-world dataset (e.g., YCB-Video format).

It follows a specific pipeline:
1. Loads a pair of frames (images, masks, poses) from a dataset.
2. Renders the object mesh in both poses to get precise depth maps.
3. Calculates the ground truth optical flow (point correspondences) between the two frames.
4. Samples corresponding points from the two point clouds.
5. Prepares the 15-DIMENSIONAL feature vector exactly as required by the
   AttentionDGCNNRotationEstimator model from 'train_rot_estimate.py'.
6. Predicts the relative rotation and compares it against the ground truth.
"""

# --- Standard and Third-Party Imports ---
import os
import numpy as np
import torch
import cv2
import time
import open3d as o3d
import json
from dataclasses import dataclass
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation as ScipyRotation

from util import *

sys.path.append('/content/drive/MyDrive/NanoSAM')
from nanosam_bbox_api import predict_mask_bbox

@dataclass
class Config:
    """Groups all configuration parameters for the inference script."""
    mesh_filename: str = "textured_simple.obj"
    poses_filename: str = "poses_ycb.txt"
    object_name: str = "009_gelatin_box"
    base_data_path: str = r"/content/drive/MyDrive/data/fast-ycb/"+object_name
    model_path: str = "/content/drive/MyDrive/zero-shot-6D-pose/pose_tracking/saved_models/deg60_256points_best.pth"
    num_points: int = 256
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

@dataclass
class TrackingState:
    """Manages the state that is passed from one frame to the next."""
    T1_mat_gt: torch.Tensor = None  # The current ground truth pose (T1)
    T2_mat_gt: torch.Tensor = None  # The current ground truth pose (T2)
    T1_mat_pred: torch.Tensor = None  # The current estimated pose (T1)
    T2_mat_pred: torch.Tensor = None  # The current estimated pose (T2)
    T2_mat_pred_ICP: torch.Tensor = None  # The current ICP refined pose (T2)
    
    mask1_gt: torch.Tensor = None   # The current object mask (mask1)
    mask2_gt: torch.Tensor = None   # The current object mask (mask2)
    mask1_pred: torch.Tensor = None   # The current object mask (mask1)
    mask2_pred: torch.Tensor = None   # The current object mask (mask2)
    
    max_iters: int = 2

def load_models_and_mesh(config: Config) -> tuple:
    """Loads the ML models and the 3D object mesh."""
    print(f"Loading AttentionDGCNN model from '{config.model_path}'...")
    model = AttentionDGCNNRotationEstimator(input_dim=15).to(config.device)
    model.load_state_dict(torch.load(config.model_path, map_location=config.device))
    model.eval()

    print("Loading NeuFlow model...")
    model_neuflow, HW = load_neuflow(image_hw=(720, 1280), device=config.device, fuse_bn=True, use_half=True)
    
    print("Loading 3D mesh...")
    path_mesh = os.path.join(config.base_data_path, config.mesh_filename)
    mesh = o3d.io.read_triangle_mesh(path_mesh)
    # mesh.scale(0.01, center=(0, 0, 0))
    mesh.compute_vertex_normals()
    
    bbox = mesh.get_axis_aligned_bounding_box()
    mesh_extent = bbox.get_extent()
    print(f"Mesh XYZ size (width, height, depth): {mesh_extent[0]:.3f}m, {mesh_extent[1]:.3f}m, {mesh_extent[2]:.3f}m")
    
    return model, model_neuflow, HW, mesh

def load_static_dataset_info(config: Config, mesh: o3d.geometry.TriangleMesh) -> dict:
    """Loads static dataset information like camera intrinsics and all ground truth poses."""
    print("Loading camera intrinsics and all GT poses...")
    cam_intrinsics_path = os.path.join(config.base_data_path, "cam_K.json")
    with open(cam_intrinsics_path, 'r') as f:
        cam_data = json.load(f)
    camK_matrix = torch.tensor(
        [[float(cam_data['fx']), 0, float(cam_data['cx'])],
         [0, float(cam_data['fy']), float(cam_data['cy'])],
         [0, 0, 1]], 
        dtype=torch.float32, device=config.device
    )

    poses_file_path = os.path.join(config.base_data_path, "gt", config.poses_filename)
    all_poses_tensor = torch.from_numpy(np.loadtxt(poses_file_path)).to(config.device, dtype=torch.float32)

    mesh_verts_tensor = torch.from_numpy(np.asarray(mesh.vertices)).to(config.device, dtype=torch.float64)
    R_max = torch.max(torch.linalg.norm(mesh_verts_tensor.float(), axis=1))
    
    obj_pcd_o3d = mesh.sample_points_uniformly(number_of_points=50000)
    obj_pcd_np = np.asarray(obj_pcd_o3d.points)
    obj_pcd_tensor = torch.from_numpy(obj_pcd_np).to(config.device, dtype=torch.float32)
    obj_pcd_normals_np = np.asarray(obj_pcd_o3d.normals)
    obj_pcd_normals_tensor = torch.from_numpy(obj_pcd_normals_np).to(config.device, dtype=torch.float32)
    pmin = obj_pcd_tensor.min(dim=0).values
    pmax = obj_pcd_tensor.max(dim=0).values
    obj_diameter = torch.linalg.norm(pmax - pmin).item()
    
    return {
        "camK": camK_matrix,
        "all_poses": all_poses_tensor,
        "mesh_verts": mesh_verts_tensor,
        "R_max": R_max,
        "obj_pcd": obj_pcd_tensor,
        "obj_pcd_normals": obj_pcd_normals_tensor,
        "obj_diameter": obj_diameter
    }

def track_one_frame(config: Config, model_neuflow, HW, mesh, static_data, state: TrackingState, img1, img2, depth1, depth2, flag_print=False,flag_EPE=False, flag_vis=False):
    
    # Compute Predicted Optical Flow and Refine Mask and Mask1 Select
    flow_pred = infer_flow(model_neuflow, img1, img2, HW, use_half=True)
    mask2_pred = mask2_from_mask1_flow_bilinear(mask1=state.mask1_pred, flow12=flow_pred, thresh=0.5)
    mask2_pred_refined = refine_mask_with_depth(mask2_pred, depth2)
    state.mask2_pred = mask2_pred_refined
    mask1_select, mask2_select = build_mask_select_global(
        img1_bgr_t=img1,
        img2_bgr_t=img2,
        flow12_hw2_t=flow_pred,
        mask1_hw_t=state.mask1_pred,              
        mask2_hw_t=state.mask2_pred,     
        magnitude_ratio=1/20,
        nn_radius_px=3,
        sim_thresh=0.60,
        sobel_kernel_size=3,
        device=config.device,
        early_stop_before_similarity=False,
        flag_vis=False
    )
    
    # Estimate Pose using Predicted Flow (This is the primary tracking result)
    pose_estimation_args = {
        "mask1": state.mask1_pred, "depth1": depth1, "depth2": depth2,
        "camK": static_data["camK"], "T1_mat": state.T1_mat_pred, 
        "R_max": static_data["R_max"], "model_rot": model,
        "num_points": config.num_points, "device": config.device,
        "T2_mat_gt": state.T2_mat_gt
    }
    T2_mat_pred = estimate_T2_from_flow(flow=flow_pred, mask2=state.mask2_pred, flow_tag="pred", flag_print=flag_print, **pose_estimation_args)
    T2_mat_pred_select = estimate_T2_from_flow(flow=flow_pred, mask2=state.mask2_pred, mask1_select=mask1_select, flow_tag="pred_select", flag_print=flag_print, **pose_estimation_args)
    state.T2_mat_pred = T2_mat_pred
    state.T2_mat_pred_ICP = state.T2_mat_pred

    # # ICP Refine Pose
    # T2_mat_pred_ICP, icp_info = icp_refine_T2_projective(
    #     T2_init=state.T2_mat_pred,
    #     depth2=depth2,
    #     camK=static_data["camK"],
    #     obj_pcd=static_data["obj_pcd"],
    #     obj_nrm=static_data["obj_pcd_normals"],
    #     mask2=state.mask2_pred,
    #     max_iters=state.max_iters,
    #     robust_kind="tukey",
    #     T2_mat_gt=state.T2_mat_gt,
    #     T1_mat_gt=state.T1_mat_gt,
    #     flag_print=True
    # )
    # state.T2_mat_pred_ICP = T2_mat_pred_ICP

    # # Generate mask and update State for the Next Iteration
    # mask2_proj, depth2_proj, mask2_proj_raw = robust_project_mask_from_pose(T2_mat=state.T2_mat_pred_ICP, camK=static_data["camK"], obj_pcd=static_data["obj_pcd"], depth_ref=depth2)
    # state.mask2_pred = mask2_proj
    
    # ratio_fit = depth_fit_ratio(depth2_proj, depth2, static_data["obj_pcd"], static_data["obj_diameter"])
    # print(f"Ratio fit: {ratio_fit:.4f}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    
    if flag_EPE:
        # Estimate pose using Ground Truth Flow
        flow_gt, is_valid = calculate_ground_truth_flow_with_data(mesh, state.T1_mat_gt, state.T2_mat_gt, static_data["camK"], state.mask1_gt, H, W, depth2)
        if is_valid:
            epe = eval_epe_on_valid(flow_pred, flow_gt, state.mask1_gt)
            # print(f"EPE of NeuFlow vs GT flow: {epe:.4f}")
            epe_select = eval_epe_on_valid(flow_pred, flow_gt, mask1_select)
            # print(f"EPE of NeuFlow_select vs GT flow: {epe_select:.4f}")
            # _ = estimate_T2_from_flow(flow=flow_gt, flow_tag="gt", flag_print=False, **pose_estimation_args)
            
    # if flag_vis:
    #     # Visualize flow and masks
    #     create_tracking_visualization(img1=img1, img2=img2, flow=flow_pred, mask1=mask1_select, mask2=mask2_select, out_path="vis_tracking_pred_select.png")
    #     create_tracking_visualization(img1=img1, img2=img2, flow=flow_pred, mask1=state.mask1_pred, out_path="vis_tracking_pred.png")
    #     create_tracking_visualization(img1=img1, img2=img2, flow=flow_pred, mask1=state.mask1_pred, mask2=state.mask2_pred, out_path="vis_tracking_pred_refined.png")
    #     create_tracking_visualization(img1=img1, img2=img2, flow=flow_gt, mask1=state.mask1_pred, out_path="vis_tracking_gt.png")
    #     visualize_and_save_masks(img1, img2, mask1_select, mask2_select, save_path="mask_proj_select.png")
    #     visualize_and_save_masks(img2, img2, mask2_proj, mask2_proj_raw, save_path="mask_proj_refine_vs_raw.png")
    
    # if True:
    #     T_d, _, _ = pnp_from_flow_two_frames(depth1, depth2, mask1_select, flow_pred, static_data["camK"])
    #     T2_mat_pred_PnP = T_d @ state.T1_mat_gt
    #     print_pose_estimation_results(
    #         T1_mat=state.T1_mat_gt,
    #         T2_mat_pred=T2_mat_pred_PnP,
    #         T2_mat_gt=state.T2_mat_gt,
    #         flow_tag = "PnP"
    #         )
    
    return T2_mat_pred, T2_mat_pred_select, epe, epe_select

if __name__ == '__main__':
    # --- Step 1: Setup ---
    config = Config()
    print(f"Using device: {config.device}")
    
    model, model_neuflow, HW, mesh = load_models_and_mesh(config)
    static_data = load_static_dataset_info(config, mesh)
    
    # Initialize lists for final evaluation
    list_T2_gt = []
    list_T1_gt = []
    list_T2_pred, list_T2_pred_select = [], []
    list_epe, list_epe_select = [], []
    
    # Initialize the tracking state
    state = TrackingState()

    # --- Step 2: Main Processing Loop ---
    for frame1_idx in range(1540):
        
        if frame1_idx % 5 !=0:
            continue
        frame2_idx = frame1_idx + 5

        print(f"\n--- Processing frame pair: {frame1_idx} -> {frame2_idx} ---")

        # Load data for the current frame pair
        img1_path = os.path.join(config.base_data_path, "rgb", f"{frame1_idx}.png")
        img2_path = os.path.join(config.base_data_path, "rgb", f"{frame2_idx}.png")
        img1 = torch.from_numpy(cv2.imread(img1_path)).to(config.device)
        img2 = torch.from_numpy(cv2.imread(img2_path)).to(config.device)
        H, W = img1.shape[:2]
        depth1 = torch.from_numpy(load_fast_ycb_depth(os.path.join(config.base_data_path, "depth", f"{frame1_idx}.float"))).to(config.device)
        depth2 = torch.from_numpy(load_fast_ycb_depth(os.path.join(config.base_data_path, "depth", f"{frame2_idx}.float"))).to(config.device)

        state.T1_mat_gt = None  # The current ground truth pose (T1)
        state.T2_mat_gt = None  # The current ground truth pose (T2)
        state.T1_mat_pred = None  # The current estimated pose (T1)
        state.T2_mat_pred = None  # The current estimated pose (T2)
        state.T2_mat_pred_ICP = None  # The current ICP refined pose (T2)
        state.mask1_gt = None   # The current object mask (mask1)
        state.mask2_gt = None   # The current object mask (mask2)
        state.mask1_pred = None   # The current object mask (mask1)
        state.mask2_pred = None   # The current object mask (mask2)

        # add ground truth info to state
        state.T1_mat_gt = pose_to_matrix(static_data["all_poses"][frame1_idx]).to(config.device)
        state.T2_mat_gt = pose_to_matrix(static_data["all_poses"][frame2_idx]).to(config.device)
        mask1_path = os.path.join(config.base_data_path, "masks", "gt", f"{config.object_name}_{frame1_idx}.png")
        state.mask1_gt = torch.from_numpy(load_image_data_from_path(mask1_path, is_mask=True)).to(config.device)
        mask2_path = os.path.join(config.base_data_path, "masks", "gt", f"{config.object_name}_{frame2_idx}.png")
        state.mask2_gt = torch.from_numpy(load_image_data_from_path(mask2_path, is_mask=True)).to(config.device)
        
        # # visualization for debugging
        # if False:
        #     depth1_render = render_depth_map_with_data(mesh, state.T1_mat_gt, static_data["camK"], W, H)
        #     depth2_render = render_depth_map_with_data(mesh, state.T2_mat_gt, static_data["camK"], W, H)
        #     depth1_proj = project_mesh_points_to_image(mesh, state.T1_mat_gt, static_data["camK"], W, H, out_path="/content/temp_output/depth1_proj.png")
        #     depth2_proj = project_mesh_points_to_image(mesh, state.T2_mat_gt, static_data["camK"], W, H, out_path="/content/temp_output/depth2_proj.png")
        #     import matplotlib.pyplot as plt
            
        #     # Convert depth tensor to numpy for plotting
        #     depth1_np = depth1.cpu().numpy()
        #     depth1_render_np = depth1_render # This is already a numpy array

        #     # Determine a shared color range, ignoring 0 values (no depth)
        #     valid_depth1 = depth1_np[depth1_np > 0]
        #     valid_depth1_render = depth1_render_np[depth1_render_np > 0]
            
        #     if valid_depth1.size > 0 and valid_depth1_render.size > 0:
        #         vmin = min(valid_depth1.min(), valid_depth1_render.min())
        #         vmax = max(valid_depth1.max(), valid_depth1_render.max())
        #     else:
        #         # Fallback if one of the depth maps is empty
        #         vmin = 0
        #         vmax = 1.0 

        #     # Create the plot
        #     fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        #     fig.suptitle(f'Depth Comparison for Frame {frame1_idx}')

        #     # Plot measured depth
        #     im1 = axes[0].imshow(depth1_np, cmap='viridis')
        #     axes[0].set_title('Measured Depth')
        #     axes[0].axis('off')

        #     # Plot rendered depth
        #     im2 = axes[1].imshow(depth1_render_np, cmap='viridis')
        #     axes[1].set_title('Rendered GT Depth')
        #     axes[1].axis('off')

        #     # Add a shared colorbar
        #     fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.8, label='Depth (meters)')
            
        #     # Save the figure
        #     output_dir = "/content/temp_output"
        #     os.makedirs(output_dir, exist_ok=True)
        #     save_path = "/content/temp_output/depth_gt_vs_render.png"
        #     plt.savefig(save_path)
        #     plt.close(fig) # Close the figure to free up memory
        #     print(f"Saved depth comparison plot to {save_path}")
        

        # initialize state for the first frame
        if state.T1_mat_pred is None:
            state.T1_mat_pred = state.T1_mat_gt
            state.mask1_pred = state.mask1_gt

        # track one frame
        T2_mat_pred, T2_mat_pred_select, epe, epe_select = track_one_frame(config, model_neuflow, HW, mesh, static_data, state, img1, img2, depth1, depth2, flag_print=True, flag_EPE=True, flag_vis=False)

    
        # Store results for final evaluation
        list_T2_pred.append(T2_mat_pred) # The new state IS the prediction for frame2
        list_T2_pred_select.append(T2_mat_pred_select) # The new state IS the prediction for frame2
        list_T2_gt.append(state.T2_mat_gt)
        list_T1_gt.append(state.T1_mat_gt)
        list_epe.append(epe)
        list_epe_select.append(epe_select)
        

    # --- Step 3: Final Evaluation ---
    stats = summarize_pose_flow_metrics(
        list_T2_pred, list_T2_pred_select, list_T2_gt, list_T1_gt,
        list_epe, list_epe_select, verbose=True, device="cuda"  # 或 "cpu"
    )