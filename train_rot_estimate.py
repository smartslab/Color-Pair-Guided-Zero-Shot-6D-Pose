# -*- coding: utf-8 -*-
"""
train_rot_estimate.py

This script trains a DGCNN-based rotation estimation model.
It features a fully programmatic data generation pipeline based on real-time rendering
to produce high-quality, physically consistent training samples.
"""

# --- Imports ---
import os
import numpy as np
import time
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import trimesh
from scipy.spatial.transform import Rotation as ScipyRotation
from scipy.ndimage import binary_erosion
from scipy.interpolate import griddata

from model import AttentionDGCNNRotationEstimator
from generate_random_mesh import generate_random_mesh, generate_deformed_plane
from render_random_mesh_resuable import ReusableRenderer # Use the new ReusableRenderer

os.environ["PYOPENGL_PLATFORM"] = "egl"


# --- Dataset Class ---
class RotationFlowDatasetFromRenderFinal(Dataset):
    """
    Creates a dataset by rendering randomly generated meshes in real-time.

    *** REVISED VERSION 3.0 - DETERMINISTIC POSE GENERATION ***
    This version implements the final proposed algorithm, which replaces the
    stochastic "guess-and-check" pose finding method with a deterministic,
    geometrically-sound calculation. It also removes the primary performance
    bottleneck related to noise generation.

    Key Features:
    1.  R_max Bounding Sphere: Instead of a minimum bounding sphere (R_master),
        it computes R_max, the radius of a sphere centered at the mesh origin
        that is guaranteed to contain all mesh vertices, even after rotation.
        This provides a perfect, rotation-invariant container.
    2.  Deterministic Safe Zone Calculation: It uses a new method to precisely
        calculate a "safe translation range" by solving for the tangency point
        between the R_max sphere and the camera's view frustum planes. This
        eliminates the need for trial-and-error visibility checks.
    3.  Erosion-Free Noise Generation: The costly and ineffective binary_erosion
        step has been completely removed from the noise generation function,
        fixing a major performance bottleneck.
    4.  All other features (consistent sampling, learning target, etc.) from
        the previous version are retained.
    """
    def __init__(self, num_samples_shape=1000, num_samples_plane=1000, num_points=100,
                 center_z_range=(0.8, 1.2), mesh_scale=0.2, max_trans_rel=0.1,
                 max_angle_deg=30.0,
                 camera_intrinsics=None,
                 samples_per_render=50,
                 depth_noise_controlpoints_range=[5,20],
                 depth_noise_max_ratio=0.05,
                 xy_noise_controlpoints_range=[1,20],
                 xy_noise_max_ratio=0.03,
                 noise_erosion_size=5, # Kept for API consistency, but no longer used.
                 centering_strategy='hybrid'
                 ):
        super().__init__()
        self.num_samples_shape = num_samples_shape
        self.num_samples_plane = num_samples_plane
        self.num_points = num_points
        self.center_z_range = center_z_range
        self.mesh_scale = mesh_scale
        self.max_trans_rel = max_trans_rel
        self.max_angle_rad = max_angle_deg * np.pi / 180.0
        self.samples_per_render = samples_per_render

        # Store noise generation parameters
        self.depth_noise_controlpoints_range = depth_noise_controlpoints_range
        self.depth_noise_max_ratio = depth_noise_max_ratio
        self.xy_noise_controlpoints_range = xy_noise_controlpoints_range
        self.xy_noise_max_ratio = xy_noise_max_ratio
        # self.noise_erosion_size is no longer used.

        # Store the centering strategy and validate it
        if centering_strategy not in ['hybrid', 'mean']:
            raise ValueError(f"centering_strategy must be 'hybrid' or 'mean', but got {centering_strategy}")
        self.centering_strategy = centering_strategy
        print(f"Using centering strategy: '{self.centering_strategy}'")

        if camera_intrinsics is None:
            raise ValueError("Camera intrinsics `camera_intrinsics` must be provided!")
        self.fx = float(camera_intrinsics['fx'])
        self.fy = float(camera_intrinsics['fy'])
        self.cx = float(camera_intrinsics['cx'])
        self.cy = float(camera_intrinsics['cy'])
        self.width = int(camera_intrinsics['width'])
        self.height = int(camera_intrinsics['height'])
        self.cam_K = np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])

        self.reusable_renderer = None
        self.R_max = None # We now use R_max instead of R_master
        self.data = []
        self.regenerate_data()

    def __del__(self):
        # Properly clean up the renderer when the object is deleted
        if hasattr(self, 'reusable_renderer') and self.reusable_renderer:
            self.reusable_renderer.delete()

    # --- NEW OR MODIFIED HELPER FUNCTIONS ---

    def _calculate_r_max(self, mesh):
        """
        Calculates R_max: the radius of a sphere centered at the mesh origin (0,0,0)
        that is guaranteed to contain all vertices of the mesh. This serves as a
        perfect, rotation-invariant container.
        """
        # Get all vertices from the mesh
        vertices = mesh.vertices
        # Calculate the distance of each vertex from the origin
        distances = np.linalg.norm(vertices, axis=1)
        # R_max is the maximum of these distances
        r_max = np.max(distances)
        print(f"  -> Calculated R_max for new mesh: {r_max:.4f}")
        return r_max if r_max > 1e-6 else 1.0

    def _calculate_safe_translation_range(self, z_dist):
        """
        Calculates the precise safe translation range for the object's center
        at a given depth z_dist. This is done by solving for the tangency
        condition between the R_max sphere and the view frustum planes.

        Args:
            z_dist (float): The depth of the object's center.

        Returns:
            tuple: A tuple containing (safe_x_range, safe_y_range).
        """
        # 1. Calculate the half-width and half-height of the view frustum at depth z_dist
        # This is the 'x_edge' from our discussion
        x_world_half_width = (self.width / 2.0) * z_dist / self.fx
        y_world_half_height = (self.height / 2.0) * z_dist / self.fy

        # 2. Calculate the slope 'm' of the frustum line in the XZ and YZ planes
        slope_x = x_world_half_width / z_dist
        slope_y = y_world_half_height / z_dist

        # 3. Calculate the required offset to ensure tangency
        # This is the term: R_max * sqrt(1 + m^2)
        offset_x = self.R_max * np.sqrt(1 + slope_x**2)
        offset_y = self.R_max * np.sqrt(1 + slope_y**2)

        # 4. The maximum safe coordinate is the frustum edge minus the offset
        max_safe_x = x_world_half_width - offset_x
        max_safe_y = y_world_half_height - offset_y
        
        # The range is symmetric around the origin
        safe_x_range = (-max_safe_x, max_safe_x)
        safe_y_range = (-max_safe_y, max_safe_y)

        # If the object is too large for this depth, the range will be invalid
        if max_safe_x <= 0 or max_safe_y <= 0:
            return None, None

        return safe_x_range, safe_y_range

    def _generate_smooth_scalar_noise_field(self, shape, mask, num_control_points, max_value, erosion_size):
        """
        Generates a spatially coherent scalar noise field on a grid.

        --- REVISED EROSION-FREE & ROBUST VERSION ---
        This version includes a sanity check to prevent QhullErrors that occur
        when control points are collinear (lie on a single straight line), which
        can happen in rare, degenerate geometric cases.
        """
        # If there's no object in the mask, return a zero-filled grid.
        if not np.any(mask):
            return np.zeros(shape, dtype=np.float32)

        # 1. Extract coordinates of ALL target points within the mask.
        target_points_y, target_points_x = np.where(mask)

        # The control points are now always selected from the full mask, as erosion
        # was removed for performance reasons.
        control_candidate_y, control_candidate_x = target_points_y, target_points_x

        # If not enough points to select controls, return zero noise.
        if len(control_candidate_y) < num_control_points:
            return np.zeros(shape, dtype=np.float32)

        # 2. Randomly sample control points from the valid candidate coordinates
        sample_indices = np.random.choice(len(control_candidate_y), num_control_points, replace=False)
        control_points_locations = np.vstack((control_candidate_y[sample_indices], control_candidate_x[sample_indices])).T
        control_point_values = np.random.uniform(-max_value, max_value, size=num_control_points)
        
        # --- NEW: Sanity check to prevent QhullError ---
        # Check if all control points are collinear (on a single horizontal or vertical line).
        # np.ptp (peak-to-peak) calculates the range (max - min) of an array.
        # If the range of x or y coordinates is 0, the points are collinear.
        if np.ptp(control_points_locations[:, 0]) == 0 or np.ptp(control_points_locations[:, 1]) == 0:
            # Triangulation is impossible for collinear points.
            # Skip smooth noise generation by returning a zero-filled noise field.
            print("Warning: Collinear control points detected for noise generation. Skipping smooth noise for this sample.")
            return np.zeros(shape, dtype=np.float32)
        # --- End of sanity check ---

        # 3. Perform stable interpolation onto the target points.
        target_points_coords = np.vstack((target_points_y, target_points_x)).T
        interpolated_values = griddata(
            points=control_points_locations,
            values=control_point_values,
            xi=target_points_coords,
            method='linear',
            fill_value=0
        )
        interpolated_values = np.nan_to_num(interpolated_values, nan=0.0)

        # 4. Place the interpolated values back onto the final output grid.
        noise_field = np.zeros(shape, dtype=np.float32)
        noise_field[target_points_y, target_points_x] = interpolated_values
        
        return noise_field

    def regenerate_data(self):
        """
        Core data generation function using the new deterministic workflow.
        """
        self.data.clear()

        # -------------------------------------------------------------------------
        # 1) Generate random shape dataset
        # -------------------------------------------------------------------------
        mesh_object = generate_random_mesh(final_scale=self.mesh_scale)
        self.R_max = self._calculate_r_max(mesh_object)

        if self.reusable_renderer:
            self.reusable_renderer.delete()
        self.reusable_renderer = ReusableRenderer(
            mesh=mesh_object, camera_intrinsics=self.cam_K, width=self.width, height=self.height
        )
        
        generated_count_shape = 0
        print(f"Starting to generate {self.num_samples_shape} shape samples with new deterministic workflow...")
        while generated_count_shape < self.num_samples_shape:
            
            # --- NEW: Deterministic Pose Generation ---
            # This loop should ideally only run once, but is kept for robustness
            # in case of rare rendering failures.
            T1_lhs = None
            for _ in range(10): # Try a few times in case of numerical instability
                # 1. Pick a random depth for the object's center
                t1_z = np.random.uniform(*self.center_z_range)

                # 2. Calculate the exact safe translation range for this depth
                safe_x_range, safe_y_range = self._calculate_safe_translation_range(t1_z)
                
                if safe_x_range is None: # This depth is too close for the object
                    continue

                # 3. Pick a random translation within the guaranteed safe range
                t_vec = np.array([
                    np.random.uniform(*safe_x_range),
                    np.random.uniform(*safe_y_range),
                    t1_z
                ])

                # 4. Apply a random rotation. The R_max sphere guarantees containment.
                rotation_mat = trimesh.transformations.random_rotation_matrix()
                translation_mat = trimesh.transformations.translation_matrix(t_vec)
                candidate_T1 = translation_mat @ rotation_mat

                # 5. Render the object. This pose is guaranteed to be visible.
                try:
                    candidate_depth1 = self.reusable_renderer.render(candidate_T1)
                    # A final check to ensure there are enough rendered pixels for sampling
                    if np.count_nonzero(candidate_depth1) > self.num_points * 5:
                        T1_lhs, depth1_gt = candidate_T1, candidate_depth1
                        break # Success!
                except Exception as e: 
                    print(f"Warning: Rendering failed unexpectedly. Retrying. Error: {e}")
                    continue
            
            if T1_lhs is None: 
                print("Warning: Failed to generate a valid initial pose after 10 attempts. Regenerating mesh...")
                mesh_object = generate_random_mesh(final_scale=self.mesh_scale)
                self.R_max = self._calculate_r_max(mesh_object)
                
                print("--> Deleting old renderer and creating a new one.")
                self.reusable_renderer.delete()
                self.reusable_renderer = ReusableRenderer(
                    mesh=mesh_object, camera_intrinsics=self.cam_K, width=self.width, height=self.height
                )
                continue
            
            # --- The rest of the pipeline remains the same ---

            mask1 = depth1_gt > 0
            num_control_points = np.random.randint(self.depth_noise_controlpoints_range[0], self.depth_noise_controlpoints_range[1])
            depth_noise_field = self._generate_smooth_scalar_noise_field(
                depth1_gt.shape, mask1, num_control_points,
                self.depth_noise_max_ratio, 0 # erosion_size is now 0
            )
            depth1_noisy = depth1_gt * (1.0 + depth_noise_field)

            pixels_y1, pixels_x1 = np.where(mask1)
            
            z1_noisy = depth1_noisy[pixels_y1, pixels_x1]
            x_cam1_noisy = (pixels_x1 - self.cx) * z1_noisy / self.fx
            y_cam1_noisy = (pixels_y1 - self.cy) * z1_noisy / self.fy
            P_cam1_noisy_all = np.vstack([x_cam1_noisy, y_cam1_noisy, z1_noisy]).T

            z1_gt = depth1_gt[pixels_y1, pixels_x1]
            x_cam1_gt = (pixels_x1 - self.cx) * z1_gt / self.fx
            y_cam1_gt = (pixels_y1 - self.cy) * z1_gt / self.fy
            P_cam1_gt_all = np.vstack([x_cam1_gt, y_cam1_gt, z1_gt]).T
            
            for _ in range(self.samples_per_render * 2):
                if generated_count_shape >= self.num_samples_shape: break
                if len(P_cam1_gt_all) < self.num_points: continue

                # The logic for finding T2_lhs still uses trial-and-error, as it's
                # a relative pose change and hard to constrain deterministically.
                # However, this is a much faster loop.
                T2_lhs = None
                for _ in range(20):
                    rel_angles = (np.random.rand(3) * 2 - 1) * self.max_angle_rad
                    R_rel_mat = trimesh.transformations.euler_matrix(rel_angles[0], rel_angles[1], rel_angles[2], 'sxyz')[:3, :3]
                    t_rel_mag = np.random.uniform(0, self.max_trans_rel) * T1_lhs[2, 3]
                    t_rel_dir = np.random.randn(3); t_rel_dir /= np.linalg.norm(t_rel_dir)
                    t_rel_vec = t_rel_dir * t_rel_mag
                    
                    candidate_T2 = np.eye(4)
                    candidate_T2[:3, :3] = R_rel_mat @ T1_lhs[:3, :3]
                    candidate_T2[:3, 3] = T1_lhs[:3, 3] + t_rel_vec

                    # Check visibility for T2 using the original method
                    if self._is_mesh_fully_visible(mesh_object, candidate_T2, self.cam_K, self.width, self.height):
                        T2_lhs = candidate_T2
                        break
                if T2_lhs is None: continue

                T_1_to_2 = T2_lhs @ np.linalg.inv(T1_lhs)
                P_cam1_gt_homo_all = np.hstack([P_cam1_gt_all, np.ones((len(P_cam1_gt_all), 1))])
                P_cam2_gt_homo_all = (T_1_to_2 @ P_cam1_gt_homo_all.T).T
                P_cam2_gt_all = P_cam2_gt_homo_all[:, :3]

                depth2_gt_sparse = np.zeros((self.height, self.width), dtype=np.float32)
                visible_mask_2 = P_cam2_gt_all[:, 2] > 1e-6
                P_cam2_gt_all_visible = P_cam2_gt_all[visible_mask_2]
                
                u2_all = (P_cam2_gt_all_visible[:, 0] / P_cam2_gt_all_visible[:, 2]) * self.fx + self.cx
                v2_all = (P_cam2_gt_all_visible[:, 1] / P_cam2_gt_all_visible[:, 2]) * self.fy + self.cy
                u2_idx_all, v2_idx_all = np.round(u2_all).astype(int), np.round(v2_all).astype(int)

                in_frame_indices = (u2_idx_all >= 0) & (u2_idx_all < self.width) & (v2_idx_all >= 0) & (v2_idx_all < self.height)
                if not np.any(in_frame_indices): continue
                
                valid_mask_in_cam1 = np.zeros_like(visible_mask_2, dtype=bool)
                valid_mask_in_cam1[visible_mask_2] = in_frame_indices
                
                if np.count_nonzero(valid_mask_in_cam1) < self.num_points: continue

                _P1_gt = P_cam1_gt_all[valid_mask_in_cam1]
                _P1_noisy = P_cam1_noisy_all[valid_mask_in_cam1]
                _P2_gt = P_cam2_gt_all[valid_mask_in_cam1]
                
                _u2_idx = u2_idx_all[in_frame_indices]
                _v2_idx = v2_idx_all[in_frame_indices]
                _u2 = u2_all[in_frame_indices]
                _v2 = v2_all[in_frame_indices]

                depth2_gt_sparse[_v2_idx, _u2_idx] = _P2_gt[:, 2]
                mask2_sparse = depth2_gt_sparse > 0
                num_control_points = np.random.randint(self.depth_noise_controlpoints_range[0], self.depth_noise_controlpoints_range[1])
                depth_noise_field_2 = self._generate_smooth_scalar_noise_field(
                    depth2_gt_sparse.shape, mask2_sparse, num_control_points,
                    self.depth_noise_max_ratio, 0 # erosion_size is now 0
                )
                
                P_cam2_noisy_z = _P2_gt[:, 2] * (1.0 + depth_noise_field_2[_v2_idx, _u2_idx])
                
                _P2_noisy = _P2_gt.copy()
                _P2_noisy[:, 2] = P_cam2_noisy_z
                _P2_noisy[:, 0] = (_u2 - self.cx) * P_cam2_noisy_z / self.fx
                _P2_noisy[:, 1] = (_v2 - self.cy) * P_cam2_noisy_z / self.fy
                
                sampled_indices = np.random.choice(len(_P1_gt), self.num_points, replace=False)
                P_cam1_noisy = _P1_noisy[sampled_indices]
                P_cam2_noisy = _P2_noisy[sampled_indices]
                
                if self.centering_strategy == 'mean':
                    t1_est = np.mean(P_cam1_noisy, axis=0)
                    t2_est = np.mean(P_cam2_noisy, axis=0)
                    Rp1_matrix = self.get_perspective_rotation(t1_est)
                    Rp2_matrix = self.get_perspective_rotation(t2_est)
                    P_centered1_noisy = P_cam1_noisy - t1_est
                    P_centered2_noisy = P_cam2_noisy - t2_est
                
                elif self.centering_strategy == 'hybrid':
                    t1_vec = T1_lhs[:3, 3]
                    t2_est = np.mean(P_cam2_noisy, axis=0)
                    Rp1_matrix = self.get_perspective_rotation(t1_vec)
                    Rp2_matrix = self.get_perspective_rotation(t2_est)
                    P_centered1_noisy = P_cam1_noisy - t1_vec
                    P_centered2_noisy = P_cam2_noisy - t2_est

                P_corrected1_noisy = (Rp1_matrix.T @ P_centered1_noisy.T).T
                P_corrected2_noisy = (Rp2_matrix.T @ P_centered2_noisy.T).T

                # Use R_max for normalization now
                P_3d_feature1 = P_corrected1_noisy / self.R_max
                P_3d_feature2 = P_corrected2_noisy / self.R_max

                P_2d_feature1_clean = P_3d_feature1[:, :2]
                P_2d_feature2_clean = P_3d_feature2[:, :2]

                num_control_points = np.random.randint(self.xy_noise_controlpoints_range[0], self.xy_noise_controlpoints_range[1])
                xy_noise1 = self._generate_smooth_vector_noise_on_points(
                    P_2d_feature1_clean, num_control_points, self.xy_noise_max_ratio
                )
                num_control_points = np.random.randint(self.xy_noise_controlpoints_range[0], self.xy_noise_controlpoints_range[1])
                xy_noise2 = self._generate_smooth_vector_noise_on_points(
                    P_2d_feature2_clean, num_control_points, self.xy_noise_max_ratio
                )

                P_2d_feature1_noisy = P_2d_feature1_clean + xy_noise1
                P_2d_feature2_noisy = P_2d_feature2_clean + xy_noise2

                flow_normalized = P_2d_feature2_noisy - P_2d_feature1_noisy

                R1_abs, R2_abs = T1_lhs[:3, :3], T2_lhs[:3, :3]
                R_delta = (Rp2_matrix.T @ R2_abs) @ (R1_abs.T @ Rp1_matrix)
                q_target_np = self.matrix_to_quaternion(R_delta)

                # features = torch.cat([
                #     torch.from_numpy(P_2d_feature1_noisy).float(),
                #     torch.from_numpy(flow_normalized).float(),
                #     torch.from_numpy(P_3d_feature1).float()
                # ], dim=1)
                
                features = torch.cat([
                    torch.from_numpy(P_2d_feature1_noisy).float(),
                    torch.from_numpy(P_3d_feature1).float(),
                    torch.from_numpy(P_2d_feature2_noisy).float(),
                    torch.from_numpy(P_3d_feature2).float(),
                    torch.from_numpy(P_2d_feature2_noisy-P_2d_feature1_noisy).float(),
                    torch.from_numpy(P_3d_feature2-P_3d_feature1).float()
                ], dim=1)
                
                q_target = torch.from_numpy(q_target_np).float()

                self.data.append((features, q_target))
                generated_count_shape += 1
   
   
        # -------------------------------------------------------------------------
        # 2) Generate random deformed plane dataset
        # -------------------------------------------------------------------------
        mesh_plane = generate_deformed_plane(final_scale=self.mesh_scale, print_flag=False)
        self.R_max = self._calculate_r_max(mesh_plane)
        
        if self.reusable_renderer:
            self.reusable_renderer.delete()
        self.reusable_renderer = ReusableRenderer(
            mesh=mesh_plane, camera_intrinsics=self.cam_K, width=self.width, height=self.height
        )

        generated_count_plane = 0
        t1_z_min, t1_z_max = self.center_z_range
        max_angle_deg_total = float(self.max_angle_rad * 180.0 / np.pi)
        plane_r1_max_deg = min(max_angle_deg_total, 30.0) 
        print(f"Starting to generate {self.num_samples_plane} plane samples with new deterministic workflow...")
        while generated_count_plane < self.num_samples_plane:

            # --------- 2.4.1 Sample T1: Small-angle random rotation + safe translation ---------
            T1_lhs = None
            for _ in range(10):  # Consistent with shape segment, try multiple times for robustness
                # Depth
                t1_z = np.random.uniform(t1_z_min, t1_z_max)

                # Safe X/Y range for current z (fully reuses general safe zone algorithm)
                safe_x_range, safe_y_range = self._calculate_safe_translation_range(t1_z)
                if safe_x_range is None:
                    continue  # Too close, cannot guarantee R_max sphere is tangent to frustum

                # Translation value
                t_vec = np.array([
                    np.random.uniform(*safe_x_range),
                    np.random.uniform(*safe_y_range),
                    t1_z
                ])

                # R1: Random axis, small perturbation angle within [0, plane_r1_max_deg]
                axis1 = np.random.randn(3); axis1 /= (np.linalg.norm(axis1) + 1e-9)
                theta1_deg = np.random.uniform(0.0, plane_r1_max_deg)
                theta1_rad = np.deg2rad(theta1_deg)
                # 4x4 rotation + translation, consistent with shape segment: T = Translation @ Rotation
                rotation_mat = trimesh.transformations.rotation_matrix(theta1_rad, axis1)      # (4,4)
                translation_mat = trimesh.transformations.translation_matrix(t_vec)            # (4,4)
                candidate_T1 = translation_mat @ rotation_mat

                # Render and perform validity check (same as shape segment)
                try:
                    candidate_depth1 = self.reusable_renderer.render(candidate_T1)
                except Exception as e:
                    continue
                if candidate_depth1 is None or np.all(candidate_depth1 <= 0):
                    continue

                # T1 confirmed
                T1_lhs = candidate_T1.copy()
                depth1_gt = candidate_depth1
                break
            if T1_lhs is None:
                continue  # Restart

            # --------- 2.4.2 Frame 1: Construct foreground, depth noise, reproject to camera 1 coordinates ---------
            mask1 = depth1_gt > 0
            # Smooth scalar field depth noise (fully reuses shape segment parameters and implementation)
            num_control_points = np.random.randint(
                self.depth_noise_controlpoints_range[0],
                self.depth_noise_controlpoints_range[1]
            )
            depth_noise_field = self._generate_smooth_scalar_noise_field(
                depth1_gt.shape, mask1, num_control_points, self.depth_noise_max_ratio, 0
            )
            depth1_noisy = depth1_gt * (1.0 + depth_noise_field)

            # Camera 1 reprojection (noisy / gt full pixel coordinates)
            pixels_y1, pixels_x1 = np.where(mask1)
            z1_noisy = depth1_noisy[pixels_y1, pixels_x1]
            x_cam1_noisy = (pixels_x1 - self.cx) * z1_noisy / self.fx
            y_cam1_noisy = (pixels_y1 - self.cy) * z1_noisy / self.fy
            P_cam1_noisy_all = np.vstack([x_cam1_noisy, y_cam1_noisy, z1_noisy]).T

            z1_gt = depth1_gt[pixels_y1, pixels_x1]
            x_cam1_gt = (pixels_x1 - self.cx) * z1_gt / self.fx
            y_cam1_gt = (pixels_y1 - self.cy) * z1_gt / self.fy
            P_cam1_gt_all = np.vstack([x_cam1_gt, y_cam1_gt, z1_gt]).T
            if len(P_cam1_gt_all) < self.num_points:
                continue

            # --------- 2.4.3 Sample T2: R2 upper bound = max_angle_deg_total - |R1|, random axis ---------
            T2_lhs = None
            for _ in range(20):
                remain_deg = max(0.0, max_angle_deg_total - float(theta1_deg))
                if remain_deg < 1e-4:
                    break

                axis2 = np.random.randn(3); axis2 /= (np.linalg.norm(axis2) + 1e-9)
                theta2_deg = np.random.uniform(0.0, remain_deg)
                theta2_rad = np.deg2rad(theta2_deg)

                # Relative rotation (3x3), consistent with shape segment using "relative @ R1_abs"
                R_rel_4 = trimesh.transformations.rotation_matrix(theta2_rad, axis2)  # (4,4)
                R_rel_mat = R_rel_4[:3, :3]

                # Relative translation magnitude upper bound: max_trans_rel * Z (consistent with shape segment)
                t_rel_mag = np.random.uniform(0.0, self.max_trans_rel) * T1_lhs[2, 3]
                t_rel_dir = np.random.randn(3); t_rel_dir /= (np.linalg.norm(t_rel_dir) + 1e-9)
                t_rel_vec = t_rel_dir * t_rel_mag

                # Construct T2 (same as shape segment: R2_abs = R_rel @ R1_abs, t2 = t1 + t_rel)
                candidate_T2 = np.eye(4, dtype=np.float64)
                candidate_T2[:3, :3] = R_rel_mat @ T1_lhs[:3, :3]
                candidate_T2[:3, 3] = T1_lhs[:3, 3] + t_rel_vec

                # Corner point quick visibility check (same function as shape segment)
                if self._is_mesh_fully_visible(mesh_plane, candidate_T2, self.cam_K, self.width, self.height):
                    T2_lhs = candidate_T2
                    break
            if T2_lhs is None:
                continue

            # --------- 2.4.4 Use T1->T2 reprojection to generate sparse depth for the second frame, and add depth noise to foreground pixels ---------
            T_1_to_2 = T2_lhs @ np.linalg.inv(T1_lhs)
            P_cam1_gt_homo_all = np.hstack([P_cam1_gt_all, np.ones((len(P_cam1_gt_all), 1))])
            P_cam2_gt_homo_all = (T_1_to_2 @ P_cam1_gt_homo_all.T).T
            P_cam2_gt_all = P_cam2_gt_homo_all[:, :3]

            depth2_gt_sparse = np.zeros((self.height, self.width), dtype=np.float32)
            visible_mask_2 = P_cam2_gt_all[:, 2] > 1e-6
            P_cam2_gt_all_visible = P_cam2_gt_all[visible_mask_2]
            if len(P_cam2_gt_all_visible) < self.num_points:
                continue

            u2_all = (P_cam2_gt_all_visible[:, 0] / P_cam2_gt_all_visible[:, 2]) * self.fx + self.cx
            v2_all = (P_cam2_gt_all_visible[:, 1] / P_cam2_gt_all_visible[:, 2]) * self.fy + self.cy
            u2_idx_all = np.round(u2_all).astype(int)
            v2_idx_all = np.round(v2_all).astype(int)

            in_frame_indices = (u2_idx_all >= 0) & (u2_idx_all < self.width) & (v2_idx_all >= 0) & (v2_idx_all < self.height)
            if not np.any(in_frame_indices):
                continue

            valid_mask_in_cam1 = np.zeros_like(visible_mask_2, dtype=bool)
            valid_mask_in_cam1[visible_mask_2] = in_frame_indices
            if np.count_nonzero(valid_mask_in_cam1) < self.num_points:
                continue

            _P1_gt = P_cam1_gt_all[valid_mask_in_cam1]
            _P1_noisy = P_cam1_noisy_all[valid_mask_in_cam1]
            _P2_gt = P_cam2_gt_all[valid_mask_in_cam1]

            _u2_idx = u2_idx_all[in_frame_indices]
            _v2_idx = v2_idx_all[in_frame_indices]
            _u2 = u2_all[in_frame_indices]
            _v2 = v2_all[in_frame_indices]

            depth2_gt_sparse[_v2_idx, _u2_idx] = _P2_gt[:, 2]
            mask2_sparse = depth2_gt_sparse > 0

            num_control_points = np.random.randint(
                self.depth_noise_controlpoints_range[0],
                self.depth_noise_controlpoints_range[1]
            )
            depth_noise_field_2 = self._generate_smooth_scalar_noise_field(
                depth2_gt_sparse.shape, mask2_sparse, num_control_points,
                self.depth_noise_max_ratio, 0
            )

            P_cam2_noisy_z = _P2_gt[:, 2] * (1.0 + depth_noise_field_2[_v2_idx, _u2_idx])
            _P2_noisy = _P2_gt.copy()
            _P2_noisy[:, 2] = P_cam2_noisy_z
            _P2_noisy[:, 0] = (_u2 - self.cx) * P_cam2_noisy_z / self.fx
            _P2_noisy[:, 1] = (_v2 - self.cy) * P_cam2_noisy_z / self.fy

            # --------- 2.4.5 Sample point pairs, then "center + perspective align + normalize + 2D noise" ---------
            sampled_indices = np.random.choice(len(_P1_gt), self.num_points, replace=False)
            P_cam1_noisy = _P1_noisy[sampled_indices]
            P_cam2_noisy = _P2_noisy[sampled_indices]

            if self.centering_strategy == 'mean':
                t1_est = np.mean(P_cam1_noisy, axis=0)
                t2_est = np.mean(P_cam2_noisy, axis=0)
                Rp1_matrix = self.get_perspective_rotation(t1_est)
                Rp2_matrix = self.get_perspective_rotation(t2_est)
                P_centered1_noisy = P_cam1_noisy - t1_est
                P_centered2_noisy = P_cam2_noisy - t2_est
            else:  # 'hybrid'
                t1_vec = T1_lhs[:3, 3]
                t2_est = np.mean(P_cam2_noisy, axis=0)
                Rp1_matrix = self.get_perspective_rotation(t1_vec)
                Rp2_matrix = self.get_perspective_rotation(t2_est)
                P_centered1_noisy = P_cam1_noisy - t1_vec
                P_centered2_noisy = P_cam2_noisy - t2_est

            P_corrected1_noisy = (Rp1_matrix.T @ P_centered1_noisy.T).T
            P_corrected2_noisy = (Rp2_matrix.T @ P_centered2_noisy.T).T

            # Normalize using current self.R_max (corresponding to mesh_plane's R_max at this point)
            P_3d_feature1 = P_corrected1_noisy / self.R_max
            P_3d_feature2 = P_corrected2_noisy / self.R_max

            # Take 2D, and add smooth vector noise (reuses shape segment implementation/parameters)
            P_2d_feature1_clean = P_3d_feature1[:, :2]
            P_2d_feature2_clean = P_3d_feature2[:, :2]

            num_control_points = np.random.randint(
                self.xy_noise_controlpoints_range[0],
                self.xy_noise_controlpoints_range[1]
            )
            xy_noise1 = self._generate_smooth_vector_noise_on_points(
                P_2d_feature1_clean, num_control_points, self.xy_noise_max_ratio
            )
            num_control_points = np.random.randint(
                self.xy_noise_controlpoints_range[0],
                self.xy_noise_controlpoints_range[1]
            )
            xy_noise2 = self._generate_smooth_vector_noise_on_points(
                P_2d_feature2_clean, num_control_points, self.xy_noise_max_ratio
            )

            P_2d_feature1_noisy = P_2d_feature1_clean + xy_noise1
            P_2d_feature2_noisy = P_2d_feature2_clean + xy_noise2

            # Supervision quaternion (exactly consistent with shape segment)
            R1_abs, R2_abs = T1_lhs[:3, :3], T2_lhs[:3, :3]
            R_delta = (Rp2_matrix.T @ R2_abs) @ (R1_abs.T @ Rp1_matrix)
            q_target_np = self.matrix_to_quaternion(R_delta)

            # Feature concatenation (consistent with shape segment)
            features = torch.cat([
                torch.from_numpy(P_2d_feature1_noisy).float(),
                torch.from_numpy(P_3d_feature1).float(),
                torch.from_numpy(P_2d_feature2_noisy).float(),
                torch.from_numpy(P_3d_feature2).float(),
                torch.from_numpy(P_2d_feature2_noisy - P_2d_feature1_noisy).float(),
                torch.from_numpy(P_3d_feature2 - P_3d_feature1).float()
            ], dim=1)
            q_target = torch.from_numpy(q_target_np).float()

            self.data.append((features, q_target))
            generated_count_plane += 1

        print(f"Dataset generation complete. Generated {len(self.data)} samples.")

    # --- UNCHANGED HELPER FUNCTIONS ---

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    @staticmethod
    def _is_mesh_fully_visible(mesh, pose_lhs, cam_K, width, height):
        # This function is now only used for the relative pose T2, which is acceptable.
        corners = trimesh.bounds.corners(mesh.bounds)
        corners_homo = np.hstack([corners, np.ones((8, 1))])
        transformed_corners_homo = (pose_lhs @ corners_homo.T).T
        if np.any(transformed_corners_homo[:, 2] <= 1e-6): return False
        z = transformed_corners_homo[:, 2]
        u = (transformed_corners_homo[:, 0] / z) * cam_K[0, 0] + cam_K[0, 2]
        v = (transformed_corners_homo[:, 1] / z) * cam_K[1, 1] + cam_K[1, 2]
        u_in_bounds = (u >= 0) & (u < width)
        v_in_bounds = (v >= 0) & (v < height)
        return np.all(u_in_bounds) and np.all(v_in_bounds)

    @staticmethod
    def get_perspective_rotation(translation_vector, up=np.array([0.0, -1.0, 0.0])):
        t = translation_vector.astype(np.float64)
        z_cam = t / np.linalg.norm(t)
        x_cam = np.cross(up, z_cam)
        if np.linalg.norm(x_cam) < 1e-8:
            x_cam = np.cross(np.array([1.0, 0.0, 0.0]), z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R = np.stack([x_cam, y_cam, z_cam], axis=1)
        return R.astype(np.float32)

    @staticmethod
    def matrix_to_quaternion(matrix):
        return ScipyRotation.from_matrix(matrix).as_quat()
    
    # This unchanged helper is not pasted here for brevity but is part of the class
    def _generate_smooth_vector_noise_on_points(self, points, num_control_points, max_offset):
        num_points = len(points)
        if num_points < num_control_points:
            return np.random.randn(num_points, 2) * max_offset
        control_indices = np.random.choice(num_points, num_control_points, replace=False)
        control_points_locations = points[control_indices, :]
        control_point_offsets = np.random.uniform(
            low=-max_offset,
            high=max_offset,
            size=(num_control_points, 2)
        )
        interpolated_offsets = griddata(
            points=control_points_locations,
            values=control_point_offsets,
            xi=points,
            method='linear',
            fill_value=0
        )
        return interpolated_offsets.astype(np.float32)    

# --- Training Function ---
class ALRS:
    """
    Adaptive Learning Rate Scheduler.
    Decays the learning rate if the loss improvement is below a threshold.
    --- NOW WITH STATE DICTIONARY SUPPORT ---
    """
    def __init__(self, optimizer, loss_ratio_threshold=0.01, decay_rate=0.97):
        self.optimizer = optimizer
        self.decay_rate = decay_rate
        self.loss_ratio_threshold = loss_ratio_threshold
        self.last_loss = 999.0 # Initialize with a large value

    def step(self, loss):
        delta = self.last_loss - loss
        if self.last_loss > 0 and (delta / self.last_loss) < self.loss_ratio_threshold:
            current_lr = self.optimizer.param_groups[0]['lr']
            new_lr = current_lr * self.decay_rate
            for group in self.optimizer.param_groups:
                group["lr"] = new_lr
            print(f"  -> ALRS: Loss improvement below threshold. LR decayed: {current_lr:.6f} -> {new_lr:.6f}")
        self.last_loss = loss

    def state_dict(self):
        """Saves the scheduler's state."""
        return {'last_loss': self.last_loss}

    def load_state_dict(self, state_dict):
        """Loads the scheduler's state."""
        self.last_loss = state_dict['last_loss']

class Model_Noise_Injector:
    """
    Injects noise into model parameters if the model fails to improve
    for a specified number of epochs.
    --- NOW WITH STATE DICTIONARY SUPPORT ---
    """
    def __init__(self, optimizer, std_ratio=0.01, epoch_interval=10):
        self.optimizer = optimizer
        self.idx_epoch_pre = 0
        self.epoch_interval = epoch_interval
        self.loss_best = float('inf')
        
    def step(self, idx_epoch, model, loss_cur):
        if loss_cur < self.loss_best:
            self.loss_best = loss_cur
            self.idx_epoch_pre = idx_epoch
        else:
            if (idx_epoch - self.idx_epoch_pre) >= self.epoch_interval:
                self.idx_epoch_pre = idx_epoch
                current_lr = self.optimizer.param_groups[0]['lr']
                std_ratio = 20 * current_lr
                print(f"  -> Model_Noise_Injector: No improvement for {self.epoch_interval} epochs. Adding weight noise.")
                for param in model.parameters():
                    if param.requires_grad and param.data.std() > 0:
                        noise = torch.randn(param.size(), device=param.device) * (std_ratio * param.data.std())
                        param.data.add_(noise)

    def state_dict(self):
        """Saves the injector's state."""
        return {'idx_epoch_pre': self.idx_epoch_pre, 'loss_best': self.loss_best}

    def load_state_dict(self, state_dict):
        """Loads the injector's state."""
        self.idx_epoch_pre = state_dict['idx_epoch_pre']
        self.loss_best = state_dict['loss_best']

def train_rotation_model(num_epochs=100,
                         batch_size=16,
                         learning_rate=1e-4,
                         num_samples_shape=5000,
                         num_samples_plane=5000,
                         num_points=100,
                         center_z_range=(0.6, 1.0),
                         mesh_scale=0.2,
                         max_trans_rel=0.2,
                         max_angle_deg=25.0,
                         device='cuda',
                         regenerate_every_n_epochs=5,
                         model_save_path='best_model.pth',
                         checkpoint_save_path='training_checkpoint.pth',
                         camera_intrinsics=None,
                         centering_strategy='hybrid',
                         depth_noise_controlpoints_range=[5,20], 
                         depth_noise_max_ratio=0.05,
                         xy_noise_controlpoints_range=[5,20], 
                         xy_noise_max_ratio=0.03,
                         noise_erosion_size=5,
                         alrs_loss_ratio_threshold=0.02,
                         alrs_decay_rate=0.98,
                         noise_injector_std_ratio=0.01,
                         noise_injector_epoch_interval=10
                         ):
    """
    Trains the DGCNN rotation estimation model with robust, separate checkpointing.
    """

    # --- Dataset and DataLoader Initialization ---
    dataset = RotationFlowDatasetFromRenderFinal(
        num_samples_shape=num_samples_shape,
        num_samples_plane=num_samples_plane,
        num_points=num_points,
        center_z_range=center_z_range,
        mesh_scale=mesh_scale,
        max_trans_rel=max_trans_rel,
        max_angle_deg=max_angle_deg,
        camera_intrinsics=camera_intrinsics,
        samples_per_render=50,
        centering_strategy=centering_strategy,
        depth_noise_controlpoints_range=depth_noise_controlpoints_range, 
        depth_noise_max_ratio=depth_noise_max_ratio,
        xy_noise_controlpoints_range=xy_noise_controlpoints_range, 
        xy_noise_max_ratio=xy_noise_max_ratio,
        noise_erosion_size=noise_erosion_size
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # --- Model, Optimizer, and Schedulers Setup ---
    model = AttentionDGCNNRotationEstimator(input_dim=15).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    alrs_scheduler = ALRS(optimizer, loss_ratio_threshold=alrs_loss_ratio_threshold, decay_rate=alrs_decay_rate)
    model_noise_injector = Model_Noise_Injector(optimizer, std_ratio=noise_injector_std_ratio, epoch_interval=noise_injector_epoch_interval)

    # --- Load Checkpoint and Resume Logic ---
    start_epoch = 0
    min_loss = float('inf')

    # Check for the training checkpoint to resume
    if os.path.exists(checkpoint_save_path):
        print(f"--- Training checkpoint found at '{checkpoint_save_path}'. Resuming training. ---")
        
        # Load the model weights first (assuming it also exists)
        if os.path.exists(model_save_path):
            model.load_state_dict(torch.load(model_save_path, map_location=device))
        else:
            print(f"Warning: Checkpoint found but model weights file '{model_save_path}' is missing.")

        # Load the training state
        checkpoint = torch.load(checkpoint_save_path, map_location=device)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        alrs_scheduler.load_state_dict(checkpoint['alrs_scheduler_state_dict'])
        model_noise_injector.load_state_dict(checkpoint['model_noise_injector_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        min_loss = checkpoint['min_loss']
        
        print(f"--- Resumed from Epoch {start_epoch-1}. Best loss so far: {min_loss:.6f} ---")
    else:
        print(f"--- No checkpoint found. Starting training from scratch. ---")
    
    # --- Training Loop ---
    model.train()
    for epoch in range(start_epoch, num_epochs):
        if epoch > 0 and epoch % regenerate_every_n_epochs == 0:
            print(f"--- Epoch {epoch+1}/{num_epochs}: Regenerating dataset ---")
            dataset.regenerate_data() 
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        running_loss = 0.0
        if not dataloader or len(dataloader) == 0:
             print(f"--- Epoch {epoch+1}/{num_epochs}: Dataloader is empty, skipping ---")
             continue

        for features, q_target in dataloader:
            features, q_target = features.to(device), q_target.to(device)
            optimizer.zero_grad()
            q_pred = model(features)
            
            eps = 1e-7
            dot_abs = torch.clamp(torch.sum(q_pred * q_target, -1).abs(), -1 + eps, 1 - eps)
            angle = torch.acos(dot_abs)
            loss = angle.mean()     
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
        
        if len(dataset) == 0:
            print(f"--- Epoch {epoch+1}/{num_epochs}: Dataset is empty, skipping loss calculation ---")
            continue
            
        epoch_loss = running_loss / len(dataset)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.6f}")

        alrs_scheduler.step(epoch_loss)
        model_noise_injector.step(epoch, model, epoch_loss)

        # --- Save Checkpoint Logic ---
        if epoch_loss < min_loss:
            min_loss = epoch_loss

            # Save the model weights separately
            torch.save(model.state_dict(), model_save_path)
            
            # Create and save the training checkpoint
            training_checkpoint = {
                'epoch': epoch,
                'optimizer_state_dict': optimizer.state_dict(),
                'alrs_scheduler_state_dict': alrs_scheduler.state_dict(),
                'model_noise_injector_state_dict': model_noise_injector.state_dict(),
                'min_loss': min_loss,
            }
            torch.save(training_checkpoint, checkpoint_save_path)
            
            print(f"  -> New best model and checkpoint saved. (Loss: {min_loss:.6f})")

    print(f"\nTraining complete. Best model saved at '{model_save_path}' with minimum loss {min_loss:.6f}")
    return model


# --- Main Execution ---
if __name__ == "__main__":
    # Set the device for training (use CUDA if available, otherwise CPU)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- Configuration ---
    # Directory to save the trained models
    save_dir = "/content/drive/MyDrive/zero-shot-6D-pose/pose_tracking/saved_models"
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "deg60_256points_best.pth")
    checkpoint_save_path = os.path.join(save_dir, "deg60_256points_best_checkpoint.pth")
    
    # Define camera intrinsic parameters for rendering
    camera_intrinsics = {
        "name": "Camera (1280x720)", "width": 1280, "height": 720,
        "fx": "1229.4285612615463", "fy": "1229.4285612615463",
        "cx": "640", "cy": "360"
    }

    # --- Start Training ---
    # Call the main training function with all hyperparameters
    train_rotation_model(
        # General training parameters
        num_epochs=5000,
        batch_size=64, # Increased batch size for potentially more stable gradients
        learning_rate=1e-3, # A common starting learning rate for Adam
        device=device,
        model_save_path=model_path,
        checkpoint_save_path=checkpoint_save_path,
        regenerate_every_n_epochs=10, # Regenerate data frequently to ensure diversity
        
        # Dataset generation parameters
        num_samples_shape=10000, # Generate random shape dataset
        num_samples_plane=2000, # Generate random deformed plane dataset
        num_points=256,    # Number of points to sample from the point cloud
        camera_intrinsics=camera_intrinsics,
        center_z_range=(0.6, 1.5),
        mesh_scale=np.random.uniform(0.15, 0.3), # Use a random scale for each run for more robustness
        max_trans_rel=0.3,
        max_angle_deg=60.0,
        
        # Centering and Noise parameters passed to the Dataset
        centering_strategy='mean',              # Use GT for frame 1, mean for frame 2
        depth_noise_max_ratio=0.1,              # 10% max depth noise
        depth_noise_controlpoints_range=[5,20], # [min, max]
        xy_noise_max_ratio=0.3,                 # 30% max 2D feature noise relative to R_master
        xy_noise_controlpoints_range=[5,20],    # [min, max]
        noise_erosion_size=5,
        
        # Scheduler parameters
        alrs_loss_ratio_threshold=0.01, # Decay LR if loss improves by less than 1%
        alrs_decay_rate=0.999,           # Decay LR by 0.2%
        noise_injector_epoch_interval=10, # Inject noise if no improvement for 10 epochs
        noise_injector_std_ratio=0.02
    )
    
    
