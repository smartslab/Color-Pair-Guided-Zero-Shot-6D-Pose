import numpy as np
import matplotlib.pyplot as plt
import trimesh
from scipy.spatial.transform import Rotation as ScipyRotation

# --- Helper Functions (Unchanged) ---

def get_rotation_from_vec(target_vec):
    """
    Calculates the rotation matrix that rotates the Z-axis to align with target_vec.
    """
    source_vec = np.array([0., 0., 1.])
    target_vec_unit = target_vec / np.linalg.norm(target_vec)
    # Find the rotation that aligns the Z-axis (source) with the target vector
    r, _ = ScipyRotation.align_vectors([target_vec_unit], [source_vec])
    return r.as_matrix()

def project_points(points_3d, camera_intrinsics):
    """
    Projects 3D points to 2D image coordinates. (Fully parallel)
    """
    fx, fy, cx, cy = camera_intrinsics[0, 0], camera_intrinsics[1, 1], camera_intrinsics[0, 2], camera_intrinsics[1, 2]
    
    # NumPy vectorized operations are fast and parallel
    x_cam, y_cam, z_cam = points_3d[:, 0], points_3d[:, 1], points_3d[:, 2]
    # Prevent division by zero or near-zero
    z_cam[z_cam < 1e-6] = 1e-6
    u = (x_cam / z_cam) * fx + cx
    v = (y_cam / z_cam) * fy + cy
    return np.vstack([u, v]).T

# -------------------------------------------------------------------
# --- THE NEW, HIGH-PERFORMANCE CORRECTION FUNCTION ---
# -------------------------------------------------------------------
def correct_projection_fast(
    initial_world_points, 
    initial_rotation, 
    initial_translation, 
    camera_intrinsics
):
    """
    Corrects the 2D projection using known 3D information.
    All operations are vectorized for high performance.

    This function simulates moving the camera to look directly at the object's center,
    resulting in a centered 2D projection without perspective distortion.

    Args:
        initial_world_points (np.array): The original 3D points in the world (shape: [N, 3]).
        initial_rotation (np.array): The original physical rotation matrix (shape: [3, 3]).
        initial_translation (np.array): The original translation vector (shape: [3,]).
        camera_intrinsics (np.array): The camera intrinsics matrix (shape: [3, 3]).

    Returns:
        np.array: The corrected 2D points (shape: [N, 2]).
    """
    # 1. Undo the initial translation to bring the object's center to the world origin.
    # This is a fast, vectorized subtraction.
    points_rotated_at_origin = initial_world_points - initial_translation

    # 2. Calculate the corrective 3D rotation.
    # This finds the rotation that would point the camera's Z-axis towards the object's original position.
    # The inverse of this rotation (the transpose) is what we need to apply to the object
    # to simulate it being viewed head-on.
    view_alignment_rotation = get_rotation_from_vec(initial_translation)
    correction_rotation = view_alignment_rotation.T 

    # 3. Apply the corrective rotation.
    # This reorients the object as if the camera moved to be directly in front of it.
    # This is a fast, parallel matrix multiplication.
    points_reoriented_at_origin = (correction_rotation @ points_rotated_at_origin.T).T

    # 4. Create the new centered 3D reference pose.
    # This new translation places the reoriented object directly on the camera's Z-axis
    # at the same distance as it was originally.
    centered_translation = np.array([0, 0, np.linalg.norm(initial_translation)])
    final_corrected_world_points = points_reoriented_at_origin + centered_translation
    
    # 5. Re-project the perfectly corrected 3D points.
    # This is a fast, vectorized projection.
    corrected_projected_points = project_points(final_corrected_world_points, camera_intrinsics)

    return corrected_projected_points

# --- Definitive Visualization ---

def run_definitive_visualization_with_correction():
    # 1. Setup scene
    mesh = trimesh.creation.box(extents=[0.1, 0.2, 0.4])
    object_points = mesh.sample(3000) # Points in object's local coordinate system
    width, height = 1280, 720; fx, fy = 1200, 1200; cx, cy = width / 2, height / 2
    camera_intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    # 2. Define a random initial pose T = (R, t) for the object
    initial_rotation = ScipyRotation.from_euler('xyz', np.random.uniform(-np.pi/4, np.pi/4, 3)).as_matrix()
    initial_translation = np.array([
        np.random.uniform(-0.5, 0.5), 
        np.random.uniform(-0.25, 0.25), 
        np.random.uniform(1.2, 1.5)
    ])
    
    # --- Step 1: Generate initial (uncorrected) world points and 2D projection ---
    # Apply rotation and translation to get the object's points in world coordinates
    points_rotated_at_origin = (initial_rotation @ object_points.T).T
    initial_world_points = points_rotated_at_origin + initial_translation
    initial_projected_points = project_points(initial_world_points, camera_intrinsics)
    
    # --- Step 2: Perform a naive (and incorrect) 2D centering ---
    # This simply shifts the 2D points, causing perspective stretching.
    object_center_2d = project_points(initial_translation[np.newaxis, :], camera_intrinsics)
    naively_centered_points = initial_projected_points - object_center_2d + np.array([cx, cy])

    # --- Step 3: Define the "Goal" projection for comparison ---
    # This is the ground truth we want our correction function to match.
    # It is calculated by explicitly creating the target 3D pose and projecting from there.
    view_alignment_rotation = get_rotation_from_vec(initial_translation)
    goal_rotation = view_alignment_rotation.T @ initial_rotation
    goal_translation = np.array([0, 0, np.linalg.norm(initial_translation)])
    
    goal_transform_matrix = np.eye(4)
    goal_transform_matrix[:3, :3] = goal_rotation
    goal_transform_matrix[:3, 3] = goal_translation
    
    object_points_homogeneous = np.hstack([object_points, np.ones((object_points.shape[0], 1))])
    goal_world_points = (goal_transform_matrix @ object_points_homogeneous.T).T[:, :3]
    goal_projected_points = project_points(goal_world_points, camera_intrinsics)

    # --- Step 4: CALL THE EFFICIENT CORRECTION FUNCTION ---
    # Use the initial world points and pose to "fix" the projection.
    corrected_projected_points = correct_projection_fast(
        initial_world_points, initial_rotation, initial_translation, camera_intrinsics
    )

    # --- PLOTTING ---
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_title("2D Projections: Comparison of Correction Methods", fontsize=16)
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.set_aspect('equal', adjustable='box')
    ax.axhline(y=cy, color='gray', linestyle='--', linewidth=1, label='Image Center')
    ax.axvline(x=cx, color='gray', linestyle='--', linewidth=1)
    
    # Plot the raw 2D points (Red)
    ax.scatter(initial_projected_points[:, 0], initial_projected_points[:, 1], c='red', s=20, 
               label='Raw Projection (Initial Pose)', alpha=0.5)
    
    # Plot the naively centered points (Green, outlines)
    ax.scatter(naively_centered_points[:, 0], naively_centered_points[:, 1], s=40, 
               label='Incorrectly Centered (Stretched)', alpha=0.5, facecolors='none', edgecolors='lime', linewidths=2)

    # Plot the ideal "goal" points (Blue)
    ax.scatter(goal_projected_points[:, 0], goal_projected_points[:, 1], c='blue', s=20,
               label="Goal Projection (From Corrected 3D Pose)", alpha=0.5)
    
    # Plot the result of our correction function (Yellow, small dots)
    # This should perfectly overlap the blue points, proving the function is correct.
    ax.scatter(corrected_projected_points[:, 0], corrected_projected_points[:, 1], c='yellow', s=5,
               label="Function Result (Geometrically Corrected)", alpha=0.7)

    ax.legend()
    ax.set_xlabel("X coordinate (pixels)")
    ax.set_ylabel("Y coordinate (pixels)")
    plt.show()

if __name__ == '__main__':
    run_definitive_visualization_with_correction()