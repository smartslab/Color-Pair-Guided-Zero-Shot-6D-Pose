import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt
from generate_random_mesh import generate_random_mesh

class ReusableRenderer:
    """
    A class that encapsulates a pyrender.Scene and OffscreenRenderer
    to avoid re-initialization overhead in rendering loops.
    """
    def __init__(self, mesh, camera_intrinsics, width, height):
        """
        Initializes the scene, renderer, and nodes once.

        Args:
            mesh (trimesh.Trimesh): The mesh object to be rendered.
            camera_intrinsics (np.ndarray): A 3x3 camera intrinsics matrix (K).
            width (int): The width of the render viewport.
            height (int): The height of the render viewport.
        """
        self.LHS_to_RHS_matrix = np.array([
            [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]
        ])

        # 1. Set up the scene, camera, and light nodes ONCE
        self.scene = pyrender.Scene(ambient_light=[0.1, 0.1, 0.3], bg_color=[0, 0, 0, 0])
        
        pyrender_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
        self.mesh_node = self.scene.add(pyrender_mesh, pose=np.eye(4)) # Add with a dummy pose

        fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
        cx, cy = camera_intrinsics[0, 2], camera_intrinsics[1, 2]
        camera = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=0.01, zfar=100.0)
        self.scene.add(camera, pose=np.eye(4))
        # self.scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0), pose=np.eye(4))

        # 2. Initialize the OffscreenRenderer ONCE
        self.renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)

    def render(self, mesh_transform_lhs):
        """
        Renders a depth image by only updating the mesh pose.

        Args:
            mesh_transform_lhs (np.ndarray): The new 4x4 LHS pose for the mesh.

        Returns:
            np.ndarray: A (height, width) numpy array with depth values.
        """
        # Convert pose and update the node
        mesh_transform_rhs = self.LHS_to_RHS_matrix @ mesh_transform_lhs
        self.scene.set_pose(self.mesh_node, pose=mesh_transform_rhs)
        
        # Render the scene
        depth_map = self.renderer.render(self.scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
        return depth_map

    def delete(self):
        """
        Properly release the renderer's resources.
        """
        print("Deleting the reusable renderer.")
        self.renderer.delete()

# ===================================================================
# EXAMPLE USAGE (MODIFIED)
# ===================================================================
if __name__ == '__main__':
    # --- Create a dummy mesh for demonstration ---
    mesh = generate_random_mesh(0.3)

    # --- Define rendering parameters ---
    IMG_WIDTH = 640
    IMG_HEIGHT = 480

    # --- Define your camera intrinsics (K matrix) ---
    fx, fy = 550.0, 550.0
    cx, cy = IMG_WIDTH / 2, IMG_HEIGHT / 2
    K = np.array([
        [fx, 0,  cx],
        [0,  fy, cy],
        [0,  0,  1]
    ])
    
    # --- 1. Initialize the ReusableRenderer ---
    print("Initializing the ReusableRenderer...")
    reusable_renderer = ReusableRenderer(mesh, K, IMG_WIDTH, IMG_HEIGHT)
    print("Initialization complete.")

    # --- 2. Call the render method in a loop (simulating your training data generation) ---
    
    # First pose
    mesh_pose_lhs_1 = trimesh.transformations.translation_matrix([0.1, 0.1, 1.0])
    print("\nRendering first pose...")
    depth_image_1 = reusable_renderer.render(mesh_pose_lhs_1)
    
    # Second pose
    mesh_pose_lhs_2 = trimesh.transformations.translation_matrix([-0.1, -0.1, 1.2])
    print("Rendering second pose (much faster)...")
    depth_image_2 = reusable_renderer.render(mesh_pose_lhs_2)
    
    # --- 3. Clean up when you're done ---
    reusable_renderer.delete()
    
    # --- Visualize the last result ---
    print(f"\nRendered depth image with shape: {depth_image_2.shape}")

    if np.any(depth_image_2 > 0):
        valid_depth = depth_image_2[depth_image_2 > 0]
        print(f"Depth values range from {valid_depth.min():.4f} to {valid_depth.max():.4f} meters.")
        
        plt.figure(figsize=(10, 8))
        plt.imshow(depth_image_2, cmap='viridis')
        plt.title("Rendered Depth Image (Pose 2)")
        plt.colorbar(label='Depth (meters)')
        plt.show()
    else:
        print("\nERROR: The mesh was not visible to the camera.")