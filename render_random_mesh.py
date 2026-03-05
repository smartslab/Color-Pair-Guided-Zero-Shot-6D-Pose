import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt
from generate_random_mesh import generate_random_mesh

# ===================================================================
#                      --- 修改的核心部分 ---
# ===================================================================

def render_depth_image(mesh_path, camera_intrinsics, mesh_transform_lhs, width, height, renderer):
    """
    Renders a depth image of a mesh using a pre-initialized renderer.
    This function accepts a mesh pose in a LEFT-HANDED coordinate system (+Z is forward)
    and internally converts it for the right-handed renderer.

    Args:
        mesh_path (str or trimesh.Trimesh): Path to the mesh file or a trimesh object.
        camera_intrinsics (np.ndarray): A 3x3 camera intrinsics matrix (K).
        mesh_transform_lhs (np.ndarray): A 4x4 transformation matrix defining the mesh's pose
                                         in a LEFT-HANDED camera coordinate system.
        width (int): The width of the desired depth image.
        height (int): The height of the desired depth image.
        renderer (pyrender.OffscreenRenderer): An existing renderer instance to use.
    """
    # --- 1. Coordinate System Conversion ---
    LHS_to_RHS_matrix = np.array([
        [1,  0,  0,  0],
        [0,  1,  0,  0],
        [0,  0, -1,  0],
        [0,  0,  0,  1]
    ])
    mesh_transform_rhs = LHS_to_RHS_matrix @ mesh_transform_lhs

    # --- 2. Load the mesh ---
    if isinstance(mesh_path, str):
        mesh = trimesh.load(mesh_path, force='mesh')
    else:
        mesh = mesh_path

    # --- 3. Set up a NEW, CLEAN pyrender scene for this specific render ---
    # 场景(Scene)每次渲染都必须是新的，以防止物体累积
    pyrender_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    scene = pyrender.Scene(ambient_light=[0.1, 0.1, 0.3], bg_color=[0, 0, 0, 0])
    scene.add(pyrender_mesh, pose=mesh_transform_rhs)

    # --- 4. Define the camera from intrinsics ---
    fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
    cx, cy = camera_intrinsics[0, 2], camera_intrinsics[1, 2]
    camera = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=0.01, zfar=100.0)

    # --- 5. Add the camera and light to the scene ---
    scene.add(camera, pose=np.eye(4))
    scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0), pose=np.eye(4))

    # --- 6. Render the depth image using the PROVIDED renderer ---
    # 【【【主要修改点】】】
    # 下面两行被移除，因为渲染器是从外部传入的
    # renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    depth_map = renderer.render(scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
    # renderer.delete()

    return depth_map

# ===================================================================
#                   --- 示例用法部分（已更新） ---
# ===================================================================
if __name__ == '__main__':
    # --- Create a dummy mesh file for demonstration ---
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

    # --- Define the mesh's pose using YOUR INTUITIVE LEFT-HANDED SYSTEM (+Z is forward) ---
    mesh_pose_lhs = trimesh.transformations.translation_matrix([0.0, 0.0, 1.0])

    print("Camera Intrinsics (K):\n", K)
    print("\nUser-provided Mesh Pose (Left-Handed, +Z is forward):\n", mesh_pose_lhs)
    
    # 【【【示例用法更新】】】
    # 1. 在调用渲染函数前，先创建渲染器
    print("\nCreating a reusable renderer instance...")
    offscreen_renderer = pyrender.OffscreenRenderer(viewport_width=IMG_WIDTH, viewport_height=IMG_HEIGHT)

    # --- Call the rendering function ---
    # 2. 将创建好的渲染器实例传入函数
    print("Rendering the image...")
    depth_image = render_depth_image(
        mesh_path=mesh,
        camera_intrinsics=K,
        mesh_transform_lhs=mesh_pose_lhs,
        width=IMG_WIDTH,
        height=IMG_HEIGHT,
        renderer=offscreen_renderer # 传入渲染器实例
    )
    
    # 3. 在所有渲染任务完成后，手动销毁渲染器
    print("Deleting the renderer instance.")
    offscreen_renderer.delete()


    # --- Visualize the result ---
    print(f"\nRendered depth image with shape: {depth_image.shape}")

    if np.any(depth_image > 0):
        valid_depth = depth_image[depth_image > 0]
        print(f"Depth values range from {valid_depth.min():.4f} to {valid_depth.max():.4f} meters.")
        
        plt.figure(figsize=(10, 8))
        plt.imshow(depth_image, cmap='viridis')
        plt.title("Rendered Depth Image")
        plt.colorbar(label='Depth (meters)')
        plt.show()
    else:
        print("\nERROR: The mesh was not visible to the camera. The entire depth image is zero.")