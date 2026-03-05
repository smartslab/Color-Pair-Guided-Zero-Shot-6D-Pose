import numpy as np
import trimesh
from scipy.spatial import Delaunay

# ===================================================================
# SHAPE PRIMITIVE GENERATORS
# ===================================================================

def generate_ellipsoid(a=None, b=None, c=None, u_res=80, v_res=80):
    """Generates an ellipsoid mesh."""
    if a is None or b is None or c is None:
        a, b, c = np.random.uniform(1.0, 2.0, size=3)
    u = np.linspace(0, np.pi, u_res)
    v = np.linspace(0, 2 * np.pi, v_res)
    uu, vv = np.meshgrid(u, v, indexing='ij')
    x = a * np.sin(uu) * np.cos(vv)
    y = b * np.sin(uu) * np.sin(vv)
    z = c * np.cos(uu)
    vertices = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T
    faces = []
    for i in range(u_res - 1):
        for j in range(v_res):
            i0, i1 = i * v_res + j, i * v_res + (j + 1) % v_res
            i2, i3 = (i + 1) * v_res + j, (i + 1) * v_res + (j + 1) % v_res
            faces.extend([[i0, i1, i2], [i1, i3, i2]])
    return trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=True)

def generate_cuboid(extents=None):
    """Generates a cuboid (box) mesh."""
    if extents is None:
        extents = np.random.uniform(1.0, 2.0, size=3)
    return trimesh.creation.box(extents=extents)

def generate_cube(edge=None):
    """Generates a cube mesh."""
    if edge is None:
        edge = np.random.uniform(1.0, 2.0)
    return trimesh.creation.box(extents=(edge, edge, edge))

def generate_tetrahedron(edge=None):
    """Generates a tetrahedron mesh."""
    if edge is None:
        edge = np.random.uniform(1.0, 2.0)
    points = np.array([
        [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
    ]) * (edge / np.sqrt(3))
    return trimesh.convex.convex_hull(points)

def generate_cylinder(radius=None, height=None, sections=32):
    """Generates a cylinder mesh."""
    if radius is None:
        radius = np.random.uniform(1.0, 2.0)
    if height is None:
        height = np.random.uniform(1.0, 2.0)
    return trimesh.creation.cylinder(radius=radius, height=height, sections=sections)

def generate_cone(radius=None, height=None, sections=32):
    """Generates a cone mesh."""
    if radius is None:
        radius = np.random.uniform(1.0, 2.0)
    if height is None:
        height = np.random.uniform(1.0, 2.0)
    return trimesh.creation.cone(radius=radius, height=height, sections=sections)

def generate_icosphere(subdivisions=2, radius=None):
    """Generates an icosphere mesh."""
    if radius is None:
        radius = np.random.uniform(1.0, 2.0)
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)

def generate_torus(radius=None, tube_radius=None, sections=32, tube_sections=16):
    """Generates a torus mesh."""
    if radius is None:
        radius = np.random.uniform(1.0, 2.0)
    if tube_radius is None:
        tube_radius = np.random.uniform(0.2, 0.8)
    return trimesh.creation.torus(major_radius=radius, minor_radius=tube_radius,
                                  major_sections=sections, minor_sections=tube_sections)

def generate_random_base_shape(print_flag=False):
    """Selects and runs a random shape generator."""
    generators = [generate_ellipsoid, generate_cuboid, generate_cube, generate_tetrahedron,
                  generate_cylinder, generate_cone, generate_icosphere, generate_torus]
    mode = np.random.choice(generators)
    if print_flag:
        print(f"Base shape generator: {mode.__name__}")
    return mode()

def generate_random_base_plane(print_flag=False):
    """
    Create a thin planar mesh aligned with the XY plane (z ~ 0) whose normal is +Z.
    Shape types: rectangle, square, circle, ellipse, triangle.
    Returned mesh is centered at the origin.
    """
    shape_type = np.random.choice(['rectangle', 'square', 'circle', 'ellipse', 'triangle'])
    # Canonical in-plane size; true scale will be set later by final_scale
    if shape_type in ['rectangle', 'square']:
        if shape_type == 'square':
            w = h = np.random.uniform(1.0, 2.0)
        else:
            w = np.random.uniform(1.0, 2.0)
            h = np.random.uniform(1.0, 2.0)
        t = max(w, h) * 1e-3  # very thin slab
        mesh = trimesh.creation.box(extents=[w, h, t])

    elif shape_type in ['circle', 'ellipse']:
        # Thin cylinder as disk; ellipse by non-uniform XY scale
        r = np.random.uniform(0.6, 1.2)
        t = r * 1e-3
        mesh = trimesh.creation.cylinder(radius=r, height=t, sections=64)
        if shape_type == 'ellipse':
            sx = np.random.uniform(0.6, 1.6)
            sy = np.random.uniform(0.6, 1.6)
            s_mean = 0.5 * (sx + sy)  # keep area scale ~1
            mesh.apply_scale([sx / s_mean, sy / s_mean, 1.0])

    else:
        # Triangle: thin triangular prism (no shapely dependency)
        a = np.random.uniform(0.8, 1.6)
        b = np.random.uniform(0.8, 1.6)
        theta = np.random.uniform(np.deg2rad(30), np.deg2rad(120))
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([a, 0.0, 0.0])
        v2 = np.array([b*np.cos(theta), b*np.sin(theta), 0.0])
        verts2d = np.stack([v0, v1, v2], axis=0)
        verts2d -= verts2d.mean(axis=0, keepdims=True)  # center
        t = max(a, b) * 1e-3
        z0, z1 = -t * 0.5, t * 0.5
        V_top = np.hstack([verts2d[:, :2], np.full((3, 1), z1)])
        V_bot = np.hstack([verts2d[:, :2], np.full((3, 1), z0)])
        V = np.vstack([V_top, V_bot])
        F = np.array([
            [0, 1, 2],      # top
            [5, 4, 3],      # bottom (reverse winding)
            [0, 1, 4], [0, 4, 3],  # side 1
            [1, 2, 5], [1, 5, 4],  # side 2
            [2, 0, 3], [2, 3, 5],  # side 3
        ], dtype=np.int32)
        mesh = trimesh.Trimesh(vertices=V, faces=F, process=True)

    # Center and report
    mesh.vertices -= mesh.center_mass
    if print_flag:
        print(f"[base] shape={shape_type}, extents={mesh.extents}")
    return mesh

# ===================================================================
# MESH DEFORMATION AND PERTURBATION FUNCTIONS
# ===================================================================

def apply_vector_field_deformation(mesh, print_flag=False):
    """
    Applies macro-scale deformation using a 3D vector noise field.
    This method generates a continuous 3D displacement vector for each vertex,
    preventing tears at sharp edges.
    """
    amplitude = np.random.uniform(0.0, 0.15) * mesh.scale
    if amplitude < 1e-6:
        return mesh

    num_layers = np.random.randint(3, 7)

    # Create a separate set of noise parameters for each axis (X, Y, Z)
    params = []
    for _ in range(3):
        frequencies = [np.random.uniform(0.5, 3.0) for _ in range(num_layers)]
        directions = [np.random.rand(3) * 2 - 1 for _ in range(num_layers)]
        directions = [d / np.linalg.norm(d) for d in directions if np.linalg.norm(d) > 1e-6]
        params.append({'freqs': frequencies, 'dirs': directions})

    if print_flag:
        print(f"Applying vector field deformation: amplitude_factor={amplitude / mesh.scale:.2f}, layers={num_layers}")

    # Normalize vertex coordinates for a stable noise effect
    verts_normalized = (mesh.vertices - mesh.bounds[0]) / (mesh.extents.max() + 1e-6)
    displacements = np.zeros_like(mesh.vertices)

    for i, v_norm in enumerate(verts_normalized):
        displacement_vector = np.zeros(3)
        # Calculate noise value separately for each of the X, Y, Z components
        for axis in range(3):
            if not params[axis]['dirs']:
                continue
            noise_val = 0.0
            current_amplitude = 1.0
            for freq, direction in zip(params[axis]['freqs'], params[axis]['dirs']):
                # Add a phase shift (axis * 10.0) to ensure different noise fields
                signal = np.dot(v_norm, direction) * freq + axis * 10.0
                noise_val += np.sin(signal) * current_amplitude
                current_amplitude *= 0.5
            displacement_vector[axis] = noise_val
        displacements[i] = displacement_vector

    # Normalize the total displacement and scale by the final amplitude
    norm_factor = np.max(np.linalg.norm(displacements, axis=1))
    if norm_factor > 1e-6:
        displacements = (displacements / norm_factor) * amplitude

    # Create the deformed mesh. process=True is safe as topology is not torn.
    return trimesh.Trimesh(vertices=mesh.vertices + displacements, faces=mesh.faces, process=True)

def add_large_gaussian_bumps(mesh, n_bumps=5, height_scale=(-0.05, 0.1), sigma_scale=(0.02, 0.15), print_flag=False):
    """
    Adds large-scale bumps/dents using a unified displacement field to prevent tearing.
    The direction (bump or dent) is controlled by the sign of the height_scale range.
    """
    verts = mesh.vertices.copy()
    mesh.fix_normals()
    normals = mesh.vertex_normals
    if len(verts) < 3 or n_bumps == 0:
        return mesh

    base_size = mesh.scale
    if base_size < 1e-6:
        return mesh

    center_indices = np.random.choice(len(verts), size=min(n_bumps, len(verts)), replace=False)
    total_displacement = np.zeros_like(verts)

    for i, center_idx in enumerate(center_indices):
        center_pos = verts[center_idx]
        center_normal = normals[center_idx]

        # A single signed height value is drawn from the range
        signed_h = base_size * np.random.uniform(*height_scale)
        master_displacement_vector = signed_h * center_normal

        sigma = base_size * np.random.uniform(*sigma_scale)
        dist2 = np.sum((verts - center_pos) ** 2, axis=1)
        gaussian_falloff = np.exp(-dist2 / (2 * sigma ** 2))
        displacement_for_this_bump = gaussian_falloff[:, np.newaxis] * master_displacement_vector
        total_displacement += displacement_for_this_bump

    new_verts = verts + total_displacement
    return trimesh.Trimesh(vertices=new_verts, faces=mesh.faces, process=True)

def fuse_with_random_addons(base_mesh, print_flag=False):
    """
    Generates several random shapes, deforms them, and fuses them to the base mesh.
    Uses absolute proportional scaling to ensure addon size is a precise ratio of the base mesh size.
    """
    num_addons = np.random.choice([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    if num_addons == 0:
        if print_flag:
            print("Fusing with 0 add-ons, returning original mesh.")
        return base_mesh

    if print_flag:
        print(f"Fusing base mesh with {num_addons} random add-on shapes...")
    base_mesh.fix_normals()
    meshes_to_fuse = [base_mesh]

    for i in range(num_addons):
        # 1. Generate a smooth base for the addon
        num_points = np.random.randint(8, 26)
        points = np.random.randn(num_points, 3)
        addon_mesh = trimesh.convex.convex_hull(points)
        try:
            addon_mesh = addon_mesh.subdivide()
            trimesh.smoothing.filter_laplacian(addon_mesh, iterations=np.random.randint(5, 15))
        except Exception as e:
            print(f"  - Could not smooth addon mesh: {e}")

        # 2. Scale the addon to an absolute proportion of the base mesh size
        addon_size_ratio = np.random.uniform(0.3, 1.5)
        target_addon_scale = addon_size_ratio * base_mesh.scale
        current_addon_scale = addon_mesh.scale
        if current_addon_scale < 1e-6:  # Avoid division by zero
            current_addon_scale = 1.0
        required_scale_factor = target_addon_scale / current_addon_scale
        addon_mesh.apply_scale(required_scale_factor)

        # 3. Independently apply bumps to the correctly-sized addon
        if print_flag:
            print(f"  - Applying bumps to add-on {i + 1}...")
        addon_mesh = add_large_gaussian_bumps(
            addon_mesh,
            n_bumps=np.random.randint(5, 20),
            height_scale=(-0.08, 0.12),
            sigma_scale=(0.15, 0.4)
        )

        # 4. Position and attach the addon to the main body's surface
        try:
            surface_points, face_indices = trimesh.sample.sample_surface(base_mesh, 1)
            if len(surface_points) == 0:
                continue
            target_point, target_normal = surface_points[0], base_mesh.face_normals[face_indices[0]]
        except Exception as e:
            print(f"  - Warning: Failed to sample surface point: {e}. Using centroid.")
            target_point, target_normal = base_mesh.centroid, np.array([1.0, 0, 0])

        addon_mesh.apply_translation(-addon_mesh.centroid)
        nudge_distance = addon_mesh.scale * 0.3
        addon_mesh.apply_translation(target_point - target_normal * nudge_distance)
        meshes_to_fuse.append(addon_mesh)
        if print_flag:
            print(f"  - Generated and deformed add-on {i + 1}/{num_addons}")

    # 5. Perform the boolean union
    if print_flag:
        print("Performing boolean union of all deformed shapes...")
    try:
        # The 'blender' engine is generally more robust if available
        combined_mesh = trimesh.boolean.union(meshes_to_fuse, engine='blender')
        if not combined_mesh or not combined_mesh.is_watertight:
            raise ValueError("Boolean union resulted in an invalid or non-watertight mesh.")
    except Exception as e:
        print(f"  - Boolean union failed: {e}. Falling back to concatenation.")
        combined_mesh = trimesh.util.concatenate(meshes_to_fuse)

    return combined_mesh.process()

def densify_plane_via_points(mesh, spacing=0.01, print_flag=False):
    """
    Resample mesh surface to dense points and rebuild a triangulated mesh.
    spacing: target sampling spacing ~ fraction of mesh.scale
    """
    # Estimate the number of points needed N ~ area / spacing^2
    N = int(mesh.area / (spacing**2))
    pts, _ = trimesh.sample.sample_surface(mesh, N)

    # --- Reconstruct using 2D Delaunay (projected to XY plane) ---
    pts_xy = pts[:, :2]
    delaunay = Delaunay(pts_xy)
    faces = delaunay.simplices

    dense_mesh = trimesh.Trimesh(vertices=pts, faces=faces, process=True)

    if print_flag:
        print(f"[densify_plane_via_points] sampled {N} points -> {len(dense_mesh.vertices)} verts, {len(dense_mesh.faces)} faces")

    return dense_mesh


# ===================================================================
# MESH REFINEMENT AND FINALIZATION
# ===================================================================

def refine_mesh_by_remeshing(mesh, density=1.0):
    """
    Remeshes the surface to create a more uniform triangular mesh.
    """
    if density <= 0.01:
        return mesh
    # Target edge length is a fraction of the mesh's overall scale
    target_edge_length = mesh.scale / (20 * (density * 4 + 1))

    new_vertices, new_faces = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=target_edge_length, max_iter=10
    )

    if len(new_faces) < 10:
        print("  - Remeshing resulted in too few faces. Returning original mesh.")
        return mesh

    return trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=True)

# ===================================================================
# MAIN EXECUTION PIPELINE
# ===================================================================

def generate_random_mesh(final_scale=1.0, print_flag=False):
    """
    Main pipeline to generate a complex procedural shape.

    Args:
        final_scale (float): The desired final 'scale' (approx. radius) of the mesh.
    """
    # STAGE 1: Generate a simple base shape
    if print_flag:
        print("--- 1. Generating Base Shape ---")
    mesh = generate_random_base_shape()

    # STAGE 2: Apply smooth, large-scale deformation
    if print_flag:
        print("\n--- 2. Applying Vector Field Deformation ---")
    mesh = apply_vector_field_deformation(mesh)

    # STAGE 3: Refine the mesh to create a uniform canvas for details
    # This provides a stable base for the high-frequency bumps.
    if print_flag:
        print("\n--- 3. Refining Mesh into a Uniform Canvas ---")   
    density = np.random.uniform(0.5, 1.0)
    mesh = refine_mesh_by_remeshing(mesh, density=density)

    # STAGE 4: Add large bumps and dents to the high-quality canvas
    # This deformation is now more stable due to the uniform input mesh.
    if print_flag:
        print("\n--- 4. Applying Large Bumps to the Refined Mesh ---")
    mesh = add_large_gaussian_bumps(mesh,
                                    n_bumps=np.random.randint(30, 80),
                                    height_scale=(-0.08, 0.1),
                                    sigma_scale=(0.1, 0.35))

    # # STAGE 5: Create and fuse similarly deformed addons
    # if print_flag:
    #     print("\n--- 5. Fusing with Deformed Add-ons ---")
    # mesh = fuse_with_random_addons(mesh)

    # STAGE 6 (Optional): Apply a final polish with a light smoothing filter
    if print_flag:
        print("\n--- 6. Applying Final Polish Smoothing ---")
    if not mesh.is_empty:
        # For a more uniform final look, another remesh could be done here
        # mesh = refine_mesh_by_remeshing(mesh, density=0.5)
        trimesh.smoothing.filter_laplacian(mesh, iterations=1)
    
    # STAGE 7: Scale the final mesh to the desired size
    if print_flag:
        print(f"\n--- 7. Scaling to Final Size ---")
        print(f"Current mesh scale: {mesh.scale:.4f}")
    scale_factor = final_scale / mesh.scale
    mesh.apply_scale(scale_factor)
    if print_flag:
        print(f"Final mesh scale: {mesh.scale:.4f}")

    # # Display the final result
    # if print_flag:
    #     print("\n--- Displaying Final Mesh ---")
    # mesh.show()

    return mesh

def generate_deformed_plane(final_scale, print_flag=False):
    """
    Generate a deformed planar mesh (XY-aligned) and scale to `final_scale`.

    Steps:
      1) generate_random_base_plane()
      2) subdivision (increase vertex density)
      3) large-scale bumps:   n∈[1,4],   sigma∈[0.5,1.0]*size, height∈[0.05,0.30]*size
      4) small-scale bumps:   n∈[10,30], sigma∈[0.01,0.10]*size, height∈[0.01,0.10]*size
      5) light smoothing (Laplacian, 1 iters)
      6) rescale to final_scale
    """
    if print_flag:
        print("[generate_deformed_plane] start")

    # 1) base planar mesh
    mesh_base = generate_random_base_plane(print_flag=print_flag)

    # Subdivide to target edge length to control granularity.
    mesh = densify_plane_via_points(mesh_base, spacing=0.01 * mesh_base.scale, print_flag=True)

    # 3) large-scale bumps (keep overall near-planar)
    n_large = int(np.random.randint(1, 5))
    mesh = add_large_gaussian_bumps(
        mesh,
        n_bumps=n_large,
        height_scale=(-0.30, 0.30),   # proportion of mesh size
        sigma_scale=(0.50, 1.50),    # wide influence radius
        print_flag=print_flag
    )

    # 4) small-scale bumps
    n_small = int(np.random.randint(10, 30))
    mesh = add_large_gaussian_bumps(
        mesh,
        n_bumps=n_small,
        height_scale=(-0.03, 0.03),
        sigma_scale=(0.01, 0.10),
        print_flag=print_flag
    )

    # 5) light smoothing
    try:
        trimesh.smoothing.filter_laplacian(mesh, iterations=1)
    except Exception as e:
        if print_flag:
            print(f"[smoothing] warning: {e}")

    # 6) scale to final_scale
    if mesh.scale <= 1e-12:
        raise ValueError("Degenerate mesh scale encountered in generate_deformed_plane.")
    mesh.apply_scale(final_scale / mesh.scale)

    if print_flag:
        print(f"[generate_deformed_plane] done. final mesh scale={mesh.scale:.4f}")
    return mesh

