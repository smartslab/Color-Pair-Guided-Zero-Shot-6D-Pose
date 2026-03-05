# -*- coding: utf-8 -*-
"""
infer_rot_estimate.py

This script loads a pre-trained DGCNN-based rotation estimation model and
performs inference on newly generated data samples. It mirrors the data
generation and feature engineering pipeline from the training script to ensure
consistency.

It can run inference on multiple samples in a loop, reporting the loss,
angular error, and axis-angle representation for each.
"""

# --- Imports ---
import os
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as ScipyRotation
from pyvirtualdisplay import Display


# --- Import reusable components from the training script ---
# This assumes 'train_rot_estimate.py' is in the same directory.
try:
    from train_rot_estimate import (
        AttentionDGCNNRotationEstimator,
        RotationFlowDatasetFromRenderFinal  # We use the dataset class to generate test samples
    )
    from util import quaternion_to_axis_angle, quaternion_angular_error
except ImportError as e:
    print("Error: Could not import from 'train_rot_estimate.py'.")
    print("Please ensure 'infer_rot_estimate.py' and 'train_rot_estimate.py' are in the same directory.")
    raise e

# --- Virtual Display Setup ---
# A virtual display is required for offscreen rendering with pyrender.
try:
    display = Display(visible=0, size=(1280, 720))
    display.start()
    print("Virtual display started successfully.")
except Exception as e:
    print(f"Warning: Could not start virtual display. This may cause issues with rendering. Error: {e}")



def run_batch_inference(model, device, config, num_tests=5):
    """
    Generates a batch of data samples, processes them in a loop, and runs inference.

    Args:
        model (torch.nn.Module): The loaded PyTorch model.
        device (str): The device to run inference on ('cuda' or 'cpu').
        config (dict): A dictionary containing camera and generation parameters.
        num_tests (int): The number of inference samples to generate and test.
    """
    print(f"\n--- Starting Batch Inference for {num_tests} Samples ---")
    model.eval() # Set the model to evaluation mode

    # 1. Generate all test samples at once using the Dataset class
    print("Generating test samples with the same pipeline as training...")
    try:
        dataset = RotationFlowDatasetFromRenderFinal(
            num_samples=num_tests,
            num_points=config['num_points'],
            camera_intrinsics=config['camera_intrinsics'],
            center_z_range=config['center_z_range'],
            mesh_scale=config['mesh_scale'],
            max_trans_rel=config['max_trans_rel'],
            max_angle_deg=config['max_angle_deg'],
            centering_strategy=config['centering_strategy'],
            depth_noise_max_ratio=config['depth_noise_max_ratio'],
            depth_noise_control_points=config['depth_noise_control_points'],
            xy_noise_max_ratio=config['xy_noise_max_ratio'],
            xy_noise_control_points=config['xy_noise_control_points']
        )
    except Exception as e:
        print(f"Error: Failed to generate data using the dataset class. Error: {e}")
        if 'dataset' in locals() and hasattr(dataset, 'reusable_renderer'):
            dataset.reusable_renderer.delete()
        return

    if not dataset or len(dataset) < num_tests:
        print("Error: Data generation failed or produced fewer samples than requested. Aborting.")
        return

    all_losses = []
    all_errors = []

    # 2. Loop through each generated sample
    for i in range(num_tests):
        print(f"\n--- Sample {i+1}/{num_tests} ---")
        features, q_target_gt = dataset[i]
        q_target_gt_np = q_target_gt.numpy()

        # Get and print the ground truth axis-angle representation
        gt_axis, gt_angle_deg = quaternion_to_axis_angle(q_target_gt_np)
        print(f"Ground Truth Rotation: Angle = {gt_angle_deg:.4f}°, Axis = [{gt_axis[0]:.4f}, {gt_axis[1]:.4f}, {gt_axis[2]:.4f}]")

        # 3. Prepare tensors for the model
        features_tensor = features.unsqueeze(0).to(device)
        q_target_tensor = q_target_gt.unsqueeze(0).to(device)

        # 4. Perform Inference
        with torch.no_grad():
            q_pred_tensor = model(features_tensor)

            # 5. Calculate loss using the same method as in the training script
            eps = 1e-7
            dot_abs = torch.clamp(torch.sum(q_pred_tensor * q_target_tensor, -1).abs(), -1 + eps, 1 - eps)
            angle = torch.acos(dot_abs)  # This is θ/2 in radians
            loss = angle.mean()
            loss_value = loss.item()
            all_losses.append(loss_value)

        # 6. Process and Display Results
        q_pred_np = q_pred_tensor.squeeze(0).cpu().numpy()
        error_deg = quaternion_angular_error(q_pred_np, q_target_gt_np)
        all_errors.append(error_deg)

        print(f"Predicted Quaternion (x,y,z,w): {q_pred_np}")
        print(f"Loss (from training formula): {loss_value:.6f}")
        print(f"Angular Error: {error_deg:.4f} degrees")

    # 7. Print Final Summary
    print("\n--- Batch Inference Complete ---")
    if all_errors and all_losses:
        avg_error = np.mean(all_errors)
        avg_loss = np.mean(all_losses)
        print(f"Average Angular Error over {num_tests} samples: {avg_error:.4f} degrees")
        print(f"Average Loss over {num_tests} samples:          {avg_loss:.6f}")
    print("--------------------------------")

    # Clean up the renderer resources held by the dataset object
    dataset.reusable_renderer.delete()


if __name__ == "__main__":
    # --- Configuration ---
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")

    MODEL_PATH = os.path.join("saved_models", "deg30_best.pth")
    NUM_INFERENCE_SAMPLES = 1000 # Number of times to run the inference loop

    INFERENCE_CONFIG = {
        "num_points": 128,
        "camera_intrinsics": {
            "name": "Camera (1280x720)", "width": 1280, "height": 720,
            "fx": "1229.4285612615463", "fy": "1229.4285612615463",
            "cx": "640", "cy": "360"
        },
        "center_z_range": (0.6, 1.5),
        "mesh_scale": 0.2,
        "max_trans_rel": 0.2,
        "max_angle_deg": 30.0,
        "centering_strategy": 'mean',
        "depth_noise_max_ratio": 0.05,
        "depth_noise_control_points": 15,
        "xy_noise_max_ratio": 0.03,
        "xy_noise_control_points": 15
    }

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at '{MODEL_PATH}'")
        print("Please ensure you have trained the model using 'train_rot_estimate.py' first.")
    else:
        # --- Load Model ---
        print(f"Loading model from '{MODEL_PATH}'...")
        model = AttentionDGCNNRotationEstimator(input_dim=15).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("Model loaded successfully.")

        # --- Run Batch Inference ---
        run_batch_inference(model, DEVICE, INFERENCE_CONFIG, num_tests=NUM_INFERENCE_SAMPLES)

    # --- Cleanup ---
    try:
        display.stop()
        print("\nVirtual display stopped.")
    except Exception as e:
        print(f"Warning: Could not stop virtual display. Error: {e}")