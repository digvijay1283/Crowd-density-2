import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import random
import os
from PIL import Image
import torchvision.transforms as transforms

# Import MCNN model from index.py
from index import MCNN

def quick_predict():
    """Quick prediction on a random frame without interactive display"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frame
    random_frame = random.choice(frame_files)
    image_path = os.path.join(frames_dir, random_frame)
    
    print(f"Testing on random frame: {random_frame}")
    
    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = MCNN(input_channels=3)
    model.to(device)
    model.eval()
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        density_map = model(img_tensor)
        density_map = density_map.squeeze().cpu().numpy()
    
    # Calculate results
    predicted_count = np.sum(density_map)
    
    # Print results
    print(f"\n--- PREDICTION RESULTS ---")
    print(f"Image: {random_frame}")
    print(f"Original size: {original_size}")
    print(f"Density map shape: {density_map.shape}")
    print(f"Predicted count: {predicted_count:.2f}")
    print(f"Max density value: {np.max(density_map):.6f}")
    print(f"Min density value: {np.min(density_map):.6f}")
    print(f"Mean density value: {np.mean(density_map):.6f}")
    
    # Save density map visualization (without showing)
    plt.figure(figsize=(12, 4))
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title('Original Image')
    plt.axis('off')
    
    # Density map
    plt.subplot(1, 3, 2)
    plt.imshow(density_map, cmap='jet')
    plt.title(f'Density Map')
    plt.colorbar()
    plt.axis('off')
    
    # Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(image)
    plt.imshow(density_map, cmap='jet', alpha=0.6)
    plt.title(f'Overlay (Count: {predicted_count:.0f})')
    plt.axis('off')
    
    plt.tight_layout()
    save_path = f"quick_prediction_{random_frame}"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()  # Close without showing
    
    print(f"Visualization saved to: {save_path}")
    
    return {
        'frame': random_frame,
        'count': predicted_count,
        'density_map': density_map,
        'original_size': original_size
    }

def batch_quick_predict(num_frames=5):
    """Quick batch prediction without interactive display"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frames
    selected_frames = random.sample(frame_files, min(num_frames, len(frame_files)))
    
    print(f"Testing on {len(selected_frames)} random frames...")
    
    # Initialize model once
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = MCNN(input_channels=3)
    model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    results = []
    
    for i, frame in enumerate(selected_frames):
        print(f"\n--- Frame {i+1}/{len(selected_frames)}: {frame} ---")
        image_path = os.path.join(frames_dir, frame)
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        img_tensor = transform(image).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            density_map = model(img_tensor)
            density_map = density_map.squeeze().cpu().numpy()
        
        predicted_count = np.sum(density_map)
        
        print(f"Predicted count: {predicted_count:.2f}")
        print(f"Density map shape: {density_map.shape}")
        print(f"Max density: {np.max(density_map):.6f}")
        print(f"Min density: {np.min(density_map):.6f}")
        
        results.append({
            'frame': frame,
            'count': predicted_count,
            'density_shape': density_map.shape
        })
    
    # Summary
    print(f"\n--- BATCH SUMMARY ---")
    total_predicted = sum([r['count'] for r in results])
    avg_predicted = total_predicted / len(results)
    
    print(f"Total frames processed: {len(results)}")
    print(f"Average predicted count per frame: {avg_predicted:.2f}")
    print(f"Total predicted count across all frames: {total_predicted:.2f}")
    
    print(f"\nDetailed Results:")
    for i, result in enumerate(results):
        print(f"{i+1}. {result['frame']}: {result['count']:.2f} people")
    
    return results

def test_model_only():
    """Test just the model architecture"""
    print("Testing MCNN model architecture...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = MCNN(input_channels=3).to(device)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    
    print(f"Input shape: {dummy_input.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    print(f"Output sum (predicted count): {torch.sum(output).item():.2f}")
    
    # Model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Summary:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nModel architecture test completed successfully!")
    return model

if __name__ == "__main__":
    print("Quick MCNN Crowd Counting Test")
    print("=" * 35)
    
    print("\n1. Testing model architecture...")
    test_model_only()
    
    print("\n2. Quick prediction on random frame...")
    quick_predict()
    
    print("\n3. Batch prediction on 3 frames...")
    batch_quick_predict(3)
    
    print("\nAll tests completed!")
