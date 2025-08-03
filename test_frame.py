import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from index import MCNN

def test_single_frame(frame_name="seq_000001.jpg"):
    """Test prediction on a single specific frame"""
    
    print(f"Testing MCNN on frame: {frame_name}")
    print("=" * 50)
    
    # Check if frame exists
    frame_path = os.path.join("frames", frame_name)
    if not os.path.exists(frame_path):
        print(f"Error: Frame {frame_name} not found!")
        available_frames = [f for f in os.listdir("frames") if f.endswith('.jpg')][:10]
        print(f"Available frames (first 10): {available_frames}")
        return None
    
    # Setup device and model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Initialize model
    model = MCNN(input_channels=3)
    model.to(device)
    model.eval()
    
    print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Load and preprocess image
    image = Image.open(frame_path).convert('RGB')
    original_size = image.size
    
    print(f"Original image size: {original_size}")
    
    # Prepare image for model
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    print(f"Input tensor shape: {img_tensor.shape}")
    
    # Make prediction
    with torch.no_grad():
        density_map = model(img_tensor)
        density_map_np = density_map.squeeze().cpu().numpy()
    
    # Calculate statistics
    predicted_count = np.sum(density_map_np)
    max_density = np.max(density_map_np)
    min_density = np.min(density_map_np)
    mean_density = np.mean(density_map_np)
    
    print(f"\n--- PREDICTION RESULTS ---")
    print(f"Density map shape: {density_map_np.shape}")
    print(f"Predicted count: {predicted_count:.2f}")
    print(f"Max density: {max_density:.6f}")
    print(f"Min density: {min_density:.6f}")
    print(f"Mean density: {mean_density:.6f}")
    print(f"Standard deviation: {np.std(density_map_np):.6f}")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title(f'Original: {frame_name}')
    axes[0].axis('off')
    
    # Density map
    im = axes[1].imshow(density_map_np, cmap='jet')
    axes[1].set_title(f'Density Map (Count: {predicted_count:.0f})')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    
    # Save without showing (to avoid interactive issues)
    save_path = f"test_prediction_{frame_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to: {save_path}")
    
    # Note about the results
    print(f"\n--- NOTES ---")
    print("⚠️  The model is using random weights (not trained yet)")
    print("⚠️  Negative counts indicate the model needs training")
    print("⚠️  The density map shows the model's current random predictions")
    print("✅ The architecture is working correctly")
    print("✅ The preprocessing pipeline is functional")
    
    return {
        'frame': frame_name,
        'predicted_count': predicted_count,
        'density_map': density_map_np,
        'original_size': original_size,
        'stats': {
            'max': max_density,
            'min': min_density,
            'mean': mean_density,
            'std': np.std(density_map_np)
        }
    }

def compare_multiple_frames():
    """Compare predictions on multiple frames"""
    
    frames_to_test = ["seq_000001.jpg", "seq_000050.jpg", "seq_000100.jpg"]
    
    print("Comparing predictions on multiple frames...")
    print("=" * 50)
    
    results = []
    
    for frame in frames_to_test:
        print(f"\nTesting {frame}...")
        result = test_single_frame(frame)
        if result:
            results.append(result)
            print(f"Count: {result['predicted_count']:.2f}")
    
    if results:
        print(f"\n--- COMPARISON SUMMARY ---")
        for i, result in enumerate(results):
            print(f"{i+1}. {result['frame']}: {result['predicted_count']:.2f} people")
        
        avg_count = np.mean([r['predicted_count'] for r in results])
        print(f"\nAverage predicted count: {avg_count:.2f}")
    
    return results

if __name__ == "__main__":
    print("MCNN Single Frame Tester")
    print("=" * 30)
    
    # Test on first frame
    print("\n1. Testing on seq_000001.jpg...")
    result1 = test_single_frame("seq_000001.jpg")
    
    print("\n" + "="*50)
    
    # Test on sample image if it exists
    if os.path.exists("frames/sample-image.jpg"):
        print("\n2. Testing on sample-image.jpg...")
        result2 = test_single_frame("sample-image.jpg")
    
    print(f"\n{'='*50}")
    print("✅ Testing completed!")
    print("📁 Check the generated PNG files for visualizations")
    print("🚀 Next step: Train the model with real crowd data!")
