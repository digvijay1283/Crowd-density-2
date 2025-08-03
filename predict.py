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

class CrowdPredictor:
    """Class for making predictions with trained MCNN model"""
    
    def __init__(self, model_path=None, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = MCNN(input_channels=3)
        self.model.to(self.device)
        
        # Load pretrained weights if available
        if model_path and os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded model from {model_path}")
            except:
                print("Could not load model weights, using random initialization")
        else:
            print("Using randomly initialized model (for testing purposes)")
        
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        # Convert to numpy for visualization
        img_np = np.array(image)
        
        # Convert to tensor
        img_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        
        return img_tensor, img_np, original_size
    
    def predict(self, image_path):
        """Make prediction on a single image"""
        print(f"Predicting on: {image_path}")
        
        # Preprocess image
        img_tensor, img_np, original_size = self.preprocess_image(image_path)
        img_tensor = img_tensor.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            density_map = self.model(img_tensor)
            density_map = density_map.squeeze().cpu().numpy()
        
        # Calculate total count
        predicted_count = np.sum(density_map)
        
        return {
            'image': img_np,
            'density_map': density_map,
            'predicted_count': predicted_count,
            'original_size': original_size
        }
    
    def visualize_prediction(self, result, save_path=None):
        """Visualize prediction results"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(result['image'])
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Density map
        im = axes[1].imshow(result['density_map'], cmap='jet', interpolation='bilinear')
        axes[1].set_title(f'Predicted Density Map')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])
        
        # Overlaid visualization
        axes[2].imshow(result['image'])
        overlay = axes[2].imshow(result['density_map'], cmap='jet', alpha=0.6, interpolation='bilinear')
        axes[2].set_title(f'Overlay (Count: {result["predicted_count"]:.0f})')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        # Close the plot instead of showing to avoid blocking
        plt.close()
        print("Visualization saved (plot closed to avoid blocking)")
        
        return fig

def predict_random_frame():
    """Predict on a random frame from the frames directory"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frame
    random_frame = random.choice(frame_files)
    image_path = os.path.join(frames_dir, random_frame)
    
    print(f"Selected random frame: {random_frame}")
    
    # Initialize predictor
    predictor = CrowdPredictor()
    
    # Make prediction
    result = predictor.predict(image_path)
    
    # Print results
    print(f"\nPrediction Results:")
    print(f"Image: {random_frame}")
    print(f"Original size: {result['original_size']}")
    print(f"Density map shape: {result['density_map'].shape}")
    print(f"Predicted count: {result['predicted_count']:.2f}")
    print(f"Max density value: {np.max(result['density_map']):.6f}")
    print(f"Min density value: {np.min(result['density_map']):.6f}")
    
    # Visualize
    predictor.visualize_prediction(result, save_path=f"prediction_{random_frame}")
    
    return result

def predict_specific_frame(frame_name):
    """Predict on a specific frame"""
    frames_dir = "frames"
    image_path = os.path.join(frames_dir, frame_name)
    
    if not os.path.exists(image_path):
        print(f"Frame {frame_name} not found in frames directory!")
        return
    
    print(f"Predicting on frame: {frame_name}")
    
    # Initialize predictor
    predictor = CrowdPredictor()
    
    # Make prediction
    result = predictor.predict(image_path)
    
    # Print results
    print(f"\nPrediction Results:")
    print(f"Image: {frame_name}")
    print(f"Original size: {result['original_size']}")
    print(f"Density map shape: {result['density_map'].shape}")
    print(f"Predicted count: {result['predicted_count']:.2f}")
    
    # Visualize
    predictor.visualize_prediction(result, save_path=f"prediction_{frame_name}")
    
    return result

def batch_predict_frames(num_frames=5):
    """Predict on multiple random frames"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frames
    selected_frames = random.sample(frame_files, min(num_frames, len(frame_files)))
    
    # Initialize predictor
    predictor = CrowdPredictor()
    
    results = []
    
    print(f"Predicting on {len(selected_frames)} random frames...")
    
    for i, frame in enumerate(selected_frames):
        print(f"\n--- Frame {i+1}/{len(selected_frames)}: {frame} ---")
        image_path = os.path.join(frames_dir, frame)
        
        # Make prediction
        result = predictor.predict(image_path)
        result['frame_name'] = frame
        results.append(result)
        
        print(f"Predicted count: {result['predicted_count']:.2f}")
    
    # Summary
    print(f"\n--- SUMMARY ---")
    total_predicted = sum([r['predicted_count'] for r in results])
    avg_predicted = total_predicted / len(results)
    
    print(f"Total frames processed: {len(results)}")
    print(f"Average predicted count per frame: {avg_predicted:.2f}")
    print(f"Total predicted count across all frames: {total_predicted:.2f}")
    
    for i, result in enumerate(results):
        print(f"Frame {i+1} ({result['frame_name']}): {result['predicted_count']:.2f}")
    
    return results

def test_model_architecture():
    """Test the model architecture without making predictions"""
    print("Testing MCNN model architecture...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
    
    return model

if __name__ == "__main__":
    print("MCNN Crowd Counting Predictor")
    print("=" * 40)
    
    while True:
        print("\nOptions:")
        print("1. Predict on random frame")
        print("2. Predict on specific frame")
        print("3. Batch predict on multiple frames")
        print("4. Test model architecture")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            predict_random_frame()
        
        elif choice == '2':
            frame_name = input("Enter frame name (e.g., seq_000001.jpg): ").strip()
            predict_specific_frame(frame_name)
        
        elif choice == '3':
            try:
                num_frames = int(input("Enter number of frames to predict (default 5): ") or "5")
                batch_predict_frames(num_frames)
            except ValueError:
                print("Invalid number, using default 5")
                batch_predict_frames(5)
        
        elif choice == '4':
            test_model_architecture()
        
        elif choice == '5':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice, please try again.")
