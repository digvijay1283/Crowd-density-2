import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
import cv2
import os
import json
import matplotlib.pyplot as plt
from PIL import Image
import scipy.ndimage as ndimage
from scipy.spatial.distance import pdist, squareform
import random
from tqdm import tqdm
import argparse

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class CrowdDataset(Dataset):
    """Dataset class for crowd counting"""
    
    def __init__(self, data_root, data_list, transform=None, train=True, patch_size=None):
        self.data_root = data_root
        self.transform = transform
        self.train = train
        self.patch_size = patch_size
        
        # Load image paths and annotations
        self.img_paths = []
        self.annotations = []
        
        with open(data_list, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    img_path, ann_path = line.split()
                    self.img_paths.append(os.path.join(data_root, img_path))
                    self.annotations.append(os.path.join(data_root, ann_path))
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        ann_path = self.annotations[idx]
        
        # Load image
        img = Image.open(img_path).convert('RGB')
        img = np.array(img)
        
        # Load annotations (head positions)
        if ann_path.endswith('.json'):
            with open(ann_path, 'r') as f:
                ann_data = json.load(f)
                points = np.array([[p['x'], p['y']] for p in ann_data['points']])
        else:
            # Assume .txt format with x,y coordinates
            points = np.loadtxt(ann_path, delimiter=',').reshape(-1, 2)
        
        # Generate density map
        density_map = self.generate_density_map(img, points)
        
        # Data augmentation for training
        if self.train:
            img, density_map = self.augment_data(img, density_map)
        
        # Convert to tensor
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        
        density_map = torch.from_numpy(density_map).float()
        
        return img, density_map
    
    def generate_density_map(self, img, points, beta=0.3, min_sigma=1.0):
        """Generate density map using geometry-adaptive kernels"""
        h, w = img.shape[:2]
        density_map = np.zeros((h//4, w//4), dtype=np.float32)  # Downsample by 4
        
        if len(points) == 0:
            return density_map
        
        # Scale points according to downsample factor
        points = points / 4.0
        
        # Calculate adaptive sigma for each point
        if len(points) > 1:
            # Calculate pairwise distances
            distances = squareform(pdist(points, metric='euclidean'))
            
            for i, point in enumerate(points):
                # Find k nearest neighbors (excluding self)
                distances_i = distances[i]
                distances_i = distances_i[distances_i > 0]  # Remove self-distance (0)
                
                if len(distances_i) >= 3:
                    k_nearest = np.partition(distances_i, 2)[:3]  # 3 nearest neighbors
                    avg_distance = np.mean(k_nearest)
                else:
                    avg_distance = np.mean(distances_i) if len(distances_i) > 0 else min_sigma
                
                sigma = max(beta * avg_distance, min_sigma)
                self.add_gaussian_to_density_map(density_map, point, sigma)
        else:
            # Single point case
            sigma = min_sigma
            self.add_gaussian_to_density_map(density_map, points[0], sigma)
        
        return density_map
    
    def add_gaussian_to_density_map(self, density_map, point, sigma):
        """Add Gaussian kernel at given point"""
        h, w = density_map.shape
        x, y = int(point[0]), int(point[1])
        
        # Check if point is within bounds
        if 0 <= x < w and 0 <= y < h:
            # Create Gaussian kernel
            kernel_size = int(6 * sigma)
            if kernel_size % 2 == 0:
                kernel_size += 1
            
            # Generate Gaussian kernel
            kernel = self.gaussian_kernel_2d(kernel_size, sigma)
            
            # Calculate boundaries
            half_kernel = kernel_size // 2
            x_start = max(0, x - half_kernel)
            x_end = min(w, x + half_kernel + 1)
            y_start = max(0, y - half_kernel)
            y_end = min(h, y + half_kernel + 1)
            
            # Calculate kernel boundaries
            kx_start = max(0, half_kernel - x)
            kx_end = kx_start + (x_end - x_start)
            ky_start = max(0, half_kernel - y)
            ky_end = ky_start + (y_end - y_start)
            
            # Add kernel to density map
            density_map[y_start:y_end, x_start:x_end] += kernel[ky_start:ky_end, kx_start:kx_end]
    
    def gaussian_kernel_2d(self, size, sigma):
        """Generate 2D Gaussian kernel"""
        kernel = np.zeros((size, size))
        center = size // 2
        
        for i in range(size):
            for j in range(size):
                x, y = i - center, j - center
                kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        return kernel / np.sum(kernel)
    
    def augment_data(self, img, density_map):
        """Data augmentation for training"""
        # Random horizontal flip
        if random.random() > 0.5:
            img = np.fliplr(img).copy()
            density_map = np.fliplr(density_map).copy()
        
        # Random crop (if patch_size is specified)
        if self.patch_size and self.train:
            h, w = img.shape[:2]
            if h > self.patch_size[0] and w > self.patch_size[1]:
                y = random.randint(0, h - self.patch_size[0])
                x = random.randint(0, w - self.patch_size[1])
                
                img = img[y:y+self.patch_size[0], x:x+self.patch_size[1]]
                density_map = density_map[y//4:(y+self.patch_size[0])//4, 
                                        x//4:(x+self.patch_size[1])//4]
        
        return img, density_map

class MCNNColumn(nn.Module):
    """Single column of MCNN"""
    
    def __init__(self, input_channels=3, filters=[16, 20, 24, 32], kernel_sizes=[7, 7, 5, 3]):
        super(MCNNColumn, self).__init__()
        
        layers = []
        in_channels = input_channels
        
        for i, (out_channels, kernel_size) in enumerate(zip(filters, kernel_sizes)):
            # Convolution layer
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2))
            layers.append(nn.ReLU(inplace=True))
            
            # Max pooling after first 3 conv layers
            if i < 3:
                layers.append(nn.MaxPool2d(2, stride=2))
            
            in_channels = out_channels
        
        self.column = nn.Sequential(*layers)
        self.output_channels = filters[-1]
    
    def forward(self, x):
        return self.column(x)

class MCNN(nn.Module):
    """Multi-Column Convolutional Neural Network for Crowd Counting"""
    
    def __init__(self, input_channels=3):
        super(MCNN, self).__init__()
        
        # Three columns with different kernel sizes
        # Column 1: Large receptive field
        self.column1 = MCNNColumn(input_channels, [16, 20, 24, 32], [7, 7, 5, 3])
        
        # Column 2: Medium receptive field  
        self.column2 = MCNNColumn(input_channels, [16, 20, 24, 32], [7, 5, 3, 3])
        
        # Column 3: Small receptive field
        self.column3 = MCNNColumn(input_channels, [8, 10, 12, 16], [7, 5, 3, 3])
        
        # Fusion layer: 1x1 convolution to combine features
        total_channels = self.column1.output_channels + self.column2.output_channels + self.column3.output_channels
        self.fusion = nn.Conv2d(total_channels, 1, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x):
        # Forward through each column
        out1 = self.column1(x)
        out2 = self.column2(x)
        out3 = self.column3(x)
        
        # Concatenate features from all columns
        features = torch.cat([out1, out2, out3], dim=1)
        
        # Fusion to density map
        density_map = self.fusion(features)
        
        return density_map
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class MCNNTrainer:
    """Trainer class for MCNN"""
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        
        # Separate optimizers for pre-training and fine-tuning
        self.optimizer = None
        self.scheduler = None
    
    def pretrain_columns(self, dataloader, epochs=50, lr=1e-4):
        """Pre-train each column separately"""
        print("Starting pre-training phase...")
        
        # Pre-train column 1
        print("Pre-training Column 1...")
        pretrain_model1 = nn.Sequential(
            self.model.column1,
            nn.Conv2d(self.model.column1.output_channels, 1, 1)
        ).to(self.device)
        self._pretrain_single_column(pretrain_model1, dataloader, epochs, lr)
        
        # Pre-train column 2
        print("Pre-training Column 2...")
        pretrain_model2 = nn.Sequential(
            self.model.column2,
            nn.Conv2d(self.model.column2.output_channels, 1, 1)
        ).to(self.device)
        self._pretrain_single_column(pretrain_model2, dataloader, epochs, lr)
        
        # Pre-train column 3
        print("Pre-training Column 3...")
        pretrain_model3 = nn.Sequential(
            self.model.column3,
            nn.Conv2d(self.model.column3.output_channels, 1, 1)
        ).to(self.device)
        self._pretrain_single_column(pretrain_model3, dataloader, epochs, lr)
        
        print("Pre-training completed!")
    
    def _pretrain_single_column(self, column_model, dataloader, epochs, lr):
        """Pre-train a single column"""
        optimizer = optim.Adam(column_model.parameters(), lr=lr)
        
        for epoch in range(epochs):
            column_model.train()
            total_loss = 0
            
            for batch_idx, (images, density_maps) in enumerate(dataloader):
                images = images.to(self.device)
                density_maps = density_maps.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                outputs = column_model(images)
                loss = self.criterion(outputs.squeeze(1), density_maps)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}')
    
    def train(self, train_dataloader, val_dataloader=None, epochs=100, lr=1e-5):
        """Fine-tune the entire network"""
        print("Starting fine-tuning phase...")
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        
        best_mae = float('inf')
        train_losses = []
        val_maes = []
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            total_loss = 0
            
            train_bar = tqdm(train_dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_idx, (images, density_maps) in enumerate(train_bar):
                images = images.to(self.device)
                density_maps = density_maps.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs.squeeze(1), density_maps)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                train_bar.set_postfix({'Loss': f'{loss.item():.6f}'})
            
            avg_loss = total_loss / len(train_dataloader)
            train_losses.append(avg_loss)
            
            # Validation
            if val_dataloader:
                val_mae = self.evaluate(val_dataloader)
                val_maes.append(val_mae)
                
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss:.6f}, Val MAE: {val_mae:.2f}')
                
                # Save best model
                if val_mae < best_mae:
                    best_mae = val_mae
                    torch.save(self.model.state_dict(), 'best_mcnn_model.pth')
                    print(f'New best model saved with MAE: {best_mae:.2f}')
            else:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss:.6f}')
            
            self.scheduler.step()
        
        return train_losses, val_maes
    
    def evaluate(self, dataloader):
        """Evaluate the model"""
        self.model.eval()
        total_mae = 0
        total_mse = 0
        
        with torch.no_grad():
            for images, density_maps in dataloader:
                images = images.to(self.device)
                density_maps = density_maps.to(self.device)
                
                outputs = self.model(images)
                
                # Calculate counts
                pred_counts = outputs.sum(dim=(1, 2, 3)).cpu().numpy()
                true_counts = density_maps.sum(dim=(1, 2)).cpu().numpy()
                
                # Calculate metrics
                mae = np.mean(np.abs(pred_counts - true_counts))
                mse = np.mean((pred_counts - true_counts) ** 2)
                
                total_mae += mae
                total_mse += mse
        
        avg_mae = total_mae / len(dataloader)
        avg_mse = total_mse / len(dataloader)
        
        return avg_mae

def create_data_lists(data_root, train_ratio=0.8):
    """Create train/test split files"""
    # This is a placeholder - you'll need to adapt this to your data structure
    # Expected structure:
    # data_root/
    #   images/
    #     img1.jpg
    #     img2.jpg
    #   annotations/
    #     img1.json (or .txt)
    #     img2.json (or .txt)
    
    images_dir = os.path.join(data_root, 'images')
    annotations_dir = os.path.join(data_root, 'annotations')
    
    # Get all image files
    image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    # Shuffle and split
    random.shuffle(image_files)
    split_idx = int(len(image_files) * train_ratio)
    
    train_files = image_files[:split_idx]
    test_files = image_files[split_idx:]
    
    # Create train list
    with open(os.path.join(data_root, 'train_list.txt'), 'w') as f:
        for img_file in train_files:
            img_name = os.path.splitext(img_file)[0]
            ann_file = img_name + '.json'  # or .txt
            f.write(f'images/{img_file} annotations/{ann_file}\n')
    
    # Create test list
    with open(os.path.join(data_root, 'test_list.txt'), 'w') as f:
        for img_file in test_files:
            img_name = os.path.splitext(img_file)[0]
            ann_file = img_name + '.json'  # or .txt
            f.write(f'images/{img_file} annotations/{ann_file}\n')
    
    print(f"Created train_list.txt with {len(train_files)} images")
    print(f"Created test_list.txt with {len(test_files)} images")

def visualize_results(model, dataset, device, num_samples=4):
    """Visualize model predictions"""
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    with torch.no_grad():
        for i in range(num_samples):
            img, true_density = dataset[i]
            
            # Get prediction
            img_batch = img.unsqueeze(0).to(device)
            pred_density = model(img_batch).squeeze().cpu().numpy()
            
            # Convert image for display
            img_display = img.permute(1, 2, 0).numpy()
            if img_display.max() <= 1:
                img_display = (img_display * 255).astype(np.uint8)
            
            # True count vs predicted count
            true_count = true_density.sum().item()
            pred_count = pred_density.sum()
            
            # Plot
            axes[i, 0].imshow(img_display)
            axes[i, 0].set_title(f'Original Image')
            axes[i, 0].axis('off')
            
            im1 = axes[i, 1].imshow(true_density.numpy(), cmap='jet')
            axes[i, 1].set_title(f'True Density (Count: {true_count:.1f})')
            axes[i, 1].axis('off')
            plt.colorbar(im1, ax=axes[i, 1])
            
            im2 = axes[i, 2].imshow(pred_density, cmap='jet')
            axes[i, 2].set_title(f'Predicted Density (Count: {pred_count:.1f})')
            axes[i, 2].axis('off')
            plt.colorbar(im2, ax=axes[i, 2])
    
    plt.tight_layout()
    plt.savefig('mcnn_results.png', dpi=150, bbox_inches='tight')
    plt.show()

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='MCNN Crowd Counting')
    parser.add_argument('--data_root', type=str, default='./data', help='Path to dataset')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--pretrain_epochs', type=int, default=50, help='Pre-training epochs')
    parser.add_argument('--pretrain_lr', type=float, default=1e-4, help='Pre-training learning rate')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Check device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data lists if they don't exist
    train_list_path = os.path.join(args.data_root, 'train_list.txt')
    test_list_path = os.path.join(args.data_root, 'test_list.txt')
    
    if not os.path.exists(train_list_path) or not os.path.exists(test_list_path):
        print("Creating data lists...")
        create_data_lists(args.data_root)
    
    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = CrowdDataset(
        data_root=args.data_root,
        data_list=train_list_path,
        transform=transform,
        train=True
    )
    
    test_dataset = CrowdDataset(
        data_root=args.data_root,
        data_list=test_list_path,
        transform=transform,
        train=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Create model
    model = MCNN(input_channels=3)
    trainer = MCNNTrainer(model, device=device)
    
    # Pre-training phase
    trainer.pretrain_columns(train_loader, epochs=args.pretrain_epochs, lr=args.pretrain_lr)
    
    # Fine-tuning phase
    train_losses, val_maes = trainer.train(train_loader, test_loader, epochs=args.epochs, lr=args.lr)
    
    # Final evaluation
    final_mae = trainer.evaluate(test_loader)
    print(f"Final Test MAE: {final_mae:.2f}")
    
    # Visualize results
    print("Generating visualization...")
    visualize_results(model, test_dataset, device)
    
    # Save final model
    torch.save(model.state_dict(), 'final_mcnn_model.pth')
    print("Model saved as 'final_mcnn_model.pth'")

if __name__ == "__main__":
    main()