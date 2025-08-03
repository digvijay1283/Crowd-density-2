import torch
import numpy as np
import os
from index import MCNN, CrowdDataset
import matplotlib.pyplot as plt

def test_model_architecture():
    """Test if the MCNN model can be created and forward pass works"""
    print("Testing MCNN Architecture...")
    
    # Create model
    model = MCNN(input_channels=3)
    
    # Test forward pass
    dummy_input = torch.randn(1, 3, 224, 224)  # Batch size 1, 3 channels, 224x224
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Check if output shape is reasonable (should be downsampled by factor of 4)
    expected_h, expected_w = 224//4, 224//4
    assert output.shape == (1, 1, expected_h, expected_w), f"Expected output shape (1, 1, {expected_h}, {expected_w}), got {output.shape}"
    
    print("✅ Model architecture test passed!")
    return True

def test_data_loading():
    """Test if data loading works"""
    print("\\nTesting Data Loading...")
    
    # Check if data directory exists
    data_dir = './data'
    if not os.path.exists(data_dir):
        print("❌ Data directory not found. Run prepare_data.py first!")
        return False
    
    # Check for train list
    train_list = os.path.join(data_dir, 'train_list.txt')
    if not os.path.exists(train_list):
        print("❌ train_list.txt not found. Run prepare_data.py first!")
        return False
    
    try:
        # Create dataset
        dataset = CrowdDataset(
            data_root=data_dir,
            data_list=train_list,
            train=True
        )
        
        if len(dataset) == 0:
            print("❌ No data found in dataset!")
            return False
        
        # Test loading one sample
        img, density_map = dataset[0]
        
        print(f"Dataset size: {len(dataset)}")
        print(f"Image shape: {img.shape}")
        print(f"Density map shape: {density_map.shape}")
        print(f"Total count in density map: {density_map.sum():.1f}")
        
        print("✅ Data loading test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

def test_training_step():
    """Test if one training step works"""
    print("\\nTesting Training Step...")
    
    try:
        # Create model
        model = MCNN(input_channels=3)
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        
        # Create dummy batch
        batch_size = 2
        images = torch.randn(batch_size, 3, 224, 224)
        density_maps = torch.randn(batch_size, 56, 56)  # 224/4 = 56
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs.squeeze(1), density_maps)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        print(f"Loss: {loss.item():.6f}")
        print("✅ Training step test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Training step failed: {e}")
        return False

def test_full_pipeline():
    """Test the complete pipeline with minimal epochs"""
    print("\\nTesting Full Pipeline (Mini Training)...")
    
    # Check if we have data
    if not os.path.exists('./data/train_list.txt'):
        print("❌ No training data. Run prepare_data.py first!")
        return False
    
    try:
        # Import required modules
        from torch.utils.data import DataLoader
        import torchvision.transforms as transforms
        from index import MCNNTrainer
        
        # Create dataset
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        dataset = CrowdDataset(
            data_root='./data',
            data_list='./data/train_list.txt',
            transform=transform,
            train=True
        )
        
        # Create data loader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        
        # Create model and trainer
        model = MCNN(input_channels=3)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        trainer = MCNNTrainer(model, device=device)
        
        print(f"Using device: {device}")
        
        # Mini pre-training (1 epoch)
        print("Mini pre-training...")
        trainer.pretrain_columns(dataloader, epochs=1, lr=1e-4)
        
        # Mini fine-tuning (1 epoch)
        print("Mini fine-tuning...")
        trainer.train(dataloader, epochs=1, lr=1e-5)
        
        print("✅ Full pipeline test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Full pipeline test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("MCNN Implementation Test Suite")
    print("=" * 40)
    
    tests = [
        test_model_architecture,
        test_data_loading,
        test_training_step,
        test_full_pipeline
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print("\\n" + "=" * 40)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your MCNN implementation is ready!")
        print("\\nNext steps:")
        print("1. Prepare real annotations for better results")
        print("2. Run full training: python index.py --data_root ./data")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        
        if not os.path.exists('./data'):
            print("\\n💡 Tip: Run 'python prepare_data.py' first to set up data structure")

if __name__ == "__main__":
    main()
