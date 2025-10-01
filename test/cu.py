import torch
"""
def available():
    print("check if gpu available ?")
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"✅ CUDA is available! Found {gpu_count} GPU(s)")
        
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Use the first GPU
        device = torch.device("cuda:0")
        
        # Additional GPU optimizations
        torch.backends.cudnn.benchmark = True  # Optimize for fixed input sizes
        torch.cuda.set_device(device)
        
        # Test GPU with a simple operation
        test_tensor = torch.randn(3, 3).cuda()
        print(f"🧪 GPU test passed: Tensor on {test_tensor.device}")
        
        return device
    else:
        print("❌ CUDA is not available")
        return None
available()
"""
def get_device():
    """Force GPU usage with comprehensive checks"""
    print("🔍 Checking GPU availability...")
    
    if not torch.cuda.is_available():
        print("❌ CUDA is not available in PyTorch")
        print("💡 Try: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        return torch.device("cpu")
    
    # Get GPU details
    gpu_count = torch.cuda.device_count()
    print(f"✅ Found {gpu_count} GPU(s)")
    
    for i in range(gpu_count):
        gpu_name = torch.cuda.get_device_name(i)
        print(f"   GPU {i}: {gpu_name}")
    
    # Try to use GPU 0
    device = torch.device("cuda:0")
    
    # Test if GPU actually works
    try:
        print("🧪 Testing GPU operations...")
        test_tensor = torch.tensor([1.0, 2.0, 3.0]).to(device)
        result = test_tensor * 2
        print(f"✅ GPU test passed! Using: {device}")
        print(f"✅ Tensor is on: {result.device}")
        
        # Set CUDA optimizations
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_device(device)
        
        return device
        
    except Exception as e:
        print(f"❌ GPU test failed: {e}")
        print("🔄 Falling back to CPU")
        return torch.device("cpu")

get_device()