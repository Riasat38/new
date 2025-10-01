# utils.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings("ignore")

def get_device():
    if torch.cuda.is_available():
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    else:
        print("⚠️ Using CPU")
        return torch.device("cpu")

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(7*7*64, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

def load_data(client_id, num_clients=10):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_data = datasets.MNIST('./data', train=False, transform=transform)
    
    total_size = len(train_data)
    partition_size = total_size // num_clients
    start_idx = client_id * partition_size
    end_idx = start_idx + partition_size if client_id < num_clients - 1 else total_size
    
    train_subset = torch.utils.data.Subset(train_data, range(start_idx, end_idx))
    
    # Ensure we have at least some samples for this client
    if len(train_subset) == 0:
        print(f"⚠️ Warning: Client {client_id} has no training data. Using test data as fallback.")
        # Use test data as fallback for clients with no training data
        test_size = len(test_data)
        test_partition_size = test_size // num_clients
        test_start_idx = client_id * test_partition_size
        test_end_idx = test_start_idx + test_partition_size if client_id < num_clients - 1 else test_size
        train_subset = torch.utils.data.Subset(test_data, range(test_start_idx, test_end_idx))
    
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    
    return train_loader, test_loader

def train(model, train_loader, device, epochs=1):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
    return len(train_loader.dataset)

def test(model, test_loader, device):
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    
    test_loss /= len(test_loader)
    accuracy = correct / len(test_loader.dataset)
    
    return test_loss, accuracy


import logging

def setup_logger(name, log_file, level=logging.INFO):
    handler = logging.FileHandler(log_file)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    handler.setFormatter(formatter)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)
    return logger


## 5. **evaluation_utils.py** (Server-side)

# evaluation_utils.py
import numpy as np

def compute_metrics(results):
    accuracies = [r['accuracy'] for r in results]
    losses = [r['loss'] for r in results]
    return {
        'mean_accuracy': float(np.mean(accuracies)),
        'mean_loss': float(np.mean(losses)),
        'max_accuracy': float(np.max(accuracies)),
        'min_accuracy': float(np.min(accuracies)),
    }