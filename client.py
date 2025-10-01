import warnings
warnings.filterwarnings("ignore")

import flwr as fl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from digital_twin import DigitalTwin
 

print("🎯 Starting Working FL Client")

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(7*7*64, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.01)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)  
        x = x.view(-1, 7*7*64)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")  # ✅ Use torch.device()
    return torch.device("cpu")       # ✅ Use torch.device()
    
class WorkingClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.device = get_device()
        self.model = CNN().to(self.device)
        
        # Load data
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
        test_data = datasets.MNIST('./data', train=False, transform=transform)
        
        # Split data for multiple clients
        total_size = len(train_data)
        partition_size = total_size // 20  # Assuming 20 clients
        start_idx = client_id * partition_size
        end_idx = start_idx + partition_size if client_id < 19 else total_size
        
        train_subset = torch.utils.data.Subset(train_data, range(start_idx, end_idx))
        
        # Ensure we have at least some samples for this client
        if len(train_subset) == 0:
            print(f"⚠️ Warning: Client {client_id} has no training data. Using test data as fallback.")
            # Use test data as fallback for clients with no training data
            test_size = len(test_data)
            test_partition_size = test_size // 20
            test_start_idx = client_id * test_partition_size
            test_end_idx = test_start_idx + test_partition_size if client_id < 19 else test_size
            train_subset = torch.utils.data.Subset(test_data, range(test_start_idx, test_end_idx))
        self.train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
        self.test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
        
        print(f"Digital Twin Process of client {client_id} started")
        self.dataset_size = len(train_subset)
        self.location = (np.random.uniform(0, 10), np.random.uniform(0, 10))  # Simulated location
        self.computational_capability = np.random.uniform(0.5, 1.0)  # Simulated capability
        
        print(f"✅ Client {client_id} ready with {len(train_subset)} samples on {self.device}")


    def create_digital_twin_update(self, accuracy, loss):
        """Create Digital Twin update after training"""
        digital_twin = DigitalTwin(
            client_id=self.client_id,
            dataset_size=self.dataset_size,
            location=self.location,
            computational_capability=self.computational_capability
        )
        
        # Update training status with current accuracy
        digital_twin.training_status = accuracy
        
        # Convert to vector for transmission
        twin_vector = digital_twin.to_vector()
        
        print(f"🔄 Client {self.client_id} Digital Twin Update:")
        print(f"   - Training Status (Accuracy): {accuracy:.4f}")
        print(f"   - Dataset Size: {self.dataset_size}")

        print(f"   - Computational Capability: {self.computational_capability:.2f}")
        print(f"   - Digital Twin Vector: {twin_vector}")
        
        return twin_vector

    def get_parameters(self):
        #params_dict = zip(self.model.state_dict().keys(), parameters)
        #state_dict = {k: torch.tensor(v) for k, v in params_dict}
       # self.model.load_state_dict(state_dict, strict=True)
       return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v).to(self.device) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
        
    def fit(self, parameters, config):
        print(f"🔧 Client {self.client_id} training...")
        self.set_parameters(parameters)
        
        # Simple training
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        
        total_loss = 0
        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            optimizer.zero_grad()
            output = self.model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.train_loader)
        num_samples = len(self.train_loader.dataset)
        print(f"✅ Client {self.client_id} trained on {num_samples} samples")
        
        updated_parameters = self.get_parameters()
        
        # Evaluate locally to get accuracy for Digital Twin
        self.model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in self.train_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        local_accuracy = correct / len(self.train_loader.dataset)
        
        # Create Digital Twin update
        digital_twin_update = self.create_digital_twin_update(local_accuracy, avg_loss)
        
        # Return both model parameters and digital twin data
        results_dict = {
            "digital_twin": str(digital_twin_update.tolist()),  # Convert numpy array to list for transmission
            "local_accuracy": local_accuracy,
            "local_loss": avg_loss
        }
        
        return updated_parameters, num_samples, results_dict
    
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        
        self.model.eval()
        test_loss = 0
        correct = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        test_loss /= len(self.test_loader.dataset)
        accuracy = correct / len(self.test_loader.dataset)
        
        print(f"📊 Client {self.client_id} - Loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return float(test_loss), len(self.test_loader.dataset), {"accuracy": float(accuracy)}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, required=True)
    args = parser.parse_args()
    
    print(f"🎯 Starting Client {args.client_id}...")
    client = WorkingClient(args.client_id)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)