import flwr as fl
import torch
import numpy as np
from digital_twin import DigitalTwin
from attack import apply_attack

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, trainloader, testloader, client_id, attack_level=0):
        self.model = model
        self.trainloader = trainloader
        self.testloader = testloader
        self.client_id = client_id
        self.attack_level = attack_level
        self.digital_twin = DigitalTwin(
            client_id=client_id,
            dataset_size=len(trainloader.dataset),
            dataset_quality=1.0,  # You can compute this if needed
            location=(0,0),
            computational_capability=1.0
        )

    def get_parameters(self, config):
        return [val.cpu().numpy() for val in self.model.parameters()]

    def set_parameters(self, parameters):
        for param, new_val in zip(self.model.parameters(), parameters):
            param.data = torch.tensor(new_val, dtype=param.data.dtype)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        # Training loop (simplified)
        for epoch in range(1):
            for data, target in self.trainloader:
                output = self.model(data)
                loss = torch.nn.functional.cross_entropy(output, target)
                loss.backward()
                for param in self.model.parameters():
                    param.data -= 0.01 * param.grad
                self.model.zero_grad()
        weights = self.get_parameters(config)
        if self.attack_level > 0:
            weights = apply_attack(weights, self.attack_level)
        # Update digital twin training status (e.g., accuracy)
        self.digital_twin.training_status = self.evaluate(parameters, config)["accuracy"]
        # Return weights and digital twin object\n        return weights, len(self.trainloader.dataset), self.digital_twin

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in self.testloader:
                output = self.model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        accuracy = correct / total
        return {"accuracy": accuracy, "loss": 0.0}

# To start a client:
# fl.client.start_numpy_client(server_address="localhost:8080", client=FlowerClient(...))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, required=True)
    parser.add_argument("--attack-level", type=int, default=0)
    args = parser.parse_args()
    
    # Load data and create client
    from utils import load_data, get_device, CNN
    device = get_device()
    trainloader, testloader = load_data(args.client_id, num_clients=20)
    model = CNN().to(device)
    
    print(f"🎯 Starting Sybil Client {args.client_id} with attack level {args.attack_level}...")
    client = FlowerClient(model, trainloader, testloader, args.client_id, args.attack_level)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)