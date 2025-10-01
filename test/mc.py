import flwr as fl
import numpy as np

print("🎯 Starting Minimal FL Client")

class SimpleClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        # Simple linear model parameters (for MNIST: 784 inputs -> 10 outputs)
        self.weights = [np.random.randn(784, 10).astype(np.float32)]
        self.bias = [np.random.randn(10).astype(np.float32)]
        print(f"✅ Client {client_id} initialized")
    
    def get_parameters(self, config):
        return self.weights + self.bias
    
    def set_parameters(self, parameters):
        self.weights = [parameters[0]]
        self.bias = [parameters[1]]
    
    def fit(self, parameters, config):
        print(f"🔧 Client {self.client_id} training...")
        self.set_parameters(parameters)
        
        # Simulate training (in real scenario, this would train on actual data)
        # For testing, we'll just add some noise to simulate learning
        new_weights = [w + np.random.normal(0, 0.1, w.shape) for w in self.weights]
        new_bias = [b + np.random.normal(0, 0.1, b.shape) for b in self.bias]
        
        self.weights = new_weights
        self.bias = new_bias
        
        # Simulate having 1000 training samples
        num_samples = 1000
        print(f"✅ Client {self.client_id} trained on {num_samples} samples")
        
        return self.get_parameters(config={}), num_samples, {}
    
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        
        # Simulate evaluation metrics
        accuracy = 0.1 + (self.client_id * 0.1)  # Just for demo
        loss = 2.0 - (self.client_id * 0.2)      # Just for demo
        
        print(f"📊 Client {self.client_id} - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return float(loss), 1000, {"accuracy": float(accuracy)}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, required=True)
    args = parser.parse_args()
    
    print(f"🎯 Starting Client {args.client_id}...")
    client = SimpleClient(args.client_id)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)