import flwr as fl
import numpy as np

print("🚀 Starting Minimal FL Server")

# Simple strategy without any complex dependencies
strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,      # Use all available clients for training
    fraction_evaluate=1.0,  # Use all available clients for evaluation
    min_fit_clients=2,     # Minimum 2 clients for training
    min_evaluate_clients=2, # Minimum 2 clients for evaluation
    min_available_clients=2, # Wait until 2 clients are available
)

if __name__ == "__main__":
    print("📡 Server listening on 0.0.0.0:8080")
    print("⏳ Waiting for 2 clients to connect...")
    
    try:
        fl.server.start_server(
            server_address="0.0.0.0:8080",
            config=fl.server.ServerConfig(num_rounds=5),
            strategy=strategy,
        )
    except Exception as e:
        print(f"❌ Server error: {e}")