import warnings
warnings.filterwarnings("ignore")

import flwr as fl
from typing import List, Tuple, Dict
from models import CNN

print("🚀 Starting Working FL Server")


# Get initial parameters from model to know the shape
def get_initial_parameters():
    model = CNN()
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

class WorkingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self):
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=2,
            min_evaluate_clients=2,
            min_available_clients=2,
            initial_parameters=fl.common.ndarrays_to_parameters(get_initial_parameters()),
        )
    
    def aggregate_fit(self, server_round, results, failures):
        aggregated, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None:
            print(f"✅ Round {server_round} completed - {len(results)} clients trained")
        return aggregated, metrics

if __name__ == "__main__":
    print("📡 Server listening on 0.0.0.0:8080")
    
    strategy = WorkingFedAvg()
    
    try:
        fl.server.start_server(
            server_address="0.0.0.0:8080",
            config=fl.server.ServerConfig(num_rounds=5),
            strategy=strategy,
            grpc_max_message_length=1024 * 1024 * 1024,
        )
    except Exception as e:
        print(f"❌ Server error: {e}")