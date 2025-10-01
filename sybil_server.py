import flwr as fl
from sybil_detection import SybilDetection
from utils import compute_metrics

# Get initial parameters from model to know the shape
def get_initial_parameters():
    from utils import CNN
    model = CNN()
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

class SybilStrategy(fl.server.strategy.FedAvg):
    def __init__(self, **kwargs):
        super().__init__(
            initial_parameters=fl.common.ndarrays_to_parameters(get_initial_parameters()),
            **kwargs
        )
        self.digital_twins = {}
        self.sybil_detector = SybilDetection(similarity_threshold=0.7, min_community_size=3)
        self.blocked_clients = set()

    def aggregate_fit(self, rnd, results, failures):
        # Collect digital twin objects
        for client_res in results:
            client_id = client_res[0].cid
            dt_object = client_res[1][2]  # (weights, num_examples, digital_twin_object)
            self.digital_twins[client_id] = dt_object
        # Run Sybil detection
        G = self.sybil_detector.build_graph(self.digital_twins)
        sybils = self.sybil_detector.detect_sybil_communities(G)
        self.blocked_clients.update(sybils)
        # Filter out Sybil clients from aggregation
        filtered_results = [r for r in results if r[0].cid not in self.blocked_clients]
        # Aggregate as usual
        return super().aggregate_fit(rnd, filtered_results, failures)

    def aggregate_evaluate(self, rnd, results, failures):
        metrics = compute_metrics([r[1] for r in results])
        # Save metrics to file or log
        print(f"Round {rnd} metrics: {metrics}")
    
    def create_digital_twin_update(self, accuracy, loss):
        """Create Digital Twin update after training"""
        digital_twin = DigitalTwin(
            client_id=self.client_id,
            dataset_size=self.dataset_size,
            dataset_quality=self.dataset_quality,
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
        print(f"   - Dataset Quality: {self.dataset_quality:.2f}")
        print(f"   - Computational Capability: {self.computational_capability:.2f}")
        print(f"   - Digital Twin Vector: {twin_vector}")
        
        return twin_vector


#fl.server.start_server(strategy=SybilStrategy(), config=fl.server.ServerConfig(num_rounds=5))

if __name__ == "__main__":
    print("📡 Server listening on 0.0.0.0:8080")
    
    strategy = SybilStrategy()
    
    try:
        fl.server.start_server(
            server_address="0.0.0.0:8080",
            config=fl.server.ServerConfig(num_rounds=5),
            strategy=strategy,
            grpc_max_message_length=1024 * 1024 * 1024,
        )
    except Exception as e:
        print(f"❌ Server error: {e}")
