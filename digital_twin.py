import numpy as np

class DigitalTwin:
    def __init__(self, client_id, dataset_size, location=(0,0), computational_capability=1.0):
        self.client_id = client_id
        self.dataset_size = dataset_size
        #self.dataset_quality = dataset_quality
        self.location = location
        self.computational_capability = computational_capability
        self.training_status = 0.0  # e.g., accuracy or loss

    def to_vector(self):
        return np.array([
            self.training_status,
            self.location[0],
            self.location[1],
            self.dataset_size,
            self.computational_capability
        ], dtype=float)

