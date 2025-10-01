import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

class SybilDetection:
    def __init__(self, similarity_threshold=0.7, min_community_size=3):
        self.similarity_threshold = similarity_threshold
        self.min_community_size = min_community_size

    def build_graph(self, digital_twins):
        ids = list(digital_twins.keys())
        vecs = np.vstack([digital_twins[i].to_vector() for i in ids])
        sim = cosine_similarity(vecs)
        G = nx.Graph()
        G.add_nodes_from(ids)
        n = len(ids)
        for i in range(n):
            for j in range(i+1, n):
                if sim[i, j] > self.similarity_threshold:
                    G.add_edge(ids[i], ids[j], weight=sim[i, j])
        return G

    def detect_sybil_communities(self, G):
        sybils = []
        for comp in nx.connected_components(G):
            if len(comp) >= self.min_community_size:
                weights = [G[u][v]['weight'] for u in comp for v in comp if u < v and G.has_edge(u, v)]
                if weights and np.mean(weights) > self.similarity_threshold:
                    sybils.extend(comp)
        return list(set(sybils))
