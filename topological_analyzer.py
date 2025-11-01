import numpy as np
import gudhi
from gudhi import representations
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
from sklearn.decomposition import PCA
from collections import defaultdict
import torch

class TopologicalAnalyzer:
    def __init__(self, max_edge_length=2.0, max_dimension=2):
        self.max_edge_length = max_edge_length
        self.max_dimension = max_dimension
        
    def compute_persistent_homology(self, data_points, metric='euclidean'):
        """Compute persistent homology for a set of data points"""
        if len(data_points) < 5:
            return self._empty_topology()
        
        try:
            # Compute distance matrix
            distance_matrix = self._compute_distance_matrix(data_points, metric)
            
            # Create Vietoris-Rips complex
            rips_complex = gudhi.RipsComplex(
                distance_matrix=distance_matrix,
                max_edge_length=self.max_edge_length
            )
            
            # Create simplex tree
            simplex_tree = rips_complex.create_simplex_tree(max_dimension=self.max_dimension)
            
            # Compute persistence
            persistence = simplex_tree.persistence()
            
            # Extract persistence diagrams by dimension
            persistence_diagrams = self._extract_persistence_diagrams(persistence)
            
            # Compute topological features
            betti_numbers = self._compute_betti_numbers(simplex_tree)
            persistence_entropy = self._compute_persistence_entropy(persistence_diagrams)
            topological_complexity = self._compute_topological_complexity(persistence_diagrams)
            
            return {
                'persistence_diagrams': persistence_diagrams,
                'betti_numbers': betti_numbers,
                'persistence_entropy': persistence_entropy,
                'topological_complexity': topological_complexity,
                'num_points': len(data_points),
                'success': True
            }
            
        except Exception as e:
            print(f"Error computing persistent homology: {e}")
            return self._empty_topology()
    
    def _compute_distance_matrix(self, data_points, metric):
        """Compute distance matrix for data points"""
        if len(data_points) > 1000:
            # Use PCA for dimensionality reduction for large datasets
            pca = PCA(n_components=50)
            data_points = pca.fit_transform(data_points)
        
        return squareform(pdist(data_points, metric=metric))
    
    def _extract_persistence_diagrams(self, persistence):
        """Extract persistence diagrams by dimension"""
        diagrams = {
            'dimension_0': [],
            'dimension_1': [], 
            'dimension_2': []
        }
        
        for dim, (birth, death) in persistence:
            if death == float('inf'):
                death = birth + 1.0  # Handle infinite persistence
                
            if dim == 0:
                diagrams['dimension_0'].append((birth, death))
            elif dim == 1:
                diagrams['dimension_1'].append((birth, death))
            elif dim == 2:
                diagrams['dimension_2'].append((birth, death))
        
        return diagrams
    
    def _compute_betti_numbers(self, simplex_tree):
        """Compute Betti numbers from simplex tree"""
        betti_numbers = [0, 0, 0]  # β₀, β₁, β₂
        
        # Count connected components (β₀)
        filtration_value = 0.5 * self.max_edge_length
        betti_numbers[0] = simplex_tree.persistent_betti_numbers(filtration_value, filtration_value)
        if isinstance(betti_numbers[0], list):
            betti_numbers[0] = betti_numbers[0][0] if betti_numbers[0] else 0
        
        # Estimate higher Betti numbers from persistence
        persistence = simplex_tree.persistence()
        for dim, (birth, death) in persistence:
            if dim == 1 and death - birth > 0.1:  # Significant 1-cycle
                betti_numbers[1] += 1
            elif dim == 2 and death - birth > 0.1:  # Significant 2-cycle
                betti_numbers[2] += 1
        
        return betti_numbers
    
    def _compute_persistence_entropy(self, persistence_diagrams):
        """Compute persistence entropy as a measure of topological complexity"""
        all_lifespans = []
        
        for dim in ['dimension_0', 'dimension_1', 'dimension_2']:
            for birth, death in persistence_diagrams[dim]:
                lifespan = death - birth
                if lifespan > 0:
                    all_lifespans.append(lifespan)
        
        if not all_lifespans:
            return 0.0
        
        # Normalize lifespans to create probability distribution
        total_lifespan = sum(all_lifespans)
        probabilities = [lifespan / total_lifespan for lifespan in all_lifespans]
        
        return entropy(probabilities)
    
    def _compute_topological_complexity(self, persistence_diagrams):
        """Compute overall topological complexity score"""
        complexity = 0.0
        
        for dim in ['dimension_0', 'dimension_1', 'dimension_2']:
            for birth, death in persistence_diagrams[dim]:
                lifespan = death - birth
                complexity += lifespan * (int(dim.split('_')[1]) + 1)  # Weight by dimension
        
        return complexity
    
    def compute_global_topology(self, client_topologies):
        """Compute global topology from multiple client topologies"""
        if not client_topologies:
            return self._empty_topology()
        
        # Aggregate persistence diagrams
        global_diagrams = {
            'dimension_0': [],
            'dimension_1': [],
            'dimension_2': []
        }
        
        total_betti = [0, 0, 0]
        total_entropy = 0.0
        total_complexity = 0.0
        total_weight = 0
        
        for topology_info in client_topologies:
            topology = topology_info['topology']
            weight = topology_info.get('num_samples', 1)
            
            if topology.get('success', False):
                # Weighted aggregation
                for dim in global_diagrams.keys():
                    global_diagrams[dim].extend(topology['persistence_diagrams'][dim])
                
                for i in range(3):
                    total_betti[i] += topology['betti_numbers'][i] * weight
                
                total_entropy += topology['persistence_entropy'] * weight
                total_complexity += topology['topological_complexity'] * weight
                total_weight += weight
        
        if total_weight == 0:
            return self._empty_topology()
        
        # Compute weighted averages
        avg_betti = [int(b / total_weight) for b in total_betti]
        avg_entropy = total_entropy / total_weight
        avg_complexity = total_complexity / total_weight
        
        return {
            'persistence_diagrams': global_diagrams,
            'betti_numbers': avg_betti,
            'persistence_entropy': avg_entropy,
            'topological_complexity': avg_complexity,
            'reference_manifold': self._compute_reference_manifold(client_topologies),
            'success': True
        }
    
    def _compute_reference_manifold(self, client_topologies):
        """Compute reference manifold for anomaly detection"""
        # This would typically involve computing a representative manifold
        # For now, return a simple placeholder
        reference_points = []
        
        for topology_info in client_topologies:
            if 'embedding_samples' in topology_info:
                reference_points.extend(topology_info['embedding_samples'])
        
        return np.array(reference_points) if reference_points else np.array([])
    
    def compute_wasserstein_distance(self, diagram1, diagram2, dimension=1):
        """Compute Wasserstein distance between two persistence diagrams"""
        try:
            if not diagram1 or not diagram2:
                return 0.0
            
            # Convert to proper format for Gudhi
            d1 = np.array([[p[0], p[1]] for p in diagram1])
            d2 = np.array([[p[0], p[1]] for p in diagram2])
            
            # Compute Wasserstein distance
            wasserstein = gudhi.wasserstein.wasserstein_distance(
                d1, d2, order=1, internal_p=2
            )
            
            return wasserstein
            
        except Exception as e:
            print(f"Error computing Wasserstein distance: {e}")
            return float('inf')
    
    def _empty_topology(self):
        """Return empty topology structure"""
        return {
            'persistence_diagrams': {
                'dimension_0': [], 'dimension_1': [], 'dimension_2': []
            },
            'betti_numbers': [0, 0, 0],
            'persistence_entropy': 0.0,
            'topological_complexity': 0.0,
            'success': False
        }
    
    def analyze_topological_stability(self, topology_sequence):
        """Analyze stability of topological features over time"""
        if len(topology_sequence) < 2:
            return {'stability_score': 1.0, 'trend': 'stable'}
        
        betti_changes = []
        entropy_changes = []
        
        for i in range(1, len(topology_sequence)):
            prev = topology_sequence[i-1]
            curr = topology_sequence[i]
            
            # Betti number changes
            betti_diff = sum(abs(a - b) for a, b in zip(prev['betti_numbers'], curr['betti_numbers']))
            betti_changes.append(betti_diff)
            
            # Entropy changes
            entropy_diff = abs(prev['persistence_entropy'] - curr['persistence_entropy'])
            entropy_changes.append(entropy_diff)
        
        avg_betti_change = np.mean(betti_changes)
        avg_entropy_change = np.mean(entropy_changes)
        
        # Compute stability score (lower is more stable)
        stability_score = (avg_betti_change + avg_entropy_change) / 2.0
        
        if stability_score < 0.1:
            trend = 'highly_stable'
        elif stability_score < 0.3:
            trend = 'stable'
        elif stability_score < 0.5:
            trend = 'moderate'
        else:
            trend = 'unstable'
        
        return {
            'stability_score': stability_score,
            'trend': trend,
            'avg_betti_change': avg_betti_change,
            'avg_entropy_change': avg_entropy_change
        }