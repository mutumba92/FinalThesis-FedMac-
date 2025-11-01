import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from topological_analyzer import TopologicalAnalyzer

class ZeroDayDetector:
    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.topological_analyzer = TopologicalAnalyzer()
        self.anomaly_detectors = {}
        self.detection_history = []
        
    def detect_anomalies(self, test_embeddings, reference_topology, current_round):
        """Detect zero-day threats using multiple anomaly detection methods"""
        if len(test_embeddings) < 10:
            return []
        
        anomalies = []
        
        # Method 1: Topological anomaly detection
        topological_anomalies = self._detect_topological_anomalies(test_embeddings, reference_topology)
        anomalies.extend(topological_anomalies)
        
        # Method 2: Statistical outlier detection
        statistical_anomalies = self._detect_statistical_anomalies(test_embeddings)
        anomalies.extend(statistical_anomalies)
        
        # Method 3: Machine learning based detection
        ml_anomalies = self._detect_ml_anomalies(test_embeddings)
        anomalies.extend(ml_anomalies)
        
        # Method 4: Temporal pattern analysis (if historical data available)
        temporal_anomalies = self._detect_temporal_anomalies(test_embeddings, current_round)
        anomalies.extend(temporal_anomalies)
        
        # Consolidate and rank anomalies
        consolidated_anomalies = self._consolidate_anomalies(anomalies)
        
        # Update detection history
        self.detection_history.append({
            'round': current_round,
            'total_samples': len(test_embeddings),
            'anomalies_detected': len(consolidated_anomalies),
            'anomaly_scores': [a['composite_score'] for a in consolidated_anomalies]
        })
        
        return consolidated_anomalies
    
    def _detect_topological_anomalies(self, test_embeddings, reference_topology):
        """Detect anomalies using topological methods"""
        anomalies = []
        
        try:
            # Compute topology of test data
            test_topology = self.topological_analyzer.compute_persistent_homology(test_embeddings)
            
            if not test_topology['success']:
                return anomalies
            
            # Compare with reference topology
            topological_score = self._compute_topological_deviation(test_topology, reference_topology)
            
            if topological_score > 0.7:
                anomaly = {
                    'type': 'topological',
                    'score': topological_score,
                    'evidence': self._generate_topological_evidence(test_topology, reference_topology),
                    'composite_score': topological_score,
                    'severity': 'high' if topological_score > 0.8 else 'medium'
                }
                anomalies.append(anomaly)
                
        except Exception as e:
            print(f"Error in topological anomaly detection: {e}")
        
        return anomalies
    
    def _compute_topological_deviation(self, test_topology, reference_topology):
        """Compute deviation from reference topology"""
        deviation_score = 0.0
        
        # Betti number deviation
        if 'betti_numbers' in test_topology and 'betti_numbers' in reference_topology:
            betti_diff = sum(abs(a - b) for a, b in zip(test_topology['betti_numbers'], reference_topology['betti_numbers']))
            deviation_score += betti_diff / 10.0
        
        # Persistence entropy deviation
        if 'persistence_entropy' in test_topology and 'persistence_entropy' in reference_topology:
            entropy_diff = abs(test_topology['persistence_entropy'] - reference_topology['persistence_entropy'])
            deviation_score += entropy_diff / 2.0
        
        # Persistence diagram Wasserstein distances
        for dim in [0, 1, 2]:
            test_diagram = test_topology['persistence_diagrams'].get(f'dimension_{dim}', [])
            ref_diagram = reference_topology['persistence_diagrams'].get(f'dimension_{dim}', [])
            
            if test_diagram and ref_diagram:
                wasserstein_dist = self.topological_analyzer.compute_wasserstein_distance(test_diagram, ref_diagram, dim)
                deviation_score += min(wasserstein_dist / 5.0, 0.3)  # Cap contribution
        
        return min(1.0, deviation_score)
    
    def _generate_topological_evidence(self, test_topology, reference_topology):
        """Generate evidence for topological anomalies"""
        evidence = []
        
        # Betti number changes
        if 'betti_numbers' in test_topology and 'betti_numbers' in reference_topology:
            betti_diff = [a - b for a, b in zip(test_topology['betti_numbers'], reference_topology['betti_numbers'])]
            
            if abs(betti_diff[0]) > 2:
                evidence.append(f"Connected components changed by {betti_diff[0]}")
            if abs(betti_diff[1]) > 1:
                evidence.append(f"Loop structures changed by {betti_diff[1]}")
            if abs(betti_diff[2]) > 0:
                evidence.append(f"Void structures changed by {betti_diff[2]}")
        
        # Entropy changes
        if 'persistence_entropy' in test_topology and 'persistence_entropy' in reference_topology:
            entropy_diff = test_topology['persistence_entropy'] - reference_topology['persistence_entropy']
            if abs(entropy_diff) > 0.3:
                evidence.append("Significant change in topological complexity")
        
        return evidence if evidence else ["Subtle topological changes detected"]
    
    def _detect_statistical_anomalies(self, test_embeddings):
        """Detect anomalies using statistical methods"""
        anomalies = []
        
        try:
            # Z-score based detection
            z_scores = np.abs(stats.zscore(test_embeddings, axis=0))
            max_z_scores = np.max(z_scores, axis=1)
            
            # Mahalanobis distance
            try:
                cov = np.cov(test_embeddings.T)
                if np.linalg.matrix_rank(cov) == cov.shape[0]:  # Check if covariance is full rank
                    inv_cov = np.linalg.inv(cov)
                    mean = np.mean(test_embeddings, axis=0)
                    mahalanobis_dists = []
                    
                    for point in test_embeddings:
                        diff = point - mean
                        dist = np.sqrt(diff @ inv_cov @ diff.T)
                        mahalanobis_dists.append(dist)
                    
                    mahalanobis_dists = np.array(mahalanobis_dists)
                    mahalanobis_threshold = np.percentile(mahalanobis_dists, 95)
                    
                    for i, (z_score, mahalanobis) in enumerate(zip(max_z_scores, mahalanobis_dists)):
                        if z_score > 3 or mahalanobis > mahalanobis_threshold:
                            score = (min(z_score / 5, 1) + min(mahalanobis / mahalanobis_threshold, 1)) / 2
                            anomalies.append({
                                'type': 'statistical',
                                'score': score,
                                'evidence': [f"Z-score: {z_score:.2f}", f"Mahalanobis: {mahalanobis:.2f}"],
                                'composite_score': score,
                                'sample_index': i,
                                'severity': 'high' if score > 0.8 else 'medium'
                            })
            except np.linalg.LinAlgError:
                # Fallback to Z-score only if covariance matrix is singular
                for i, z_score in enumerate(max_z_scores):
                    if z_score > 3:
                        score = min(z_score / 5, 1)
                        anomalies.append({
                            'type': 'statistical',
                            'score': score,
                            'evidence': [f"High Z-score: {z_score:.2f}"],
                            'composite_score': score,
                            'sample_index': i,
                            'severity': 'high' if score > 0.8 else 'medium'
                        })
                        
        except Exception as e:
            print(f"Error in statistical anomaly detection: {e}")
        
        return anomalies
    
    def _detect_ml_anomalies(self, test_embeddings):
        """Detect anomalies using machine learning methods"""
        anomalies = []
        
        try:
            # Isolation Forest
            iso_forest = IsolationForest(contamination=self.contamination, random_state=42)
            iso_predictions = iso_forest.fit_predict(test_embeddings)
            iso_scores = iso_forest.decision_function(test_embeddings)
            
            # Local Outlier Factor
            lof = LocalOutlierFactor(contamination=self.contamination)
            lof_predictions = lof.fit_predict(test_embeddings)
            lof_scores = lof.negative_outlier_factor_
            
            # Normalize scores
            iso_scores_norm = 1 - (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())
            lof_scores_norm = 1 - (lof_scores - lof_scores.min()) / (lof_scores.max() - lof_scores.min())
            
            for i in range(len(test_embeddings)):
                if iso_predictions[i] == -1 or lof_predictions[i] == -1:
                    ml_score = (iso_scores_norm[i] + lof_scores_norm[i]) / 2
                    
                    if ml_score > 0.7:
                        anomalies.append({
                            'type': 'machine_learning',
                            'score': ml_score,
                            'evidence': [
                                f"Isolation Forest score: {iso_scores_norm[i]:.3f}",
                                f"LOF score: {lof_scores_norm[i]:.3f}"
                            ],
                            'composite_score': ml_score,
                            'sample_index': i,
                            'severity': 'high' if ml_score > 0.8 else 'medium'
                        })
                        
        except Exception as e:
            print(f"Error in ML anomaly detection: {e}")
        
        return anomalies
    
    def _detect_temporal_anomalies(self, test_embeddings, current_round):
        """Detect anomalies using temporal pattern analysis"""
        anomalies = []
        
        if len(self.detection_history) < 3:
            return anomalies
        
        try:
            # Analyze trend in anomaly rates
            recent_history = self.detection_history[-3:]
            anomaly_rates = [h['anomalies_detected'] / h['total_samples'] for h in recent_history]
            
            # Detect sudden spikes in anomaly rate
            if len(anomaly_rates) >= 2:
                current_rate = anomaly_rates[-1] if anomaly_rates else 0
                previous_avg = np.mean(anomaly_rates[:-1]) if len(anomaly_rates) > 1 else 0
                
                if previous_avg > 0 and current_rate > 2 * previous_avg:
                    temporal_score = min(current_rate / previous_avg / 3, 1.0)
                    
                    anomalies.append({
                        'type': 'temporal',
                        'score': temporal_score,
                        'evidence': [
                            f"Anomaly rate spike: {current_rate:.3f} (vs avg {previous_avg:.3f})",
                            f"Increase of {current_rate/previous_avg:.1f}x"
                        ],
                        'composite_score': temporal_score,
                        'severity': 'high' if temporal_score > 0.8 else 'medium'
                    })
                    
        except Exception as e:
            print(f"Error in temporal anomaly detection: {e}")
        
        return anomalies
    
    def _consolidate_anomalies(self, anomalies):
        """Consolidate and rank anomalies from different detection methods"""
        if not anomalies:
            return []
        
        # Group by sample index and compute composite scores
        sample_anomalies = {}
        
        for anomaly in anomalies:
            sample_idx = anomaly.get('sample_index', -1)
            
            if sample_idx not in sample_anomalies:
                sample_anomalies[sample_idx] = {
                    'detection_methods': [],
                    'scores': [],
                    'evidence': [],
                    'max_severity': 'low'
                }
            
            sample_anomalies[sample_idx]['detection_methods'].append(anomaly['type'])
            sample_anomalies[sample_idx]['scores'].append(anomaly['composite_score'])
            sample_anomalies[sample_idx]['evidence'].extend(anomaly['evidence'])
            
            # Update severity
            if anomaly['severity'] == 'high':
                sample_anomalies[sample_idx]['max_severity'] = 'high'
            elif anomaly['severity'] == 'medium' and sample_anomalies[sample_idx]['max_severity'] != 'high':
                sample_anomalies[sample_idx]['max_severity'] = 'medium'
        
        # Create consolidated anomalies
        consolidated = []
        for sample_idx, info in sample_anomalies.items():
            if sample_idx == -1:  # Non-sample-specific anomalies
                composite_score = np.mean(info['scores'])
            else:
                composite_score = np.max(info['scores'])  # Use maximum score for sample-specific
            
            consolidated.append({
                'sample_index': sample_idx if sample_idx != -1 else None,
                'composite_score': composite_score,
                'detection_methods': info['detection_methods'],
                'evidence': list(set(info['evidence'])),  # Remove duplicates
                'severity': info['max_severity'],
                'is_zero_day': composite_score > 0.8
            })
        
        # Sort by composite score (descending)
        consolidated.sort(key=lambda x: x['composite_score'], reverse=True)
        
        return consolidated
    
    def get_detection_statistics(self):
        """Get statistics about anomaly detection performance"""
        if not self.detection_history:
            return {}
        
        total_samples = sum(h['total_samples'] for h in self.detection_history)
        total_anomalies = sum(h['anomalies_detected'] for h in self.detection_history)
        
        return {
            'total_rounds': len(self.detection_history),
            'total_samples_analyzed': total_samples,
            'total_anomalies_detected': total_anomalies,
            'overall_anomaly_rate': total_anomalies / total_samples if total_samples > 0 else 0,
            'recent_trend': self._compute_recent_trend()
        }
    
    def _compute_recent_trend(self):
        """Compute recent trend in anomaly detection"""
        if len(self.detection_history) < 2:
            return 'stable'
        
        recent = self.detection_history[-5:]  # Last 5 rounds
        anomaly_rates = [h['anomalies_detected'] / h['total_samples'] for h in recent if h['total_samples'] > 0]
        
        if len(anomaly_rates) < 2:
            return 'stable'
        
        # Simple linear trend
        x = np.arange(len(anomaly_rates))
        slope, _, _, _, _ = stats.linregress(x, anomaly_rates)
        
        if slope > 0.01:
            return 'increasing'
        elif slope < -0.01:
            return 'decreasing'
        else:
            return 'stable'