import torch
import torch.optim as optim
from models_topological import get_model
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from client_topological import TopologicalClient
import copy
import csv
import os
from torch.utils.tensorboard import SummaryWriter
import seaborn as sns
import numpy as np
import json
from topological_analyzer import TopologicalAnalyzer
from manifold_aligner import ManifoldAligner
from zero_day_detector import ZeroDayDetector

class TopologicalServer:
    def __init__(self, num_clients=6):
        self.num_clients = num_clients
        self.topological_analyzer = TopologicalAnalyzer()
        self.manifold_aligner = ManifoldAligner()
        self.zero_day_detector = ZeroDayDetector()

        self.dataset_map = {
            1: 'malimg',
            2: 'malimg', 
            3: 'ember',
            4: 'ember',
            5: 'microsoftbig',
            6: 'microsoftbig'
        }

        self.global_num_classes_map = {
            'malimg': 25,
            'ember': 2,
            'microsoftbig': 9
        }

        self.clients = [
            TopologicalClient(client_id=i, dataset_type=self.dataset_map[i],
                            global_num_classes=self.global_num_classes_map[self.dataset_map[i]])
            for i in range(1, self.num_clients + 1)
        ]

        self.global_models = {
            dataset: get_model(dataset, num_classes)
            for dataset, num_classes in self.global_num_classes_map.items()
        }

        # Topological specific attributes
        self.global_topology = {}
        self.client_topologies = defaultdict(dict)
        self.zero_day_alerts = []
        self.topological_evolution = []
        
        # Performance tracking
        self.client_updates = defaultdict(list)
        self.global_accuracies = defaultdict(list)
        self.client_scores = defaultdict(dict)
        self.best_models = {}
        self.best_acc = defaultdict(float)
        self.best_f1 = defaultdict(float)

        os.makedirs("logs_topological", exist_ok=True)
        self.writers = {
            dataset: SummaryWriter(log_dir=f"logs_topological/tensorboard/{dataset}")
            for dataset in self.global_models.keys()
        }

    def train_global_model(self, rounds=10):
        """Enhanced training with topological analysis"""
        print("🚀 Starting Topological Federated Learning")
        print("=" * 60)
        
        for round_num in range(rounds):
            print(f"\n🌍 Topological Global Round {round_num + 1}")
            print("-" * 40)

            # Collect client topologies and updates
            round_topologies = []
            client_updates_this_round = []
            
            for client in self.clients:
                print(f"🔁 Processing Client {client.client_id} ({client.dataset_type})")

                # Load global model
                client.model.load_state_dict(self.global_models[client.dataset_type].state_dict())

                # Train client with topological regularization
                criterion = torch.nn.CrossEntropyLoss()
                if client.dataset_type == 'ember':
                    lr = 0.001 * (0.9 ** round_num)
                else:
                    lr = 0.002 * (0.85 ** round_num)
                optimizer = optim.Adam(client.model.parameters(), lr=lr)
                
                client.train(criterion, optimizer, epochs=3, clip_grad_norm=1.0)
                
                # Extract topological features
                client_topology = client.compute_topological_features()
                round_topologies.append({
                    'client_id': client.client_id,
                    'dataset_type': client.dataset_type,
                    'topology': client_topology,
                    'num_samples': client.num_samples
                })
                
                # Store update
                client_update = client.send_update()
                client_updates_this_round.append((client, client_update))

            # Federate topological knowledge
            self.federate_topological_knowledge(round_topologies, round_num)
            
            # Perform manifold alignment
            aligned_updates = self.align_client_manifolds(client_updates_this_round, round_num)
            
            # Aggregate updates with topological guidance
            self.aggregate_topological_updates(aligned_updates)
            
            # Test with zero-day detection
            self.test_global_model(round_num + 1)
            
            # Run topological anomaly detection
            self.detect_topological_anomalies(round_num + 1)

        # Save final topological analysis
        self.save_topological_analysis()
        for writer in self.writers.values():
            writer.close()

    def federate_topological_knowledge(self, client_topologies, round_num):
        """Fuse topological features from all clients"""
        print(f"🧠 Federating topological knowledge from {len(client_topologies)} clients...")
        
        # Group topologies by dataset type
        dataset_topologies = defaultdict(list)
        for topology_info in client_topologies:
            dataset = topology_info['dataset_type']
            dataset_topologies[dataset].append(topology_info)
        
        # Compute global topology for each dataset
        for dataset, topologies in dataset_topologies.items():
            global_topology = self.topological_analyzer.compute_global_topology(topologies)
            
            # Store topological evolution
            topological_snapshot = {
                'round': round_num,
                'dataset': dataset,
                'betti_numbers': global_topology['betti_numbers'],
                'persistence_entropy': global_topology['persistence_entropy'],
                'topological_complexity': global_topology['topological_complexity']
            }
            self.topological_evolution.append(topological_snapshot)
            
            # Update global topology
            self.global_topology[dataset] = global_topology
            
            # Log topological metrics
            self.writers[dataset].add_scalar('Topology/Betti_0', global_topology['betti_numbers'][0], round_num)
            self.writers[dataset].add_scalar('Topology/Betti_1', global_topology['betti_numbers'][1], round_num)
            self.writers[dataset].add_scalar('Topology/Complexity', global_topology['topological_complexity'], round_num)
        
        print(f"✅ Global topology updated for {len(dataset_topologies)} datasets")

    def align_client_manifolds(self, client_updates, round_num):
        """Align client manifolds using geometric methods"""
        print("🔄 Aligning client manifolds...")
        
        aligned_updates = []
        
        for client, update in client_updates:
            # Get client's topological features
            client_topology = self.client_topologies[client.client_id].get(f'round_{round_num}', {})
            
            if client_topology:
                # Compute alignment transformation
                alignment = self.manifold_aligner.compute_alignment(
                    client_topology, 
                    self.global_topology[client.dataset_type]
                )
                
                # Apply alignment to model updates
                aligned_update = self.apply_topological_alignment(update, alignment)
                aligned_updates.append((client, aligned_update))
            else:
                aligned_updates.append((client, update))
        
        return aligned_updates

    def apply_topological_alignment(self, model_update, alignment):
        """Apply topological alignment to model parameters"""
        aligned_update = {}
        
        for key, param in model_update.items():
            if 'weight' in key and len(param.shape) >= 2:
                # Apply alignment transformation to weight matrices
                if alignment.get('transformation_matrix') is not None:
                    transformation = alignment['transformation_matrix']
                    if param.shape[0] == transformation.shape[0]:
                        aligned_param = torch.matmul(transformation, param)
                        aligned_update[key] = aligned_param
                    else:
                        aligned_update[key] = param
                else:
                    aligned_update[key] = param
            else:
                aligned_update[key] = param
        
        return aligned_update

    def aggregate_topological_updates(self, aligned_updates):
        """Aggregate updates with topological weighting"""
        print("📊 Aggregating updates with topological guidance...")
        
        with torch.no_grad():
            dataset_clients = defaultdict(list)
            for client, update in aligned_updates:
                dataset_clients[client.dataset_type].append((client, update))

            for dataset_type, client_group in dataset_clients.items():
                global_model = self.global_models[dataset_type]
                global_dict = global_model.state_dict()

                # Calculate topological weights
                topological_weights = self.calculate_topological_weights(client_group, dataset_type)
                
                total_weight = sum(topological_weights.values())
                for key in global_dict.keys():
                    weighted_sum = sum(
                        update[key] * topological_weights[client.client_id]
                        for client, update in client_group
                    )
                    global_dict[key] = weighted_sum / total_weight

                global_model.load_state_dict(global_dict)

    def calculate_topological_weights(self, client_group, dataset_type):
        """Calculate weights based on topological significance"""
        weights = {}
        
        for client, update in client_group:
            client_id = client.client_id
            
            # Base weight from data quantity
            base_weight = client.num_samples
            
            # Topological significance bonus
            topological_bonus = 0
            client_topology = self.client_topologies[client_id].get('latest', {})
            
            if client_topology:
                # Reward clients with diverse topological features
                betti_diversity = sum(client_topology.get('betti_numbers', [0, 0, 0]))
                persistence_quality = client_topology.get('persistence_entropy', 0)
                topological_bonus = (betti_diversity + persistence_quality) * 10
            
            # Penalty for topological anomalies
            anomaly_penalty = 0
            if hasattr(self, 'recent_anomalies'):
                client_anomalies = [a for a in self.recent_anomalies 
                                  if a['client_id'] == client_id]
                anomaly_penalty = len(client_anomalies) * 5
            
            weights[client_id] = max(0.1, base_weight + topological_bonus - anomaly_penalty)
        
        return weights

    def test_global_model(self, round_num):
        """Enhanced testing with topological analysis"""
        for dataset_type in self.global_models.keys():
            all_preds, all_labels, all_embeddings = [], [], []
            
            print(f"\n🧪 Testing Topological Global Model: {dataset_type}")
            
            dataset_client_scores = {}

            for client in self.clients:
                if client.dataset_type != dataset_type:
                    continue

                client.model.load_state_dict(self.global_models[dataset_type].state_dict())
                client.model.eval()

                preds, labels, embeddings = [], [], []
                with torch.no_grad():
                    for inputs, lbls in client.test_loader:
                        inputs, lbls = inputs.to(client.device), lbls.to(client.device)
                        outputs = client.model(inputs)
                        _, predicted = torch.max(outputs, 1)
                        
                        # Extract embeddings for topological analysis
                        batch_embeddings = client.extract_embeddings(inputs)
                        
                        preds.extend(predicted.cpu().numpy())
                        labels.extend(lbls.cpu().numpy())
                        embeddings.extend(batch_embeddings.cpu().numpy())

                acc = accuracy_score(labels, preds)
                prec = precision_score(labels, preds, average='macro', zero_division=0)
                rec = recall_score(labels, preds, average='macro', zero_division=0)
                f1 = f1_score(labels, preds, average='macro', zero_division=0)

                all_preds.extend(preds)
                all_labels.extend(labels)
                all_embeddings.extend(embeddings)

                dataset_client_scores[client.client_id] = {
                    'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1
                }

                print(f"📊 Client {client.client_id} - Acc: {acc:.3f}, F1: {f1:.3f}")

            if dataset_client_scores:
                self.client_scores[round_num] = dataset_client_scores

                if all_preds:
                    acc = accuracy_score(all_labels, all_preds)
                    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
                    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
                    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

                    print(f"✅ Global {dataset_type} - Acc: {acc * 100:.2f}%, F1: {f1:.4f}")

                    # Analyze test embeddings topologically
                    test_topology = self.topological_analyzer.compute_persistent_homology(np.array(all_embeddings))
                    self.log_topological_analysis(dataset_type, round_num, test_topology)

                    self.global_accuracies[dataset_type].append(acc)

                    self.writers[dataset_type].add_scalar('Accuracy', acc, round_num)
                    self.writers[dataset_type].add_scalar('Precision', precision, round_num)
                    self.writers[dataset_type].add_scalar('Recall', recall, round_num)
                    self.writers[dataset_type].add_scalar('F1-score', f1, round_num)

                    if acc > self.best_acc[dataset_type] or f1 > self.best_f1[dataset_type]:
                        self.best_acc[dataset_type] = max(acc, self.best_acc[dataset_type])
                        self.best_f1[dataset_type] = max(f1, self.best_f1[dataset_type])
                        self.best_models[dataset_type] = copy.deepcopy(self.global_models[dataset_type].state_dict())
                        print(f"📂 New best model for {dataset_type}")

                    self.save_to_csv(dataset_type, round_num, acc, precision, recall, f1)
                    self.plot_topological_evolution(dataset_type)

    def detect_topological_anomalies(self, round_num):
        """Detect zero-day threats using topological methods"""
        print(f"🔍 Running topological anomaly detection for round {round_num}...")
        
        recent_anomalies = []
        
        for client in self.clients:
            # Get client's latest test data for anomaly detection
            client_anomalies = client.detect_anomalies(self.global_topology[client.dataset_type])
            
            for anomaly in client_anomalies:
                anomaly_info = {
                    'round': round_num,
                    'client_id': client.client_id,
                    'dataset_type': client.dataset_type,
                    'anomaly_score': anomaly['anomaly_score'],
                    'topological_evidence': anomaly['topological_evidence'],
                    'sample_indices': anomaly.get('sample_indices', []),
                    'timestamp': np.datetime64('now')
                }
                
                recent_anomalies.append(anomaly_info)
                
                # Log high-confidence anomalies as zero-day alerts
                if anomaly['anomaly_score'] > 0.8:
                    zero_day_alert = {
                        **anomaly_info,
                        'alert_level': 'HIGH',
                        'description': f"Zero-day threat detected in client {client.client_id}",
                        'recommended_action': 'Isolate and analyze samples'
                    }
                    self.zero_day_alerts.append(zero_day_alert)
                    print(f"🚨 ZERO-DAY ALERT: Client {client.client_id} - Score: {anomaly['anomaly_score']:.3f}")
        
        self.recent_anomalies = recent_anomalies
        
        # Log anomaly statistics
        for dataset in self.global_models.keys():
            dataset_anomalies = [a for a in recent_anomalies if a['dataset_type'] == dataset]
            self.writers[dataset].add_scalar('Anomaly/Count', len(dataset_anomalies), round_num)
            if dataset_anomalies:
                avg_score = np.mean([a['anomaly_score'] for a in dataset_anomalies])
                self.writers[dataset].add_scalar('Anomaly/Avg_Score', avg_score, round_num)

    def log_topological_analysis(self, dataset_type, round_num, topology):
        """Log detailed topological analysis"""
        topology_file = f"logs_topological/topology_{dataset_type}_round_{round_num}.json"
        
        topology_data = {
            'round': round_num,
            'dataset': dataset_type,
            'betti_numbers': topology['betti_numbers'],
            'persistence_diagrams': {
                'dimension_0': [[float(b), float(d)] for b, d in topology['persistence_diagrams']['dimension_0']],
                'dimension_1': [[float(b), float(d)] for b, d in topology['persistence_diagrams']['dimension_1']],
                'dimension_2': [[float(b), float(d)] for b, d in topology['persistence_diagrams']['dimension_2']]
            },
            'topological_metrics': {
                'persistence_entropy': float(topology['persistence_entropy']),
                'topological_complexity': float(topology['topological_complexity']),
                'wasserstein_distances': topology.get('wasserstein_distances', {})
            }
        }
        
        with open(topology_file, 'w') as f:
            json.dump(topology_data, f, indent=2)
        
        # Create topological visualization
        self.plot_persistence_diagrams(dataset_type, round_num, topology['persistence_diagrams'])

    def plot_persistence_diagrams(self, dataset_type, round_num, persistence_diagrams):
        """Plot persistence diagrams for visualization"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for dim, (ax, (dim_name, diagram)) in enumerate(zip(axes, persistence_diagrams.items())):
            if diagram:
                births, deaths = zip(*diagram)
                ax.scatter(births, deaths, alpha=0.6)
                max_val = max(max(births), max(deaths)) * 1.1
                ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5)
                ax.set_xlabel('Birth')
                ax.set_ylabel('Death')
                ax.set_title(f'Persistence Diagram - {dim_name}')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"logs_topological/persistence_diagram_{dataset_type}_round_{round_num}.png")
        plt.close()

    def plot_topological_evolution(self, dataset_type):
        """Plot evolution of topological features over rounds"""
        dataset_evolution = [e for e in self.topological_evolution if e['dataset'] == dataset_type]
        
        if len(dataset_evolution) < 2:
            return
            
        rounds = [e['round'] for e in dataset_evolution]
        betti_0 = [e['betti_numbers'][0] for e in dataset_evolution]
        betti_1 = [e['betti_numbers'][1] for e in dataset_evolution]
        complexity = [e['topological_complexity'] for e in dataset_evolution]
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.plot(rounds, betti_0, 'o-', label='Betti 0')
        plt.xlabel('Round')
        plt.ylabel('Betti 0 (Components)')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 2)
        plt.plot(rounds, betti_1, 'o-', label='Betti 1', color='orange')
        plt.xlabel('Round')
        plt.ylabel('Betti 1 (Loops)')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 3)
        plt.plot(rounds, complexity, 'o-', label='Complexity', color='green')
        plt.xlabel('Round')
        plt.ylabel('Topological Complexity')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"logs_topological/topological_evolution_{dataset_type}.png")
        plt.close()

    def save_topological_analysis(self):
        """Save comprehensive topological analysis"""
        analysis_file = "logs_topological/comprehensive_topological_analysis.json"
        
        analysis_data = {
            'topological_evolution': self.topological_evolution,
            'zero_day_alerts': self.zero_day_alerts,
            'global_topology_summary': {
                dataset: {
                    'final_betti_numbers': topology['betti_numbers'],
                    'final_complexity': topology['topological_complexity'],
                    'total_alerts': len([a for a in self.zero_day_alerts if a['dataset_type'] == dataset])
                }
                for dataset, topology in self.global_topology.items()
            },
            'performance_correlation': self.analyze_topology_performance_correlation()
        }
        
        with open(analysis_file, 'w') as f:
            json.dump(analysis_data, f, indent=2)
        
        print(f"💾 Topological analysis saved with {len(self.zero_day_alerts)} zero-day alerts")

    def analyze_topology_performance_correlation(self):
        """Analyze correlation between topological features and performance"""
        correlations = {}
        
        for dataset in self.global_models.keys():
            dataset_evolution = [e for e in self.topological_evolution if e['dataset'] == dataset]
            dataset_accuracies = self.global_accuracies[dataset]
            
            if len(dataset_evolution) == len(dataset_accuracies) and len(dataset_evolution) > 1:
                betti_0 = [e['betti_numbers'][0] for e in dataset_evolution]
                complexities = [e['topological_complexity'] for e in dataset_evolution]
                
                # Compute correlations
                betti_corr = np.corrcoef(betti_0, dataset_accuracies)[0, 1] if len(betti_0) > 1 else 0
                complexity_corr = np.corrcoef(complexities, dataset_accuracies)[0, 1] if len(complexities) > 1 else 0
                
                correlations[dataset] = {
                    'betti_0_accuracy_correlation': float(betti_corr),
                    'complexity_accuracy_correlation': float(complexity_corr)
                }
        
        return correlations

    def save_to_csv(self, dataset_type, round_num, acc, prec, rec, f1):
        filepath = f"logs_topological/global_metrics_{dataset_type}.csv"
        file_exists = os.path.isfile(filepath)

        with open(filepath, mode='a', newline='') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(['Round', 'Accuracy', 'Precision', 'Recall', 'F1'])
            writer.writerow([round_num, acc, prec, rec, f1])

if __name__ == "__main__":
    server = TopologicalServer(num_clients=6)
    server.train_global_model(rounds=10)