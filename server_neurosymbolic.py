import torch
import torch.optim as optim
from models import get_model
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from client_neurosymbolic import NeuroSymbolicClient
import copy
import csv
import os
from torch.utils.tensorboard import SummaryWriter
import seaborn as sns
import numpy as np
import json
from symbolic_reasoner import SymbolicReasoner
from formal_verifier import FormalVerifier

class NeuroSymbolicServer:
    def __init__(self, num_clients=6):
        self.num_clients = num_clients
        self.symbolic_reasoner = SymbolicReasoner()
        self.verifier = FormalVerifier()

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
            NeuroSymbolicClient(client_id=i, dataset_type=self.dataset_map[i],
                              global_num_classes=self.global_num_classes_map[self.dataset_map[i]])
            for i in range(1, self.num_clients + 1)
        ]

        self.global_models = {
            dataset: get_model(dataset, num_classes)
            for dataset, num_classes in self.global_num_classes_map.items()
        }

        # Neuro-symbolic specific attributes
        self.global_knowledge_base = {}
        self.client_rules = defaultdict(list)
        self.explanations_history = defaultdict(list)
        self.verification_results = {}
        
        self.client_updates = defaultdict(list)
        self.global_accuracies = defaultdict(list)
        self.client_scores = defaultdict(dict)
        self.best_models = {}
        self.best_acc = defaultdict(float)
        self.best_f1 = defaultdict(float)

        os.makedirs("logs_neurosymbolic", exist_ok=True)
        self.writers = {
            dataset: SummaryWriter(log_dir=f"logs_neurosymbolic/tensorboard/{dataset}")
            for dataset in self.global_models.keys()
        }

    def train_global_model(self, rounds=5):
        for round_num in range(rounds):
            print(f"\n🌍 Neuro-Symbolic Global training round {round_num + 1}")

            # Collect symbolic knowledge from clients
            round_rules = []
            for client in self.clients:
                print(f"🔁 Training client {client.client_id} ({client.dataset_type})")

                client.model.load_state_dict(self.global_models[client.dataset_type].state_dict())

                criterion = torch.nn.CrossEntropyLoss()
                if client.dataset_type == 'ember':
                    lr = 0.001 * (0.9 ** round_num)
                else:
                    lr = 0.002 * (0.85 ** round_num)
                optimizer = optim.Adam(client.model.parameters(), lr=lr)
                
                # Neuro-symbolic training with rule extraction
                client.train(criterion, optimizer, epochs=3, clip_grad_norm=1.0)
                
                # Extract symbolic rules from trained model
                client_rules = client.extract_symbolic_rules()
                round_rules.extend(client_rules)
                
                client_update = client.send_update()
                self.client_updates[client.client_id].append(client_update)

            # Federate symbolic knowledge
            self.federate_symbolic_knowledge(round_rules, round_num)
            
            # Aggregate neural updates
            self.aggregate_updates()
            
            # Test with explanations
            self.test_global_model(round_num + 1)
            
            # Formal verification
            self.verify_global_properties(round_num + 1)

        # Save final knowledge base
        self.save_knowledge_base()
        for writer in self.writers.values():
            writer.close()

    def federate_symbolic_knowledge(self, client_rules, round_num):
        """Fuse symbolic knowledge from all clients"""
        print(f"🧠 Federating symbolic knowledge from {len(client_rules)} rules...")
        
        # Group rules by type and target
        rule_groups = defaultdict(list)
        for rule in client_rules:
            key = (rule['rule_type'], rule['target_class'])
            rule_groups[key].append(rule)
        
        # Fuse rules using symbolic reasoner
        fused_rules = []
        for (rule_type, target_class), rules in rule_groups.items():
            if len(rules) > 1:
                fused_rule = self.symbolic_reasoner.fuse_rules(rules)
                fused_rules.append(fused_rule)
            else:
                fused_rules.extend(rules)
        
        # Update global knowledge base
        self.global_knowledge_base[f'round_{round_num}'] = fused_rules
        
        print(f"✅ Fused {len(client_rules)} rules into {len(fused_rules)} global rules")
        
        # Log symbolic knowledge metrics
        for dataset in self.global_models.keys():
            dataset_rules = [r for r in fused_rules if r['source_dataset'] == dataset]
            self.writers[dataset].add_scalar('Symbolic_Rules_Count', len(dataset_rules), round_num)

    def aggregate_updates(self):
        """Enhanced aggregation with symbolic guidance"""
        with torch.no_grad():
            dataset_clients = defaultdict(list)
            for client in self.clients:
                dataset_clients[client.dataset_type].append(client)

            for dataset_type, client_group in dataset_clients.items():
                global_model = self.global_models[dataset_type]
                global_dict = global_model.state_dict()

                # Calculate symbolic-aware weights
                symbolic_weights = self.calculate_symbolic_weights(client_group, dataset_type)
                
                total_weight = sum(symbolic_weights.values())
                for key in global_dict.keys():
                    weighted_sum = sum(
                        (self.client_updates[client.client_id][-1][key] * symbolic_weights[client.client_id])
                        for client in client_group
                    )
                    global_dict[key] = weighted_sum / total_weight

                global_model.load_state_dict(global_dict)

    def calculate_symbolic_weights(self, client_group, dataset_type):
        """Calculate weights based on symbolic rule quality"""
        weights = {}
        for client in client_group:
            # Base weight from data quantity
            base_weight = client.num_samples
            
            # Symbolic quality bonus
            symbolic_bonus = 0
            client_rules = [r for r in self.get_recent_rules() 
                          if r['source_client'] == client.client_id]
            
            if client_rules:
                avg_confidence = np.mean([r['confidence'] for r in client_rules])
                rule_diversity = len(set(r['rule_type'] for r in client_rules))
                symbolic_bonus = avg_confidence * rule_diversity * 0.1
            
            weights[client.client_id] = base_weight + symbolic_bonus
        
        return weights

    def get_recent_rules(self):
        """Get rules from recent rounds"""
        recent_rules = []
        for round_key in sorted(self.global_knowledge_base.keys())[-3:]:  # Last 3 rounds
            recent_rules.extend(self.global_knowledge_base[round_key])
        return recent_rules

    def test_global_model(self, round_num):
        """Enhanced testing with explanations"""
        for dataset_type in self.global_models.keys():
            all_preds, all_labels, all_explanations = [], [], []
            
            print(f"\n🧪 Testing neuro-symbolic global model for {dataset_type}")
            
            dataset_client_scores = {}

            for client in self.clients:
                if client.dataset_type != dataset_type:
                    continue

                client.model.load_state_dict(self.global_models[dataset_type].state_dict())
                client.model.eval()

                preds, labels, explanations = [], [], []
                with torch.no_grad():
                    for inputs, lbls in client.test_loader:
                        outputs = client.model(inputs)
                        _, predicted = torch.max(outputs, 1)
                        
                        # Generate explanations for each prediction
                        batch_explanations = client.explain_predictions(inputs, predicted, self.global_knowledge_base)
                        
                        preds.extend(predicted.cpu().numpy())
                        labels.extend(lbls.cpu().numpy())
                        explanations.extend(batch_explanations)

                acc = accuracy_score(labels, preds)
                prec = precision_score(labels, preds, average='macro', zero_division=0)
                rec = recall_score(labels, preds, average='macro', zero_division=0)
                f1 = f1_score(labels, preds, average='macro', zero_division=0)

                all_preds.extend(preds)
                all_labels.extend(labels)
                all_explanations.extend(explanations)

                dataset_client_scores[client.client_id] = {
                    'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1
                }

                print(f"📊 Client {client.client_id} - Acc: {acc:.2f}, F1: {f1:.2f}")

            if dataset_client_scores:
                self.client_scores[round_num] = dataset_client_scores

                if all_preds:
                    acc = accuracy_score(all_labels, all_preds)
                    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
                    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
                    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

                    print(f"✅ Global {dataset_type} Accuracy: {acc * 100:.2f}%")
                    print(f"📌 Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")

                    # Log explanations
                    self.log_explanations(dataset_type, round_num, all_explanations)

                    self.global_accuracies[dataset_type].append(acc)
                    self.plot_global_accuracy(dataset_type)

                    self.writers[dataset_type].add_scalar('Accuracy', acc, round_num)
                    self.writers[dataset_type].add_scalar('Precision', precision, round_num)
                    self.writers[dataset_type].add_scalar('Recall', recall, round_num)
                    self.writers[dataset_type].add_scalar('F1-score', f1, round_num)

                    if acc > self.best_acc[dataset_type] or f1 > self.best_f1[dataset_type]:
                        self.best_acc[dataset_type] = max(acc, self.best_acc[dataset_type])
                        self.best_f1[dataset_type] = max(f1, self.best_f1[dataset_type])
                        self.best_models[dataset_type] = copy.deepcopy(self.global_models[dataset_type].state_dict())
                        print(f"📂 Saved best model for {dataset_type}")

                    self.save_to_csv(dataset_type, round_num, acc, precision, recall, f1)
                    self.plot_heatmap(dataset_type, round_num)

    def log_explanations(self, dataset_type, round_num, explanations):
        """Log and analyze explanations"""
        explanation_file = f"logs_neurosymbolic/explanations_{dataset_type}_round_{round_num}.json"
        
        # Analyze explanation quality
        rule_based_explanations = [e for e in explanations if e['explanation_type'] == 'rule_based']
        neural_based_explanations = [e for e in explanations if e['explanation_type'] == 'neural_pattern']
        
        explanation_stats = {
            'total_explanations': len(explanations),
            'rule_based_count': len(rule_based_explanations),
            'neural_based_count': len(neural_based_explanations),
            'avg_rule_confidence': np.mean([e.get('confidence', 0) for e in rule_based_explanations]) if rule_based_explanations else 0,
            'sample_explanations': explanations[:5]  # Sample for inspection
        }
        
        with open(explanation_file, 'w') as f:
            json.dump(explanation_stats, f, indent=2)
        
        # Log to tensorboard
        self.writers[dataset_type].add_scalar('Explanations/Rule_Based', len(rule_based_explanations), round_num)
        self.writers[dataset_type].add_scalar('Explanations/Neural_Based', len(neural_based_explanations), round_num)
        self.writers[dataset_type].add_scalar('Explanations/Avg_Confidence', explanation_stats['avg_rule_confidence'], round_num)

    def verify_global_properties(self, round_num):
        """Formal verification of global properties"""
        print(f"🔒 Verifying global properties for round {round_num}...")
        
        verification_properties = {
            'no_false_positives_benign': 
                "For all samples with benign signatures, model should not classify as malware",
            'malware_detection_completeness':
                "All samples with malicious behaviors should eventually be detected",
            'explanation_consistency':
                "High-confidence rules should align with neural predictions"
        }
        
        results = {}
        for prop_name, prop_description in verification_properties.items():
            # Simulate verification (implement actual model checking)
            satisfies = self.verifier.verify_property(
                self.global_models, self.global_knowledge_base, prop_name
            )
            results[prop_name] = {
                'satisfies': satisfies,
                'description': prop_description
            }
            
            # Log verification results
            for dataset in self.global_models.keys():
                self.writers[dataset].add_scalar(f'Verification/{prop_name}', int(satisfies), round_num)
        
        self.verification_results[f'round_{round_num}'] = results
        print(f"✅ Verification completed: {sum(int(r['satisfies']) for r in results.values())}/{len(results)} properties satisfied")

    def save_knowledge_base(self):
        """Save the global symbolic knowledge base"""
        kb_file = "logs_neurosymbolic/global_knowledge_base.json"
        kb_data = {
            'final_rules': self.get_recent_rules(),
            'verification_history': self.verification_results,
            'knowledge_stats': {
                'total_rules': len(self.get_recent_rules()),
                'rule_types': defaultdict(int),
                'avg_confidence': np.mean([r.get('confidence', 0) for r in self.get_recent_rules()])
            }
        }
        
        # Count rule types
        for rule in self.get_recent_rules():
            kb_data['knowledge_stats']['rule_types'][rule['rule_type']] += 1
        
        with open(kb_file, 'w') as f:
            json.dump(kb_data, f, indent=2)
        
        print(f"💾 Knowledge base saved with {len(self.get_recent_rules())} rules")

    def save_to_csv(self, dataset_type, round_num, acc, prec, rec, f1):
        filepath = f"logs_neurosymbolic/global_metrics_{dataset_type}.csv"
        file_exists = os.path.isfile(filepath)

        with open(filepath, mode='a', newline='') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(['Round', 'Accuracy', 'Precision', 'Recall', 'F1'])
            writer.writerow([round_num, acc, prec, rec, f1])

    def plot_global_accuracy(self, dataset_type):
        plt.figure()
        plt.plot([a * 100 for a in self.global_accuracies[dataset_type]], marker='o')
        plt.title(f'Neuro-Symbolic Global Model Accuracy - {dataset_type}')
        plt.xlabel('Communication Round')
        plt.ylabel('Accuracy (%)')
        plt.grid(True)
        plt.savefig(f"logs_neurosymbolic/global_accuracy_plot_{dataset_type}.png")
        plt.close()

    def plot_heatmap(self, dataset_type, round_num):
        if round_num not in self.client_scores:
            return

        data = self.client_scores[round_num]
        client_ids = list(data.keys())
        scores = [list(data[c].values()) for c in client_ids]

        plt.figure(figsize=(10, 6))
        sns.heatmap(scores, annot=True, fmt=".2f", xticklabels=['Acc', 'Prec', 'Rec', 'F1'], yticklabels=client_ids)
        plt.title(f"Neuro-Symbolic Client Performance - Round {round_num} ({dataset_type})")
        plt.savefig(f"logs_neurosymbolic/client_heatmap_round_{round_num}_{dataset_type}.png")
        plt.close()

if __name__ == "__main__":
    server = NeuroSymbolicServer(num_clients=6)
    server.train_global_model(rounds=10)