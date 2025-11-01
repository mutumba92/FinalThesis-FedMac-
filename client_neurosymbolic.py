import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from models import get_model
import pandas as pd
from torch.nn.functional import cosine_similarity
import torch.nn.functional as F
from rule_extractor import RuleExtractor
from explanation_generator import ExplanationGenerator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NeuroSymbolicClient:
    def __init__(self, client_id, dataset_type='malimg', global_num_classes=None):
        self.client_id = client_id
        self.dataset_type = dataset_type
        self.global_num_classes = global_num_classes
        self.train_loader, self.val_loader, self.test_loader, self.num_classes = self.load_data()
        self.model = get_model(dataset_type, self.global_num_classes or self.num_classes).to(device)
        
        # Neuro-symbolic components
        self.rule_extractor = RuleExtractor()
        self.explanation_generator = ExplanationGenerator()
        self.local_rules = []
        self.logs = []

    def load_data(self):
        # Same as original client.py but with neuro-symbolic enhancements
        if self.dataset_type == 'malimg':
            folder = f"/Volumes/MukeUsb/Federated/datasets/clients/client_{self.client_id}_mal"
            transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((256, 256)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
                transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
            
            train = datasets.ImageFolder(os.path.join(folder, "train"), transform)
            val = datasets.ImageFolder(os.path.join(folder, "val"), transform)
            test = datasets.ImageFolder(os.path.join(folder, "test"), transform)
            num_classes = len(train.classes)
        
        elif self.dataset_type in ['ember', 'microsoftbig']:
            if self.dataset_type == 'ember':
                folder = f"/Volumes/MukeUsb/Federated/datasets/clients/client_{self.client_id}_ember"
                train = NumpyDataset(os.path.join(folder, 'train_X.npy'), os.path.join(folder, 'train_y.npy'))
                val = NumpyDataset(os.path.join(folder, 'val_X.npy'), os.path.join(folder, 'val_y.npy'))
                test = NumpyDataset(os.path.join(folder, 'test_X.npy'), os.path.join(folder, 'test_y.npy'))
            else:
                folder = f"/Volumes/MukeUsb/Federated/datasets/clients/client_{self.client_id}_big"
                transform = transforms.Compose([
                    transforms.Grayscale(num_output_channels=1),
                    transforms.Resize((256, 256)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(20),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5], std=[0.5])
                ])
                
                train = datasets.ImageFolder(os.path.join(folder, "train"), transform)
                val = datasets.ImageFolder(os.path.join(folder, "val"), transform)
                test = datasets.ImageFolder(os.path.join(folder, "test"), transform)
            
            num_classes = len(np.unique(train.labels)) if self.dataset_type == 'ember' else len(train.classes)

        train_loader = DataLoader(train, batch_size=32, shuffle=True)
        val_loader = DataLoader(val, batch_size=32, shuffle=False)
        test_loader = DataLoader(test, batch_size=32, shuffle=False)
        
        self.num_samples = len(train_loader.dataset)
        return train_loader, val_loader, test_loader, num_classes

    def train(self, criterion, optimizer, epochs=5, early_stopping_patience=3, clip_grad_norm=None):
        train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []
        best_val_loss = float('inf')
        epochs_no_improve = 0

        for epoch in range(epochs):
            epoch_train_loss, epoch_train_acc = self.train_one_epoch(criterion, optimizer, clip_grad_norm)
            epoch_val_loss, epoch_val_acc = self.validate(criterion)
            train_losses.append(epoch_train_loss)
            val_losses.append(epoch_val_loss)
            train_accuracies.append(epoch_train_acc)
            val_accuracies.append(epoch_val_acc)

            print(f"Client {self.client_id}, Epoch {epoch+1}: Train Loss {epoch_train_loss:.4f}, Train Accuracy {epoch_train_acc:.2f}%")
            print(f"Client {self.client_id}, Epoch {epoch+1}: Validation Loss {epoch_val_loss:.4f}, Validation Accuracy {epoch_val_acc:.2f}%")
            
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                epochs_no_improve = 0
                torch.save(self.model.state_dict(), f"client_{self.client_id}_best_model.pth")
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= early_stopping_patience:
                print(f"Early stopping on epoch {epoch + 1}")
                break

            self.plot_metrics(train_losses, val_losses, train_accuracies, val_accuracies)

        self.test()
        self.save_logs()

    def train_one_epoch(self, criterion, optimizer, clip_grad_norm):
        self.model.train()
        running_loss = 0.0
        correct, total = 0, 0
        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            
            # Add symbolic regularization if rules exist
            if self.local_rules:
                symbolic_loss = self.symbolic_regularization(outputs, inputs, labels)
                loss += 0.1 * symbolic_loss  # Weight for symbolic regularization
            
            loss.backward()
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad_norm)
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        epoch_loss = running_loss / len(self.train_loader)
        accuracy = 100 * correct / total
        return epoch_loss, accuracy

    def symbolic_regularization(self, outputs, inputs, labels):
        """Regularize neural outputs to align with symbolic rules"""
        symbolic_loss = 0.0
        batch_size = outputs.size(0)
        
        for rule in self.local_rules:
            if rule['confidence'] > 0.7:  # Only use high-confidence rules
                rule_loss = self.evaluate_rule_constraint(outputs, inputs, rule)
                symbolic_loss += rule_loss
        
        return symbolic_loss / max(len(self.local_rules), 1)

    def evaluate_rule_constraint(self, outputs, inputs, rule):
        """Evaluate how well the batch satisfies a symbolic rule"""
        if rule['rule_type'] == 'feature_presence':
            # Rule: IF feature X present THEN class Y
            feature_presence = self.detect_feature_presence(inputs, rule['feature'])
            class_prob = F.softmax(outputs, dim=1)[:, rule['target_class']]
            
            # Implication: feature_presence → high_class_prob
            violation = torch.relu(feature_presence - class_prob)
            return violation.mean()
        
        elif rule['rule_type'] == 'class_exclusion':
            # Rule: classes A and B cannot co-occur
            class_probs = F.softmax(outputs, dim=1)
            class_a_prob = class_probs[:, rule['class_a']]
            class_b_prob = class_probs[:, rule['class_b']]
            
            # Penalize high probabilities for both classes
            violation = class_a_prob * class_b_prob
            return violation.mean()
        
        return 0.0

    def detect_feature_presence(self, inputs, feature_description):
        """Detect if specific features are present in inputs"""
        # This is a simplified implementation
        # In practice, you would use feature detectors or analyze activations
        if self.dataset_type == 'malimg':
            # For image data, analyze specific patterns
            return self.analyze_image_patterns(inputs, feature_description)
        else:
            # For tabular/behavioral data
            return self.analyze_feature_patterns(inputs, feature_description)

    def extract_symbolic_rules(self):
        """Extract symbolic rules from the trained model and local data"""
        print(f"🧠 Client {self.client_id} extracting symbolic rules...")
        
        self.model.eval()
        rules = []
        
        # Analyze feature importance
        feature_rules = self.rule_extractor.extract_feature_rules(
            self.model, self.train_loader, self.dataset_type
        )
        rules.extend(feature_rules)
        
        # Extract class relationship rules
        relationship_rules = self.rule_extractor.extract_relationship_rules(
            self.model, self.train_loader
        )
        rules.extend(relationship_rules)
        
        # Extract behavioral patterns (for microsoftbig)
        if self.dataset_type == 'microsoftbig':
            behavioral_rules = self.rule_extractor.extract_behavioral_rules(
                self.model, self.train_loader
            )
            rules.extend(behavioral_rules)
        
        # Add client metadata to rules
        for rule in rules:
            rule.update({
                'source_client': self.client_id,
                'source_dataset': self.dataset_type,
                'num_samples': self.num_samples
            })
        
        self.local_rules = rules
        print(f"✅ Client {self.client_id} extracted {len(rules)} symbolic rules")
        return rules

    def explain_predictions(self, inputs, predictions, global_knowledge_base):
        """Generate explanations for predictions using both local and global knowledge"""
        explanations = []
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(inputs)
            probabilities = F.softmax(outputs, dim=1)
            
            for i, (input_tensor, pred, prob) in enumerate(zip(inputs, predictions, probabilities)):
                explanation = self.explanation_generator.generate_explanation(
                    input_tensor, pred, prob, self.local_rules, global_knowledge_base
                )
                explanations.append(explanation)
        
        return explanations

    def validate(self, criterion):
        # Same as original but with symbolic enhancements
        self.model.eval()
        correct, total, val_loss = 0, 0, 0.0
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        val_loss /= len(self.val_loader)
        accuracy = 100 * correct / total
        return val_loss, accuracy

    def test(self):
        # Enhanced testing with explanations
        self.model.eval()
        correct, total = 0, 0
        all_labels, all_preds = [], []
        all_explanations = []
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                
                # Generate explanations for this batch
                batch_explanations = self.explain_predictions(inputs, predicted, {})
                all_explanations.extend(batch_explanations)

        accuracy = 100 * correct / total
        precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

        print(f"Client {self.client_id} Test Accuracy: {accuracy:.2f}%")
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")
        
        # Log explanations
        self.log_test_explanations(all_explanations)
        self.plot_confusion_matrix(all_labels, all_preds)

    def log_test_explanations(self, explanations):
        """Log explanations from test set"""
        explanation_file = f"client_{self.client_id}_test_explanations.json"
        
        explanation_stats = {
            'total_predictions': len(explanations),
            'rule_based_explanations': len([e for e in explanations if e['explanation_type'] == 'rule_based']),
            'neural_based_explanations': len([e for e in explanations if e['explanation_type'] == 'neural_pattern']),
            'sample_explanations': explanations[:10]  # First 10 for inspection
        }
        
        with open(explanation_file, 'w') as f:
            json.dump(explanation_stats, f, indent=2)

    def plot_metrics(self, train_losses, val_losses, train_accuracies, val_accuracies):
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title(f"Neuro-Symbolic Client {self.client_id} - Loss Curve")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label='Train Accuracy')
        plt.plot(val_accuracies, label='Validation Accuracy')
        plt.title(f"Neuro-Symbolic Client {self.client_id} - Accuracy Curve")
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"client_{self.client_id}_neuro_symbolic_metrics.png")
        plt.close()

    def plot_confusion_matrix(self, true_labels, preds):
        cm = confusion_matrix(true_labels, preds)
        plt.figure(figsize=(6, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(true_labels), yticklabels=np.unique(true_labels))
        plt.title(f"Neuro-Symbolic Client {self.client_id} - Confusion Matrix")
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.savefig(f"client_{self.client_id}_neuro_symbolic_confusion_matrix.png")
        plt.close()

    def save_logs(self):
        log_df = pd.DataFrame(self.logs)
        log_df.to_csv(f"client_{self.client_id}_neuro_symbolic_training_log.csv", index=False)

    def send_update(self):
        return self.model.state_dict()

# Helper class for NumpyDataset (same as original)
class NumpyDataset(Dataset):
    def __init__(self, data_path, labels_path):
        self.data = np.load(data_path)
        self.labels = np.load(labels_path)
        self.classes = np.unique(self.labels)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.labels = np.array([self.class_to_idx[label] for label in self.labels])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)