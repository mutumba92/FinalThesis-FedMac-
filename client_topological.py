import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from models_topological import get_model
import pandas as pd
from topological_analyzer import TopologicalAnalyzer
from manifold_aligner import ManifoldAligner
import torch.nn.functional as F
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TopologicalClient:
    def __init__(self, client_id, dataset_type='malimg', global_num_classes=None):
        self.client_id = client_id
        self.dataset_type = dataset_type
        self.global_num_classes = global_num_classes
        self.device = device
        
        # Load data
        self.train_loader, self.val_loader, self.test_loader, self.num_classes = self.load_data()
        self.model = get_model(dataset_type, self.global_num_classes or self.num_classes).to(device)
        
        # Topological components
        self.topological_analyzer = TopologicalAnalyzer()
        self.manifold_aligner = ManifoldAligner()
        self.local_topology = {}
        self.anomaly_history = []
        
        self.logs = []

    def load_data(self):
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
        """Enhanced training with topological regularization"""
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

            print(f"Client {self.client_id}, Epoch {epoch+1}: Train Loss {epoch_train_loss:.4f}, Train Acc {epoch_train_acc:.2f}%")
            print(f"Client {self.client_id}, Epoch {epoch+1}: Val Loss {epoch_val_loss:.4f}, Val Acc {epoch_val_acc:.2f}%")
            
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
        """Training with topological regularization"""
        self.model.train()
        running_loss = 0.0
        correct, total = 0, 0
        
        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            
            # Add topological regularization if we have local topology
            if self.local_topology:
                topological_loss = self.topological_regularization(inputs, outputs)
                loss += 0.05 * topological_loss  # Weight for topological regularization
            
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

    def topological_regularization(self, inputs, outputs):
        """Regularize based on local topological structure"""
        topological_loss = 0.0
        
        # Extract embeddings for topological analysis
        with torch.no_grad():
            embeddings = self.extract_embeddings(inputs)
        
        # Compute current batch topology
        batch_topology = self.topological_analyzer.compute_persistent_homology(
            embeddings.cpu().numpy()
        )
        
        # Compare with local topology and penalize large deviations
        if 'betti_numbers' in self.local_topology and 'betti_numbers' in batch_topology:
            betti_diff = np.abs(
                np.array(self.local_topology['betti_numbers']) - 
                np.array(batch_topology['betti_numbers'])
            ).sum()
            topological_loss += float(betti_diff)
        
        return topological_loss

    def compute_topological_features(self):
        """Compute topological features from local data"""
        print(f"🔍 Client {self.client_id} computing topological features...")
        
        # Extract embeddings from training data
        all_embeddings = []
        all_labels = []
        
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in self.train_loader:
                inputs = inputs.to(self.device)
                embeddings = self.extract_embeddings(inputs)
                all_embeddings.extend(embeddings.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        all_embeddings = np.array(all_embeddings)
        all_labels = np.array(all_labels)
        
        # Compute persistent homology
        topology = self.topological_analyzer.compute_persistent_homology(all_embeddings)
        
        # Add label information for class-specific topology
        class_topologies = {}
        for class_id in np.unique(all_labels):
            class_embeddings = all_embeddings[all_labels == class_id]
            if len(class_embeddings) > 10:  # Minimum samples for topology
                class_topology = self.topological_analyzer.compute_persistent_homology(class_embeddings)
                class_topologies[class_id] = class_topology
        
        topology['class_topologies'] = class_topologies
        topology['dataset_size'] = len(all_embeddings)
        topology['embedding_dim'] = all_embeddings.shape[1]
        
        # Store locally
        self.local_topology = topology
        
        print(f"✅ Client {self.client_id} computed topology: Betti={topology['betti_numbers']}")
        return topology

    def extract_embeddings(self, inputs):
        """Extract feature embeddings from the model"""
        self.model.eval()
        with torch.no_grad():
            # Use the model's feature extraction layers
            if hasattr(self.model, 'extract_features'):
                embeddings = self.model.extract_features(inputs)
            else:
                # Default: use the layer before the final classification
                if hasattr(self.model, 'resnet'):
                    # For ResNet-based models
                    x = self.model.resnet.conv1(inputs)
                    x = self.model.resnet.bn1(x)
                    x = self.model.resnet.relu(x)
                    x = self.model.resnet.maxpool(x)
                    x = self.model.resnet.layer1(x)
                    x = self.model.resnet.layer2(x)
                    x = self.model.resnet.layer3(x)
                    x = self.model.resnet.layer4(x)
                    x = self.model.resnet.avgpool(x)
                    embeddings = torch.flatten(x, 1)
                else:
                    # For CNN models, use the last conv layer
                    x = self.model.conv1(inputs)
                    x = self.model.pool(F.relu(x))
                    x = self.model.conv2(x)
                    x = self.model.pool(F.relu(x))
                    x = self.model.conv3(x)
                    x = self.model.pool(F.relu(x))
                    embeddings = x.view(x.size(0), -1)
            
            return embeddings

    def detect_anomalies(self, global_topology):
        """Detect topological anomalies indicating zero-day threats"""
        print(f"🔎 Client {self.client_id} running anomaly detection...")
        
        anomalies = []
        
        # Extract test embeddings
        test_embeddings = []
        test_labels = []
        
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)
                embeddings = self.extract_embeddings(inputs)
                test_embeddings.extend(embeddings.cpu().numpy())
                test_labels.extend(labels.numpy())
        
        test_embeddings = np.array(test_embeddings)
        test_labels = np.array(test_labels)
        
        # Compute test topology
        test_topology = self.topological_analyzer.compute_persistent_homology(test_embeddings)
        
        # Compare with global topology to detect anomalies
        anomaly_score = self.compute_topological_anomaly_score(test_topology, global_topology)
        
        # Identify specific anomalous samples
        anomalous_samples = self.identify_anomalous_samples(test_embeddings, global_topology)
        
        if anomaly_score > 0.5 or len(anomalous_samples) > 0:
            anomaly_info = {
                'anomaly_score': anomaly_score,
                'topological_evidence': self.generate_anomaly_evidence(test_topology, global_topology),
                'sample_indices': anomalous_samples,
                'test_set_size': len(test_embeddings)
            }
            anomalies.append(anomaly_info)
            
            self.anomaly_history.append({
                'timestamp': np.datetime64('now'),
                'score': anomaly_score,
                'samples_detected': len(anomalous_samples)
            })
        
        return anomalies

    def compute_topological_anomaly_score(self, test_topology, global_topology):
        """Compute anomaly score based on topological differences"""
        score = 0.0
        
        # Betti number differences
        if 'betti_numbers' in test_topology and 'betti_numbers' in global_topology:
            betti_diff = np.abs(
                np.array(test_topology['betti_numbers']) - 
                np.array(global_topology['betti_numbers'])
            ).sum()
            score += betti_diff / 10.0  # Normalize
        
        # Persistence entropy difference
        if 'persistence_entropy' in test_topology and 'persistence_entropy' in global_topology:
            entropy_diff = abs(test_topology['persistence_entropy'] - global_topology['persistence_entropy'])
            score += entropy_diff / 2.0
        
        # Wasserstein distance to reference
        if 'persistence_diagrams' in test_topology and 'persistence_diagrams' in global_topology:
            for dim in [0, 1, 2]:
                test_diagram = test_topology['persistence_diagrams'].get(f'dimension_{dim}', [])
                global_diagram = global_topology['persistence_diagrams'].get(f'dimension_{dim}', [])
                if test_diagram and global_diagram:
                    # Simplified Wasserstein distance calculation
                    wasserstein_dist = self.compute_wasserstein_distance(test_diagram, global_diagram)
                    score += wasserstein_dist / 5.0
        
        return min(1.0, score)  # Cap at 1.0

    def compute_wasserstein_distance(self, diagram1, diagram2):
        """Compute approximate Wasserstein distance between persistence diagrams"""
        if not diagram1 or not diagram2:
            return 0.0
        
        # Convert to numpy arrays
        d1 = np.array(diagram1)
        d2 = np.array(diagram2)
        
        # Simple approximation: average distance to nearest point
        distances = []
        for point1 in d1:
            min_dist = np.min(np.linalg.norm(point1 - d2, axis=1))
            distances.append(min_dist)
        
        return np.mean(distances) if distances else 0.0

    def identify_anomalous_samples(self, embeddings, global_topology):
        """Identify specific samples that are topologically anomalous"""
        anomalous_indices = []
        
        # Use distance to global topology manifold
        if 'reference_manifold' in global_topology:
            reference_manifold = global_topology['reference_manifold']
            for i, embedding in enumerate(embeddings):
                # Compute distance to reference manifold
                distance = self.compute_manifold_distance(embedding, reference_manifold)
                if distance > 2.0:  # Threshold for anomaly
                    anomalous_indices.append(i)
        
        return anomalous_indices

    def compute_manifold_distance(self, point, manifold_points):
        """Compute distance from point to manifold"""
        if len(manifold_points) == 0:
            return 0.0
        
        distances = np.linalg.norm(point - manifold_points, axis=1)
        return np.min(distances)

    def generate_anomaly_evidence(self, test_topology, global_topology):
        """Generate human-readable evidence for anomalies"""
        evidence = []
        
        if 'betti_numbers' in test_topology and 'betti_numbers' in global_topology:
            betti_diff = np.array(test_topology['betti_numbers']) - np.array(global_topology['betti_numbers'])
            if abs(betti_diff[0]) > 2:
                evidence.append(f"Connected components changed by {betti_diff[0]}")
            if abs(betti_diff[1]) > 1:
                evidence.append(f"Loop structures changed by {betti_diff[1]}")
        
        if 'persistence_entropy' in test_topology and 'persistence_entropy' in global_topology:
            entropy_diff = test_topology['persistence_entropy'] - global_topology['persistence_entropy']
            if abs(entropy_diff) > 0.5:
                evidence.append(f"Topological complexity changed significantly")
        
        return evidence if evidence else ["Subtle topological changes detected"]

    def validate(self, criterion):
        self.model.eval()
        correct, total, val_loss = 0, 0, 0.0
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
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
        self.model.eval()
        correct, total = 0, 0
        all_labels, all_preds = [], []
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())

        accuracy = 100 * correct / total
        precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

        print(f"Client {self.client_id} Test Accuracy: {accuracy:.2f}%")
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")
        
        self.plot_confusion_matrix(all_labels, all_preds)

    def plot_metrics(self, train_losses, val_losses, train_accuracies, val_accuracies):
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title(f"Topological Client {self.client_id} - Loss Curve")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label='Train Accuracy')
        plt.plot(val_accuracies, label='Validation Accuracy')
        plt.title(f"Topological Client {self.client_id} - Accuracy Curve")
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"client_{self.client_id}_topological_metrics.png")
        plt.close()

    def plot_confusion_matrix(self, true_labels, preds):
        cm = confusion_matrix(true_labels, preds)
        plt.figure(figsize=(6, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=np.unique(true_labels), 
                   yticklabels=np.unique(true_labels))
        plt.title(f"Topological Client {self.client_id} - Confusion Matrix")
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.savefig(f"client_{self.client_id}_topological_confusion_matrix.png")
        plt.close()

    def save_logs(self):
        log_df = pd.DataFrame(self.logs)
        log_df.to_csv(f"client_{self.client_id}_topological_training_log.csv", index=False)

    def send_update(self):
        return self.model.state_dict()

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