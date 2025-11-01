import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class TopologicalRegularization(nn.Module):
    """Topological regularization for neural networks"""
    def __init__(self, lambda_topo=0.01):
        super(TopologicalRegularization, self).__init__()
        self.lambda_topo = lambda_topo
        
    def forward(self, embeddings, reference_topology):
        """Compute topological regularization loss"""
        # This would implement the actual topological regularization
        # For now, return zero (placeholder implementation)
        return torch.tensor(0.0, device=embeddings.device)

def get_model(dataset_type, num_classes):
    if dataset_type == 'malimg':
        return get_image_model(num_classes)
    elif dataset_type == 'ember':
        return get_2d_cnn_model(num_classes)
    elif dataset_type == 'microsoftbig':
        return get_microsoftbig_model(num_classes)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

def get_image_model(num_classes):
    """ResNet18 for Malimg with topological features"""
    class TopologicalResNet(nn.Module):
        def __init__(self, num_classes):
            super(TopologicalResNet, self).__init__()
            self.resnet = models.resnet18(pretrained=True)
            
            # Modify first convolution for grayscale
            original_first_conv = self.resnet.conv1
            self.resnet.conv1 = nn.Conv2d(
                in_channels=1,
                out_channels=original_first_conv.out_channels,
                kernel_size=original_first_conv.kernel_size,
                stride=original_first_conv.stride,
                padding=original_first_conv.padding,
                bias=original_first_conv.bias
            )
            
            # Initialize weights for grayscale
            with torch.no_grad():
                self.resnet.conv1.weight.data = original_first_conv.weight.data.mean(dim=1, keepdim=True)
            
            # Topological regularization
            self.topo_regularizer = TopologicalRegularization()
            
            # Replace final layer
            self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
            
        def forward(self, x):
            return self.resnet(x)
            
        def extract_features(self, x):
            """Extract features for topological analysis"""
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)
            x = self.resnet.layer1(x)
            x = self.resnet.layer2(x)
            x = self.resnet.layer3(x)
            x = self.resnet.layer4(x)
            x = self.resnet.avgpool(x)
            return torch.flatten(x, 1)
            
    return TopologicalResNet(num_classes)

def get_microsoftbig_model(num_classes):
    """ResNet18 for MicrosoftBIG with topological features"""
    class MicrosoftBIGResNet(nn.Module):
        def __init__(self, num_classes):
            super(MicrosoftBIGResNet, self).__init__()
            self.resnet = models.resnet18(pretrained=True)
            
            # Modify first convolution for grayscale
            original_first_conv = self.resnet.conv1
            self.resnet.conv1 = nn.Conv2d(
                in_channels=1,
                out_channels=original_first_conv.out_channels,
                kernel_size=original_first_conv.kernel_size,
                stride=original_first_conv.stride,
                padding=original_first_conv.padding,
                bias=original_first_conv.bias
            )
            
            # Initialize weights for grayscale
            with torch.no_grad():
                self.resnet.conv1.weight.data = original_first_conv.weight.data.mean(dim=1, keepdim=True)
            
            # Topological regularization
            self.topo_regularizer = TopologicalRegularization()
            
            # Replace final layer
            self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
            
        def forward(self, x):
            return self.resnet(x)
            
        def extract_features(self, x):
            """Extract features for topological analysis"""
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)
            x = self.resnet.layer1(x)
            x = self.resnet.layer2(x)
            x = self.resnet.layer3(x)
            x = self.resnet.layer4(x)
            x = self.resnet.avgpool(x)
            return torch.flatten(x, 1)
            
    return MicrosoftBIGResNet(num_classes)

def get_2d_cnn_model(num_classes):
    """2D CNN for EMBER with topological features"""
    class TopologicalCNN2D(nn.Module):
        def __init__(self, num_classes):
            super(TopologicalCNN2D, self).__init__()
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
            
            # Calculate flattened size
            self.flattened_size = self._get_flattened_size()
            
            # Topological regularization
            self.topo_regularizer = TopologicalRegularization()
            
            # Fully connected layers
            self.fc1 = nn.Linear(self.flattened_size, 512)
            self.dropout = nn.Dropout(0.5)
            self.fc2 = nn.Linear(512, num_classes)

        def _get_flattened_size(self):
            with torch.no_grad():
                dummy_input = torch.zeros(1, 1, 49, 49)
                x = self.pool(F.relu(self.conv1(dummy_input)))
                x = self.pool(F.relu(self.conv2(x)))
                x = self.pool(F.relu(self.conv3(x)))
                return x.view(1, -1).shape[1]

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = self.pool(F.relu(self.conv3(x)))
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            return x
            
        def extract_features(self, x):
            """Extract features for topological analysis"""
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = self.pool(F.relu(self.conv3(x)))
            return x.view(x.size(0), -1)
            
    return TopologicalCNN2D(num_classes)