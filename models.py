import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class NeuroSymbolicLayer(nn.Module):
    """Enhanced neural layer with symbolic reasoning capabilities"""
    def __init__(self, in_features, out_features, num_symbolic_rules=0):
        super(NeuroSymbolicLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.symbolic_weights = nn.Parameter(torch.zeros(num_symbolic_rules, out_features))
        self.symbolic_bias = nn.Parameter(torch.zeros(out_features))
        self.num_symbolic_rules = num_symbolic_rules
        
    def forward(self, x, symbolic_inputs=None):
        neural_output = self.linear(x)
        
        if symbolic_inputs is not None and self.num_symbolic_rules > 0:
            symbolic_contribution = torch.matmul(symbolic_inputs, self.symbolic_weights) + self.symbolic_bias
            neural_output = neural_output + symbolic_contribution
            
        return neural_output

class SymbolicAttention(nn.Module):
    """Attention mechanism for symbolic rule integration"""
    def __init__(self, hidden_size):
        super(SymbolicAttention, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=8)
        self.rule_projection = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, neural_features, symbolic_rules):
        # Project symbolic rules to same space as neural features
        projected_rules = self.rule_projection(symbolic_rules)
        
        # Apply attention between neural features and symbolic rules
        attended_features, attention_weights = self.attention(
            neural_features.unsqueeze(1), 
            projected_rules.unsqueeze(1), 
            projected_rules.unsqueeze(1)
        )
        
        return attended_features.squeeze(1), attention_weights

def get_model(dataset_type, num_classes, use_neurosymbolic=True):
    if dataset_type == 'malimg':
        return get_image_model(num_classes, use_neurosymbolic)
    elif dataset_type == 'ember':
        return get_2d_cnn_model(num_classes, use_neurosymbolic)
    elif dataset_type == 'microsoftbig':
        return get_microsoftbig_model(num_classes, use_neurosymbolic)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

def get_image_model(num_classes, use_neurosymbolic=True):
    """Modified ResNet18 for grayscale Malimg images with neuro-symbolic enhancements"""
    
    class NeuroSymbolicResNet(nn.Module):
        def __init__(self, num_classes, use_neurosymbolic=True):
            super(NeuroSymbolicResNet, self).__init__()
            self.use_neurosymbolic = use_neurosymbolic
            
            # Base ResNet18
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
            
            # Neuro-symbolic components
            if self.use_neurosymbolic:
                self.symbolic_attention = SymbolicAttention(512)  # ResNet18 feature size
                self.rule_embedding = nn.Embedding(100, 512)  # Embedding for symbolic rules
                self.feature_fusion = nn.Linear(512 * 2, 512)
                
            # Replace final layer
            self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
            
            # Symbolic rule storage (non-trainable)
            self.register_buffer('symbolic_rules', torch.zeros(0, 512))
            self.symbolic_rule_count = 0
            
        def add_symbolic_rule(self, rule_embedding):
            """Add a symbolic rule embedding to the model"""
            if not self.use_neurosymbolic:
                return
                
            rule_embedding = rule_embedding.detach().to(self.symbolic_rules.device)
            self.symbolic_rules = torch.cat([self.symbolic_rules, rule_embedding.unsqueeze(0)], dim=0)
            self.symbolic_rule_count += 1
            
        def clear_symbolic_rules(self):
            """Clear all symbolic rules"""
            self.symbolic_rules = torch.zeros(0, 512).to(self.symbolic_rules.device)
            self.symbolic_rule_count = 0
            
        def forward(self, x, symbolic_inputs=None):
            # Base ResNet forward pass
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)

            x = self.resnet.layer1(x)
            x = self.resnet.layer2(x)
            x = self.resnet.layer3(x)
            x = self.resnet.layer4(x)

            x = self.resnet.avgpool(x)
            features = torch.flatten(x, 1)
            
            # Neuro-symbolic integration
            if self.use_neurosymbolic and self.symbolic_rule_count > 0 and symbolic_inputs is not None:
                # Apply symbolic attention
                attended_features, attention_weights = self.symbolic_attention(
                    features, self.symbolic_rules
                )
                
                # Fuse neural and symbolic features
                fused_features = torch.cat([features, attended_features], dim=1)
                features = self.feature_fusion(fused_features)
                
                # Store attention weights for explanation generation
                self.attention_weights = attention_weights
            
            # Final classification
            x = self.resnet.fc(features)
            return x
            
        def get_feature_importance(self, x):
            """Extract feature importance for rule generation"""
            self.eval()
            with torch.no_grad():
                # Get intermediate features
                x = self.resnet.conv1(x)
                x = self.resnet.bn1(x)
                x = self.resnet.relu(x)
                x = self.resnet.maxpool(x)

                x = self.resnet.layer1(x)
                x = self.resnet.layer2(x)
                x = self.resnet.layer3(x)
                x = self.resnet.layer4(x)

                # Global average pooling to get feature importance
                feature_maps = x
                importance = F.adaptive_avg_pool2d(feature_maps, (1, 1)).squeeze()
                
            return importance.cpu().numpy()

    return NeuroSymbolicResNet(num_classes, use_neurosymbolic)

def get_microsoftbig_model(num_classes, use_neurosymbolic=True):
    """Modified ResNet18 for MicrosoftBIG with neuro-symbolic enhancements"""
    
    class MicrosoftBIGResNet(nn.Module):
        def __init__(self, num_classes, use_neurosymbolic=True):
            super(MicrosoftBIGResNet, self).__init__()
            self.use_neurosymbolic = use_neurosymbolic
            
            # Base ResNet18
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
            
            # Behavioral pattern recognition layers
            self.behavior_encoder = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128)
            )
            
            # Neuro-symbolic components for behavioral analysis
            if self.use_neurosymbolic:
                self.behavior_attention = SymbolicAttention(128)
                self.temporal_encoder = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
                
            # Final classification
            final_input_size = 512 + (128 if use_neurosymbolic else 0)
            self.resnet.fc = nn.Linear(final_input_size, num_classes)
            
        def forward(self, x, behavioral_sequences=None):
            # Base feature extraction
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)

            x = self.resnet.layer1(x)
            x = self.resnet.layer2(x)
            x = self.resnet.layer3(x)
            x = self.resnet.layer4(x)

            x = self.resnet.avgpool(x)
            base_features = torch.flatten(x, 1)
            
            # Behavioral analysis if sequences provided
            if self.use_neurosymbolic and behavioral_sequences is not None:
                behavioral_features = self.behavior_encoder(base_features)
                
                if hasattr(self, 'temporal_encoder'):
                    # Process temporal patterns
                    behavioral_features = behavioral_features.unsqueeze(1)
                    temporal_features, _ = self.temporal_encoder(behavioral_features)
                    behavioral_features = temporal_features.squeeze(1)
                
                # Combine base and behavioral features
                combined_features = torch.cat([base_features, behavioral_features], dim=1)
                x = self.resnet.fc(combined_features)
            else:
                x = self.resnet.fc(base_features)
                
            return x
            
        def extract_behavioral_patterns(self, x):
            """Extract behavioral patterns for rule generation"""
            self.eval()
            with torch.no_grad():
                # Get base features
                x = self.resnet.conv1(x)
                x = self.resnet.bn1(x)
                x = self.resnet.relu(x)
                x = self.resnet.maxpool(x)

                x = self.resnet.layer1(x)
                x = self.resnet.layer2(x)
                x = self.resnet.layer3(x)
                x = self.resnet.layer4(x)

                x = self.resnet.avgpool(x)
                features = torch.flatten(x, 1)
                
                # Encode behavioral patterns
                behavioral_patterns = self.behavior_encoder(features)
                
            return behavioral_patterns.cpu().numpy()

    return MicrosoftBIGResNet(num_classes, use_neurosymbolic)

def get_2d_cnn_model(num_classes, use_neurosymbolic=True):
    """2D CNN for EMBER features with neuro-symbolic enhancements"""
    
    class NeuroSymbolicCNN2D(nn.Module):
        def __init__(self, num_classes, use_neurosymbolic=True):
            super(NeuroSymbolicCNN2D, self).__init__()
            self.use_neurosymbolic = use_neurosymbolic
            
            # CNN layers for 2D feature maps (49x49 from 2381 features)
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
            
            # Calculate flattened size
            self.flattened_size = self._get_flattened_size()
            
            # Neuro-symbolic components
            if self.use_neurosymbolic:
                self.feature_importance = nn.Linear(self.flattened_size, 2381)  # EMBER feature count
                self.symbolic_gate = nn.Sequential(
                    nn.Linear(self.flattened_size, 512),
                    nn.ReLU(),
                    nn.Linear(512, 1),
                    nn.Sigmoid()
                )
                fusion_input_size = self.flattened_size + 512
            else:
                fusion_input_size = self.flattened_size
                
            # Fully connected layers
            self.fc1 = nn.Linear(fusion_input_size, 512)
            self.dropout = nn.Dropout(0.5)
            self.fc2 = nn.Linear(512, num_classes)
            
            # Symbolic rule storage
            self.symbolic_embeddings = nn.Parameter(torch.zeros(10, 512))  # Up to 10 rules
            self.rule_activations = nn.Parameter(torch.zeros(10))

        def _get_flattened_size(self):
            with torch.no_grad():
                dummy_input = torch.zeros(1, 1, 49, 49)
                x = self.pool(F.relu(self.conv1(dummy_input)))
                x = self.pool(F.relu(self.conv2(x)))
                x = self.pool(F.relu(self.conv3(x)))
                return x.view(1, -1).shape[1]

        def forward(self, x, symbolic_rules=None):
            # CNN feature extraction
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = self.pool(F.relu(self.conv3(x)))
            cnn_features = x.view(x.size(0), -1)
            
            # Neuro-symbolic integration
            if self.use_neurosymbolic:
                # Calculate feature importance
                feature_importance = torch.sigmoid(self.feature_importance(cnn_features))
                
                # Symbolic rule application
                if symbolic_rules is not None and self.symbolic_embeddings.shape[0] > 0:
                    # Calculate rule activations
                    rule_similarity = F.cosine_similarity(
                        cnn_features.unsqueeze(1), 
                        self.symbolic_embeddings.unsqueeze(0), 
                        dim=2
                    )
                    rule_activations = rule_similarity * self.rule_activations
                    
                    # Apply symbolic gate
                    symbolic_gate = self.symbolic_gate(cnn_features)
                    symbolic_contribution = torch.matmul(rule_activations, self.symbolic_embeddings)
                    symbolic_contribution = symbolic_gate * symbolic_contribution
                    
                    # Combine features
                    combined_features = torch.cat([cnn_features, symbolic_contribution], dim=1)
                else:
                    combined_features = cnn_features
            else:
                combined_features = cnn_features
            
            # Final classification
            x = F.relu(self.fc1(combined_features))
            x = self.dropout(x)
            x = self.fc2(x)
            
            # Store for explanation generation
            if self.use_neurosymbolic:
                self.feature_importance_weights = feature_importance
                if symbolic_rules is not None:
                    self.rule_similarities = rule_similarity
                    
            return x

        def get_feature_importance(self, x):
            """Get importance scores for each EMBER feature"""
            self.eval()
            with torch.no_grad():
                # Forward pass to compute feature importance
                _ = self.forward(x)
                return self.feature_importance_weights.cpu().numpy()
                
        def add_symbolic_rule(self, rule_embedding, activation_weight=1.0):
            """Add a symbolic rule to the model"""
            if not self.use_neurosymbolic:
                return
                
            with torch.no_grad():
                # Add new rule embedding
                new_embeddings = torch.cat([
                    self.symbolic_embeddings, 
                    rule_embedding.unsqueeze(0)
                ], dim=0)
                
                new_activations = torch.cat([
                    self.rule_activations,
                    torch.tensor([activation_weight], device=self.rule_activations.device)
                ])
                
                self.symbolic_embeddings = nn.Parameter(new_embeddings)
                self.rule_activations = nn.Parameter(new_activations)

    return NeuroSymbolicCNN2D(num_classes, use_neurosymbolic)

class RuleEmbeddingNetwork(nn.Module):
    """Network for converting symbolic rules to neural embeddings"""
    def __init__(self, rule_dim=100, embedding_dim=512):
        super(RuleEmbeddingNetwork, self).__init__()
        self.rule_encoder = nn.Sequential(
            nn.Linear(rule_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim),
            nn.Tanh()
        )
        
    def forward(self, rule_features):
        return self.rule_encoder(rule_features)

class ExplanationGenerator(nn.Module):
    """Neural network for generating explanations"""
    def __init__(self, feature_dim, num_classes, vocab_size=1000):
        super(ExplanationGenerator, self).__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        self.explanation_encoder = nn.Sequential(
            nn.Linear(feature_dim + num_classes, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        
        self.attention = nn.MultiheadAttention(256, num_heads=8)
        self.explanation_decoder = nn.Linear(256, vocab_size)
        
    def forward(self, features, predictions, rule_embeddings=None):
        # Encode features and predictions
        encoded = self.explanation_encoder(
            torch.cat([features, F.softmax(predictions, dim=1)], dim=1)
        )
        
        # Apply attention if rule embeddings provided
        if rule_embeddings is not None:
            attended, _ = self.attention(
                encoded.unsqueeze(1),
                rule_embeddings.unsqueeze(1),
                rule_embeddings.unsqueeze(1)
            )
            encoded = attended.squeeze(1)
            
        # Generate explanation logits
        explanation_logits = self.explanation_decoder(encoded)
        return explanation_logits

# Utility functions for model management
def save_model_with_rules(model, filepath, rules_metadata=None):
    """Save model along with symbolic rules metadata"""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'symbolic_rules_metadata': rules_metadata or {},
        'model_config': {
            'num_classes': getattr(model, 'num_classes', None),
            'use_neurosymbolic': getattr(model, 'use_neurosymbolic', True)
        }
    }
    torch.save(checkpoint, filepath)

def load_model_with_rules(model, filepath):
    """Load model along with symbolic rules"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint.get('symbolic_rules_metadata', {})

def count_learnable_parameters(model):
    """Count learnable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Test the models
if __name__ == "__main__":
    # Test each model type
    print("Testing Neuro-Symbolic Models...")
    
    # Test Malimg model
    malimg_model = get_image_model(25)
    print(f"Malimg model parameters: {count_learnable_parameters(malimg_model):,}")
    
    # Test EMBER model  
    ember_model = get_2d_cnn_model(2)
    print(f"EMBER model parameters: {count_learnable_parameters(ember_model):,}")
    
    # Test MicrosoftBIG model
    big_model = get_microsoftbig_model(9)
    print(f"MicrosoftBIG model parameters: {count_learnable_parameters(big_model):,}")
    
    print("All models created successfully!")