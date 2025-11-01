import torch
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import torch.nn.functional as F

class RuleExtractor:
    def __init__(self):
        self.feature_names = self._initialize_feature_names()
    
    def extract_feature_rules(self, model, dataloader, dataset_type):
        """Extract rules based on feature importance"""
        rules = []
        
        # Use model activations to identify important features
        important_features = self._analyze_feature_importance(model, dataloader)
        
        for feature, importance in important_features[:10]:  # Top 10 features
            rule = {
                'rule_type': 'feature_presence',
                'feature': feature,
                'importance': importance,
                'confidence': min(importance * 2, 1.0),  # Scale to 0-1
                'support': len(dataloader.dataset),
                'description': f"IF {feature} present THEN indicative of specific class"
            }
            rules.append(rule)
        
        return rules
    
    def _analyze_feature_importance(self, model, dataloader):
        """Analyze which features are most important for predictions"""
        model.eval()
        activations = []
        predictions = []
        
        with torch.no_grad():
            for inputs, labels in dataloader:
                outputs = model(inputs)
                activations.append(outputs.cpu().numpy())
                predictions.append(torch.argmax(outputs, dim=1).cpu().numpy())
        
        # Simple feature importance based on output variance
        all_activations = np.vstack(activations)
        feature_importance = np.std(all_activations, axis=0)
        
        # Create feature names based on importance ranking
        important_features = []
        for i, importance in enumerate(feature_importance):
            important_features.append((f'feature_{i}', importance))
        
        return sorted(important_features, key=lambda x: x[1], reverse=True)
    
    def extract_relationship_rules(self, model, dataloader):
        """Extract rules about class relationships"""
        rules = []
        
        # Analyze class co-occurrence and exclusivity
        model.eval()
        all_predictions = []
        
        with torch.no_grad():
            for inputs, labels in dataloader:
                outputs = model(inputs)
                predictions = torch.argmax(outputs, dim=1)
                all_predictions.extend(predictions.cpu().numpy())
        
        # Simple rule: if a sample is confidently in one class, it's unlikely in others
        # This is a simplified implementation
        rule = {
            'rule_type': 'class_exclusion',
            'description': 'High confidence in one class excludes others',
            'confidence': 0.8,
            'support': len(all_predictions)
        }
        rules.append(rule)
        
        return rules