class ExplanationGenerator:
    def __init__(self):
        self.explanation_templates = {
            'rule_based': "Classified as {class} because {rules}",
            'neural_pattern': "Classified as {class} based on neural pattern similarity",
            'hybrid': "Classified as {class} because {rules} and neural patterns"
        }
    
    def generate_explanation(self, input_tensor, prediction, probability, local_rules, global_knowledge_base):
        """Generate explanation for a single prediction"""
        
        # Try rule-based explanation first
        rule_based_explanation = self._generate_rule_based_explanation(
            prediction, probability, local_rules, global_knowledge_base
        )
        
        if rule_based_explanation and rule_based_explanation['confidence'] > 0.7:
            return rule_based_explanation
        
        # Fall back to neural pattern explanation
        return self._generate_neural_explanation(prediction, probability)
    
    def _generate_rule_based_explanation(self, prediction, probability, local_rules, global_knowledge_base):
        """Generate explanation based on symbolic rules"""
        applicable_rules = []
        
        # Check local rules
        for rule in local_rules:
            if self._is_rule_applicable(rule, prediction, probability):
                applicable_rules.append(rule)
        
        # Check global rules
        for round_key, rules in global_knowledge_base.items():
            for rule in rules:
                if self._is_rule_applicable(rule, prediction, probability):
                    applicable_rules.append(rule)
        
        if applicable_rules:
            # Use the highest confidence rule
            best_rule = max(applicable_rules, key=lambda x: x.get('confidence', 0))
            
            return {
                'explanation_type': 'rule_based',
                'prediction': prediction.item(),
                'confidence': probability[prediction].item(),
                'rule_used': best_rule,
                'description': f"Classified as {prediction.item()} because {best_rule.get('description', 'rule matched')}",
                'rule_confidence': best_rule.get('confidence', 0)
            }
        
        return None
    
    def _is_rule_applicable(self, rule, prediction, probability):
        """Check if a rule is applicable to the current prediction"""
        if rule['rule_type'] == 'feature_presence':
            return rule.get('target_class', -1) == prediction.item()
        return False
    
    def _generate_neural_explanation(self, prediction, probability):
        """Generate explanation based on neural network patterns"""
        return {
            'explanation_type': 'neural_pattern',
            'prediction': prediction.item(),
            'confidence': probability[prediction].item(),
            'description': f"Classified as {prediction.item()} based on neural pattern recognition",
            'top_features': ['pattern_similarity', 'activation_strength']
        }