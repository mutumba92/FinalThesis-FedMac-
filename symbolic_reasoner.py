import numpy as np
from collections import defaultdict
import torch
import torch.nn.functional as F

class SymbolicReasoner:
    def __init__(self):
        self.rule_templates = self._initialize_rule_templates()
        
    def _initialize_rule_templates(self):
        return {
            'feature_presence': "IF {features} THEN {class}",
            'class_exclusion': "IF {class_a} THEN NOT {class_b}",
            'behavioral_sequence': "IF {behaviors} THEN {class}",
            'temporal_pattern': "IF {pattern} WITHIN {timeframe} THEN {class}"
        }
    
    def fuse_rules(self, rules):
        """Fuse multiple similar rules into a single consolidated rule"""
        if not rules:
            return []
            
        # Group by rule type and target
        rule_groups = defaultdict(list)
        for rule in rules:
            key = (rule['rule_type'], rule.get('target_class', 'unknown'))
            rule_groups[key].append(rule)
        
        fused_rules = []
        for (rule_type, target_class), rule_list in rule_groups.items():
            if rule_type == 'feature_presence':
                fused_rule = self._fuse_feature_rules(rule_list, target_class)
            elif rule_type == 'class_exclusion':
                fused_rule = self._fuse_exclusion_rules(rule_list)
            else:
                fused_rule = self._fuse_generic_rules(rule_list)
            
            if fused_rule:
                fused_rules.append(fused_rule)
        
        return fused_rules
    
    def _fuse_feature_rules(self, rules, target_class):
        """Fuse feature presence rules"""
        all_features = []
        total_confidence = 0
        total_support = 0
        sources = set()
        
        for rule in rules:
            all_features.extend(rule.get('features', []))
            total_confidence += rule.get('confidence', 0)
            total_support += rule.get('support', 0)
            sources.add(rule.get('source_client', 'unknown'))
        
        # Remove duplicates and keep most frequent features
        feature_counts = defaultdict(int)
        for feature in all_features:
            feature_counts[feature] += 1
        
        # Keep features that appear in at least 30% of rules
        threshold = len(rules) * 0.3
        consolidated_features = [feature for feature, count in feature_counts.items() 
                               if count >= threshold]
        
        if not consolidated_features:
            return None
            
        return {
            'rule_type': 'feature_presence',
            'features': consolidated_features,
            'target_class': target_class,
            'confidence': total_confidence / len(rules),
            'support': total_support,
            'sources': list(sources),
            'fused_from': len(rules),
            'description': f"IF features {consolidated_features} THEN class {target_class}"
        }
    
    def _fuse_exclusion_rules(self, rules):
        """Fuse class exclusion rules"""
        # Implementation for exclusion rule fusion
        pass
    
    def _fuse_generic_rules(self, rules):
        """Fuse generic rules"""
        # Implementation for generic rule fusion
        pass
    
    def evaluate_rule_consistency(self, rules):
        """Check for contradictions in the rule set"""
        contradictions = []
        
        # Check for direct contradictions
        for i, rule1 in enumerate(rules):
            for j, rule2 in enumerate(rules[i+1:], i+1):
                if self._are_contradictory(rule1, rule2):
                    contradictions.append((rule1, rule2))
        
        return contradictions
    
    def _are_contradictory(self, rule1, rule2):
        """Check if two rules are contradictory"""
        # Implementation for contradiction detection
        return False