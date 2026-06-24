"""
Separation and Cluster Loss for Learnable Image Prototypes

This module implements:
1. Separation Loss: Encourages prototypes from different classes to be far apart
2. Cluster Loss: Encourages prototypes from the same class to be close together
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparationClusterLoss(nn.Module):
    """
    Diversity loss combining separation and cluster objectives for learnable prototypes.
    
    Separation Loss: Maximizes distance between prototypes of different classes
    Cluster Loss: Minimizes distance between prototypes of the same class
    """
    
    def __init__(
        self,
        num_prototypes_per_class: int = 6,  # Total prototypes per class (3 text + 3 learnable)
        num_text_prototypes_per_class: int = 3,  # Text prototypes per class
        separation_weight: float = 1.0,
        cluster_weight: float = 1.0,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.num_prototypes_per_class = num_prototypes_per_class
        self.num_text_prototypes_per_class = num_text_prototypes_per_class
        self.num_learnable_prototypes_per_class = num_prototypes_per_class - num_text_prototypes_per_class
        self.separation_weight = separation_weight
        self.cluster_weight = cluster_weight
        self.temperature = temperature
        
    def forward(self, prototypes: torch.Tensor, num_classes: int):
        """
        Compute separation and cluster loss for learnable image prototypes.
        
        Args:
            prototypes: [total_prototypes, feature_dim] - All prototypes (text + learnable)
                       Order: [text_0, learnable_0, text_1, learnable_1, ...]
            num_classes: Number of classes
            
        Returns:
            loss: Combined separation and cluster loss
        """
        # Normalize prototypes
        prototypes = F.normalize(prototypes, dim=-1)
        
        # Extract only learnable image prototypes (skip text prototypes)
        # For each class, we have: [text_0, learnable_0, text_1, learnable_1, text_2, learnable_2]
        # We want to extract: [learnable_0, learnable_1, learnable_2] for each class
        learnable_prototypes = []
        for c in range(num_classes):
            class_start_idx = c * self.num_prototypes_per_class
            # Extract learnable prototypes for this class (indices 1, 3, 5)
            for i in range(self.num_learnable_prototypes_per_class):
                proto_idx = class_start_idx + (i * 2) + 1  # +1 to skip text prototype
                learnable_prototypes.append(prototypes[proto_idx])
        
        learnable_prototypes = torch.stack(learnable_prototypes, dim=0)  # [num_classes * num_learnable_per_class, dim]
        learnable_prototypes = F.normalize(learnable_prototypes, dim=-1)
        
        # Reshape to [num_classes, num_learnable_prototypes_per_class, feature_dim]
        learnable_prototypes = learnable_prototypes.view(
            num_classes, self.num_learnable_prototypes_per_class, -1
        )
        
        # ========== CLUSTER LOSS ==========
        # Encourage prototypes within the same class to be close together
        cluster_loss = 0.0
        for c in range(num_classes):
            class_prototypes = learnable_prototypes[c]  # [num_learnable_per_class, dim]
            
            # Compute pairwise similarities within class
            # Similarity matrix: [num_learnable_per_class, num_learnable_per_class]
            sim_matrix = class_prototypes @ class_prototypes.t()
            
            # We want high similarity (close to 1) between prototypes of the same class
            # Loss = negative of average similarity (we want to maximize similarity)
            # Exclude diagonal (self-similarity)
            mask = torch.eye(sim_matrix.size(0), device=sim_matrix.device, dtype=torch.bool)
            off_diagonal = sim_matrix[~mask].view(self.num_learnable_prototypes_per_class, 
                                                   self.num_learnable_prototypes_per_class - 1)
            
            # Average similarity should be high (close to 1)
            # Loss = 1 - average_similarity (minimize this)
            avg_similarity = off_diagonal.mean()
            cluster_loss += (1.0 - avg_similarity)
        
        cluster_loss = cluster_loss / num_classes
        
        # ========== SEPARATION LOSS ==========
        # Encourage prototypes from different classes to be far apart
        separation_loss = 0.0
        num_pairs = 0
        
        for c1 in range(num_classes):
            for c2 in range(c1 + 1, num_classes):
                prototypes_c1 = learnable_prototypes[c1]  # [num_learnable_per_class, dim]
                prototypes_c2 = learnable_prototypes[c2]  # [num_learnable_per_class, dim]
                
                # Compute all pairwise similarities between classes
                # [num_learnable_per_class, num_learnable_per_class]
                cross_class_sim = prototypes_c1 @ prototypes_c2.t()
                
                # We want low similarity (close to 0) between prototypes of different classes
                # Loss = average similarity (we want to minimize this)
                separation_loss += cross_class_sim.mean()
                num_pairs += 1
        
        if num_pairs > 0:
            separation_loss = separation_loss / num_pairs
        else:
            separation_loss = torch.tensor(0.0, device=prototypes.device)
        
        # ========== COMBINED LOSS ==========
        total_loss = (
            self.separation_weight * separation_loss +
            self.cluster_weight * cluster_loss
        )
        
        return {
            'total_loss': total_loss,
            'separation_loss': separation_loss,
            'cluster_loss': cluster_loss,
        }

