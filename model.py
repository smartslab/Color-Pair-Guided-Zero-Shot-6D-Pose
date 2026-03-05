
import os
import numpy as np
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

class SelfAttentionPooling(nn.Module):
    """
    Self-Attention Pooling layer.
    This layer learns to assign an importance weight to each point's feature
    and computes a weighted average of all features.
    """
    def __init__(self, input_dim):
        super(SelfAttentionPooling, self).__init__()
        # A small MLP to compute the attention scores
        self.attention_net = nn.Sequential(
            nn.Conv1d(input_dim, 128, 1),
            nn.ReLU(),
            nn.Conv1d(128, 1, 1)
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input features of shape (B, D, N),
                              where B is batch size, D is feature dimension,
                              and N is number of points.
        Returns:
            torch.Tensor: Aggregated global feature of shape (B, D).
        """
        # 1. Compute attention scores for each point
        # Input: (B, D, N) -> AttentionNet -> (B, 1, N)
        attention_scores = self.attention_net(x)

        # 2. Convert scores to weights using softmax
        # The softmax is applied over the N points dimension.
        # This makes the sum of weights for each sample in the batch equal to 1.
        attention_weights = F.softmax(attention_scores, dim=2)

        # 3. Compute the weighted average of features
        # x shape: (B, D, N)
        # attention_weights shape: (B, 1, N)
        # We need to multiply them element-wise. torch.mul does this.
        weighted_features = torch.mul(x, attention_weights)

        # 4. Sum up the weighted features to get the global feature vector
        # Sum over the N dimension.
        # (B, D, N) -> sum -> (B, D)
        global_feature = torch.sum(weighted_features, dim=2)

        return global_feature

class AttentionDGCNNRotationEstimator(nn.Module):
    """
    A modified DGCNN rotation estimator that replaces Global Max Pooling
    with a Self-Attention Pooling layer to better aggregate point features.

    Input: (B, N, 7) -> Same as before
    Output: (B, 4) -> Same as before
    """
    def __init__(self, input_dim=7, k=8, emb_dims=128, dropout=0.1):
        super(AttentionDGCNNRotationEstimator, self).__init__()
        self.k = k

        # EdgeConv layers remain the same
        self.edgeconv1 = nn.Sequential(nn.Conv2d(2 * input_dim, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.edgeconv2 = nn.Sequential(nn.Conv2d(2 * 64, 128, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2))
        self.edgeconv3 = nn.Sequential(nn.Conv2d(2 * 128, emb_dims, 1, bias=False), nn.BatchNorm2d(emb_dims), nn.LeakyReLU(0.2))

        # The concatenated feature dimension
        concat_dim = 64 + 128 + emb_dims

        # ========================== MODIFICATION START ==========================
        # Replace Global Max Pooling with our new SelfAttentionPooling layer
        self.pooling_layer = SelfAttentionPooling(input_dim=concat_dim)
        # =========================== MODIFICATION END ===========================

        # The final MLP (regressor) remains the same
        self.linear1 = nn.Linear(concat_dim, 256, bias=False)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(256, 128, bias=False)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(p=dropout)
        self.linear3 = nn.Linear(128, 4)

    # knn and get_graph_feature methods are identical to the original model
    def knn(self, x):
        """Find the k-nearest neighbors for each point in the feature space."""
        inner = -2 * torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x**2, dim=1, keepdim=True)
        pairwise_distance = xx.transpose(2, 1) + xx + inner
        _, idx = pairwise_distance.topk(k=self.k, dim=-1, largest=False)
        return idx

    def get_graph_feature(self, x, idx):
        """Construct edge features [x_i, x_j - x_i] for EdgeConv."""
        batch_size, D, N = x.shape
        device = x.device
        idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * N
        idx_flat = (idx + idx_base).view(-1)
        x_flat = x.transpose(2, 1).contiguous().view(-1, D)
        neighbor_feature = x_flat[idx_flat, :].view(batch_size, N, self.k, D)
        x_i = x.transpose(2, 1).contiguous().view(batch_size, N, 1, D).repeat(1, 1, self.k, 1)
        feature = torch.cat((x_i, neighbor_feature - x_i), dim=3).permute(0, 3, 1, 2).contiguous()
        return feature

    def forward(self, x):
        """Model forward pass."""
        # Permute to (B, D, N) for convolutions
        x = x.permute(0, 2, 1).contiguous()

        # Feature extraction using EdgeConv layers
        out1 = self.edgeconv1(self.get_graph_feature(x, self.knn(x))).max(dim=-1, keepdim=False)[0]
        out2 = self.edgeconv2(self.get_graph_feature(out1, self.knn(out1))).max(dim=-1, keepdim=False)[0]
        out3 = self.edgeconv3(self.get_graph_feature(out2, self.knn(out2))).max(dim=-1, keepdim=False)[0]

        # Concatenate features from all layers
        # Resulting shape is (B, D_concat, N)
        per_point_features = torch.cat((out1, out2, out3), dim=1)

        # ========================== MODIFICATION START ==========================
        # Use Attention Pooling instead of Global Max Pooling
        # This aggregates the per-point features into a global feature vector
        # (B, D_concat, N) -> pooling -> (B, D_concat)
        global_feature = self.pooling_layer(per_point_features)
        # =========================== MODIFICATION END ===========================

        # Pass the global feature through the final MLP to get the quaternion
        out = F.leaky_relu(self.bn1(self.linear1(global_feature)), negative_slope=0.2)
        out = self.dropout1(out)
        out = F.leaky_relu(self.bn2(self.linear2(out)), negative_slope=0.2)
        out = self.dropout2(out)
        q = self.linear3(out)

        # Normalize the output to ensure it's a valid unit quaternion
        return F.normalize(q, p=2, dim=1)
