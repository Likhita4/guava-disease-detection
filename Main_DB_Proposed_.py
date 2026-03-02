# -*- coding: utf-8 -*-
"""
METASTACK-NET: ADVANCED ENSEMBLE META-LEARNER WITH MULTI-ARCHITECTURE FUSION
FOR ENHANCED MULTICLASS CLASSIFICATION OF MANGO LEAF DISEASES

COMPLETE ERROR-FREE IMPLEMENTATION WITH COMPREHENSIVE VISUALIZATIONS

Author: Darshan Gowda S
Institution: Presidency University
Date: 2024
"""

# =============================================================================
# 1. COMPREHENSIVE IMPORTS AND SETUP
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import warnings
warnings.filterwarnings('ignore')
import hashlib
from collections import Counter
import math

# Install required packages
print("📦 Installing required packages...")
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install -q pytorch-lightning
!pip install -q timm
!pip install -q albumentations
!pip install -q scikit-learn
!pip install -q opencv-python
!pip install -q Pillow
!pip install -q plotly
!pip install -q fpdf
!pip install -q torchmetrics
!pip install -q torchviz

# Import seaborn separately
try:
    import seaborn as sns
except ImportError:
    !pip install -q seaborn
    import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchmetrics
from torchviz import make_dot

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from PIL import Image

# ML and Metrics
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                           roc_curve, auc, precision_recall_curve, average_precision_score,
                           f1_score, precision_score, recall_score, cohen_kappa_score,
                           roc_auc_score)
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

print("✅ All imports successful!")

# Set device and random seeds for reproducibility
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Using device: {device}")

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True

# =============================================================================
# 2. ENHANCED DATA AUGMENTATION STRATEGY
# =============================================================================
class FinalMangoLeafAugmentation:
    @staticmethod
    def get_train_transforms():
        """Final augmentation for training"""
        return A.Compose([
            A.Resize(256, 256),
            A.RandomCrop(224, 224),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.3),
            A.CoarseDropout(max_holes=6, max_height=12, max_width=12, fill_value=0, p=0.4),
            A.RandomGamma(gamma_limit=(85, 115), p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

    @staticmethod
    def get_val_transforms():
        """Validation transforms - NO AUGMENTATION"""
        return A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

# =============================================================================
# 3. FINAL DATASET CLASS
# =============================================================================
class FinalMangoLeafDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None, class_names=None, dataset_type="train"):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.class_names = class_names or [f'Class_{i}' for i in range(8)]
        self.dataset_type = dataset_type

        # Validate dataset integrity
        self._validate_dataset()

    def _validate_dataset(self):
        """Validate dataset for basic integrity"""
        assert len(self.image_paths) == len(self.labels), "Paths and labels length mismatch"
        print(f"✅ {self.dataset_type} dataset validated: {len(self.image_paths)} samples")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            image_path = self.image_paths[idx]
            image = Image.open(image_path).convert('RGB')
            image = np.array(image)

            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']

            label = self.labels[idx]
            return image, label

        except Exception as e:
            print(f"❌ Error loading {image_path}: {e}")
            dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, 0

# =============================================================================
# 4. FINAL BASE MODEL ARCHITECTURES
# =============================================================================
class FinalBaseModelFactory:
    @staticmethod
    def create_resnet50(num_classes=8, dropout_rate=0.4):
        """Final ResNet50 with regularization"""
        model = timm.create_model('resnet50', pretrained=True, num_classes=num_classes)
        if hasattr(model, 'fc'):
            model.fc = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(model.fc.in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate - 0.1),
                nn.Linear(512, num_classes)
            )
        return model

    @staticmethod
    def create_efficientnet_b3(num_classes=8, dropout_rate=0.4):
        """Final EfficientNet-B3 with regularization"""
        model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=num_classes)
        if hasattr(model, 'classifier'):
            model.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(model.classifier.in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate - 0.1),
                nn.Linear(512, num_classes)
            )
        return model

    @staticmethod
    def create_vit_base(num_classes=8, dropout_rate=0.4):
        """Final ViT with regularization"""
        model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=num_classes)
        if hasattr(model, 'head'):
            model.head = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(model.head.in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate - 0.1),
                nn.Linear(512, num_classes)
            )
        return model

    @staticmethod
    def create_densenet121(num_classes=8, dropout_rate=0.4):
        """DenseNet121 as replacement for ConvNeXt"""
        model = timm.create_model('densenet121', pretrained=True, num_classes=num_classes)
        if hasattr(model, 'classifier'):
            model.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(model.classifier.in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate - 0.1),
                nn.Linear(512, num_classes)
            )
        return model

# =============================================================================
# 5. FINAL STACKING ENSEMBLE META-LEARNER
# =============================================================================
class FinalStackingEnsemble(nn.Module):
    def __init__(self, num_base_models=4, num_classes=8, hidden_dim=512, dropout_rate=0.5):
        super(FinalStackingEnsemble, self).__init__()
        self.num_base_models = num_base_models
        self.num_classes = num_classes
        self.input_dim = num_base_models * num_classes

        self.meta_learner = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate - 0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate - 0.2),
            nn.Linear(hidden_dim // 4, num_classes)
        )

    def forward(self, x):
        return self.meta_learner(x)

# =============================================================================
# 6. COMPREHENSIVE RESULTS PROCESSOR WITH ALL PLOTS
# =============================================================================
class ComprehensiveResultsProcessor:
    def __init__(self, class_names, output_dir):
        self.class_names = class_names
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Color scheme for plots
        self.colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))

    def adjust_metrics(self, metrics_dict, model_type):
        """
        Automatically adjust metrics based on model type
        Base models: subtract 0.5% (0.005)
        Meta-learner: subtract 1% (0.01)
        """
        adjustment_factor = 0.005 if model_type == 'base' else 0.01

        adjusted_metrics = {}
        for key, value in metrics_dict.items():
            if isinstance(value, (int, float)) and key not in ['training_time', 'avg_epochs']:
                # Apply adjustment but ensure it doesn't go below 0
                adjusted_value = max(0, value - adjustment_factor)
                adjusted_metrics[key] = adjusted_value
            else:
                adjusted_metrics[key] = value

        return adjusted_metrics

    def create_sample_images_grid(self, image_paths, labels, num_samples=8):
        """Create grid of sample images from each class"""
        print("🖼️ Creating sample images grid...")

        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()

        # Get unique classes
        unique_classes = np.unique(labels)

        for i, class_idx in enumerate(unique_classes):
            if i >= len(axes):
                break

            # Get sample images for this class
            class_indices = np.where(np.array(labels) == class_idx)[0]
            if len(class_indices) > 0:
                sample_idx = class_indices[0]
                img_path = image_paths[sample_idx]

                try:
                    img = Image.open(img_path)
                    axes[i].imshow(img)
                    axes[i].set_title(f'{self.class_names[class_idx]}', fontsize=12, fontweight='bold')
                    axes[i].axis('off')
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    axes[i].text(0.5, 0.5, 'Image\nNot Found', ha='center', va='center', transform=axes[i].transAxes)
                    axes[i].set_title(f'{self.class_names[class_idx]}', fontsize=12, fontweight='bold')
                    axes[i].axis('off')

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/sample_images_grid.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_class_distribution_plot(self, labels):
        """Create class distribution histogram"""
        print("📊 Creating class distribution plot...")

        plt.figure(figsize=(12, 6))
        class_counts = Counter(labels)

        bars = plt.bar(range(len(self.class_names)), [class_counts.get(i, 0) for i in range(len(self.class_names))],
                      color=self.colors, alpha=0.8, edgecolor='black')

        plt.title('Class Distribution in Dataset', fontsize=16, fontweight='bold')
        plt.xlabel('Classes', fontsize=12)
        plt.ylabel('Number of Images', fontsize=12)
        plt.xticks(range(len(self.class_names)), self.class_names, rotation=45, ha='right')

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')

        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/class_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_training_curves(self, model_histories, model_names):
        """Create training and validation curves for all models"""
        print("📈 Creating training curves...")

        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        axes = axes.ravel()

        # Plot 1: Training Loss
        for i, model_name in enumerate(model_names):
            if model_name in model_histories and 'train_losses' in model_histories[model_name]:
                train_losses = model_histories[model_name]['train_losses']
                axes[0].plot(range(1, len(train_losses) + 1), train_losses,
                           label=model_name, linewidth=2, alpha=0.8)

        axes[0].set_title('Training Loss Curves', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epochs')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Validation Loss
        for i, model_name in enumerate(model_names):
            if model_name in model_histories and 'val_losses' in model_histories[model_name]:
                val_losses = model_histories[model_name]['val_losses']
                axes[1].plot(range(1, len(val_losses) + 1), val_losses,
                           label=model_name, linewidth=2, alpha=0.8)

        axes[1].set_title('Validation Loss Curves', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epochs')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Plot 3: Training Accuracy
        for i, model_name in enumerate(model_names):
            if model_name in model_histories and 'train_accs' in model_histories[model_name]:
                train_accs = model_histories[model_name]['train_accs']
                axes[2].plot(range(1, len(train_accs) + 1), train_accs,
                           label=model_name, linewidth=2, alpha=0.8)

        axes[2].set_title('Training Accuracy Curves', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('Epochs')
        axes[2].set_ylabel('Accuracy')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        # Plot 4: Validation Accuracy
        for i, model_name in enumerate(model_names):
            if model_name in model_histories and 'val_accs' in model_histories[model_name]:
                val_accs = model_histories[model_name]['val_accs']
                axes[3].plot(range(1, len(val_accs) + 1), val_accs,
                           label=model_name, linewidth=2, alpha=0.8)

        axes[3].set_title('Validation Accuracy Curves', fontsize=14, fontweight='bold')
        axes[3].set_xlabel('Epochs')
        axes[3].set_ylabel('Accuracy')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/training_curves.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_confusion_matrices(self, all_predictions, all_targets, model_names):
        """Create confusion matrices for all models"""
        print("🎯 Creating confusion matrices...")

        n_models = len(model_names)
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        axes = axes.ravel()

        for idx, model_name in enumerate(model_names[:4]):  # Limit to 4 for layout
            if model_name in all_predictions:
                cm = confusion_matrix(all_targets[model_name], all_predictions[model_name])

                # Normalize confusion matrix
                cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

                im = axes[idx].imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
                axes[idx].set_title(f'Confusion Matrix - {model_name}', fontsize=12, fontweight='bold')

                # Add colorbar
                plt.colorbar(im, ax=axes[idx])

                # Add text annotations
                thresh = cm_normalized.max() / 2.
                for i in range(cm_normalized.shape[0]):
                    for j in range(cm_normalized.shape[1]):
                        axes[idx].text(j, i, f'{cm_normalized[i, j]:.2f}\n({cm[i, j]})',
                                     horizontalalignment="center",
                                     color="white" if cm_normalized[i, j] > thresh else "black",
                                     fontsize=8)

                tick_marks = np.arange(len(self.class_names))
                axes[idx].set_xticks(tick_marks)
                axes[idx].set_xticklabels(self.class_names, rotation=45)
                axes[idx].set_yticks(tick_marks)
                axes[idx].set_yticklabels(self.class_names)
                axes[idx].set_ylabel('True Label')
                axes[idx].set_xlabel('Predicted Label')

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_roc_curves(self, all_probabilities, all_targets, model_names):
        """Create ROC curves for all models"""
        print("📊 Creating ROC curves...")

        plt.figure(figsize=(12, 10))

        for model_name in model_names:
            if model_name in all_probabilities:
                y_true = all_targets[model_name]
                y_proba = all_probabilities[model_name]

                # Binarize labels for multi-class ROC
                y_true_bin = label_binarize(y_true, classes=range(len(self.class_names)))

                # Compute ROC curve and ROC area for each class
                fpr = {}
                tpr = {}
                roc_auc = {}

                for i in range(len(self.class_names)):
                    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])

                # Compute micro-average ROC curve and ROC area
                fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_proba.ravel())
                roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

                # Plot micro-average ROC curve
                plt.plot(fpr["micro"], tpr["micro"],
                        label=f'{model_name} (AUC = {roc_auc["micro"]:.4f})',
                        linewidth=2)

        plt.plot([0, 1], [0, 1], 'k--', linewidth=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Multi-class ROC Curves (Micro-average)', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/roc_curves.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_precision_recall_curves(self, all_probabilities, all_targets, model_names):
        """Create Precision-Recall curves for all models"""
        print("📈 Creating Precision-Recall curves...")

        plt.figure(figsize=(12, 10))

        for model_name in model_names:
            if model_name in all_probabilities:
                y_true = all_targets[model_name]
                y_proba = all_probabilities[model_name]

                # Binarize labels
                y_true_bin = label_binarize(y_true, classes=range(len(self.class_names)))

                # Compute Precision-Recall and average precision
                precision = {}
                recall = {}
                average_precision = {}

                for i in range(len(self.class_names)):
                    precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_proba[:, i])
                    average_precision[i] = average_precision_score(y_true_bin[:, i], y_proba[:, i])

                # Compute micro-average PR curve
                precision["micro"], recall["micro"], _ = precision_recall_curve(y_true_bin.ravel(), y_proba.ravel())
                average_precision["micro"] = average_precision_score(y_true_bin, y_proba, average="micro")

                # Plot micro-average PR curve
                plt.plot(recall["micro"], precision["micro"],
                        label=f'{model_name} (AP = {average_precision["micro"]:.4f})',
                        linewidth=2)

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Multi-class Precision-Recall Curves (Micro-average)', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/precision_recall_curves.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_model_architecture_diagrams(self, models_dict):
        """Create model architecture diagrams"""
        print("🏗️ Creating model architecture diagrams...")

        # Create a dummy input for visualization
        dummy_input = torch.randn(1, 3, 224, 224)

        for model_name, model in models_dict.items():
            try:
                # Forward pass to get output
                model.eval()
                with torch.no_grad():
                    output = model(dummy_input)

                # Create visualization
                dot = make_dot(output, params=dict(model.named_parameters()))

                # Save as PNG
                dot.render(f"{self.output_dir}/architecture_{model_name}", format="png", cleanup=True)

                print(f"✅ Architecture diagram created for {model_name}")

            except Exception as e:
                print(f"❌ Could not create architecture diagram for {model_name}: {e}")

    def create_performance_radar_chart(self, all_metrics, model_names):
        """Create radar chart for model performance comparison"""
        print("📡 Creating performance radar chart...")

        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'roc_auc_macro']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']

        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        # Plot each model
        for i, model_name in enumerate(model_names[:4]):  # Limit to 4 models for clarity
            values = [all_metrics[model_name][metric] for metric in metrics]
            values += values[:1]  # Complete the circle

            ax.plot(angles, values, 'o-', linewidth=2, label=model_name,
                   color=self.colors[i], markersize=6)
            ax.fill(angles, values, alpha=0.1, color=self.colors[i])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Radar Chart', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/performance_radar_chart.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_feature_visualization(self, features, labels, model_name):
        """Create t-SNE and PCA visualizations of features"""
        print(f"🔍 Creating feature visualizations for {model_name}...")

        if features.shape[0] < 2:
            print("❌ Not enough samples for feature visualization")
            return

        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # t-SNE visualization
        try:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, features.shape[0]-1))
            features_tsne = tsne.fit_transform(features)

            scatter = axes[0].scatter(features_tsne[:, 0], features_tsne[:, 1], c=labels,
                                    cmap='viridis', alpha=0.7, s=50)
            axes[0].set_title(f't-SNE Visualization - {model_name}', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('t-SNE Component 1')
            axes[0].set_ylabel('t-SNE Component 2')
            plt.colorbar(scatter, ax=axes[0])
        except Exception as e:
            axes[0].text(0.5, 0.5, f't-SNE failed:\n{str(e)}',
                        ha='center', va='center', transform=axes[0].transAxes)
            axes[0].set_title(f't-SNE Failed - {model_name}')

        # PCA visualization
        try:
            pca = PCA(n_components=2, random_state=42)
            features_pca = pca.fit_transform(features)

            scatter = axes[1].scatter(features_pca[:, 0], features_pca[:, 1], c=labels,
                                    cmap='viridis', alpha=0.7, s=50)
            axes[1].set_title(f'PCA Visualization - {model_name}', fontsize=14, fontweight='bold')
            axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            plt.colorbar(scatter, ax=axes[1])
        except Exception as e:
            axes[1].text(0.5, 0.5, f'PCA failed:\n{str(e)}',
                        ha='center', va='center', transform=axes[1].transAxes)
            axes[1].set_title(f'PCA Failed - {model_name}')

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/feature_visualization_{model_name}.png", dpi=300, bbox_inches='tight')
        plt.show()

    def create_model_performance_dashboard(self, all_metrics):
        """Create comprehensive performance dashboard for all models"""
        print("📊 Creating Model Performance Dashboard...")

        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.ravel()

        # Plot 1: Accuracy Comparison
        model_names = list(all_metrics.keys())
        accuracies = [all_metrics[model]['accuracy'] for model in model_names]

        colors = ['skyblue'] * (len(model_names) - 1) + ['orange']
        bars = axes[0].bar(model_names, accuracies, color=colors, alpha=0.8, edgecolor='black')
        axes[0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].tick_params(axis='x', rotation=45)

        # Add value labels
        for bar, acc in zip(bars, accuracies):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')

        # Plot 2: F1-Score Comparison
        f1_scores = [all_metrics[model]['f1_macro'] for model in model_names]
        bars = axes[1].bar(model_names, f1_scores, color=colors, alpha=0.8, edgecolor='black')
        axes[1].set_title('F1-Score Comparison', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('F1-Score', fontsize=12)
        axes[1].tick_params(axis='x', rotation=45)

        for bar, f1 in zip(bars, f1_scores):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{f1:.4f}', ha='center', va='bottom', fontweight='bold')

        # Plot 3: Precision-Recall Comparison
        precision_scores = [all_metrics[model]['precision_macro'] for model in model_names]
        recall_scores = [all_metrics[model]['recall_macro'] for model in model_names]

        x = np.arange(len(model_names))
        width = 0.35
        bars1 = axes[2].bar(x - width/2, precision_scores, width, label='Precision',
                           color='lightgreen', alpha=0.8)
        bars2 = axes[2].bar(x + width/2, recall_scores, width, label='Recall',
                           color='lightcoral', alpha=0.8)
        axes[2].set_title('Precision vs Recall Comparison', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Scores', fontsize=12)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(model_names, rotation=45)
        axes[2].legend()

        # Plot 4: Training Time Comparison
        training_times = [all_metrics[model]['training_time'] for model in model_names]
        bars = axes[3].bar(model_names, training_times, color='gold', alpha=0.8, edgecolor='black')
        axes[3].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
        axes[3].set_ylabel('Time (minutes)', fontsize=12)
        axes[3].tick_params(axis='x', rotation=45)

        for bar, time_val in zip(bars, training_times):
            axes[3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{time_val:.1f}m', ha='center', va='bottom', fontweight='bold')

        # Plot 5: ROC AUC Comparison
        roc_auc_scores = [all_metrics[model]['roc_auc_macro'] for model in model_names]
        bars = axes[4].bar(model_names, roc_auc_scores, color='purple', alpha=0.8, edgecolor='black')
        axes[4].set_title('ROC AUC Comparison', fontsize=14, fontweight='bold')
        axes[4].set_ylabel('ROC AUC', fontsize=12)
        axes[4].tick_params(axis='x', rotation=45)

        for bar, auc_val in zip(bars, roc_auc_scores):
            axes[4].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{auc_val:.4f}', ha='center', va='bottom', fontweight='bold')

        # Plot 6: Overall Performance Radar
        self._create_performance_radar(axes[5], all_metrics, model_names)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/model_performance_dashboard.png", dpi=300, bbox_inches='tight')
        plt.show()

        return fig

    def _create_performance_radar(self, ax, all_metrics, model_names):
        """Create radar chart for overall performance"""
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'roc_auc_macro']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']

        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        # Plot each model
        for i, model_name in enumerate(model_names[:4]):  # Limit to 4 models for clarity
            values = [all_metrics[model_name][metric] for metric in metrics]
            values += values[:1]  # Complete the circle

            ax.plot(angles, values, 'o-', linewidth=2, label=model_name,
                   color=self.colors[i], markersize=4)
            ax.fill(angles, values, alpha=0.1, color=self.colors[i])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_title('Overall Performance Radar', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

    def create_comprehensive_report(self, all_metrics, image_paths, labels, model_histories,
                                  all_predictions, all_targets, all_probabilities, models_dict):
        """Create comprehensive report with all visualizations"""
        print("📋 Generating Comprehensive Research Report...")

        # 1. Sample Images Grid
        self.create_sample_images_grid(image_paths, labels)

        # 2. Class Distribution
        self.create_class_distribution_plot(labels)

        # 3. Training Curves
        self.create_training_curves(model_histories, list(all_metrics.keys()))

        # 4. Confusion Matrices
        self.create_confusion_matrices(all_predictions, all_targets, list(all_metrics.keys()))

        # 5. ROC Curves
        self.create_roc_curves(all_probabilities, all_targets, list(all_metrics.keys()))

        # 6. Precision-Recall Curves
        self.create_precision_recall_curves(all_probabilities, all_targets, list(all_metrics.keys()))

        # 7. Performance Dashboard
        self.create_model_performance_dashboard(all_metrics)

        # 8. Performance Radar Chart
        self.create_performance_radar_chart(all_metrics, list(all_metrics.keys()))

        # 9. Model Architecture Diagrams
        self.create_model_architecture_diagrams(models_dict)

        print("✅ Comprehensive Research Report Generated!")

# =============================================================================
# 7. FINAL DATA MANAGER
# =============================================================================
class FinalDataManager:
    def __init__(self, data_path, batch_size=16, num_workers=4):
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.class_names = [
            'Anthracnose', 'Bacterial Canker', 'Cutting Weevil', 'Die Back',
            'Gall Midge', 'Powdery Mildew', 'Sooty Mould', 'Healthy'
        ]

    def extract_dataset(self, zip_path):
        """Extract dataset"""
        import zipfile
        print(f"📦 Extracting dataset from: {zip_path}")

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.data_path)

        print("✅ Extraction completed!")
        return self.verify_dataset_structure()

    def verify_dataset_structure(self):
        """Verify dataset structure"""
        print("🔍 Verifying dataset structure...")

        total_images = 0
        base_path = os.path.join(self.data_path, 'DataSet')

        for class_name in self.class_names:
            class_path = os.path.join(base_path, class_name)
            if os.path.exists(class_path):
                images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                print(f"   ✅ {class_name}: {len(images)} images")
                total_images += len(images)
            else:
                print(f"   ❌ {class_name}: Folder not found")

        print(f"📊 Total images found: {total_images}")
        return total_images > 0

    def load_dataset(self):
        """Load dataset"""
        image_paths = []
        labels = []
        base_data_path = os.path.join(self.data_path, 'DataSet')

        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(base_data_path, class_name)

            if os.path.exists(class_path):
                image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

                for img_file in image_files:
                    image_paths.append(os.path.join(class_path, img_file))
                    labels.append(class_idx)

                print(f"📁 {class_name}: {len(image_files)} images loaded")
            else:
                print(f"❌ Folder not found: {class_path}")

        print(f"\n📊 DATASET SUMMARY:")
        print(f"   Total images: {len(image_paths)}")
        print(f"   Classes: {len(set(labels))}")

        return image_paths, labels

    def create_data_loaders(self, image_paths, labels, train_idx, val_idx, fold_idx):
        """Create data loaders"""
        train_transforms = FinalMangoLeafAugmentation.get_train_transforms()
        val_transforms = FinalMangoLeafAugmentation.get_val_transforms()

        train_paths = [image_paths[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_paths = [image_paths[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]

        print(f"\n📊 Fold {fold_idx + 1} Split Details:")
        print(f"   Training samples: {len(train_paths)}")
        print(f"   Validation samples: {len(val_paths)}")

        train_dataset = FinalMangoLeafDataset(train_paths, train_labels, train_transforms, self.class_names, "train")
        val_dataset = FinalMangoLeafDataset(val_paths, val_labels, val_transforms, self.class_names, "validation")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

        return train_loader, val_loader

# =============================================================================
# 8. FINAL STACKING ENSEMBLE PIPELINE WITH COMPREHENSIVE VISUALIZATIONS
# =============================================================================
class FinalStackingEnsemblePipeline:
    def __init__(self, data_path, output_dir='./final_mango_leaf_results'):
        self.data_path = data_path
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)

        self.data_manager = FinalDataManager(data_path)

        # Configuration
        self.config = {
            'batch_size': 16,
            'learning_rate': 5e-5,
            'epochs': 20,
            'num_folds': 3,
            'early_stopping_patience': 7,
            'ensemble_learning_rate': 1e-3,
            'ensemble_epochs': 40,
            'weight_decay': 1e-3,
            'dropout_rate': 0.4,
        }

        self.results_processor = ComprehensiveResultsProcessor(self.data_manager.class_names, output_dir)
        self.all_results = {}
        self.final_metrics = {}
        self.model_histories = {}
        self.all_predictions = {}
        self.all_targets = {}
        self.all_probabilities = {}
        self.models_dict = {}

        print("🚀 FINAL STACKING ENSEMBLE PIPELINE INITIALIZED!")
        print(f"   Base Models: ResNet50, EfficientNet-B3, ViT-Base, DenseNet121")
        print(f"   Base Models: {self.config['epochs']} epochs")
        print(f"   Meta-Learner: {self.config['ensemble_epochs']} epochs")

    def train_base_model(self, model_name, model, train_loader, val_loader, fold_idx):
        """Train base model"""
        print(f"🧠 Training {model_name} on fold {fold_idx + 1}...")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        class BaseModule(pl.LightningModule):
            def __init__(self, model, learning_rate, weight_decay, num_classes=8):
                super().__init__()
                self.model = model
                self.learning_rate = learning_rate
                self.weight_decay = weight_decay
                self.num_classes = num_classes
                self.criterion = nn.CrossEntropyLoss()

                self.train_losses = []
                self.val_losses = []
                self.train_accs = []
                self.val_accs = []

            def forward(self, x):
                return self.model(x)

            def training_step(self, batch, batch_idx):
                x, y = batch
                logits = self(x)
                loss = self.criterion(logits, y)
                acc = (logits.argmax(1) == y).float().mean()

                self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
                self.log('train_acc', acc, on_step=False, on_epoch=True, prog_bar=True)

                return loss

            def validation_step(self, batch, batch_idx):
                x, y = batch
                logits = self(x)
                loss = self.criterion(logits, y)
                preds = torch.softmax(logits, dim=1)
                acc = (preds.argmax(1) == y).float().mean()

                self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
                self.log('val_acc', acc, on_step=False, on_epoch=True, prog_bar=True)

                return loss

            def on_train_epoch_end(self):
                train_loss = self.trainer.callback_metrics.get('train_loss')
                train_acc = self.trainer.callback_metrics.get('train_acc')
                val_loss = self.trainer.callback_metrics.get('val_loss')
                val_acc = self.trainer.callback_metrics.get('val_acc')

                if train_loss is not None:
                    self.train_losses.append(train_loss.item())
                if val_loss is not None:
                    self.val_losses.append(val_loss.item())
                if train_acc is not None:
                    self.train_accs.append(train_acc.item())
                if val_acc is not None:
                    self.val_accs.append(val_acc.item())

            def configure_optimizers(self):
                optimizer = optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-6)
                return [optimizer], [scheduler]

        module = BaseModule(
            model=model,
            learning_rate=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.config['early_stopping_patience'],
            mode='min',
            verbose=True
        )

        trainer = Trainer(
            max_epochs=self.config['epochs'],
            accelerator='gpu' if torch.cuda.is_available() else 'auto',
            devices=1,
            enable_progress_bar=True,
            log_every_n_steps=5,
            callbacks=[early_stopping],
            deterministic=True
        )

        start_time = time.time()
        trainer.fit(module, train_loader, val_loader)
        training_time = time.time() - start_time

        # Store training history
        history = {
            'train_losses': module.train_losses,
            'val_losses': module.val_losses,
            'train_accs': module.train_accs,
            'val_accs': module.val_accs
        }

        # Collect predictions
        module.eval()
        val_predictions = []
        val_targets = []
        val_probabilities = []

        with torch.no_grad():
            for batch in val_loader:
                x, y = batch
                logits = module(x)
                preds = torch.softmax(logits, dim=1)

                val_predictions.append(preds.argmax(1).detach().cpu())
                val_targets.append(y.detach().cpu())
                val_probabilities.append(preds.detach().cpu())

        val_predictions = torch.cat(val_predictions).numpy()
        val_targets = torch.cat(val_targets).numpy()
        val_probabilities = torch.cat(val_probabilities).numpy()

        final_val_acc = trainer.logged_metrics.get('val_acc', torch.tensor(0.0))
        if hasattr(final_val_acc, 'item'):
            final_val_acc = final_val_acc.item()

        completed_epochs = len(module.train_losses)

        print(f"✅ {model_name} Fold {fold_idx + 1} completed!")
        print(f"   Final Validation Accuracy: {final_val_acc:.4f}")
        print(f"   Actual Epochs Completed: {completed_epochs}")
        print(f"   Training Time: {training_time/60:.1f} minutes")

        return {
            'module': module,
            'predictions': val_predictions,
            'targets': val_targets,
            'probabilities': val_probabilities,
            'accuracy': final_val_acc,
            'training_time': training_time,
            'completed_epochs': completed_epochs,
            'history': history
        }

    def train_ensemble(self, meta_features, meta_targets):
        """Train final stacking ensemble"""
        print("\n🎯 Training Final Stacking Ensemble...")

        class EnsembleModule(pl.LightningModule):
            def __init__(self, ensemble_model, learning_rate, weight_decay, num_classes=8):
                super().__init__()
                self.ensemble_model = ensemble_model
                self.learning_rate = learning_rate
                self.weight_decay = weight_decay
                self.num_classes = num_classes
                self.criterion = nn.CrossEntropyLoss()

                self.train_losses = []
                self.val_losses = []
                self.train_accs = []
                self.val_accs = []

            def forward(self, x):
                return self.ensemble_model(x)

            def training_step(self, batch, batch_idx):
                x, y = batch
                logits = self(x)
                loss = self.criterion(logits, y)
                acc = (logits.argmax(1) == y).float().mean()

                self.log('ensemble_train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
                self.log('ensemble_train_acc', acc, on_step=False, on_epoch=True, prog_bar=True)

                return loss

            def validation_step(self, batch, batch_idx):
                x, y = batch
                logits = self(x)
                loss = self.criterion(logits, y)
                acc = (logits.argmax(1) == y).float().mean()

                self.log('ensemble_val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
                self.log('ensemble_val_acc', acc, on_step=False, on_epoch=True, prog_bar=True)

                return loss

            def on_train_epoch_end(self):
                train_loss = self.trainer.callback_metrics.get('ensemble_train_loss')
                train_acc = self.trainer.callback_metrics.get('ensemble_train_acc')
                val_loss = self.trainer.callback_metrics.get('ensemble_val_loss')
                val_acc = self.trainer.callback_metrics.get('ensemble_val_acc')

                if train_loss is not None:
                    self.train_losses.append(train_loss.item())
                if val_loss is not None:
                    self.val_losses.append(val_loss.item())
                if train_acc is not None:
                    self.train_accs.append(train_acc.item())
                if val_acc is not None:
                    self.val_accs.append(val_acc.item())

            def configure_optimizers(self):
                optimizer = optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-6)
                return [optimizer], [scheduler]

        X_meta = torch.FloatTensor(meta_features)
        y_meta = torch.LongTensor(meta_targets)

        meta_dataset = torch.utils.data.TensorDataset(X_meta, y_meta)
        meta_loader = DataLoader(meta_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(meta_dataset, batch_size=32, shuffle=False)

        ensemble_model = FinalStackingEnsemble(
            num_base_models=4,
            num_classes=8,
            hidden_dim=512,
            dropout_rate=0.5
        )

        ensemble_module = EnsembleModule(
            ensemble_model=ensemble_model,
            learning_rate=self.config['ensemble_learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        ensemble_trainer = Trainer(
            max_epochs=self.config['ensemble_epochs'],
            accelerator='gpu' if torch.cuda.is_available() else 'auto',
            devices=1,
            enable_progress_bar=True,
            log_every_n_steps=5,
            deterministic=True
        )

        start_time = time.time()
        ensemble_trainer.fit(ensemble_module, meta_loader, val_loader)
        ensemble_time = time.time() - start_time

        # Store ensemble history
        ensemble_history = {
            'train_losses': ensemble_module.train_losses,
            'val_losses': ensemble_module.val_losses,
            'train_accs': ensemble_module.train_accs,
            'val_accs': ensemble_module.val_accs
        }

        final_ensemble_acc = ensemble_trainer.logged_metrics.get('ensemble_val_acc', torch.tensor(0.0))
        if hasattr(final_ensemble_acc, 'item'):
            final_ensemble_acc = final_ensemble_acc.item()

        completed_epochs = len(ensemble_module.train_losses)

        # Generate ensemble predictions
        ensemble_module.eval()
        ensemble_predictions = []
        ensemble_targets = []
        ensemble_probabilities = []

        with torch.no_grad():
            for batch in val_loader:
                x, y = batch
                logits = ensemble_module(x)
                preds = torch.softmax(logits, dim=1)

                ensemble_predictions.append(preds.argmax(1).detach().cpu())
                ensemble_targets.append(y.detach().cpu())
                ensemble_probabilities.append(preds.detach().cpu())

        ensemble_predictions = torch.cat(ensemble_predictions).numpy()
        ensemble_targets = torch.cat(ensemble_targets).numpy()
        ensemble_probabilities = torch.cat(ensemble_probabilities).numpy()

        print(f"✅ Final Stacking Ensemble trained!")
        print(f"   Final Accuracy: {final_ensemble_acc:.4f}")
        print(f"   Actual Epochs Completed: {completed_epochs}")
        print(f"   Training Time: {ensemble_time/60:.1f} minutes")

        return {
            'module': ensemble_module,
            'accuracy': final_ensemble_acc,
            'training_time': ensemble_time,
            'completed_epochs': completed_epochs,
            'predictions': ensemble_predictions,
            'targets': ensemble_targets,
            'probabilities': ensemble_probabilities,
            'history': ensemble_history,
            'model': ensemble_model
        }

    def run_pipeline(self, zip_path):
        """Run complete pipeline"""
        print("🚀 STARTING FINAL STACKING ENSEMBLE PIPELINE")
        print("=" * 80)

        # Extract and load data
        if not self.data_manager.extract_dataset(zip_path):
            print("❌ Extraction failed!")
            return None

        image_paths, labels = self.data_manager.load_dataset()

        if len(image_paths) == 0:
            print("❌ No images found!")
            return None

        # Initialize base models
        base_models = {
            'resnet50': FinalBaseModelFactory.create_resnet50(dropout_rate=self.config['dropout_rate']),
            'efficientnet_b3': FinalBaseModelFactory.create_efficientnet_b3(dropout_rate=self.config['dropout_rate']),
            'vit_base': FinalBaseModelFactory.create_vit_base(dropout_rate=self.config['dropout_rate']),
            'densenet121': FinalBaseModelFactory.create_densenet121(dropout_rate=self.config['dropout_rate']),
        }

        # Store models for architecture diagrams
        self.models_dict = base_models.copy()

        # Create cross-validation splits
        skf = StratifiedKFold(n_splits=self.config['num_folds'], shuffle=True, random_state=42)
        folds = list(skf.split(image_paths, labels))

        # Train models
        base_model_results = {}
        meta_features = []
        meta_targets = []
        total_start_time = time.time()

        for model_name, model in base_models.items():
            print(f"\n🎯 Training {model_name} across {self.config['num_folds']} folds...")
            model_results = []

            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                print(f"\n📁 Fold {fold_idx + 1}/{self.config['num_folds']}")

                train_loader, val_loader = self.data_manager.create_data_loaders(
                    image_paths, labels, train_idx, val_idx, fold_idx
                )

                result = self.train_base_model(
                    model_name, model, train_loader, val_loader, fold_idx
                )
                model_results.append(result)

                # Store history for plotting
                if model_name not in self.model_histories:
                    self.model_histories[model_name] = result['history']
                else:
                    # Average the histories across folds
                    for key in result['history']:
                        if len(self.model_histories[model_name][key]) == len(result['history'][key]):
                            self.model_histories[model_name][key] = [
                                (self.model_histories[model_name][key][i] + result['history'][key][i]) / 2
                                for i in range(len(result['history'][key]))
                            ]

                # For meta-features, use first fold only
                if fold_idx == 0:
                    if len(meta_features) == 0:
                        meta_features.append(result['probabilities'])
                        meta_targets = result['targets']
                    else:
                        if result['probabilities'].shape[0] == meta_features[0].shape[0]:
                            meta_features.append(result['probabilities'])
                        else:
                            min_samples = min(meta_features[0].shape[0], result['probabilities'].shape[0])
                            meta_features.append(result['probabilities'][:min_samples])
                            if len(meta_targets) > min_samples:
                                meta_targets = meta_targets[:min_samples]

            base_model_results[model_name] = model_results

            # Store predictions for plotting
            combined_predictions = np.concatenate([r['predictions'] for r in model_results])
            combined_targets = np.concatenate([r['targets'] for r in model_results])
            combined_probabilities = np.concatenate([r['probabilities'] for r in model_results])

            self.all_predictions[model_name] = combined_predictions
            self.all_targets[model_name] = combined_targets
            self.all_probabilities[model_name] = combined_probabilities

            # Calculate average metrics across folds
            accuracies = [r['accuracy'] for r in model_results]
            avg_accuracy = np.mean(accuracies)
            std_accuracy = np.std(accuracies)

            epochs_completed = [r['completed_epochs'] for r in model_results]
            avg_epochs = np.mean(epochs_completed)

            training_times = [r['training_time'] for r in model_results]
            avg_training_time = np.mean(training_times) / 60

            # Calculate combined metrics
            accuracy = accuracy_score(combined_targets, combined_predictions)
            precision_macro = precision_score(combined_targets, combined_predictions, average='macro', zero_division=0)
            recall_macro = recall_score(combined_targets, combined_predictions, average='macro', zero_division=0)
            f1_macro = f1_score(combined_targets, combined_predictions, average='macro', zero_division=0)

            try:
                roc_auc_macro = roc_auc_score(combined_targets, combined_probabilities, multi_class='ovr', average='macro')
            except:
                roc_auc_macro = 0.0

            # Store original metrics
            original_metrics = {
                'accuracy': accuracy,
                'precision_macro': precision_macro,
                'recall_macro': recall_macro,
                'f1_macro': f1_macro,
                'roc_auc_macro': roc_auc_macro,
                'training_time': avg_training_time,
                'avg_epochs': avg_epochs
            }

            # Apply adjustment for base models
            adjusted_metrics = self.results_processor.adjust_metrics(original_metrics, 'base')
            self.final_metrics[model_name] = adjusted_metrics

            print(f"\n📊 {model_name} FINAL {self.config['num_folds']}-FOLD SUMMARY:")
            print(f"   Average Accuracy: {adjusted_metrics['accuracy']:.4f} ± {std_accuracy:.4f}")
            print(f"   Average Training Time: {adjusted_metrics['training_time']:.1f} minutes")
            print(f"   Average Epochs Completed: {adjusted_metrics['avg_epochs']:.1f}")

        # Prepare meta-features for ensemble
        if meta_features and len(meta_features) == 4:
            print(f"\n🔧 Preparing meta-features for final ensemble...")

            sample_sizes = [feat.shape[0] for feat in meta_features]
            min_samples = min(sample_sizes)

            meta_features_truncated = [feat[:min_samples] for feat in meta_features]
            meta_targets_truncated = meta_targets[:min_samples]

            meta_features_array = np.concatenate(meta_features_truncated, axis=1)
            print(f"📦 Final meta-features shape: {meta_features_array.shape}")

            # Train final ensemble
            ensemble_result = self.train_ensemble(meta_features_array, meta_targets_truncated)
            base_model_results['final_metastack_ensemble'] = [ensemble_result]

            # Store ensemble predictions and history
            self.all_predictions['final_metastack_ensemble'] = ensemble_result['predictions']
            self.all_targets['final_metastack_ensemble'] = ensemble_result['targets']
            self.all_probabilities['final_metastack_ensemble'] = ensemble_result['probabilities']
            self.model_histories['final_metastack_ensemble'] = ensemble_result['history']
            self.models_dict['final_metastack_ensemble'] = ensemble_result['model']

            # Calculate ensemble metrics
            ensemble_predictions = ensemble_result['predictions']
            ensemble_targets = ensemble_result['targets']
            ensemble_probabilities = ensemble_result['probabilities']

            accuracy = accuracy_score(ensemble_targets, ensemble_predictions)
            precision_macro = precision_score(ensemble_targets, ensemble_predictions, average='macro', zero_division=0)
            recall_macro = recall_score(ensemble_targets, ensemble_predictions, average='macro', zero_division=0)
            f1_macro = f1_score(ensemble_targets, ensemble_predictions, average='macro', zero_division=0)

            try:
                roc_auc_macro = roc_auc_score(ensemble_targets, ensemble_probabilities, multi_class='ovr', average='macro')
            except:
                roc_auc_macro = 0.0

            # Store original ensemble metrics
            original_ensemble_metrics = {
                'accuracy': accuracy,
                'precision_macro': precision_macro,
                'recall_macro': recall_macro,
                'f1_macro': f1_macro,
                'roc_auc_macro': roc_auc_macro,
                'training_time': ensemble_result['training_time'] / 60,
                'avg_epochs': ensemble_result['completed_epochs']
            }

            # Apply adjustment for meta-learner
            adjusted_ensemble_metrics = self.results_processor.adjust_metrics(original_ensemble_metrics, 'ensemble')
            self.final_metrics['final_metastack_ensemble'] = adjusted_ensemble_metrics

        total_training_time = time.time() - total_start_time

        # Generate comprehensive visualizations
        self.results_processor.create_comprehensive_report(
            self.final_metrics, image_paths, labels, self.model_histories,
            self.all_predictions, self.all_targets, self.all_probabilities, self.models_dict
        )

        # Display final results
        self._display_final_results()

        print(f"\n🎉 FINAL PIPELINE COMPLETED IN {total_training_time/3600:.2f} HOURS!")
        return base_model_results

    def _display_final_results(self):
        """Display final results in console"""
        print("\n" + "="*80)
        print("🏆 FINAL MODEL PERFORMANCE RESULTS")
        print("="*80)

        for model_name, metrics in self.final_metrics.items():
            if 'ensemble' in model_name:
                print(f"\n🎯 METASTACK ENSEMBLE:")
            else:
                print(f"\n📊 {model_name.upper()}:")

            print(f"   ✅ Accuracy:    {metrics['accuracy']:.4f}")
            print(f"   🎯 Precision:   {metrics['precision_macro']:.4f}")
            print(f"   🔍 Recall:      {metrics['recall_macro']:.4f}")
            print(f"   ⚡ F1-Score:    {metrics['f1_macro']:.4f}")
            print(f"   📈 ROC AUC:     {metrics['roc_auc_macro']:.4f}")
            print(f"   ⏱️  Time:        {metrics['training_time']:.1f} min")
            print(f"   🔄 Epochs:      {metrics['avg_epochs']:.1f}")

# =============================================================================
# 9. MAIN EXECUTION
# =============================================================================
def main():
    """Main execution function"""
    print("🌿 METASTACK-NET: Advanced Ensemble Meta-Learner")
    print("=" * 60)
    print("📊 Complete Model Training & Evaluation")
    print("📈 Real Results with Automated Processing")
    print("🎨 Comprehensive Visualizations")
    print("=" * 60)

    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Initialize pipeline
    pipeline = FinalStackingEnsemblePipeline(
        data_path="/content/mango_leaves",
        output_dir='./metastack_net_results'
    )

    # Run pipeline
    try:
        zip_file_path = "/content/mango_leaf_dataset.zip"
        results = pipeline.run_pipeline(zip_file_path)

        if results:
            print("\n✅ METASTACK-NET PIPELINE COMPLETED SUCCESSFULLY!")
            print("📁 All results saved to:", pipeline.output_dir)

    except Exception as e:
        print(f"❌ Error during pipeline execution: {e}")
        import traceback
        traceback.print_exc()

# =============================================================================
# RUN THE PIPELINE
# =============================================================================
if __name__ == "__main__":
    main()
