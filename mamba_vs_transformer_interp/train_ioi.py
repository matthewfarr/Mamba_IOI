"""
Training script for IOI task with Logit Difference metric.

The key metric is:
    Logit Difference = Logit(Correct Name) - Logit(Incorrect Name)

We want this to be > 3.0 (very confident predictions).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import json

from data_ioi import create_ioi_dataloaders, IOIDataset
from models import MambaLM, TransformerLM


def compute_logit_difference(
    logits: torch.Tensor,
    correct_labels: torch.Tensor,
    name1: torch.Tensor,
    name2: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the logit difference metric.

    Args:
        logits: (batch, vocab_size) - logits at final position
        correct_labels: (batch,) - correct name IDs
        name1: (batch,) - first name in the example
        name2: (batch,) - second name in the example

    Returns:
        logit_diff: (batch,) - Logit(correct) - Logit(incorrect)
    """
    batch_size = logits.shape[0]

    # Get correct and incorrect name IDs
    correct_ids = correct_labels
    incorrect_ids = torch.where(
        correct_labels == name1,
        name2,
        name1
    )

    # Extract logits
    correct_logits = logits[torch.arange(batch_size), correct_ids]
    incorrect_logits = logits[torch.arange(batch_size), incorrect_ids]

    # Compute difference
    logit_diff = correct_logits - incorrect_logits

    return logit_diff


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
) -> dict:
    """
    Train for one epoch.

    Returns:
        metrics: Dict with loss, accuracy, and logit difference
    """
    model.train()

    total_loss = 0
    total_correct = 0
    total_logit_diff = 0
    total_samples = 0

    pbar = tqdm(train_loader, desc='Training')
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)
        name1 = batch['name1'].to(device)
        name2 = batch['name2'].to(device)

        batch_size = input_ids.shape[0]

        # Forward pass
        logits, _ = model(input_ids)

        # Get logits at final position
        final_logits = logits[:, -1, :]  # (batch, vocab_size)

        # Cross-entropy loss
        loss = nn.functional.cross_entropy(final_logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        with torch.no_grad():
            predictions = final_logits.argmax(dim=-1)
            correct = (predictions == labels).sum().item()

            logit_diff = compute_logit_difference(final_logits, labels, name1, name2)
            avg_logit_diff = logit_diff.mean().item()

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_logit_diff += logit_diff.sum().item()
        total_samples += batch_size

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{correct/batch_size:.4f}',
            'logit_diff': f'{avg_logit_diff:.4f}',
        })

    return {
        'loss': total_loss / total_samples,
        'accuracy': total_correct / total_samples,
        'logit_diff': total_logit_diff / total_samples,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    device: str,
) -> dict:
    """
    Evaluate on test set.

    Returns:
        metrics: Dict with loss, accuracy, and logit difference
    """
    model.eval()

    total_loss = 0
    total_correct = 0
    total_logit_diff = 0
    total_samples = 0

    for batch in tqdm(test_loader, desc='Evaluating'):
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)
        name1 = batch['name1'].to(device)
        name2 = batch['name2'].to(device)

        batch_size = input_ids.shape[0]

        # Forward pass
        logits, _ = model(input_ids)

        # Get logits at final position
        final_logits = logits[:, -1, :]  # (batch, vocab_size)

        # Cross-entropy loss
        loss = nn.functional.cross_entropy(final_logits, labels)

        # Metrics
        predictions = final_logits.argmax(dim=-1)
        correct = (predictions == labels).sum().item()

        logit_diff = compute_logit_difference(final_logits, labels, name1, name2)

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_logit_diff += logit_diff.sum().item()
        total_samples += batch_size

    return {
        'loss': total_loss / total_samples,
        'accuracy': total_correct / total_samples,
        'logit_diff': total_logit_diff / total_samples,
    }


def train_model(
    model_type: str,
    vocab_size: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    max_epochs: int = 100,
    target_logit_diff: float = 3.0,
    lr: float = 1e-3,
    save_dir: str = 'checkpoints',
) -> dict:
    """
    Train a model until it reaches target logit difference.

    Args:
        model_type: 'mamba' or 'transformer'
        vocab_size: Size of vocabulary
        train_loader: Training data
        test_loader: Test data
        device: Device to train on
        max_epochs: Maximum number of epochs
        target_logit_diff: Stop when test logit diff exceeds this
        lr: Learning rate
        save_dir: Directory to save checkpoints

    Returns:
        history: Training history
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} model")
    print(f"{'='*60}")

    # Create model
    if model_type == 'mamba':
        model = MambaLM(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            d_state=16,
        )
    elif model_type == 'transformer':
        model = TransformerLM(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=256,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = model.to(device)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_logit_diff': [],
        'test_loss': [],
        'test_acc': [],
        'test_logit_diff': [],
    }

    # Training loop
    best_logit_diff = -float('inf')
    Path(save_dir).mkdir(exist_ok=True)

    for epoch in range(max_epochs):
        print(f"\nEpoch {epoch + 1}/{max_epochs}")

        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device)

        # Evaluate
        test_metrics = evaluate(model, test_loader, device)

        # Log
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"Logit Diff: {train_metrics['logit_diff']:.4f}")
        print(f"Test  - Loss: {test_metrics['loss']:.4f}, "
              f"Acc: {test_metrics['accuracy']:.4f}, "
              f"Logit Diff: {test_metrics['logit_diff']:.4f}")

        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_logit_diff'].append(train_metrics['logit_diff'])
        history['test_loss'].append(test_metrics['loss'])
        history['test_acc'].append(test_metrics['accuracy'])
        history['test_logit_diff'].append(test_metrics['logit_diff'])

        # Save best model
        if test_metrics['logit_diff'] > best_logit_diff:
            best_logit_diff = test_metrics['logit_diff']
            checkpoint_path = f"{save_dir}/{model_type}_best.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_metrics': test_metrics,
            }, checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")

        # Check stopping condition
        if test_metrics['logit_diff'] >= target_logit_diff:
            print(f"\n🎉 Reached target logit difference of {target_logit_diff}!")
            print(f"Final test logit diff: {test_metrics['logit_diff']:.4f}")
            break

    # Save final model
    final_path = f"{save_dir}/{model_type}_final.pt"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_metrics': test_metrics,
        'history': history,
    }, final_path)
    print(f"\nSaved final model to {final_path}")

    return history


def plot_training_curves(history_mamba: dict, history_transformer: dict, save_path: str = 'training_curves.png'):
    """
    Plot training curves for both models.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = [
        ('loss', 'Loss'),
        ('acc', 'Accuracy'),
        ('logit_diff', 'Logit Difference'),
    ]

    for ax, (metric_key, metric_name) in zip(axes, metrics):
        # Mamba
        if history_mamba:
            ax.plot(history_mamba[f'train_{metric_key}'], label='Mamba Train', color='blue', alpha=0.6)
            ax.plot(history_mamba[f'test_{metric_key}'], label='Mamba Test', color='blue', linestyle='--')

        # Transformer
        if history_transformer:
            ax.plot(history_transformer[f'train_{metric_key}'], label='Transformer Train', color='red', alpha=0.6)
            ax.plot(history_transformer[f'test_{metric_key}'], label='Transformer Test', color='red', linestyle='--')

        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric_name)
        ax.set_title(metric_name)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved training curves to {save_path}")


if __name__ == '__main__':
    # Configuration
    TRAIN_SIZE = 10000
    TEST_SIZE = 2000
    BATCH_SIZE = 64
    VOCAB_SIZE = 100
    MAX_EPOCHS = 100
    TARGET_LOGIT_DIFF = 3.0
    LEARNING_RATE = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Device: {DEVICE}")

    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, test_loader, vocab_size = create_ioi_dataloaders(
        train_size=TRAIN_SIZE,
        test_size=TEST_SIZE,
        batch_size=BATCH_SIZE,
        vocab_size=VOCAB_SIZE,
    )
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    print(f"Vocabulary size: {vocab_size}")

    # Train Mamba
    history_mamba = train_model(
        model_type='mamba',
        vocab_size=vocab_size,
        train_loader=train_loader,
        test_loader=test_loader,
        device=DEVICE,
        max_epochs=MAX_EPOCHS,
        target_logit_diff=TARGET_LOGIT_DIFF,
        lr=LEARNING_RATE,
    )

    # Train Transformer
    history_transformer = train_model(
        model_type='transformer',
        vocab_size=vocab_size,
        train_loader=train_loader,
        test_loader=test_loader,
        device=DEVICE,
        max_epochs=MAX_EPOCHS,
        target_logit_diff=TARGET_LOGIT_DIFF,
        lr=LEARNING_RATE,
    )

    # Plot results
    plot_training_curves(history_mamba, history_transformer)

    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)
