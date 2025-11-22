"""
Indirect Object Identification (IOI) Dataset Generator
Based on Wang et al. (2022) but simplified for small vocabularies.

The task: Predict the indirect object (IO) in a sentence like:
"Then [A] and [B] went to the park. [B] gave a drink to [?]"
The answer should be [A] (the name that appeared first in the clause).
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict
import random


class IOIDataset(Dataset):
    """
    Synthetic IOI dataset with two templates:
    - ABB: "Then A and B went to the park. B gave a drink to [A]"
    - BAB: "Then A and B went to the park. A gave a drink to [B]"

    The model must predict the indirect object (the first-mentioned name in the clause).
    """

    def __init__(self, num_samples: int, vocab_size: int = 100, seed: int = 42):
        """
        Args:
            num_samples: Number of examples to generate
            vocab_size: Number of unique names (0-99 by default)
            seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.vocab_size = vocab_size
        self.seed = seed

        # Special tokens
        self.THEN_TOKEN = vocab_size      # 100
        self.AND_TOKEN = vocab_size + 1   # 101
        self.WENT_TOKEN = vocab_size + 2  # 102
        self.TO_TOKEN = vocab_size + 3    # 103
        self.THE_TOKEN = vocab_size + 4   # 104
        self.PARK_TOKEN = vocab_size + 5  # 105
        self.GAVE_TOKEN = vocab_size + 6  # 106
        self.A_TOKEN = vocab_size + 7     # 107
        self.DRINK_TOKEN = vocab_size + 8 # 108
        self.PAD_TOKEN = vocab_size + 9   # 109

        self.total_vocab_size = vocab_size + 10  # 110 total

        # Template types
        self.templates = ['ABB', 'BAB']

        # Generate all examples
        self.examples = self._generate_examples()

    def _generate_examples(self) -> List[Tuple[List[int], int, str, int, int]]:
        """
        Generate all examples.
        Returns list of (sequence, label, template, name1, name2)
        """
        random.seed(self.seed)
        np.random.seed(self.seed)

        examples = []
        for _ in range(self.num_samples):
            # Sample two distinct names
            name1, name2 = random.sample(range(self.vocab_size), 2)

            # Sample template
            template = random.choice(self.templates)

            # Build sequence and determine label
            if template == 'ABB':
                # "Then A and B went to the park. B gave a drink to [A]"
                sequence = [
                    self.THEN_TOKEN,
                    name1,  # A (first mention)
                    self.AND_TOKEN,
                    name2,  # B
                    self.WENT_TOKEN,
                    self.TO_TOKEN,
                    self.THE_TOKEN,
                    self.PARK_TOKEN,
                    name2,  # B (subject of second clause)
                    self.GAVE_TOKEN,
                    self.A_TOKEN,
                    self.DRINK_TOKEN,
                    self.TO_TOKEN,
                ]
                label = name1  # A is the indirect object

            else:  # BAB
                # "Then B and A went to the park. A gave a drink to [B]"
                sequence = [
                    self.THEN_TOKEN,
                    name2,  # B (first mention)
                    self.AND_TOKEN,
                    name1,  # A
                    self.WENT_TOKEN,
                    self.TO_TOKEN,
                    self.THE_TOKEN,
                    self.PARK_TOKEN,
                    name1,  # A (subject of second clause)
                    self.GAVE_TOKEN,
                    self.A_TOKEN,
                    self.DRINK_TOKEN,
                    self.TO_TOKEN,
                ]
                label = name2  # B is the indirect object

            examples.append((sequence, label, template, name1, name2))

        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sequence, label, template, name1, name2 = self.examples[idx]

        return {
            'input_ids': torch.tensor(sequence, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long),
            'template': template,
            'name1': name1,
            'name2': name2,
        }

    def get_position_info(self, idx: int) -> Dict[str, int]:
        """
        Get position information for analysis.
        Returns positions of key tokens in the sequence.
        """
        sequence, label, template, name1, name2 = self.examples[idx]

        if template == 'ABB':
            io_position = 1  # Position of A (indirect object)
            s_position = 8   # Position of B (subject)
            s2_position = 4  # Position of B in first clause
        else:  # BAB
            io_position = 3  # Position of A (indirect object, second in first clause)
            s_position = 8   # Position of A (subject)
            s2_position = 1  # Position of B in first clause

        return {
            'io_position': io_position,      # Indirect object position (answer)
            's_position': s_position,        # Subject position (second clause)
            's2_position': s2_position,      # Other name in first clause
            'final_position': len(sequence) - 1,  # Final token position
        }


def create_ioi_dataloaders(
    train_size: int = 10000,
    test_size: int = 2000,
    batch_size: int = 64,
    vocab_size: int = 100,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Create train and test dataloaders for IOI task.

    Returns:
        train_loader, test_loader, vocab_size
    """
    train_dataset = IOIDataset(train_size, vocab_size=vocab_size, seed=42)
    test_dataset = IOIDataset(test_size, vocab_size=vocab_size, seed=12345)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader, train_dataset.total_vocab_size


if __name__ == '__main__':
    # Test the dataset
    print("Creating IOI dataset...")
    dataset = IOIDataset(num_samples=10, vocab_size=100, seed=42)

    print(f"\nDataset size: {len(dataset)}")
    print(f"Total vocabulary size: {dataset.total_vocab_size}")

    # Show a few examples
    for i in range(3):
        example = dataset[i]
        pos_info = dataset.get_position_info(i)

        print(f"\n--- Example {i} ---")
        print(f"Template: {example['template']}")
        print(f"Sequence: {example['input_ids'].tolist()}")
        print(f"Label (correct name): {example['labels'].item()}")
        print(f"Name1: {example['name1']}, Name2: {example['name2']}")
        print(f"IO Position: {pos_info['io_position']}")
        print(f"Subject Position: {pos_info['s_position']}")

    print("\n" + "="*50)
    print("Testing dataloaders...")
    train_loader, test_loader, vocab_size = create_ioi_dataloaders(
        train_size=100,
        test_size=20,
        batch_size=8,
    )

    print(f"Vocabulary size: {vocab_size}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # Show one batch
    batch = next(iter(train_loader))
    print(f"\nBatch shape: {batch['input_ids'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")
