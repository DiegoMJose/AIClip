"""Training loops for the three content networks.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from classifier import ContentClassifier


class ModelTrainer:
    """
    Training utilities for the ML models.

    Usage:
        trainer = ModelTrainer()

        # Train content classifier
        history = trainer.train_classifier(
            model, X_train, y_train, epochs=50
        )

        # Train viral predictor
        history = trainer.train_regressor(
            model, X_train, y_train, epochs=50
        )
    """

    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )

    def train_classifier(
        self,
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001
    ) -> Dict[str, List[float]]:
        """
        Train a classification model (content or approval).

        Returns:
            History dict with 'loss', 'accuracy' (and 'val_loss', 'val_accuracy' if validation provided)
        """
        model.to(self.device)
        model.train()

        # Create data loader
        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer and loss
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.CrossEntropyLoss()

        history = {'loss': [], 'accuracy': []}
        if X_val is not None:
            history['val_loss'] = []
            history['val_accuracy'] = []

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            correct = 0
            total = 0

            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += y_batch.size(0)
                correct += predicted.eq(y_batch).sum().item()

            avg_loss = total_loss / len(loader)
            accuracy = correct / total

            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)

            # Validation
            if X_val is not None:
                val_loss, val_acc = self._evaluate_classifier(
                    model, X_val, y_val, criterion
                )
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_acc)
                scheduler.step(val_loss)

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | "
                          f"Loss: {avg_loss:.4f} Acc: {accuracy:.4f} | "
                          f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}")
            else:
                scheduler.step(avg_loss)
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} Acc: {accuracy:.4f}")

        return history

    def train_regressor(
        self,
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001
    ) -> Dict[str, List[float]]:
        """
        Train a regression model (viral predictor).

        Returns:
            History dict with 'loss' (and 'val_loss' if validation provided)
        """
        model.to(self.device)
        model.train()

        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train).view(-1, 1)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.MSELoss()

        history = {'loss': []}
        if X_val is not None:
            history['val_loss'] = []

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            history['loss'].append(avg_loss)

            if X_val is not None:
                val_loss = self._evaluate_regressor(model, X_val, y_val, criterion)
                history['val_loss'].append(val_loss)
                scheduler.step(val_loss)

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f}")
            else:
                scheduler.step(avg_loss)
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        return history

    def _evaluate_classifier(
        self,
        model: nn.Module,
        X: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """Evaluate classification model."""
        model.eval()

        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)

        with torch.no_grad():
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor).item()
            _, predicted = outputs.max(1)
            accuracy = predicted.eq(y_tensor).sum().item() / len(y)

        return loss, accuracy

    def _evaluate_regressor(
        self,
        model: nn.Module,
        X: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module
    ) -> float:
        """Evaluate regression model."""
        model.eval()

        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).view(-1, 1).to(self.device)

        with torch.no_grad():
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor).item()

        return loss
