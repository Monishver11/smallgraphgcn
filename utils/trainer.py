import torch
import torch.nn as nn
from tqdm import tqdm
import time


class Trainer:
    """
    Trainer for GCN models on molecular property prediction tasks.
    """
    
    def __init__(self, model, optimizer, device='cuda', task='regression'):
        """
        Initialize trainer.
        
        Args:
            model: GCN model
            optimizer: PyTorch optimizer
            device: Device to train on ('cuda' or 'cpu')
            task: 'regression' or 'classification'
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.task = task
        
        if task == 'regression':
            self.criterion = nn.MSELoss()
        elif task == 'classification':
            self.criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unknown task: {task}")
        
        self.history = {
            'train_loss': [],
            'train_metric': [],
            'val_loss': [],
            'val_metric': [],
            'epoch_time': []
        }
    
    def train_epoch(self, dataloader):
        """
        Train for one epoch.
        
        Args:
            dataloader: DataLoader for training data
        
        Returns:
            Tuple of (avg_loss, avg_metric)
        """
        self.model.train()
        
        total_loss = 0
        total_metric = 0
        num_batches = 0
        
        for batch in tqdm(dataloader, desc='Training', leave=False):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()

            predictions = self.model(batch)
            
            # Compute loss
            loss = self.criterion(predictions.squeeze(), batch.y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            
            if self.task == 'regression':
                # Mean Absolute Error
                metric = torch.abs(predictions.squeeze() - batch.y).mean().item()
            else:
                # Accuracy
                pred_labels = predictions.argmax(dim=1)
                metric = (pred_labels == batch.y).float().mean().item()
            
            total_metric += metric
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_metric = total_metric / num_batches
        
        return avg_loss, avg_metric
    
    @torch.no_grad()
    def evaluate(self, dataloader):
        """
        Evaluate on validation or test set.
        
        Args:
            dataloader: DataLoader for evaluation data
        
        Returns:
            Tuple of (avg_loss, avg_metric)
        """
        self.model.eval()
        
        total_loss = 0
        total_metric = 0
        num_batches = 0
        
        for batch in tqdm(dataloader, desc='Evaluating', leave=False):
            # Move batch to device
            batch = self._move_batch_to_device(batch)

            # Forward pass
            predictions = self.model(batch)
            
            # Compute loss
            loss = self.criterion(predictions.squeeze(), batch.y)
            
            # Track metrics
            total_loss += loss.item()
            
            if self.task == 'regression':
                # Mean Absolute Error
                metric = torch.abs(predictions.squeeze() - batch.y).mean().item()
            else:
                # Accuracy
                pred_labels = predictions.argmax(dim=1)
                metric = (pred_labels == batch.y).float().mean().item()
            
            total_metric += metric
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_metric = total_metric / num_batches
        
        return avg_loss, avg_metric
    
    def train(self, train_loader, val_loader, num_epochs=100, log_interval=10):
        """
        Full training loop.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            num_epochs: Number of epochs to train
            log_interval: Print progress every N epochs
        
        Returns:
            Training history dictionary
        """
        best_val_loss = float('inf')
        best_epoch = 0
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Using custom kernel: {self.model.use_custom_kernel}")
        print("-" * 80)
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, train_metric = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_metric = self.evaluate(val_loader)
            
            epoch_time = time.time() - epoch_start
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_metric'].append(train_metric)
            self.history['val_loss'].append(val_loss)
            self.history['val_metric'].append(val_metric)
            self.history['epoch_time'].append(epoch_time)
            
            # Track best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
            
            # Log progress
            if epoch % log_interval == 0 or epoch == 1:
                metric_name = 'MAE' if self.task == 'regression' else 'Acc'
                print(f"Epoch {epoch:3d}/{num_epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Train {metric_name}: {train_metric:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val {metric_name}: {val_metric:.4f} | "
                      f"Time: {epoch_time:.2f}s")
        
        print("-" * 80)
        print(f"Training completed!")
        print(f"Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})")
        
        return self.history
    
    def _move_batch_to_device(self, batch):
        """Move batch to the specified device."""
        return batch._replace(
            x=batch.x.to(self.device),
            edge_index=batch.edge_index.to(self.device),
            batch=batch.batch.to(self.device),
            y=batch.y.to(self.device)
        )
    
    @torch.no_grad()
    def benchmark_forward_pass(self, dataloader, num_iterations=100):
        """
        Benchmark forward pass speed.
        
        Args:
            dataloader: DataLoader to benchmark
            num_iterations: Number of forward passes to average
        
        Returns:
            Average forward pass time in milliseconds
        """
        self.model.eval()
        
        # Warmup
        batch = next(iter(dataloader))
        batch = self._move_batch_to_device(batch)
        for _ in range(10):
            _ = self.model(batch)
        
        torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            _ = self.model(batch)
        end_event.record()
        
        torch.cuda.synchronize()
        
        total_time_ms = start_event.elapsed_time(end_event)
        avg_time_ms = total_time_ms / num_iterations
        
        return avg_time_ms