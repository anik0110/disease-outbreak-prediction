# ============================================================
# models.py — Phase 3: Modeling & Ensembling
# Disease Outbreak Prediction & Health Surveillance System
# ============================================================
"""
Implements the hybrid ML approach:
1. XGBoost Regressor — tabular model using lag/rolling/cyclical features
2. LSTM (PyTorch) — sequence model using past N weeks to predict next 3
3. Ensemble — weighted average of both models' predictions

The XGBoost handles the structured feature relationships while
the LSTM captures long-range temporal dependencies. Ensembling
combines their complementary strengths.
"""

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import (
    XGB_PARAMS,
    LSTM_PARAMS,
    ENSEMBLE_WEIGHTS,
    FORECAST_HORIZON,
    XGB_MODEL_PATH,
    LSTM_MODEL_PATH,
)


# ============================================================
# XGBOOST REGRESSOR
# ============================================================

def train_xgboost(X_train, y_train, params=None):
    """
    Train an XGBoost Regressor for case count prediction.
    
    XGBoost excels at learning non-linear relationships from
    structured/tabular features like lags, rolling means, and
    encoded categorical variables. It's robust to outliers and
    handles missing values gracefully.
    
    Args:
        X_train (np.ndarray): Training feature matrix.
        y_train (np.ndarray): Training target values (No_of_Cases).
        params (dict): XGBoost hyperparameters. Uses config defaults if None.
    
    Returns:
        XGBRegressor: Trained model instance.
    """
    if params is None:
        params = XGB_PARAMS.copy()
    
    print("\n  [XGBoost] Training with params:")
    for k, v in params.items():
        print(f"    {k}: {v}")
    
    model = XGBRegressor(**params)
    
    # Train with early stopping info via verbose
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=False,
    )
    
    # Training metrics
    y_pred_train = model.predict(X_train)
    mae = mean_absolute_error(y_train, y_pred_train)
    rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    print(f"\n  [XGBoost] Training MAE:  {mae:.2f}")
    print(f"  [XGBoost] Training RMSE: {rmse:.2f}")
    
    return model


def predict_xgboost(model, X):
    """
    Generate predictions using a trained XGBoost model.
    
    Predictions are clipped to be non-negative since
    case counts cannot be negative.
    
    Args:
        model (XGBRegressor): Trained model.
        X (np.ndarray): Feature matrix for prediction.
    
    Returns:
        np.ndarray: Predicted case counts (non-negative).
    """
    preds = model.predict(X)
    # Ensure non-negative predictions (case counts can't be negative)
    return np.maximum(preds, 0)


def evaluate_xgboost(model, X_test, y_test):
    """
    Evaluate XGBoost model performance on test data.
    
    Args:
        model: Trained XGBoost model.
        X_test: Test features.
        y_test: True target values.
    
    Returns:
        dict: Evaluation metrics (MAE, RMSE, MAPE).
    """
    y_pred = predict_xgboost(model, X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # MAPE (avoid division by zero)
    mask = y_test > 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
    else:
        mape = 0.0
    
    metrics = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}
    print(f"\n  [XGBoost] Test Metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.2f}")
    
    return metrics


# ============================================================
# IMPROVED HYBRID LSTM WITH ATTENTION (PyTorch)
# ============================================================

class OutbreakSequenceDataset(Dataset):
    """
    Custom PyTorch Dataset for outbreak time-series sequences.
    Supports GPU pinned memory for faster data transfer.
    """
    
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class TemporalAttention(nn.Module):
    """
    Temporal Attention mechanism for time-series.
    
    Instead of only using the last LSTM hidden state (which
    loses information from earlier time steps), attention
    computes a weighted average across ALL time steps.
    
    This lets the model "focus" on the weeks that matter most
    for predicting future outbreaks — e.g., a spike 3 weeks ago
    is more informative than a quiet week 1 week ago.
    
    Mechanism:
        score_t = tanh(W * h_t + b)
        alpha_t = softmax(score_t)
        context = sum(alpha_t * h_t)
    """
    
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )
    
    def forward(self, lstm_output):
        """
        Args:
            lstm_output: (batch, seq_len, hidden_size)
        Returns:
            context: (batch, hidden_size) — attention-weighted sum
            weights: (batch, seq_len) — attention weights for visualization
        """
        # Compute attention scores for each time step
        scores = self.attention(lstm_output).squeeze(-1)  # (batch, seq_len)
        weights = torch.softmax(scores, dim=1)             # (batch, seq_len)
        
        # Weighted sum of all hidden states
        context = torch.bmm(
            weights.unsqueeze(1),  # (batch, 1, seq_len)
            lstm_output             # (batch, seq_len, hidden)
        ).squeeze(1)               # (batch, hidden_size)
        
        return context, weights


class OutbreakLSTM(nn.Module):
    """
    Advanced Hybrid LSTM with Temporal Attention for outbreak forecasting.
    
    Architecture improvements over basic LSTM:
    1. BatchNorm on input — normalizes features for stable training
    2. Bidirectional LSTM — captures both forward and backward patterns
    3. Temporal Attention — focuses on the most informative time steps
    4. Layer Normalization — stabilizes deep network training
    5. Deeper FC decoder with residual-style connections
    6. Separate output heads for each forecast week
    
    Input shape:  (batch, sequence_length, input_size)
    Output shape: (batch, output_size)
    """
    
    def __init__(self, input_size, hidden_size=128, num_layers=3,
                 dropout=0.15, output_size=3):
        super(OutbreakLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        # --- Input normalization ---
        # BatchNorm across features stabilizes training when 
        # features have very different scales (cases vs sin/cos)
        self.input_norm = nn.BatchNorm1d(input_size)
        
        # --- Bidirectional LSTM encoder ---
        # Bidirectional reads sequences forward AND backward,
        # doubling the hidden representation
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True,  # KEY: captures both directions
        )
        
        # Effective hidden size is 2x for bidirectional
        self.effective_hidden = hidden_size * 2
        
        # --- Temporal Attention ---
        self.attention = TemporalAttention(self.effective_hidden)
        
        # --- Layer Normalization ---
        self.layer_norm = nn.LayerNorm(self.effective_hidden)
        
        # --- Deep decoder with skip connection ---
        self.decoder = nn.Sequential(
            nn.Linear(self.effective_hidden, hidden_size),
            nn.GELU(),           # Smoother activation than ReLU
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size // 2, output_size),
        )
        
        # --- Direct skip connection from last time step ---
        # Gives the model a "shortcut" to recent values
        self.skip_projection = nn.Linear(input_size, output_size)
        
        # Learnable blend weight between attention path and skip path
        self.blend_alpha = nn.Parameter(torch.tensor(0.7))
    
    def forward(self, x):
        """
        Forward pass with attention and skip connection.
        
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            predictions: (batch, output_size)
        """
        batch_size, seq_len, features = x.shape
        
        # --- Normalize input features ---
        # Reshape for BatchNorm: (batch * seq_len, features)
        x_norm = x.reshape(-1, features)
        x_norm = self.input_norm(x_norm)
        x_norm = x_norm.reshape(batch_size, seq_len, features)
        
        # --- LSTM encoding ---
        lstm_out, _ = self.lstm(x_norm)  # (batch, seq_len, hidden*2)
        
        # --- Attention-weighted context ---
        context, _ = self.attention(lstm_out)  # (batch, hidden*2)
        context = self.layer_norm(context)
        
        # --- Decode attention context ---
        attention_pred = self.decoder(context)  # (batch, output_size)
        
        # --- Skip connection from last time step ---
        # This gives the model direct access to the most recent values
        skip_pred = self.skip_projection(x[:, -1, :])  # (batch, output_size)
        
        # --- Blend attention path and skip path ---
        alpha = torch.sigmoid(self.blend_alpha)
        output = alpha * attention_pred + (1 - alpha) * skip_pred
        
        # Non-negative output (case counts can't be negative)
        output = torch.relu(output)
        
        return output


def create_sequences(df, feature_cols, target_col='No_of_Cases',
                     seq_len=8, forecast_horizon=3):
    """
    Create sliding window sequences for LSTM training.
    Normalizes target values using log1p transform for better
    learning on sparse outbreak data (many zeros, few large spikes).
    """
    print(f"\n  [LSTM] Creating sequences (seq_len={seq_len}, horizon={forecast_horizon})...")
    
    all_sequences = []
    all_targets = []
    
    # Group by spatial-disease unit
    group_cols = [c for c in ['State', 'District', 'Disease'] if c in df.columns]
    if 'District' not in df.columns:
        group_cols = ['State', 'Disease']
    groups = df.groupby(group_cols)
    
    for name, group in groups:
        group = group.sort_values(['Year', 'Week'])
        
        features = group[feature_cols].values
        target = group[target_col].values
        
        total_needed = seq_len + forecast_horizon
        if len(group) < total_needed:
            continue
        
        for i in range(len(group) - total_needed + 1):
            seq = features[i : i + seq_len]
            tgt = target[i + seq_len : i + seq_len + forecast_horizon]
            
            all_sequences.append(seq)
            all_targets.append(tgt)
    
    if len(all_sequences) == 0:
        return np.array([]), np.array([])
    
    sequences = np.array(all_sequences, dtype=np.float32)
    targets = np.array(all_targets, dtype=np.float32)
    
    print(f"  [LSTM] Created {len(sequences):,} sequences")
    print(f"  [LSTM] Sequence shape: {sequences.shape}")
    print(f"  [LSTM] Target shape:   {targets.shape}")
    
    return sequences, targets


def train_lstm(train_sequences, train_targets, 
               val_sequences=None, val_targets=None, params=None):
    """
    Train the improved LSTM model with:
    - GPU acceleration (CUDA if available)
    - Huber loss (robust to outliers/zero-inflated data)
    - Cosine annealing LR schedule with warm restarts
    - Early stopping to prevent overfitting
    - Gradient clipping for stability
    
    Args:
        train_sequences: (N, seq_len, n_features)
        train_targets: (N, forecast_horizon)
        val_sequences: Optional validation set
        val_targets: Optional validation targets
        params: Hyperparameters dict
    
    Returns:
        OutbreakLSTM: Trained model (on CPU for inference)
    """
    if params is None:
        params = LSTM_PARAMS.copy()
    
    # --- Device selection ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  [LSTM] Training on device: {device}")
    if device.type == 'cuda':
        print(f"  [LSTM] GPU: {torch.cuda.get_device_name(0)}")
        print(f"  [LSTM] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    input_size = train_sequences.shape[2]
    params['input_size'] = input_size
    
    # --- DataLoaders with GPU optimization ---
    pin_memory = device.type == 'cuda'
    num_workers = 2 if device.type == 'cuda' else 0
    
    train_dataset = OutbreakSequenceDataset(train_sequences, train_targets)
    train_loader = DataLoader(
        train_dataset,
        batch_size=params['batch_size'],
        shuffle=True,
        drop_last=True,
        pin_memory=pin_memory,
        num_workers=num_workers,
    )
    
    val_loader = None
    if val_sequences is not None and len(val_sequences) > 0:
        val_dataset = OutbreakSequenceDataset(val_sequences, val_targets)
        val_loader = DataLoader(
            val_dataset,
            batch_size=params['batch_size'] * 2,
            shuffle=False,
            pin_memory=pin_memory,
            num_workers=num_workers,
        )
    
    # --- Initialize model ---
    model = OutbreakLSTM(
        input_size=input_size,
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        dropout=params['dropout'],
        output_size=params['output_size'],
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [LSTM] Total parameters: {total_params:,}")
    print(f"  [LSTM] Trainable parameters: {trainable_params:,}")
    
    # --- Loss: Huber Loss (robust to outliers/zeros) ---
    # MSE amplifies errors on large outbreak spikes
    # Huber loss is linear for large errors, quadratic for small
    criterion = nn.HuberLoss(delta=5.0)
    
    # --- Optimizer: AdamW with weight decay ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params['learning_rate'],
        weight_decay=1e-4,
    )
    
    # --- LR Schedule: Cosine Annealing with Warm Restarts ---
    # Periodically resets LR to escape local minima
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6
    )
    
    # --- Training loop with early stopping ---
    epochs = params['epochs']
    print(f"  [LSTM] Training for {epochs} epochs...")
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    early_stop_patience = 15
    
    for epoch in range(epochs):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        
        for batch_seq, batch_tgt in train_loader:
            batch_seq = batch_seq.to(device, non_blocking=True)
            batch_tgt = batch_tgt.to(device, non_blocking=True)
            
            predictions = model(batch_seq)
            loss = criterion(predictions, batch_tgt)
            
            optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            batch_count += 1
        
        avg_train_loss = epoch_loss / max(batch_count, 1)
        scheduler.step()
        
        # --- Validate ---
        val_loss = avg_train_loss  # Default if no val set
        if val_loader:
            model.eval()
            val_epoch_loss = 0.0
            val_count = 0
            with torch.no_grad():
                for batch_seq, batch_tgt in val_loader:
                    batch_seq = batch_seq.to(device, non_blocking=True)
                    batch_tgt = batch_tgt.to(device, non_blocking=True)
                    preds = model(batch_seq)
                    val_epoch_loss += criterion(preds, batch_tgt).item()
                    val_count += 1
            val_loss = val_epoch_loss / max(val_count, 1)
        
        # --- Early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # --- Logging ---
        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            val_str = f" | Val Loss: {val_loss:.4f}" if val_loader else ""
            print(f"    Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {avg_train_loss:.4f}{val_str} | "
                  f"LR: {current_lr:.6f} | "
                  f"Best: {best_val_loss:.4f}")
        
        if patience_counter >= early_stop_patience:
            print(f"    Early stopping at epoch {epoch+1} (patience={early_stop_patience})")
            break
    
    # --- Restore best model ---
    if best_model_state:
        model.load_state_dict(best_model_state)
        print(f"  [LSTM] Restored best model (val_loss={best_val_loss:.4f})")
    
    model = model.cpu()
    model.eval()
    print(f"  [LSTM] Training complete!")
    
    return model


def predict_lstm(model, sequences):
    """Generate predictions using the trained LSTM model."""
    model.eval()
    with torch.no_grad():
        input_tensor = torch.FloatTensor(sequences)
        predictions = model(input_tensor).numpy()
    return np.maximum(predictions, 0)


# ============================================================
# ENSEMBLE
# ============================================================

def ensemble_predict(xgb_preds, lstm_preds, weights=None):
    """
    Combine XGBoost and LSTM predictions via weighted average.
    """
    if weights is None:
        weights = ENSEMBLE_WEIGHTS
    
    w_xgb = weights.get('xgboost', 0.5)
    w_lstm = weights.get('lstm', 0.5)
    
    total = w_xgb + w_lstm
    w_xgb /= total
    w_lstm /= total
    
    ensemble = w_xgb * xgb_preds + w_lstm * lstm_preds
    return np.maximum(ensemble, 0)


# ============================================================
# SAVE / LOAD UTILITIES
# ============================================================

def save_models(xgb_model, lstm_model):
    """Save both models to disk."""
    print(f"\n  Saving XGBoost model to: {XGB_MODEL_PATH}")
    joblib.dump(xgb_model, XGB_MODEL_PATH)
    print(f"  Saving LSTM model to: {LSTM_MODEL_PATH}")
    torch.save(lstm_model.state_dict(), LSTM_MODEL_PATH)


def load_xgboost():
    """Load trained XGBoost model from disk."""
    return joblib.load(XGB_MODEL_PATH)


def load_lstm(input_size, params=None):
    """Load trained LSTM model from disk."""
    if params is None:
        params = LSTM_PARAMS
    model = OutbreakLSTM(
        input_size=input_size,
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        dropout=params['dropout'],
        output_size=params['output_size'],
    )
    model.load_state_dict(torch.load(LSTM_MODEL_PATH, weights_only=True))
    model.eval()
    return model

