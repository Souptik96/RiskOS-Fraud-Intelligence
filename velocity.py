"""
Velocity-based fraud detection
"""
import pandas as pd
from datetime import timedelta
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

def detect_burst(df: pd.DataFrame, window_minutes: int = 10, threshold: int = 5) -> List[Dict]:
    """
    Detect burst patterns in transaction velocity
    
    Args:
        df: DataFrame with columns ['timestamp', 'amount', 'transaction_id', etc.]
        window_minutes: Time window to check for burst patterns
        threshold: Number of transactions in window to trigger flag
    
    Returns:
        List of flagged transactions with risk information
    """
    try:
        # Convert timestamp to datetime
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        flagged = []
        
        for i in range(len(df)):
            current_time = df.iloc[i]['timestamp']
            window_start = current_time
            window_end = current_time + timedelta(minutes=window_minutes)
            
            # Count transactions in window
            window_mask = (
                (df['timestamp'] >= window_start) & 
                (df['timestamp'] <= window_end)
            )
            window_count = window_mask.sum()
            
            if window_count > threshold:
                # Get all transactions in the burst window
                window_transactions = df[window_mask]
                
                flagged.append({
                    "transaction": df.iloc[i].to_dict(),
                    "velocity_count": int(window_count),
                    "risk_factor": "high_velocity",
                    "risk_score": min(float(window_count) / threshold, 1.0),
                    "window_start": window_start.isoformat(),
                    "window_end": window_end.isoformat(),
                    "burst_transactions": window_transactions['transaction_id'].tolist()
                })
        
        # Remove duplicates based on transaction_id
        seen_ids = set()
        unique_flagged = []
        for item in flagged:
            txn_id = item['transaction']['transaction_id']
            if txn_id not in seen_ids:
                seen_ids.add(txn_id)
                unique_flagged.append(item)
        
        logger.info(f"Velocity check found {len(unique_flagged)} unique flagged transactions")
        return unique_flagged
        
    except Exception as e:
        logger.error(f"Error in velocity detection: {e}")
        return []

def detect_frequency_anomaly(df: pd.DataFrame, user_id: str = None, lookback_days: int = 30) -> List[Dict]:
    """
    Detect unusual transaction frequency patterns
    
    Args:
        df: Transaction DataFrame
        user_id: Optional user identifier for personalized thresholds
        lookback_days: Days to look back for establishing baseline
    
    Returns:
        List of flagged transactions
    """
    try:
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        # Calculate daily transaction counts
        df['date'] = df['timestamp'].dt.date
        daily_counts = df.groupby('date').size()
        
        if len(daily_counts) < 7:  # Need at least a week of data
            return []
        
        # Calculate baseline statistics
        mean_daily = daily_counts.mean()
        std_daily = daily_counts.std()
        
        flagged = []
        
        # Check each day for anomalies
        for date, count in daily_counts.items():
            if std_daily > 0:
                z_score = abs(count - mean_daily) / std_daily
                if z_score > 2.5:  # 2.5 standard deviations
                    day_transactions = df[df['date'] == date]
                    for _, txn in day_transactions.iterrows():
                        flagged.append({
                            "transaction": txn.to_dict(),
                            "frequency_anomaly": True,
                            "daily_count": int(count),
                            "baseline_mean": float(mean_daily),
                            "z_score": float(z_score),
                            "risk_factor": "frequency_anomaly",
                            "risk_score": min(z_score / 3.0, 1.0)
                        })
        
        return flagged
        
    except Exception as e:
        logger.error(f"Error in frequency anomaly detection: {e}")
        return []