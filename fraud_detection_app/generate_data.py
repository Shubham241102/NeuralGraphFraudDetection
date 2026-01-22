import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_fraud_data(n_normal=100, n_fraud_rings=3):
    data = []
    start_time = datetime.now()

    # 1. Generate Normal Transactions (Random behavior)
    for i in range(n_normal):
        sender = f"User_{random.randint(1000, 5000)}"
        receiver = f"User_{random.randint(1000, 5000)}"
        if sender != receiver:
            data.append([
                sender, receiver, 
                round(random.uniform(10, 2000), 2),
                start_time + timedelta(minutes=random.randint(1, 1000))
            ])

    # 2. Inject Fraud Rings (Circular Transactions: A -> B -> C -> A)
    for r in range(n_fraud_rings):
        ring_users = [f"Fraudster_{r}_{i}" for i in range(4)]
        amount = random.uniform(5000, 10000) # Higher amounts for fraud
        
        for i in range(len(ring_users)):
            sender = ring_users[i]
            receiver = ring_users[(i + 1) % len(ring_users)] # Loop back to start
            data.append([
                sender, receiver, 
                round(amount + random.uniform(-50, 50), 2),
                start_time + timedelta(minutes=random.randint(1000, 1100))
            ])

    df = pd.DataFrame(data, columns=['sender', 'receiver', 'amount', 'timestamp'])
    df.to_csv('transactions.csv', index=False)
    print("✅ Created 'transactions.csv' with injected fraud rings.")

if __name__ == "__main__":
    generate_fraud_data()