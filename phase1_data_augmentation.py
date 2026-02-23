import pandas as pd
import numpy as np

print("="*70)
print("STEP 2: AUGMENTING DATA FOR ML TRAINING")
print("="*70)

# Load your clean data
df = pd.read_csv('experimental_data_clean.csv')

print(f"\nStarting with {len(df)} real tests...")

# Select only the features we need for ML
feature_columns = [
    'strain_delta',
    'recovery_rate', 
    'healing_efficiency',
    'residual_strain',
    'force_impact',
    'pressure_spike',
    'temp_delta',
    'force_delta'
]

# Create augmented dataset
augmented_data = []

for idx, row in df.iterrows():
    # Keep the original test
    augmented_data.append(row)
    
    # Generate 60 variations of each test
    # (This simulates slightly different impact angles, speeds, materials)
    for i in range(60):
        new_row = row.copy()
        
        # Add small realistic noise to measurements
        
        # Strain measurements: ±5% variation
        noise_strain = np.random.normal(0, 0.05)
        new_row['strain_delta'] = row['strain_delta'] * (1 + noise_strain)
        new_row['residual_strain'] = row['residual_strain'] * (1 + noise_strain)
        
        # Force measurements: ±10% variation
        noise_force = np.random.normal(0, 0.10)
        new_row['force_impact'] = max(100, row['force_impact'] * (1 + noise_force))
        new_row['force_delta'] = max(50, row['force_delta'] * (1 + noise_force))
        
        # Recovery rate: ±8% variation
        noise_recovery = np.random.normal(0, 0.08)
        new_row['recovery_rate'] = max(0.1, row['recovery_rate'] * (1 + noise_recovery))
        
        # Healing efficiency: ±5% variation (keep between 0-100%)
        noise_healing = np.random.normal(0, 0.05)
        new_row['healing_efficiency'] = np.clip(
            row['healing_efficiency'] * (1 + noise_healing), 0, 100
        )
        
        # Temperature: ±1°F variation
        new_row['temp_delta'] = row['temp_delta'] + np.random.normal(0, 1)
        
        # Pressure spike: keep same (binary)
        # Severity class: keep same (label)
        # Healing success: recalculate based on new efficiency
        new_row['healing_success'] = new_row['healing_efficiency'] > 80
        
        augmented_data.append(new_row)

# Create augmented dataframe
aug_df = pd.DataFrame(augmented_data)

print(f" Created {len(aug_df)} training samples from {len(df)} original tests")
print(f"   ({len(aug_df) // len(df)}x augmentation)")

# Show distribution of severity classes
print("\n Severity Class Distribution:")
print(aug_df['severity_class'].value_counts())

print("\n Healing Success Distribution:")
print(aug_df['healing_success'].value_counts())

# Save augmented dataset
aug_df.to_csv('mmod_training_data.csv', index=False)
print("\n Saved to: mmod_training_data.csv")
print(" Ready for ML training")
