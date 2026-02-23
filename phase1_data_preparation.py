import pandas as pd
import numpy as np

# Your actual experimental data from the table
test_data = {
    'test_id': [1, 2, 3, 4, 5, 6, 7, 8],
    'time_pre': ['13:30:00', '13:35:00', '13:40:00', '13:47:46', '13:50:00', '13:55:00', '14:00:00', '14:05:00'],
    'time_impact': ['13:30:05', '13:35:05', '13:40:05', '13:48:10', '13:50:05', '13:55:05', '14:00:05', '14:05:05'],
    'time_post': ['13:30:35', '13:35:35', '13:40:47', '13:48:44', '13:50:39', '13:55:43', '14:00:35', '14:05:40'],

    

    # Pre-Impact readings
    'temp_pre': [75.2, 71, 70.4, 83.6, 83.3, 83.4, 83.9, 83.8],
    'pressure_pre': [14.38, 14.37, 14.38, 14.43, 14.43, 14.4, 14.4, 14.4],
    'force_pre': [390, 332, 311, 252, 253, 261, 192, 315],
    'strain_pre': [1787, 1781, 1799, 1785, 1789, 1775, 1784, 1788],
    
    # Impact readings
    'temp_impact': [75.2, 71.6, 70.4, 83.2, 83.6, 83.6, 84, 85.3],
    'pressure_impact': [14.38, 14.39, 14.38, 14.43, 14.43, 14.4, 14.4, 14.4],
    'force_impact': [1512, 415, 311, 295, 3945, 307, 694, 653],
    'strain_impact': [1800, 1803, 1792, 1801, 1823, 1801, 1832, 1794],
    
    # Post-Impact readings
    'temp_post': [75, 71.7, 70.4, 83.2, 83.9, 83.6, 83.5, 85.2],
    'pressure_post': [14.38, 14.38, 14.39, 14.43, 14.43, 14.4, 14.4, 14.4],
    'force_post': [391, 304, 307, 253, 270, 273, 371, 489],
    'strain_post': [1788, 1788, 1794, 1787, 1777, 1784, 1789, 1790],
    
    # Recovery time
    # Recovery time
    'recovery_time_s': [30, 30, 42, 45, 34, 38, 30, 35]
}

df = pd.DataFrame(test_data)


# Convert timestamps to datetime and calculate time features
df['time_pre'] = pd.to_datetime(df['time_pre'], format='%H:%M:%S')
df['time_impact'] = pd.to_datetime(df['time_impact'], format='%H:%M:%S')
df['time_post'] = pd.to_datetime(df['time_post'], format='%H:%M:%S')

# Calculate actual elapsed times
df['time_to_impact'] = (df['time_impact'] - df['time_pre']).dt.total_seconds()
df['time_to_recovery'] = (df['time_post'] - df['time_impact']).dt.total_seconds()

# Anomaly indicator: timestamp recovery time differs from recorded recovery_time_s
df['time_discrepancy'] = abs(df['time_to_recovery'] - df['recovery_time_s'])


df = pd.DataFrame(test_data)

print("="*70)
print("STEP 1: CALCULATING FEATURES FROM YOUR EXPERIMENTAL DATA")
print("="*70)

# Feature 1: Strain Delta (how much deformation happened)
df['strain_delta'] = df['strain_impact'] - df['strain_pre']
print("\n Strain Delta (deformation magnitude):")
print(df[['test_id', 'strain_pre', 'strain_impact', 'strain_delta']])

# Feature 2: Recovery Rate (how fast did it heal)
df['recovery_rate'] = (df['strain_impact'] - df['strain_post']) / df['recovery_time_s']
print("\n Recovery Rate (healing speed):")
print(df[['test_id', 'recovery_time_s', 'recovery_rate']].round(2))

# Feature 3: Healing Efficiency (percentage of damage repaired)
df['healing_efficiency'] = ((df['strain_impact'] - df['strain_post']) / 
                            (df['strain_impact'] - df['strain_pre']) * 100)
# Handle division by zero
df['healing_efficiency'] = df['healing_efficiency'].fillna(0)
print("\n Healing Efficiency (% repaired):")
print(df[['test_id', 'healing_efficiency']].round(1))

# Feature 4: Residual Strain (permanent damage left over)
df['residual_strain'] = df['strain_post'] - df['strain_pre']
print("\n  Residual Strain (permanent damage):")
print(df[['test_id', 'residual_strain']])

# Feature 5: Pressure Spike Indicator (did pressure change suddenly?)
df['pressure_spike'] = (df['pressure_impact'] - df['pressure_pre']).abs() > 0.01
print("\n Pressure Spike Detected:")
print(df[['test_id', 'pressure_pre', 'pressure_impact', 'pressure_spike']])

# Feature 6: Temperature Delta
df['temp_delta'] = df['temp_impact'] - df['temp_pre']

# Feature 7: Force Delta (impact force change)
df['force_delta'] = df['force_impact'] - df['force_pre']
# Feature 8: Recovery Pattern (monotonic decrease = normal)
df['recovery_monotonic'] = (df['strain_post'] <= df['strain_impact']).astype(int)
# Now CLASSIFY each test based on severity
def classify_severity(row):
    """
    Classification rules:
    - RED: Pressure spike OR (high strain AND high force)
    - YELLOW: Moderate strain (>20) OR high force (>500)
    - GREEN: Minor impact
    """
    if row['pressure_spike'] == True:
        return 'RED'
    elif row['strain_delta'] > 30 and row['force_impact'] > 600:
        return 'RED'
    elif row['strain_delta'] > 20 or row['force_impact'] > 500:
        return 'YELLOW'
    else:
        return 'GREEN'

df['severity_class'] = df.apply(classify_severity, axis=1)

# Classify healing success (>80% efficiency = success)
df['healing_success'] = df['healing_efficiency'] > 80

print("\n" + "="*70)
print("FINAL CLASSIFICATIONS:")
print("="*70)
print(df[['test_id', 'strain_delta', 'force_impact', 'healing_efficiency', 
          'severity_class', 'healing_success']].round(1))

# Save to CSV
df.to_csv('experimental_data_clean.csv', index=False)
print("\n Saved to: experimental_data_clean.csv")
print(f" Created {len(df)} clean test records")
