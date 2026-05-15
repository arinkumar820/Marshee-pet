import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def professional_operation(file_path):
    print("=== Professional Data Science Operations ===")
    df = pd.read_csv(file_path)
    
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    df['time_delta'] = df['timestamp'].diff().dt.total_seconds().fillna(0)
    
    
    if 'accel_mag' not in df.columns:
        df['accel_mag'] = np.sqrt(df['accel_x']**2 + df['accel_y']**2 + df['accel_z']**2)
        df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)


    def label_activity(row):
        if row['gps_speed'] < 0.1 and row['motion_variance'] < 0.2: return 'Resting'
        elif row['gps_speed'] > 5: return 'Running'
        elif row['gps_speed'] > 0.5: return 'Walking'
        else: return 'Resting'
    df['label'] = df.apply(label_activity, axis=1)

    features = ['accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z', 'gps_speed', 'motion_variance', 'accel_mag', 'gyro_mag', 'time_delta']
    X = df[features]
    y = df['label']

    
    print("\n[1] Applying PCA for Dimensionality Reduction...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=0.95) 
    X_pca = pca.fit_transform(X_scaled)
    print(f"Reduced features from {X.shape[1]} to {X_pca.shape[1]} PCA components.")

    
    print("\n[2] Performing 5-Fold Cross-Validation...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_pca, y, cv=kf)
    
    print(f"Cross-Validation Scores: {cv_scores}")
    print(f"Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    
    clf.fit(X, y)
    importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    print("\n[3] Feature Importance (Raw Features):")
    print(importances)

    
    df['pca_1'] = X_pca[:, 0]
    df['pca_2'] = X_pca[:, 1]
    df.to_csv('professional_results.csv', index=False)
    print("\nOperations complete. 'professional_results.csv' created.")

if __name__ == "__main__":
    professional_operation('marshee_pet_activity_dataset_v2.csv')
