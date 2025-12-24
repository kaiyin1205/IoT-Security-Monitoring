# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost_model import XGBClassifier  # <--- Đã mở khóa (Uncommented)
# from sklearn.ensemble import RandomForestClassifier  # <--- Đã đóng (Commented out)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load the dataset
data_path = 'RT_IOT2022.csv'
df = pd.read_csv(data_path)

# Data Preprocessing
print("\nPreprocessing the dataset...")
try:
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')

    # One-hot encoding
    categorical_columns = ['proto', 'service']
    df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

    # Label encode target
    le = LabelEncoder()
    df['Attack_type'] = le.fit_transform(df['Attack_type'])

    # Define features and target
    X = df.drop(columns=['Attack_type'])
    y = df['Attack_type']

    # Ensure feature consistency
    model_features = X.columns
    missing_features = set(model_features) - set(X.columns)
    for col in missing_features:
        X[col] = 0

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
except Exception as e:
    print(f"Error during preprocessing: {e}")
    exit()

# Train the XGBoost model

from xgboost_model import XGBClassifier
print("\nTraining the XGBOOST model...")
rf_model = XGBClassifier(eval_metric='logloss', random_state=42) 
rf_model.fit(X_train, y_train)

# Save the trained model
joblib.dump(rf_model, 'xgboost_model.pkl') # Đổi tên file save
print("Model saved as xgboost_model.pkl")

# Make predictions
print("\nMaking predictions...")
y_pred = rf_model.predict(X_test)

# Anomaly Detection Logic
anomalous_labels = [label for label in le.classes_ if label != 'Normal']
anomaly_predictions = [(index, pred) for index, pred in enumerate(y_pred) if le.inverse_transform([pred])[0] in anomalous_labels]

if len(anomaly_predictions) > 0:
    print(f"\nAnomalies Detected: {len(anomaly_predictions)} instances.")
    # Lưu file csv kết quả
    anomalies_df = pd.DataFrame(anomaly_predictions, columns=['Index', 'Predicted_Label'])
    anomalies_df['Predicted_Label'] = anomalies_df['Predicted_Label'].apply(lambda x: le.inverse_transform([x])[0])
    anomalies_df.to_csv('detected_anomalies_xgboost.csv', index=False)
    print("Detected anomalies saved.")
else:
    print("\nNo anomalies detected.")

# Evaluate the Model
print("\nConfusion Matrix:")
conf_matrix = confusion_matrix(y_test, y_pred)
print(conf_matrix)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Visualization
print("\nVisualizing results...")
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='g')
plt.title('Confusion Matrix - XGBoost Classifier') # Đã sửa tiêu đề
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()