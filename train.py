import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib

#Load feartured data
df = pd.read_csv('featured_data.csv')

#Step 1 : Select sensor features only
sensor_cols = [c for c in df.columns if 'sensor' in c]
X = df[sensor_cols]
y = df['anomaly']

print("Features shape:",X.shape)
print("Anomaly distribution:\n",y.value_counts)

# Step 2: Scale Features  #normalize features to common scale
scaler = StandardScaler()     
X_scaled = scaler.fit_transform(X)
print("\n Features scaled")

# Step 3: train Isoaltion Forest
# conatamination =  0 % of anomalies in data (3100/20631 = 0.15)
model = IsolationForest(n_estimators=100,contamination=0.15,random_state=42)
model.fit(X_scaled)
print('Isolation Forest trained!')


#Step 4: Predict
#Isoaltion Forest returns: -1 = anomaly,  1 = normal
#Convert to: 1 = anomaly,  0 = normal (match our labels)
preds_raw = model.predict(X_scaled)
df['predicted_anomaly'] = (preds_raw == -1).astype(int)

#Step 5: Evaluate
print("\n--Classification Report---")
print(classification_report(y, df['predicted_anomaly']))

#Step 6: Confusion Matrix
cm = confusion_matrix(y, df['predicted_anomaly'])
plt.figure(figsize=(6,4))
sns.heatmap(cm,  annot=True, fmt='d', cmap='Reds', xticklabels=['Normal', 'Anomaly'],yticklabels=['Normal', 'Anomaly'])
plt.title('Confusion Matrix - Isolation Forest')
plt.ylabel('Actual')
plt.xlabel('predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Confusion matrix saved")

#Step 7: Anomaly score per engine
df['anomaly_score'] = model.decision_function(X_scaled) * -1
engine_risk = df.groupby('engine_id')['anomaly_score'].mean().reset_index()
engine_risk=engine_risk.rename(columns={'anomaly_score':'risk_score'})
engine_risk = engine_risk.sort_values('risk_score', ascending=False)

print("\nTop 10 highet risk engines:")
print(engine_risk.head(10))

#  Step:8Plot risk scores
plt.figure(figsize=(12, 4))
plt.bar(engine_risk['engine_id'],engine_risk['risk_score'], color='tomato', alpha=0.7)
plt.axhline(y=engine_risk['risk_score'].mean(), color='navy', linestyle='--', label='Average Risk')
plt.title('Risk Score per Engine')
plt.xlabel('Engine ID')
plt.ylabel('Engine Anomaly risk score')
plt.legend()
plt.tight_layout()
plt.savefig('engine_risk.png')
print('Risk score chart saved')

#Step 9: Save model and  Scaler
joblib.dump(model, 'anomaly_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
df.to_csv('predicted_data.csv',index=False)
print('Model and scaler saved')