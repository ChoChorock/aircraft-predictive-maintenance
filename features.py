import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#---Load data
cols = ["engine_id","cycle","op1","op2","op3"] + \
        [f"sensor_{i}" for i in range(1, 22)]

df = pd.read_csv("CMaps/train_FD001.txt",sep= ' ',header=None)
df.drop(columns=[26,27], inplace=True)
df.columns=cols

#STEP 1 CALCULATE (RUL)
#MAXIMUM CYCLE PER ENGINE = ENGINE LAST KNOWN CYCLE(failure point)
max_cycles = df.groupby("engine_id")['cycle'].max().reset_index()
max_cycles.columns=["engine_id","max_cycle"]

df = df.merge(max_cycles, on='engine_id')
df["RUL"] = df["max_cycle"] - df['cycle']
df.drop(columns=["max_cycle"], inplace=True)

print("RUL added")
print(df[["engine_id","cycle","RUL"]].head(10))
print("\nRUL stats:")
print(df["RUL"].describe())

#step 2: label anomaly
#Engines with RUL <=30 cycles are in danger zone
df['anomaly'] = (df['RUL'] <= 30).astype(int)
print("\nAnomaly distribution")
print(df["anomaly"].value_counts())

#Step3: Stop sensors with no variations (useless for ML)
#These sensors read same value always-no signal
drop_sensors = ["sensor_1","sensor_5","sensor_6",'sensor_10','sensor_16',"sensor_18","sensor_19"]
df.drop(columns=drop_sensors,inplace=True)
print("\nShape after dropping flat sensors:",df.shape)

#Step:4 Rolling average (smooth out noise)
#Sensors are noisy -5-cucle rolling mean captures trend better
sensor_cols = [c for c in df.columns if 'sensor' in c]
for col in sensor_cols:
    df[col] = df.groupby('engine_id')[col] \
                   .transform(lambda x:x.rolling(5,min_periods=1).mean())
print("ROlling average applied")

#STEP 5: Visualize RUL distribution
plt.figure(figsize=(8,4))
df['RUL'].hist(bins=50,color='steelblue',edgecolor='black')
plt.title("RUL Distribution Across All Engines")
plt.xlabel('Remaining Usefull Life (cycles)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('rul_distribution.png')
print("RUL chart saved")

#STEP 6: visualize anomaly zones for Engine 1
eng1 = df[df['engine_id']==1]
plt.figure=(12, 4)
plt.plot(eng1['cycle'],eng1['sensor_2'], color='steelblue', label='Sensor 2')
plt.axvspan(eng1[eng1['anomaly']==1]['cycle'].min(),eng1['cycle'].max(),alpha=0.3, color='red', label='Danger ZXone (RUL ≤ 30)')
plt.title('Engine 1 - sensor 2 with Anomaly Zone ')
plt.xlabel("Flight Cycle")
plt.ylabel("Sensor")
plt.legend()
plt.tight_layout()
plt.savefig("anomaly_zone.png")
print("Anonmaly zone chart saved!")

#Save features
df.to_csv("featured_data.csv", index=False)
print("Featured data saved as featured_data.csv")
print("\nFinal shap:",df.shape)