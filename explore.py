import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

#---- Column names (NASA dataset has no headers )
cols = ['engine_id', 'cycle', 'op1', 'op2', 'op3'] + \
       [f'sensor_{i}' for i  in range(1, 22)]

#-- Load data
df = pd.read_csv('CMaps/train_FD001.txt', sep=' ', header=None)
df.drop(columns=[26,27], inplace=True)                    #remove empty cols
df.columns=cols 

print("Shape",df.shape)
print("\nFirst 5 rows:")
print(df.head)
print("\nUnique engines:", df['engine_id'].nunique())
print("Max cycle:", df['cycle'].max)
print("\nMissing values:", df.isnull().sum().sum())


#---Plot sensor reading for one engine
engine_1 = df[df['engine_id']==1]
plt.figure(figsize=(12, 4))
plt.plot(engine_1['cycle'], engine_1['sensor_2'], color='steelblue')
plt.title('Engine 1 - sensor 2 Reading Over Flight Cycles')
plt.xlabel("Flight")
plt.ylabel("Sensor Value")
plt.tight_layout()
plt.savefig('engine_sensor_plot.png')
print("\nSensor plot saved")
