import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df=pd.read_csv("data/creditcard.csv")
scaler=StandardScaler()
df['Amount']=scaler.fit_transform(df[['Amount']])
df['Time']=scaler.fit_transform(df[['Time']])
X=df.drop('Class',axis=1)
y=df['Class']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
np.save('data/X_train.npy',X_train)
np.save('data/X_test.npy',X_test)
np.save('data/Y_train.npy',y_train)
np.save('data/Y_test.npy',y_test)

print(f"training sample:{X_train.shape[0]}")
print(f"Testing sample:{X_test.shape[0]}")
print(f"Fraud in training: {y_train.sum()}")
print(f"Fraud in testing: {y_test.sum()}")