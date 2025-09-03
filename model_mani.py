import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb


data = pd.read_csv('/bank_transactions_data_2.csv')

data['TransactionDate'] = pd.to_datetime(data['TransactionDate'])
data['PreviousTransactionDate'] = pd.to_datetime(data['PreviousTransactionDate'])
data['DaysSinceLastTransaction'] = (data['TransactionDate'] - data['PreviousTransactionDate']).dt.days
data['AmountToBalanceRatio'] = data['TransactionAmount'] / data['AccountBalance']
data['TransactionHour'] = data['TransactionDate'].dt.hour  
data['TransactionDayOfWeek'] = data['TransactionDate'].dt.dayofweek 
data['IsWeekend'] = data['TransactionDayOfWeek'].apply(lambda x: 1 if x >= 5 else 0) 
data['AvgTransactionAmount'] = data.groupby('AccountID')['TransactionAmount'].transform('mean')  
data['TransactionCount'] = data.groupby('AccountID')['TransactionID'].transform('count')
data['UniqueDevicesUsed'] = data.groupby('AccountID')['DeviceID'].transform('nunique')  
data['UniqueLocations'] = data.groupby('AccountID')['Location'].transform('nunique')  
data['TransactionAmountStdDev'] = data.groupby('AccountID')['TransactionAmount'].transform('std')  
data['LargeTransactionFlag'] = (data['TransactionAmount'] > 0.5 * data['AccountBalance']).astype(int)  
data['MostUsedChannel'] = data.groupby('AccountID')['Channel'].transform(lambda x: x.mode()[0]) 
data['ChannelDiversity'] = data.groupby('AccountID')['Channel'].transform('nunique')  
data['PreferredMerchant'] = data.groupby('AccountID')['MerchantID'].transform(lambda x: x.mode()[0])  
data['UniqueMerchants'] = data.groupby('AccountID')['MerchantID'].transform('nunique')
data['DaysSinceLastTransaction'] = (data['TransactionDate'] - data['PreviousTransactionDate']).dt.days  
data['AmountToBalanceRatio'] = data['TransactionAmount'] / data['AccountBalance'] 



data['DaysSinceLastTransaction'] = (pd.to_datetime(data['TransactionDate']) -
                                    pd.to_datetime(data['PreviousTransactionDate'])).dt.days
data['AmountToBalanceRatio'] = data['TransactionAmount'] / data['AccountBalance']
data['TransactionHour'] = pd.to_datetime(data['TransactionDate']).dt.hour
data['TransactionDayOfWeek'] = pd.to_datetime(data['TransactionDate']).dt.dayofweek
data['IsWeekend'] = data['TransactionDayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
data['AvgTransactionAmount'] = data.groupby('AccountID')['TransactionAmount'].transform('mean')
data['TransactionCount'] = data.groupby('AccountID')['TransactionID'].transform('count')
data['UniqueDevicesUsed'] = data.groupby('AccountID')['DeviceID'].transform('nunique')
data['UniqueLocations'] = data.groupby('AccountID')['Location'].transform('nunique')
data['TransactionAmountStdDev'] = data.groupby('AccountID')['TransactionAmount'].transform('std')
data['LargeTransactionFlag'] = (data['TransactionAmount'] > 0.5 * data['AccountBalance']).astype(int)
data['ChannelDiversity'] = data.groupby('AccountID')['Channel'].transform('nunique')
data['UniqueMerchants'] = data.groupby('AccountID')['MerchantID'].transform('nunique')


features = ['TransactionAmount', 'AmountToBalanceRatio', 'DaysSinceLastTransaction',
            'TransactionHour', 'TransactionDayOfWeek', 'IsWeekend',
            'AvgTransactionAmount', 'TransactionCount', 'UniqueDevicesUsed',
            'UniqueLocations', 'TransactionAmountStdDev', 'LargeTransactionFlag',
            'ChannelDiversity', 'UniqueMerchants']

data_features = data[features].fillna(0) 
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_features)
optimal_clusters = 3  
kmeans = KMeans(n_clusters=optimal_clusters, random_state=42)
data['Cluster'] = kmeans.fit_predict(data_scaled)
data['ScaledAmount'] = scaler.fit_transform(data[['TransactionAmount']])
data['ScaledAge'] = scaler.fit_transform(data[['DaysSinceLastTransaction']])
data['PotentialFraud'] = (data['AmountToBalanceRatio'] > 0.8).astype(int)  
potential_frauds = data[data['PotentialFraud'] == 1]
print(f"Total Number of Potential Frauds using kmeans: {len(potential_frauds)}")
print("Potential Fraud Transactions:")
print(potential_frauds)


dbscan_features = ['TransactionAmount', 'AmountToBalanceRatio', 'DaysSinceLastTransaction',
                   'TransactionHour', 'TransactionDayOfWeek', 'IsWeekend',
                   'AvgTransactionAmount', 'TransactionCount', 'UniqueDevicesUsed',
                   'UniqueLocations', 'TransactionAmountStdDev', 'LargeTransactionFlag',
                   'ChannelDiversity', 'UniqueMerchants']
X_dbscan = data[dbscan_features].fillna(0)  
scaler = StandardScaler()
X_scaled_dbscan = scaler.fit_transform(X_dbscan)
dbscan = DBSCAN(eps=0.3, min_samples=5) 
dbscan_labels = dbscan.fit_predict(X_scaled_dbscan)
data['DBSCAN_Cluster'] = dbscan_labels
label_mapping = {-1: 'Fraud', 0: 'Normal', 1: 'Suspicious Group 1', 2: 'Suspicious Group 2'}
data['DBSCAN_Cluster'] = data['DBSCAN_Cluster'].map(label_mapping)
fraud_count_dbscan = len(data[data['DBSCAN_Cluster'] == 'Fraud'])
print(f"Total Number of Potential Frauds detected by DBSCAN: {fraud_count_dbscan}")


features = ['TransactionAmount', 'AmountToBalanceRatio', 'DaysSinceLastTransaction',
            'TransactionHour', 'TransactionAmountStdDev', 'LargeTransactionFlag',
            'UniqueDevicesUsed', 'UniqueLocations']
X = data[features].fillna(0)  
y = (data['Outlier_Prediction'] == 'Potential Fraud').astype(int) 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print("Linear Regression Model Performance (Refined Features):")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R-squared:", r2_score(y_test, y_pred))


logreg = LogisticRegression(random_state=42)
logreg.fit(X_train_scaled, y_train)
y_pred = logreg.predict(X_test_scaled)
print("Logistic Regression Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))


rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)
print("Random Forest Classifier Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf))


svc_model = SVC(random_state=42)
svc_model.fit(X_train_scaled, y_train)
y_pred_svc = svc_model.predict(X_test_scaled)
print("Support Vector Classifier (SVC) Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred_svc))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svc))
print("Classification Report:\n", classification_report(y_test, y_pred_svc))


xgb_model = xgb.XGBClassifier(random_state=42)
xgb_model.fit(X_train_scaled, y_train)
y_pred_xgb = xgb_model.predict(X_test_scaled)
print("XGBoost Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_xgb))
print("Classification Report:\n", classification_report(y_test, y_pred_xgb))