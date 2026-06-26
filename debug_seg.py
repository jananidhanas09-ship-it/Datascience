import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path

path = Path('uploads/sample_retail.csv')
print('loading', path)
df = pd.read_csv(path, low_memory=False)
print('customers unique', df['CustomerID'].nunique())
print('columns', df.columns.tolist())
df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
print('InvoiceDate dtype', df['InvoiceDate'].dtype)
print('max date', df['InvoiceDate'].max())
snapshot = df['InvoiceDate'].max() + pd.Timedelta(days=1)
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalAmount': 'sum'
})
rfm.columns = ['Recency', 'Frequency', 'Monetary']
print('RFM data')
print(rfm)
X = rfm[['Recency', 'Frequency', 'Monetary']].copy().fillna(0)
print('X shape', X.shape)
print('X dtypes', X.dtypes)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print('X_scaled shape', X_scaled.shape)
for k in range(1, 6):
    try:
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X_scaled)
        print('k', k, 'inertia', km.inertia_)
    except Exception as e:
        print('k', k, 'error', type(e).__name__, e)
