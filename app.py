from flask import Flask, render_template, request, redirect, url_for, send_file, session
import os
import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules
import plotly
import plotly.express as px
import json
import pdfkit

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'replace-this-with-a-secure-key'

# Folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
DATASET_FOLDER = os.path.join(BASE_DIR, 'dataset')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATASET_FOLDER, exist_ok=True)


def load_dataset(path):
    """Load dataset from CSV path into a pandas DataFrame."""
    return pd.read_csv(path, encoding='utf-8', low_memory=False)


def clean_data(df):
    """Perform cleaning: drop duplicates, handle missing, remove negative qty, convert dates, add TotalAmount."""
    # Before stats
    before = {
        'rows': int(df.shape[0]),
        'columns': int(df.shape[1]),
        'duplicates': int(df.duplicated().sum()),
        'missing_values': int(df.isnull().sum().sum())
    }

    # Drop duplicates
    df = df.drop_duplicates()

    # Convert date-like columns
    for col in df.columns:
        if 'date' in col.lower() or 'invoice date' in col.lower() or 'invoice' in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
            except Exception:
                pass

    # Remove negative quantities if present
    if 'Quantity' in df.columns:
        df = df[df['Quantity'] > 0]

    # Replace missing values with zeros for numeric, empty for object
    for c in df.columns:
        if df[c].dtype in [np.float64, np.int64]:
            df[c] = df[c].fillna(0)
        else:
            df[c] = df[c].fillna('')

    # Create TotalAmount if possible
    if 'Quantity' in df.columns and 'UnitPrice' in df.columns:
        df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    else:
        df['TotalAmount'] = 0

    after = {
        'rows': int(df.shape[0]),
        'columns': int(df.shape[1]),
        'duplicates': int(df.duplicated().sum()),
        'missing_values': int(df.isnull().sum().sum())
    }
    return df, before, after


def create_plotly_json(fig):
    """Return a JSON representation for Plotly plot embedding."""
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        f = request.files.get('file')
        if not f:
            return redirect(request.url)
        filename = f.filename
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        f.save(save_path)
        session['uploaded_file'] = save_path
        return redirect(url_for('upload'))

    df = None
    rows = cols = 0
    if 'uploaded_file' in session:
        try:
            df = load_dataset(session['uploaded_file'])
            rows, cols = df.shape
            preview = df.head(10).to_html(classes='table table-striped', index=False)
        except Exception as e:
            preview = f'<div class="alert alert-danger">Failed to load file: {e}</div>'
    else:
        preview = ''

    return render_template('upload.html', preview=preview, rows=rows, cols=cols)


@app.route('/cleaning')
def cleaning():
    if 'uploaded_file' not in session:
        return redirect(url_for('upload'))
    df = load_dataset(session['uploaded_file'])
    before_stats = {
        'rows': int(df.shape[0]),
        'columns': int(df.shape[1]),
        'duplicates': int(df.duplicated().sum()),
        'missing_values': int(df.isnull().sum().sum())
    }
    cleaned, before, after = clean_data(df.copy())
    # Save cleaned dataset
    cleaned_path = os.path.join(DATASET_FOLDER, 'cleaned.csv')
    cleaned.to_csv(cleaned_path, index=False)
    session['cleaned_file'] = cleaned_path
    before_html = pd.DataFrame([before]).to_html(classes='table table-bordered', index=False)
    after_html = pd.DataFrame([after]).to_html(classes='table table-bordered', index=False)
    return render_template('cleaning.html', before_html=before_html, after_html=after_html)


@app.route('/eda')
def eda():
    if 'cleaned_file' not in session:
        return redirect(url_for('cleaning'))
    df = pd.read_csv(session['cleaned_file'], low_memory=False)

    # Top selling products
    if 'Description' in df.columns and 'Quantity' in df.columns:
        top_products = df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
        fig1 = px.bar(top_products, x=top_products.index, y=top_products.values, labels={'x':'Product','y':'Quantity'}, title='Top Selling Products')
    else:
        fig1 = px.bar(x=[], y=[], title='Top Selling Products (insufficient data)')

    # Revenue by Country
    if 'Country' in df.columns and 'TotalAmount' in df.columns:
        rev_country = df.groupby('Country')['TotalAmount'].sum().sort_values(ascending=False).head(10)
        fig2 = px.pie(values=rev_country.values, names=rev_country.index, title='Revenue by Country')
    else:
        fig2 = px.pie(values=[], names=[], title='Revenue by Country (insufficient data)')

    # Monthly Sales Trend
    date_col = None
    for c in df.columns:
        if 'date' in c.lower() or 'invoice' in c.lower():
            date_col = c
            break
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        monthly = df.set_index(date_col).resample('M')['TotalAmount'].sum().reset_index()
        fig3 = px.line(monthly, x=date_col, y='TotalAmount', title='Monthly Sales Trend')
    else:
        fig3 = px.line(title='Monthly Sales Trend (no date column)')

    # Product Distribution
    if 'Description' in df.columns:
        prod_counts = df['Description'].value_counts().head(20)
        fig4 = px.bar(prod_counts, x=prod_counts.index, y=prod_counts.values, title='Product Distribution')
    else:
        fig4 = px.bar(title='Product Distribution (no product description)')

    return render_template('eda.html', fig1=create_plotly_json(fig1), fig2=create_plotly_json(fig2), fig3=create_plotly_json(fig3), fig4=create_plotly_json(fig4))


@app.route('/behavior')
def behavior():
    if 'cleaned_file' not in session:
        return redirect(url_for('cleaning'))
    df = pd.read_csv(session['cleaned_file'], low_memory=False)
    # Identify customer id and invoice/date columns
    cust_col = None
    inv_col = None
    date_col = None
    for c in df.columns:
        if 'customer' in c.lower():
            cust_col = c
        if 'invoice' in c.lower() and inv_col is None:
            inv_col = c
        if 'date' in c.lower() or 'invoice' in c.lower():
            date_col = c

    if cust_col is None or date_col is None:
        rfm_html = '<div class="alert alert-warning">Insufficient columns for RFM analysis.</div>'
        return render_template('behavior.html', rfm_table=rfm_html, summary={})

    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    snapshot_date = df[date_col].max() + pd.Timedelta(days=1)
    # Aggregate RFM
    rfm = df.groupby(cust_col).agg({date_col: lambda x: (snapshot_date - x.max()).days,
                                     inv_col: 'nunique' if inv_col in df.columns else (lambda x: x.nunique()),
                                     'TotalAmount': 'sum'})
    rfm.columns = ['Recency', 'Frequency', 'Monetary']
    rfm = rfm.reset_index()
    rfm_table_html = rfm.head(50).to_html(classes='table table-sm table-bordered', index=False)
    summary = rfm.describe().to_html(classes='table table-sm')
    # Save rfm
    rfm.to_csv(os.path.join(DATASET_FOLDER, 'rfm.csv'), index=False)
    session['rfm_file'] = os.path.join(DATASET_FOLDER, 'rfm.csv')
    return render_template('behavior.html', rfm_table=rfm_table_html, summary=summary)


@app.route('/segmentation', methods=['GET', 'POST'])
def segmentation():
    if 'rfm_file' not in session:
        return redirect(url_for('behavior'))
    rfm = pd.read_csv(session['rfm_file'])
    X = rfm[['Recency', 'Frequency', 'Monetary']].copy()
    X = X.fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow method
    inertias = []
    n_samples = X_scaled.shape[0]
    max_k = min(7, max(1, n_samples))
    K = range(1, max_k + 1)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    fig_elbow = px.line(x=list(K), y=inertias, markers=True, title='Elbow Method')

    # Choose k (basic heuristic or from POST)
    if request.method == 'POST':
        requested_k = int(request.form.get('n_clusters', 4))
        k = min(requested_k, n_samples)
        k = max(1, k)
    else:
        k = min(4, n_samples)
        k = max(1, k)

    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    rfm['cluster'] = labels
    # Silhouette score (k>1 and valid)
    sil_score = None
    if k > 1 and n_samples > 1:
        try:
            sil_score = silhouette_score(X_scaled, labels)
        except Exception:
            sil_score = None

    # Map clusters to segments by median Monetary
    cluster_summary = rfm.groupby('cluster')['Monetary'].median().sort_values(ascending=False)
    mapping = {}
    for i, cl in enumerate(cluster_summary.index):
        if i == 0:
            mapping[cl] = 'Premium Customers'
        elif i == 1:
            mapping[cl] = 'Loyal Customers'
        elif i == 2:
            mapping[cl] = 'Occasional Customers'
        else:
            mapping[cl] = 'At-Risk Customers'

    rfm['segment'] = rfm['cluster'].map(mapping)
    cluster_counts = rfm['segment'].value_counts().to_dict()

    # 2D visualization using first two scaled columns
    vis_df = pd.DataFrame(X_scaled, columns=['R','F','M'])
    vis_df['cluster'] = labels.astype(str)
    fig_cluster = px.scatter(vis_df, x='R', y='F', color='cluster', title='Cluster Visualization')

    # Save segmentation
    rfm.to_csv(os.path.join(DATASET_FOLDER, 'segmentation.csv'), index=False)
    session['seg_file'] = os.path.join(DATASET_FOLDER, 'segmentation.csv')

    # Warning if dataset too small
    warning = None
    if n_samples < 4:
        warning = f'Note: Dataset has only {n_samples} customer(s). K-Means clustering limited to {k} cluster(s).'

    return render_template('segmentation.html', fig_elbow=create_plotly_json(fig_elbow), fig_cluster=create_plotly_json(fig_cluster), cluster_counts=cluster_counts, sil_score=sil_score, n_clusters=k, table=rfm.head(50).to_html(classes='table table-sm table-bordered', index=False), warning=warning)


@app.route('/basket')
def basket():
    if 'cleaned_file' not in session:
        return redirect(url_for('cleaning'))
    df = pd.read_csv(session['cleaned_file'], low_memory=False)
    # Build basket: invoice x product matrix
    if 'InvoiceNo' in df.columns and 'Description' in df.columns:
        basket = (df.groupby(['InvoiceNo', 'Description'])['Quantity'].sum().unstack().fillna(0))
        basket = basket.applymap(lambda x: 1 if x > 0 else 0)
        freq_itemsets = apriori(basket, min_support=0.01, use_colnames=True)
        rules = association_rules(freq_itemsets, metric='lift', min_threshold=1)
        rules_sorted = rules.sort_values(['confidence','lift'], ascending=False).head(20)
        rules_html = rules_sorted[['antecedents','consequents','support','confidence','lift']].head(20).to_html(classes='table table-sm table-bordered')
        # Save
        freq_itemsets.to_csv(os.path.join(DATASET_FOLDER, 'freq_itemsets.csv'), index=False)
        rules_sorted.to_csv(os.path.join(DATASET_FOLDER, 'rules.csv'), index=False)
        session['rules_file'] = os.path.join(DATASET_FOLDER, 'rules.csv')
    else:
        rules_html = '<div class="alert alert-warning">Insufficient columns for Market Basket Analysis.</div>'

    return render_template('basket.html', rules_html=rules_html)


@app.route('/insights')
def insights():
    insights = []
    # Best customer segment
    seg_path = os.path.join(DATASET_FOLDER, 'segmentation.csv')
    if os.path.exists(seg_path):
        seg = pd.read_csv(seg_path)
        revenue_by_seg = seg.groupby('segment')['Monetary'].sum().sort_values(ascending=False)
        best_segment = revenue_by_seg.index[0]
        insights.append({'title':'Best Customer Segment', 'text':f'{best_segment} generates highest revenue.'})
        insights.append({'title':'Highest Revenue Segment', 'text':f'{best_segment} with revenue {revenue_by_seg.iloc[0]:.2f}'})

    # At-risk customers
    if os.path.exists(seg_path):
        seg = pd.read_csv(seg_path)
        if 'segment' in seg.columns:
            atrisk = seg[seg['segment']=='At-Risk Customers']
            insights.append({'title':'At-Risk Customers', 'text':f'{len(atrisk)} customers are at risk.'})

    # Frequent product combos
    rules_path = os.path.join(DATASET_FOLDER, 'rules.csv')
    if os.path.exists(rules_path):
        rules = pd.read_csv(rules_path)
        if not rules.empty:
            top = rules.iloc[0]
            insights.append({'title':'Top Association Rule', 'text':f"{top.get('antecedents')} -> {top.get('consequents')} (conf={top.get('confidence'):.2f})"})

    return render_template('insights.html', insights=insights)


@app.route('/results')
def results():
    sil = 'N/A'
    n_clusters = 'N/A'
    total_rules = 0
    top_rule = 'N/A'
    # silhouette stored in segmentation route via URL params? read file
    seg_path = os.path.join(DATASET_FOLDER, 'segmentation.csv')
    if os.path.exists(seg_path):
        seg = pd.read_csv(seg_path)
        if 'cluster' in seg.columns:
            n_clusters = seg['cluster'].nunique()

    rules_path = os.path.join(DATASET_FOLDER, 'rules.csv')
    if os.path.exists(rules_path):
        rules = pd.read_csv(rules_path)
        total_rules = len(rules)
        if total_rules>0:
            top = rules.iloc[0]
            top_rule = f"{top.get('antecedents')} -> {top.get('consequents')} (conf={top.get('confidence')})"

    return render_template('results.html', silhouette=sil, n_clusters=n_clusters, total_rules=total_rules, top_rule=top_rule)


@app.route('/report')
def report():
    # Render report HTML
    cleaned = None
    rfm = None
    seg = None
    rules = None
    if os.path.exists(os.path.join(DATASET_FOLDER, 'cleaned.csv')):
        cleaned = pd.read_csv(os.path.join(DATASET_FOLDER, 'cleaned.csv'))
    if os.path.exists(os.path.join(DATASET_FOLDER, 'rfm.csv')):
        rfm = pd.read_csv(os.path.join(DATASET_FOLDER, 'rfm.csv'))
    if os.path.exists(os.path.join(DATASET_FOLDER, 'segmentation.csv')):
        seg = pd.read_csv(os.path.join(DATASET_FOLDER, 'segmentation.csv'))
    if os.path.exists(os.path.join(DATASET_FOLDER, 'rules.csv')):
        rules = pd.read_csv(os.path.join(DATASET_FOLDER, 'rules.csv'))

    return render_template('report.html', cleaned=cleaned, rfm=rfm, seg=seg, rules=rules)


@app.route('/download_report')
def download_report():
    # Generate PDF using pdfkit (requires wkhtmltopdf installed)
    report_html = url_for('report', _external=True)
    pdf_path = os.path.join(DATASET_FOLDER, 'report.pdf')
    try:
        pdfkit.from_url(report_html, pdf_path)
        return send_file(pdf_path, as_attachment=True)
    except Exception as e:
        return f"PDF generation failed: {e}. Ensure wkhtmltopdf is installed. You can open the report page at {report_html}"


if __name__ == '__main__':
    app.run(debug=True)
