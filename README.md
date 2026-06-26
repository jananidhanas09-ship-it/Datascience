# Customer Segmentation and Market Basket Analysis System

This is a simple Flask web app for performing customer segmentation (RFM + KMeans) and market basket analysis (Apriori).

Setup

1. Create a virtual environment and install dependencies:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Install `wkhtmltopdf` if you want PDF export (used by `pdfkit`).

Usage

```bash
python app.py
# then open http://127.0.0.1:5000
```

Pages
- Home, Upload, Cleaning, EDA, Behavior (RFM), Segmentation, Market Basket, Insights, Results, Report.

Notes
- Ensure your CSV has columns like `InvoiceNo`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country` for full functionality.
