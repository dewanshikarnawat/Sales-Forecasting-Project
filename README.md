# 📊 Sales Forecasting & Demand Intelligence System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sales-forecasting-dewanshi.streamlit.app/)

An end-to-end **Sales Forecasting and Demand Intelligence System** built on the Superstore retail dataset, combining time-series forecasting, anomaly detection, and product demand segmentation — all delivered through an interactive **Streamlit dashboard**.

This project was developed as part of a data analytics/data science internship, covering the complete workflow from raw data exploration to a deployed, business-ready decision-support tool.

### 🔗 Live Demo

**The dashboard is live and deployed on Streamlit Community Cloud:**

## 👉 [https://sales-forecasting-dewanshi.streamlit.app/](https://sales-forecasting-dewanshi.streamlit.app/)

No installation needed — click the link above to explore the Sales Overview, Forecast Explorer, Anomaly Report, and Product Demand Segments pages directly in your browser.

---

## 🚀 Project Overview

Retail businesses need reliable demand forecasts to plan inventory, avoid stock-outs, and respond quickly to unusual sales behavior. This project builds that capability from the ground up using four years of historical Superstore sales data.

**Core objectives:**
- Explore and understand historical sales trends, seasonality, and regional patterns
- Forecast future sales using multiple time-series models and select the best performer
- Detect anomalous sales weeks that may signal promotions, disruptions, or risk
- Segment products into demand clusters to guide inventory strategy
- Package all insights into a single interactive dashboard for business users

---

## 🧠 Key Insights

| Area | Insight |
|---|---|
| **Top Category** | Technology generates the highest total revenue |
| **Most Consistent Growth** | South region shows the steadiest year-over-year sales growth |
| **Shipping** | Average shipping time is ~9.22 days; South is fastest, Central is slowest |
| **Seasonality** | Sales consistently peak in November each year |
| **Best Forecast Model** | SARIMA — MAE: 13,579.97, RMSE: 14,639.49 (outperformed Prophet & XGBoost) |

**3-Month SARIMA Forecast**

| Month | Forecasted Sales |
|---|---|
| October 2018 | $58,251.81 |
| November 2018 | $75,098.27 |
| December 2018 | $77,550.44 |

---

## 🏗️ Project Workflow

The project is organized into progressive analytical tasks, all documented in `analysis.ipynb`:

1. **Data Loading, Merging & Deep Exploration** – Data cleaning and exploratory analysis to uncover category, regional, and shipping trends
2. **Time Series Analysis & Decomposition** – Trend, seasonality, and stationarity analysis of monthly sales
3. **Sales Forecasting (3 Models)** – SARIMA, Facebook Prophet, and XGBoost, evaluated using MAE, RMSE, and MAPE
4. **Category & Region-Level Forecasting** – Granular forecasts to identify the strongest-growth segments
5. **Anomaly Detection** – Isolation Forest and Z-Score methods applied to weekly sales to flag unusual behavior
6. **Product Demand Segmentation** – K-Means clustering of products by sales volume, growth, volatility, and order value
7. **Deployment** – All outputs integrated into an interactive Streamlit dashboard
8. **Executive Business Report** – Findings translated into actionable business recommendations

---

## 📁 Repository Structure

```
SalesForecasting_Dewanshi_Karnawat/
│
├── app.py                     # Streamlit dashboard application
├── analysis.ipynb             # Full analysis notebook (Tasks 1–8)
├── train.csv                  # Superstore sales dataset
├── requirements.txt           # Python dependencies
├── summary.docx               # Executive business report
└── charts/                    # Exported visualizations (EDA, forecasts, anomalies, clusters)
```

---

## 🖥️ Dashboard Features

The Streamlit app (`app.py`) is organized into four interactive pages:

### 1. 📊 Sales Overview
- Total sales KPI, yearly sales bar chart, and monthly sales trend line
- Interactive filters by Region and Category

### 2. 🔮 Forecast Explorer
- SARIMA-based sales forecasting by Category or Region
- Adjustable forecast horizon (1–3 months) via slider

### 3. 🚨 Anomaly Report
- Weekly sales anomaly detection using **Isolation Forest** and **Rolling Z-Score**
- Side-by-side comparison of flagged anomalies from both methods

### 4. 📦 Product Demand Segments
- K-Means clustering of product sub-categories (PCA-reduced visualization)
- Cluster summary table to guide inventory and stocking decisions

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python |
| **Dashboard** | Streamlit |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Forecasting** | Statsmodels (SARIMA), Prophet, XGBoost |
| **Machine Learning** | Scikit-learn (Isolation Forest, K-Means, PCA) |
| **Statistics** | SciPy |

---

## ⚙️ Installation & Local Setup

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/SalesForecasting_Dewanshi_Karnawat.git
cd SalesForecasting_Dewanshi_Karnawat
```

### 2. (Recommended) Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🌐 Deployment

### ☁️ Option 1: Use the Hosted App (Recommended)

The dashboard is deployed on **Streamlit Community Cloud** and is publicly accessible — no setup required:

**🔗 [https://sales-forecasting-dewanshi.streamlit.app/](https://sales-forecasting-dewanshi.streamlit.app/)**

Simply open the link in any browser to explore all four dashboard pages live. Anyone with the link can view and interact with it.

### 💻 Option 2: Run the Dashboard Locally

The dashboard runs on **Streamlit's local development server**. Once dependencies are installed, launch it with:

```bash
streamlit run app.py
```

or equivalently:

```bash
python -m streamlit run app.py
```

Once the server starts, Streamlit will display two URLs in your terminal:

```
Local URL:    http://localhost:8501
Network URL:  http://<your-local-ip>:8501
```

### 🔗 Accessing the app
- Open your browser and go to **[http://localhost:8501](http://localhost:8501)** to view the dashboard on your own machine
- To access it from another device on the same Wi-Fi/network, use the **Network URL** shown in the terminal instead
- If port `8501` is already in use, launch on a custom port:
  ```bash
  streamlit run app.py --server.port 8502
  ```
  then visit `http://localhost:8502`
- To stop the server, press `Ctrl + C` in the terminal

> 💡 Streamlit usually opens the app in your default browser automatically. If it doesn't, just copy the Local URL into any browser manually.

---

## 📓 Exploring the Analysis Notebook

For the full step-by-step analysis, model comparisons, and observations behind the dashboard, open:

```bash
jupyter notebook analysis.ipynb
```

This includes EDA, decomposition, model evaluation (SARIMA vs Prophet vs XGBoost), anomaly detection logic, and clustering methodology.

---

## 📈 Business Recommendations

1. **Increase inventory ahead of Q4** — Sales peak sharply in November; pre-stocking reduces stock-out risk
2. **Use SARIMA for production forecasting** — It delivered the lowest MAE and RMSE among the three models tested
3. **Monitor weekly anomaly alerts** — Combining Isolation Forest and Z-Score enables earlier detection of unusual demand shifts
4. **Apply cluster-specific stocking strategies** — Tailor inventory policy to each product segment's volume, growth, and volatility profile

---

## ⚠️ Limitations

Forecasts are based entirely on historical patterns and do not account for unforeseen events such as economic shocks, competitor actions, or supply chain disruptions. Models should be **retrained periodically** with the latest sales data to maintain accuracy.

---

## 👩‍💻 Author

**Dewanshi Karnawat**
Data Science / Data Analytics Internship Project

---

## 📄 License

This project is open-source and available for educational and portfolio purposes.
