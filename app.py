import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# PAGE CONFIG

st.set_page_config(
    page_title="Superstore Analytics Dashboard",
    layout="wide"
)

# LOAD DATA

df = pd.read_csv("train.csv")


df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    dayfirst=True
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"],
    dayfirst=True
)


df["Year"] = df["Order Date"].dt.year

df["Month"] = df["Order Date"].dt.month

df["Month_Name"] = (
    df["Order Date"]
    .dt.to_period("M")
    .astype(str)
)


# SIDEBAR


page = st.sidebar.radio(
    "Dashboard Pages",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)

# PAGE 1 : SALES OVERVIEW


if page == "Sales Overview":

    st.title(
        "📊 Sales Overview Dashboard"
    )


    total_sales = df["Sales"].sum()


    st.metric(
        "Total Sales",
        f"${total_sales:,.2f}"
    )


    # Year Sales

    year_sales = (
        df.groupby("Year")["Sales"]
        .sum()
        .reset_index()
    )


    fig = px.bar(
        year_sales,
        x="Year",
        y="Sales",
        title="Total Sales by Year"
    )


    st.plotly_chart(fig)



    # Monthly Trend


    monthly_sales = (
        df.groupby("Month_Name")["Sales"]
        .sum()
        .reset_index()
    )


    fig2 = px.line(
        monthly_sales,
        x="Month_Name",
        y="Sales",
        title="Monthly Sales Trend"
    )


    st.plotly_chart(fig2)



    st.subheader(
        "Region and Category Analysis"
    )


    col1,col2 = st.columns(2)


    with col1:

        region = st.selectbox(
            "Select Region",
            df["Region"].unique()
        )


    with col2:

        category = st.selectbox(
            "Select Category",
            df["Category"].unique()
        )


    filtered = df[
        (df["Region"]==region)
        &
        (df["Category"]==category)
    ]


    st.dataframe(
        filtered
    )


# PAGE 2 : FORECAST EXPLORER


elif page == "Forecast Explorer":

    st.title(
        "🔮 Forecast Explorer"
    )


    from statsmodels.tsa.statespace.sarimax import SARIMAX


    def sarima_forecast(data, steps):

        monthly = (
    data.resample(
        "ME",
        on="Order Date"
    )["Sales"]
    .sum()
)


        model = SARIMAX(
            monthly,
            order=(1,1,1),
            seasonal_order=(1,1,1,12)
        )


        result = model.fit(
            disp=False
        )


        forecast = result.get_forecast(
            steps=steps
        )


        return forecast.predicted_mean




    option = st.selectbox(

        "Forecast By",

        [
            "Category",
            "Region"
        ]

    )



    months = st.slider(

        "Forecast Horizon (Months)",

        1,

        3,

        3

    )



    # CATEGORY FORECAST


    if option == "Category":


        selected = st.selectbox(

            "Select Category",

            df["Category"].unique()

        )


        filtered = df[
            df["Category"] == selected
        ]


        prediction = sarima_forecast(
            filtered,
            months
        )


        forecast_df = pd.DataFrame({

            "Month":prediction.index,

            "Predicted Sales":prediction.values

        })


        st.subheader(
            f"{selected} Forecast"
        )


        fig = px.line(

            forecast_df,

            x="Month",

            y="Predicted Sales",

            markers=True,

            title="SARIMA Sales Forecast"

        )


        st.plotly_chart(fig)



    # REGION FORECAST


    else:


        selected = st.selectbox(

            "Select Region",

            df["Region"].unique()

        )


        filtered = df[

            df["Region"] == selected

        ]


        prediction = sarima_forecast(

            filtered,

            months

        )


        forecast_df = pd.DataFrame({

            "Month":prediction.index,

            "Predicted Sales":prediction.values

        })



        st.subheader(

            f"{selected} Region Forecast"

        )


        fig = px.line(

            forecast_df,

            x="Month",

            y="Predicted Sales",

            markers=True,

            title="SARIMA Sales Forecast"

        )


        st.plotly_chart(fig)


    # Model Information

    st.success(

        "Forecast generated using SARIMA(1,1,1)(1,1,1,12) model"

    )


    st.info(

        "Model evaluation metrics were calculated during Task 4 training."

    )


# PAGE 3 : ANOMALY REPORT


elif page == "Anomaly Report":


    st.title(
        "🚨 Sales Anomaly Detection"
    )


    weekly_sales = (
        df.resample(
            "W",
            on="Order Date"
        )["Sales"]
        .sum()
        .reset_index()
    )


    # Isolation Forest


    iso = IsolationForest(
        contamination=0.05,
        random_state=42
    )


    weekly_sales["IF_Anomaly"] = (
        iso.fit_predict(
            weekly_sales[["Sales"]]
        )
    )


    anomalies = weekly_sales[
        weekly_sales["IF_Anomaly"]==-1
    ]



    fig = px.line(
        weekly_sales,
        x="Order Date",
        y="Sales",
        title="Isolation Forest Anomalies"
    )


    fig.add_scatter(
        x=anomalies["Order Date"],
        y=anomalies["Sales"],
        mode="markers",
        name="IF Anomaly"
    )


    st.plotly_chart(fig)


    st.dataframe(
        anomalies
    )



    # Z Score


    weekly_sales["RollingMean"] = (
        weekly_sales["Sales"]
        .rolling(8)
        .mean()
    )


    weekly_sales["RollingStd"] = (
        weekly_sales["Sales"]
        .rolling(8)
        .std()
    )


    weekly_sales["ZScore"] = (

        weekly_sales["Sales"]
        -
        weekly_sales["RollingMean"]

    ) / weekly_sales["RollingStd"]



    weekly_sales["Z_Anomaly"] = (

        weekly_sales["ZScore"]
        .abs()
        >
        1.8

    )


    z_anomaly = weekly_sales[
        weekly_sales["Z_Anomaly"]
    ]


    st.subheader(
        "Z Score Anomalies"
    )


    st.dataframe(
        z_anomaly
    )


    col1,col2,col3 = st.columns(3)


    col1.metric(
        "Isolation Forest",
        len(anomalies)
    )


    col2.metric(
        "Z Score",
        len(z_anomaly)
    )


    common = pd.merge(
        anomalies,
        z_anomaly,
        on="Order Date"
    )


    col3.metric(
        "Common",
        len(common)
    )


# PAGE 4 : PRODUCT SEGMENTATION


elif page == "Product Demand Segments":


    st.title(
        "📦 Product Demand Segmentation"
    )



    monthly_sales = (
        df.groupby(
            [
                "Sub-Category",
                "Year",
                "Month"
            ]
        )["Sales"]
        .sum()
        .reset_index()
    )



    total_sales = (
        df.groupby(
            "Sub-Category"
        )["Sales"]
        .sum()
    )


    average_order = (
        df.groupby(
            "Sub-Category"
        )["Sales"]
        .mean()
    )


    volatility = (
        monthly_sales
        .groupby(
            "Sub-Category"
        )["Sales"]
        .std()
    )


    yearly_sales = (
        df.groupby(
            [
                "Sub-Category",
                "Year"
            ]
        )["Sales"]
        .sum()
        .reset_index()
    )


    yearly_sales["Growth"] = (
        yearly_sales
        .groupby("Sub-Category")["Sales"]
        .pct_change()
    )


    growth = (
        yearly_sales
        .groupby("Sub-Category")
        ["Growth"]
        .mean()
    )



    cluster_df = pd.DataFrame({

        "Total Sales":total_sales,

        "Growth Rate":growth,

        "Sales Volatility":volatility,

        "Average Order Value":average_order

    }).fillna(0)



    scaler = StandardScaler()


    scaled_data = scaler.fit_transform(
        cluster_df
    )


    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )


    cluster_df["Cluster"] = (
        kmeans.fit_predict(
            scaled_data
        )
    )



    pca = PCA(
        n_components=2
    )


    pca_data = pca.fit_transform(
        scaled_data
    )


    cluster_df["PCA1"] = pca_data[:,0]

    cluster_df["PCA2"] = pca_data[:,1]



    fig = px.scatter(

        cluster_df,

        x="PCA1",

        y="PCA2",

        color="Cluster",

        hover_name=cluster_df.index,

        title="K-Means Product Demand Segmentation"

    )


    st.plotly_chart(fig)



    st.subheader(
        "Cluster Mapping"
    )


    st.dataframe(
        cluster_df[["Cluster"]]
    )



    st.subheader(
        "Cluster Summary"
    )


    st.dataframe(
        cluster_df.groupby("Cluster")
        .mean(numeric_only=True)
    )