from flask import Flask, render_template, request, send_file
import pandas as pd
from sklearn.cluster import KMeans
import plotly.express as px
import plotly.io as pio
import os

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global dataframe
df = None

@app.route('/')
def upload_page():

    return render_template('upload.html')

@app.route('/analyze', methods=['POST'])
def analyze():

    global df

    file = request.files['file']

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)

    file.save(filepath)

    # Load dataset
    df = pd.read_csv(filepath)

    # Select features
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    # KMeans clustering
    kmeans = KMeans(
        n_clusters=5,
        random_state=42
    )

    df['Cluster'] = kmeans.fit_predict(X)

    # Cluster names
    cluster_names = {

        0: "Luxury Buyers",

        1: "Smart Shoppers",

        2: "Premium Loyalists",

        3: "Impulse Buyers",

        4: "Elite Customers"
    }

    df['Cluster_Name'] = df['Cluster'].map(cluster_names)

    # Plotly graph
    fig = px.scatter(

        df,

        x='Annual Income (k$)',

        y='Spending Score (1-100)',

        color='Cluster_Name',

        hover_data=['Gender', 'Age'],

        title='AI Customer Segmentation Matrix',

        template='plotly_dark'
    )

    fig.update_traces(

        marker=dict(

            size=14,

            line=dict(
                width=2,
                color='white'
            )
        )
    )

    fig.update_layout(

        paper_bgcolor='#0f172a',

        plot_bgcolor='#0f172a',

        font=dict(color='white'),

        title_font_size=28
    )

    graph_html = pio.to_html(
        fig,
        full_html=False
    )

    # Dashboard stats
    total_customers = len(df)

    avg_income = round(
        df['Annual Income (k$)'].mean(),
        1
    )

    avg_spending = round(
        df['Spending Score (1-100)'].mean(),
        1
    )

    dominant_cluster = df['Cluster_Name'].value_counts().idxmax()

    return render_template(

        'dashboard.html',

        graph_html=graph_html,

        total_customers=total_customers,

        avg_income=avg_income,

        avg_spending=avg_spending,

        dominant_cluster=dominant_cluster
    )

# DOWNLOAD REPORT

@app.route('/download_report')
def download_report():

    global df

    total_customers = len(df)

    avg_income = round(
        df['Annual Income (k$)'].mean(),
        1
    )

    avg_spending = round(
        df['Spending Score (1-100)'].mean(),
        1
    )

    dominant_cluster = df['Cluster_Name'].value_counts().idxmax()

    report_content = f"""

NEUROCLUSTER AI - CUSTOMER SEGMENTATION REPORT

--------------------------------------------------

Total Customers Analyzed: {total_customers}

Average Income: ₹{avg_income}k

Average Spending Score: {avg_spending}

Dominant Segment: {dominant_cluster}

--------------------------------------------------

AI Insights:

1. High-value customer groups demonstrate strong spending behavior.

2. AI clustering detected multiple unique purchasing patterns.

3. Premium customer segments contribute significantly to business value.

4. Smart shoppers show stable and optimized spending habits.

--------------------------------------------------

Generated dynamically using uploaded dataset.

Powered by NeuroCluster AI
Flask + K-Means Clustering + Plotly

"""

    with open(
        "customer_report.txt",
        "w", encoding="utf-8"
    ) as file:

        file.write(report_content)

    return send_file(

        "customer_report.txt",

        as_attachment=True
    )

if __name__ == "__main__":

    app.run(debug=True)