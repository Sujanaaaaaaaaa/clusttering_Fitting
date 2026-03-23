"""
This is the template file for the clustering and fitting assignment.
You will be expected to complete all the sections and
make this a fully working, documented file.
You should NOT change any function, file or variable names,
 if they are given to you here.
Make use of the functions presented in the lectures
and ensure your code is PEP-8 compliant, including docstrings.
Fitting should be done with only 1 target variable and 1 feature variable,
likewise, clustering should be done with only 2 variables.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as ss
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LinearRegression


def plot_relational_plot(df):
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x='Caloric Value', y='Protein', ax=ax)
    ax.set_title('Caloric Value vs Protein')
    plt.savefig('relational_plot.png')
    return


def plot_categorical_plot(df):
    fig, ax = plt.subplots()
    sns.histplot(df['Caloric Value'], bins=20, kde=True, ax=ax)
    ax.set_title('Distribution of Caloric Value')
    plt.savefig('categorical_plot.png')
    return


def plot_statistical_plot(df):
    fig, ax = plt.subplots()
    sns.boxplot(y=df['Caloric Value'], ax=ax)
    ax.set_title('Boxplot of Caloric Value')
    plt.savefig('statistical_plot.png')
    return


def statistical_analysis(df, col: str):
    mean = df[col].mean()
    stddev = df[col].std()
    skew = ss.skew(df[col])
    excess_kurtosis = ss.kurtosis(df[col])
    return mean, stddev, skew, excess_kurtosis


def preprocessing(df):
    # Drop unnecessary index columns
    df = df.drop(columns=['Unnamed: 0', 'Unnamed: 0.1'], errors='ignore')

    # Quick checks
    print(df.head())
    print(df.describe())
    print(df.corr(numeric_only=True))

    # Drop missing values
    df = df.dropna()

    return df


def writing(moments, col):
    print(f'For the attribute {col}:')
    print(f'Mean = {moments[0]:.2f}, '
          f'Standard Deviation = {moments[1]:.2f}, '
          f'Skewness = {moments[2]:.2f}, and '
          f'Excess Kurtosis = {moments[3]:.2f}.')

    if moments[2] > 0:
        skewness = "right skewed"
    elif moments[2] < 0:
        skewness = "left skewed"
    else:
        skewness = "not skewed"

    if moments[3] > 0:
        kurt = "leptokurtic"
    elif moments[3] < 0:
        kurt = "platykurtic"
    else:
        kurt = "mesokurtic"

    print(f'The data is {skewness} and {kurt}.')
    return


def perform_clustering(df, col1, col2):

    def plot_elbow_method(data):
        inertia = []
        k_range = range(2, 10)

        for k in k_range:
            model = KMeans(n_clusters=k, random_state=42)
            model.fit(data)
            inertia.append(model.inertia_)

        fig, ax = plt.subplots()
        ax.plot(k_range, inertia, marker='o')
        ax.set_title('Elbow Method')
        plt.savefig('elbow_plot.png')

    def one_silhouette_inertia(data):
        model = KMeans(n_clusters=3, random_state=42)
        labels = model.fit_predict(data)
        _score = silhouette_score(data, labels)
        _inertia = model.inertia_
        return _score, _inertia

    # Gather data
    data = df[[col1, col2]]

    # Scale data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # Find best clusters
    score, inertia = one_silhouette_inertia(data_scaled)
    print(f'Silhouette Score: {score:.2f}, Inertia: {inertia:.2f}')

    plot_elbow_method(data_scaled)

    # Final clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(data_scaled)

    centres = scaler.inverse_transform(kmeans.cluster_centers_)
    xkmeans = centres[:, 0]
    ykmeans = centres[:, 1]

    return labels, data, xkmeans, ykmeans, labels


def plot_clustered_data(labels, data, xkmeans, ykmeans, centre_labels):
    fig, ax = plt.subplots()
    scatter = ax.scatter(data.iloc[:, 0], data.iloc[:, 1], c=labels)
    ax.scatter(xkmeans, ykmeans, marker='x', s=100)
    ax.set_title('Clustered Data')
    plt.savefig('clustering.png')
    return


def perform_fitting(df, col1, col2):
    data = df[[col1, col2]].dropna()

    x = data[[col1]].values
    y = data[col2].values

    model = LinearRegression()
    model.fit(x, y)

    x_range = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
    y_pred = model.predict(x_range)

    return data, x_range, y_pred


def plot_fitted_data(data, x, y):
    fig, ax = plt.subplots()
    ax.scatter(data.iloc[:, 0], data.iloc[:, 1])
    ax.plot(x, y)
    ax.set_title('Fitted Data (Linear Regression)')
    plt.savefig('fitting.png')
    return


def main():
    df = pd.read_csv('data.csv')
    df = preprocessing(df)

    col = 'Caloric Value'

    plot_relational_plot(df)
    plot_statistical_plot(df)
    plot_categorical_plot(df)

    moments = statistical_analysis(df, col)
    writing(moments, col)

    clustering_results = perform_clustering(df, 'Fat', 'Carbohydrates')
    plot_clustered_data(*clustering_results)

    fitting_results = perform_fitting(df, 'Caloric Value', 'Protein')
    plot_fitted_data(*fitting_results)

    return


if __name__ == '__main__':
    main()
