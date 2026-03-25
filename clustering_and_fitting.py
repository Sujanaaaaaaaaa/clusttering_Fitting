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
    ax.set_xlabel('Caloric Value')
    ax.set_ylabel('Protein')

    plt.savefig('relational_plot.png')
    return


def plot_categorical_plot(df):
    fig, ax = plt.subplots()
    sns.histplot(df['Caloric Value'], kde=True, ax=ax)

    ax.set_title('Distribution of Caloric Value')
    ax.set_xlabel('Caloric Value')
    ax.set_ylabel('Frequency')

    plt.savefig('categorical_plot.png')
    return


def plot_statistical_plot(df):
    fig, ax = plt.subplots()
    sns.boxplot(y=df['Caloric Value'], ax=ax)

    ax.set_title('Boxplot of Caloric Value')
    ax.set_ylabel('Caloric Value')

    plt.savefig('statistical_plot.png')
    return


def statistical_analysis(df, col: str):
    mean = df[col].mean()
    stddev = df[col].std()
    skew = ss.skew(df[col])
    excess_kurtosis = ss.kurtosis(df[col])

    return mean, stddev, skew, excess_kurtosis


def preprocessing(df):
    print(df.head())
    print(df.describe())
    print(df.corr(numeric_only=True))

    df = df.drop(columns=['Unnamed: 0', 'Unnamed: 0.1'], errors='ignore')
    df = df.dropna()

    return df


def writing(moments, col):
    print(f'\nFor the attribute {col}:')
    print(f'Mean = {moments[0]:.2f}, '
          f'Standard Deviation = {moments[1]:.2f}, '
          f'Skewness = {moments[2]:.2f}, and '
          f'Excess Kurtosis = {moments[3]:.2f}.')

    if moments[2] > 0:
        skewness = 'right skewed'
    elif moments[2] < 0:
        skewness = 'left skewed'
    else:
        skewness = 'not skewed'

    if moments[3] > 0:
        kurt = 'leptokurtic'
    elif moments[3] < 0:
        kurt = 'platykurtic'
    else:
        kurt = 'mesokurtic'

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
        ax.set_xlabel('Number of Clusters')
        ax.set_ylabel('Inertia')

        plt.savefig('elbow_plot.png')

    def one_silhouette_inertia(data):
        model = KMeans(n_clusters=3, random_state=42)
        labels = model.fit_predict(data)

        _score = silhouette_score(data, labels)
        _inertia = model.inertia_

        return _score, _inertia

    data = df[[col1, col2]]

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    score, inertia = one_silhouette_inertia(data_scaled)
    print(f'\nSilhouette Score: {score:.2f}, Inertia: {inertia:.2f}')

    plot_elbow_method(data_scaled)

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(data_scaled)

    centres = scaler.inverse_transform(kmeans.cluster_centers_)
    xkmeans = centres[:, 0]
    ykmeans = centres[:, 1]

    # 🔥 Clustering prediction (NEW points)
    new_points = np.array([[10, 20], [5, 50]])
    new_scaled = scaler.transform(new_points)
    new_labels = kmeans.predict(new_scaled)

    print("New Data Predictions (Clusters):", new_labels)

    cenlabels = labels

    return labels, data, xkmeans, ykmeans, cenlabels, new_points


def plot_clustered_data(labels, data, xkmeans, ykmeans, centre_labels, new_points):
    fig, ax = plt.subplots()

    scatter = ax.scatter(data.iloc[:, 0], data.iloc[:, 1],
                         c=labels, cmap='viridis', label='Data')

    ax.scatter(xkmeans, ykmeans, marker='X', s=200,
               c='red', label='Centres')

    # 🔥 Plot new predicted points
    ax.scatter(new_points[:, 0], new_points[:, 1],
               c='black', marker='*', s=150, label='New Data')

    ax.set_title('Clustering Result')
    ax.set_xlabel('Fat')
    ax.set_ylabel('Carbohydrates')

    ax.legend()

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

    # 🔥 Fitting prediction
    sample = np.array([[200], [300]])
    predictions = model.predict(sample)

    print("Fitting Predictions:", predictions)

    return data, x_range, y_pred


def plot_fitted_data(data, x, y):
    fig, ax = plt.subplots()

    # 🔥 Confidence interval added
    sns.regplot(x=data.iloc[:, 0], y=data.iloc[:, 1],
                ci=95, ax=ax)

    ax.set_title('Fitted Line with Confidence Interval')
    ax.set_xlabel('Caloric Value')
    ax.set_ylabel('Protein')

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


if __name__ == '__main__':
    main()
