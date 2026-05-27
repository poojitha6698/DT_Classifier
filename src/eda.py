import matplotlib.pyplot as plt
import seaborn as sns

def plot_target_distribution(df):

    fig, ax = plt.subplots(figsize=(6,4))

    sns.countplot(x='Exited', data=df, ax=ax)

    plt.title("Target Variable Distribution")

    return fig


def plot_age_distribution(df):

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(df['Age'], kde=True, ax=ax)

    plt.title("Age Distribution")

    return fig


def plot_balance_distribution(df):

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(df['Balance'], kde=True, ax=ax)

    plt.title("Balance Distribution")

    return fig


def plot_heatmap(df):

    fig, ax = plt.subplots(figsize=(12,6))

    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)

    plt.title("Correlation Heatmap")

    return fig