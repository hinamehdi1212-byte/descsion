# STEP 2: EDA (look at the data) - makes 5 figures
import matplotlib
matplotlib.use("Agg")  # save pictures without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from cleaning import BASE

FIGURES = BASE / "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name)
    plt.close()
    print("Saved:", name)


def run_eda(df, target):
    FIGURES.mkdir(exist_ok=True)

    print(df.head())
    print(df.describe())

    numbers = df.select_dtypes(include="number")
    cols = list(numbers.columns[:9])  # first 9 number columns

    # Figure 1: missing values
    plt.figure(figsize=(10, 5))
    df.isnull().sum().plot(kind="bar")
    plt.title("Missing values in each column")
    save("1_missing_values.png")

    # Figure 2: target column
    plt.figure(figsize=(8, 5))
    if df[target].nunique() <= 10:
        df[target].value_counts().plot(kind="bar")
    else:
        df[target].plot(kind="hist", bins=30)
    plt.title("Target: " + target)
    save("2_target.png")

    # Figure 3: histograms
    if cols:
        numbers[cols].hist(figsize=(12, 9), bins=20)
        save("3_histograms.png")

    # Figure 4: boxplots (to see outliers)
    if cols:
        plt.figure(figsize=(12, 9))
        for i, col in enumerate(cols):
            plt.subplot(3, 3, i + 1)
            sns.boxplot(y=df[col])
            plt.title(col)
        save("4_boxplots.png")

    # Figure 5: correlation heatmap
    if numbers.shape[1] > 1:
        plt.figure(figsize=(10, 8))
        sns.heatmap(numbers.corr(), annot=numbers.shape[1] <= 12, cmap="coolwarm")
        plt.title("Correlation between number columns")
        save("5_correlation.png")