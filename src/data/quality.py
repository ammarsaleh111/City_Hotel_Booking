from src.data.loader import load_data
from src.data.prepare_data import clean_dataframe


def check_quality():
    df = clean_dataframe(load_data())

    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nNegative ADR:")
    print((df["ADR"] < 0).sum())

    print("\nBookings without guests:")
    guests = df["Adults"] + df["Children"] + df["Babies"]
    print((guests == 0).sum())

    print("\nADR statistics:")
    print(df["ADR"].describe())

    print("\nLeadTime statistics:")
    print(df["LeadTime"].describe())

    print("\nADR outliers:")
    q1 = df["ADR"].quantile(0.25)
    q3 = df["ADR"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[
        (df["ADR"] < lower) |
        (df["ADR"] > upper)
    ]

    print("Lower limit:", lower)
    print("Upper limit:", upper)
    print("Number of outliers:", len(outliers))

    print("\nData quality analysis completed")


if __name__ == "__main__":
    check_quality()