import numpy as np
import pandas as pd


def add_features(df):
    df = df.copy()

    df["TotalStayNights"] = (
        df["StaysInWeekendNights"] +
        df["StaysInWeekNights"]
    )

    df["TotalGuests"] = (
        df["Adults"] +
        df["Children"] +
        df["Babies"]
    )

    df["HasChildren"] = df["Children"].gt(0).where(
        df["Children"].notna()
    ).astype(float)

    df["HasBabies"] = (df["Babies"] > 0).astype(int)

    df["IsFamily"] = (
        (df["Children"] + df["Babies"]) > 0
    ).where(df["Children"].notna()).astype(float)

    df["IsSoloTraveler"] = (
        df["TotalGuests"] == 1
    ).where(df["TotalGuests"].notna()).astype(float)

    df["TotalPreviousBookings"] = (
        df["PreviousCancellations"] +
        df["PreviousBookingsNotCanceled"]
    )

    df["PreviousCancellationRate"] = (
        df["PreviousCancellations"] /
        df["TotalPreviousBookings"].replace(0, np.nan)
    )

    df["PreviousCancellationRate"] = (
        df["PreviousCancellationRate"].fillna(0)
    )

    df["LogLeadTime"] = np.log1p(df["LeadTime"])

    df["LogPreviousCancellations"] = np.log1p(
        df["PreviousCancellations"]
    )

    df["LogPreviousBookings"] = np.log1p(
        df["PreviousBookingsNotCanceled"]
    )

    df["WeekendRatio"] = (
        df["StaysInWeekendNights"] /
        df["TotalStayNights"].replace(0, np.nan)
    ).fillna(0)

    df["HasAgent"] = df["Agent"].notna().astype(int)

    months = {
        "January": 1, "February": 2,
        "March": 3, "April": 4,
        "May": 5, "June": 6,
        "July": 7, "August": 8,
        "September": 9, "October": 10,
        "November": 11, "December": 12
    }

    month = df["ArrivalDateMonth"].map(months)

    df["ArrivalMonthSin"] = np.sin(2 * np.pi * month / 12)
    df["ArrivalMonthCos"] = np.cos(2 * np.pi * month / 12)

    return df