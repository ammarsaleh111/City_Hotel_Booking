from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Count = Annotated[int, Field(ge=0, le=99999)]
Category = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Month = Literal[
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

FIELD_LABELS = {
    "LeadTime": "Lead time (days)",
    "ArrivalDateYear": "Arrival year",
    "ArrivalDateMonth": "Arrival month",
    "ArrivalDateWeekNumber": "Arrival week",
    "ArrivalDateDayOfMonth": "Arrival day",
    "StaysInWeekendNights": "Weekend nights",
    "StaysInWeekNights": "Weekday nights",
    "Adults": "Adults",
    "Children": "Children",
    "Babies": "Babies",
    "IsRepeatedGuest": "Returning guest",
    "PreviousCancellations": "Previous cancellations",
    "PreviousBookingsNotCanceled": "Previous completed bookings",
    "Meal": "Meal plan",
    "Country": "Country code",
    "MarketSegment": "Market segment",
    "DistributionChannel": "Distribution channel",
    "ReservedRoomType": "Reserved room type",
    "CustomerType": "Customer type",
    "Agent": "Agent code",
}


class Booking(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    LeadTime: Count
    ArrivalDateYear: Annotated[int, Field(ge=1900, le=9999)]
    ArrivalDateMonth: Month
    ArrivalDateWeekNumber: Annotated[int, Field(ge=1, le=53)]
    ArrivalDateDayOfMonth: Annotated[int, Field(ge=1, le=31)]
    StaysInWeekendNights: Count
    StaysInWeekNights: Count
    Adults: Count
    Children: Count | None = None
    Babies: Count
    IsRepeatedGuest: Annotated[int, Field(ge=0, le=1)]
    PreviousCancellations: Count
    PreviousBookingsNotCanceled: Count
    Meal: Category
    Country: Category | None = None
    MarketSegment: Category
    DistributionChannel: Category
    ReservedRoomType: Category
    CustomerType: Category

    @model_validator(mode="after")
    def validate_stay(self):
        if self.StaysInWeekendNights + self.StaysInWeekNights == 0:
            raise ValueError("Enter at least one night.")
        if self.Adults + (self.Children or 0) + self.Babies == 0:
            raise ValueError("Enter at least one guest.")
        return self


class ClassificationBooking(Booking):
    Agent: Category | None = None


class RegressionPrediction(BaseModel):
    model: str
    adr: float


class ClassificationPrediction(BaseModel):
    model: str
    canceled: bool
    cancellation_probability: float | None
