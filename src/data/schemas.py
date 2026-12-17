from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TransactionSchema(BaseModel):
    # Transaction payload validation schema
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        str_min_length=1,
        str_max_length=256,
        allow_inf_nan=False,
        strict=True,
    )

    trans_date_trans_time: str = Field(
        ..., description="Timestamp of transaction in YYYY-MM-DD HH:MM:SS format"
    )
    cc_num: int = Field(
        ..., le=9223372036854775807, ge=1, description="Credit card number"
    )
    merchant: str = Field(..., description="Merchant name")
    category: str = Field(..., description="Transaction category")
    amt: float = Field(..., gt=0, le=1e12, description="Transaction amount")
    first: str = Field(..., description="First name of cardholder")
    last: str = Field(..., description="Last name of cardholder")
    gender: Literal["M", "F"] = Field(..., description="Gender of cardholder (M/F)")
    street: str = Field(..., description="Street address")
    city: str = Field(..., description="City of cardholder")
    state: str = Field(..., description="State of cardholder")
    zip: int = Field(..., le=99999, ge=0, description="Zip code")
    lat: float = Field(..., ge=-90, le=90, description="Latitude of cardholder")
    long: float = Field(..., ge=-180, le=180, description="Longitude of cardholder")
    city_pop: int = Field(
        ..., le=10000000000, ge=0, description="Population of cardholder's city"
    )
    job: str = Field(..., description="Job of cardholder")
    dob: str = Field(..., description="Date of birth of cardholder (YYYY-MM-DD)")
    trans_num: str = Field(..., description="Unique transaction ID")
    unix_time: int = Field(
        ..., le=253402300799, ge=0, description="Unix epoch timestamp"
    )
    merch_lat: float = Field(..., ge=-90, le=90, description="Latitude of merchant")
    merch_long: float = Field(..., ge=-180, le=180, description="Longitude of merchant")

    @model_validator(mode="after")
    def valid_dates(self):
        transaction = datetime.strptime(self.trans_date_trans_time, "%Y-%m-%d %H:%M:%S")
        birth = datetime.strptime(self.dob, "%Y-%m-%d")
        if birth > transaction or birth.year < 1800 or transaction.year > 2200:
            raise ValueError("Invalid transaction dates")
        return self
