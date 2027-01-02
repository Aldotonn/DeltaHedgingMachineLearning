import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)


class NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


SPECIAL_CLOSURES = pd.to_datetime(["2012-10-29", "2012-10-30", "2018-12-05"])


def trading_days(start="2010-01-01", end="2020-01-10"):
    """Days on which the New York market was open, as text like QUOTE_DATE."""
    days = pd.bdate_range(start, end)
    days = days.difference(NYSEHolidays().holidays(start, end)).difference(SPECIAL_CLOSURES)
    return list(days.strftime("%Y-%m-%d"))