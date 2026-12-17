"""Miami weather: past observations + 16-day forecast + historical averages,
two months on one page.

Run locally:  streamlit run app.py
Data source:  Open-Meteo (free, no API key needed)
"""
import calendar
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import requests
import streamlit as st

# =============== 1. Settings: change the place or the trip dates here ===============
PLACE = "Miami"
LAT, LON = 25.76, -80.19
PLACE_TZ = "America/New_York"
TRIP = (date(2027, 1, 12), date(2027, 1, 16))  # dates highlighted by default; set to None to disable
NORMAL_YEARS = 10    # how many past years go into the "historical average"
FORECAST_DAYS = 16   # Open-Meteo's forecast limit
PAST_DAYS = 92       # Open-Meteo's look-back limit
ACCUWEATHER = "https://www.accuweather.com/en/us/miami/33128/{month}-weather/347936"

FORECAST_API = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"

OBS, FCST, NORM = "Observed", "Forecast", "Average"  # every day is one of these three kinds

# WMO weather code -> (icon, description)
WMO = {
    0: ("☀️", "Clear"), 1: ("🌤️", "Mainly clear"), 2: ("⛅", "Partly cloudy"), 3: ("☁️", "Overcast"),
    45: ("🌫️", "Fog"), 48: ("🌫️", "Rime fog"),
    51: ("🌦️", "Light drizzle"), 53: ("🌦️", "Drizzle"), 55: ("🌦️", "Dense drizzle"),
    56: ("🌧️", "Freezing drizzle"), 57: ("🌧️", "Freezing drizzle"),
    61: ("🌧️", "Light rain"), 63: ("🌧️", "Rain"), 65: ("🌧️", "Heavy rain"),
    66: ("🌧️", "Freezing rain"), 67: ("🌧️", "Freezing rain"),
    71: ("🌨️", "Light snow"), 73: ("🌨️", "Snow"), 75: ("🌨️", "Heavy snow"), 77: ("🌨️", "Snow grains"),
    80: ("🌦️", "Light showers"), 81: ("🌧️", "Showers"), 82: ("⛈️", "Violent showers"),
    85: ("🌨️", "Snow showers"), 86: ("🌨️", "Heavy snow showers"),
    95: ("⛈️", "Thunderstorm"), 96: ("⛈️", "Thunderstorm with hail"),
    97: ("⛈️", "Heavy thunderstorm"), 99: ("⛈️", "Thunderstorm with hail"),
}


# =============== 2. Loading data (everything here is cached) ===============
def unit_params(unit: str) -> dict:
    if unit == "°F":
        return {"temperature_unit": "fahrenheit", "precipitation_unit": "inch"}
    return {"temperature_unit": "celsius", "precipitation_unit": "mm"}


def get_json(url: str, params: dict) -> dict:
    """Call Open-Meteo. Raises on failure: a raised error is never cached, so the next run retries."""
    resp = requests.get(url, params=params, timeout=60)
    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError(f"HTTP {resp.status_code}, response was not JSON") from None
    if not resp.ok or data.get("error"):
        raise RuntimeError(data.get("reason") or f"HTTP {resp.status_code}")
    return data


@st.cache_data(ttl=timedelta(hours=24), show_spinner="Loading observations and forecast...")
def load_recent(unit: str) -> tuple[pd.DataFrame, datetime]:
    """Past 92 days + next 16 days in one request. The cache expires after 24 hours,
    so the next visit after that reloads automatically."""
    data = get_json(FORECAST_API, {
        "latitude": LAT, "longitude": LON, "timezone": PLACE_TZ,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,weather_code",
        "past_days": PAST_DAYS, "forecast_days": FORECAST_DAYS,
        **unit_params(unit),
    })
    df = pd.DataFrame(data["daily"]).rename(columns={
        "time": "date",
        "temperature_2m_max": "tmax",
        "temperature_2m_min": "tmin",
        "precipitation_sum": "precip",
        "precipitation_probability_max": "rain_prob",
        "weather_code": "code",
    })
    df["date"] = pd.to_datetime(df["date"])
    return df, datetime.now(timezone.utc)  # the timestamp is cached with the data = "last updated"


@st.cache_data(ttl=timedelta(days=30), show_spinner="Computing historical averages (slow only the first time)...")
def load_normals(unit: str) -> pd.DataFrame:
    """Every day of the past N years, averaged by month and day.
    History does not change, so this is cached for 30 days."""
    last_year = date.today().year - 1
    data = get_json(ARCHIVE_API, {
        "latitude": LAT, "longitude": LON, "timezone": PLACE_TZ,
        "start_date": f"{last_year - NORMAL_YEARS + 1}-01-01",
        "end_date": f"{last_year}-12-31",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        **unit_params(unit),
    })
    df = pd.DataFrame(data["daily"])
    day = pd.to_datetime(df["time"])
    wet_threshold = 0.04 if unit == "°F" else 1.0  # a day counts as rainy at >= 1 mm
    return (
        df.assign(month=day.dt.month, day=day.dt.day,
                  wet=df["precipitation_sum"] >= wet_threshold)
        .groupby(["month", "day"])
        .agg(norm_tmax=("temperature_2m_max", "mean"),
             norm_tmin=("temperature_2m_min", "mean"),
             norm_wet=("wet", "mean"))       # share of years with rain on that day
        .reset_index()
    )


def build_table(recent, normals, start, end, today) -> pd.DataFrame:
    """Join the three sources into one table: one row per day in the range,
    with a `kind` column saying which source that day comes from."""
    df = pd.DataFrame({"date": pd.date_range(start, end)})
    df = df.merge(recent, on="date", how="left")
    df["month"], df["day"] = df["date"].dt.month, df["date"].dt.day
    df = df.merge(normals, on=["month", "day"], how="left").drop(columns=["month", "day"])

    has_data = df["tmax"].notna()
    df["kind"] = NORM                                   # no observation and no forecast -> average
    df.loc[has_data & (df["date"] < today), "kind"] = OBS
    df.loc[has_data & (df["date"] >= today), "kind"] = FCST

    # Display columns: real data where it exists, historical average otherwise
    df["hi"] = df["tmax"].fillna(df["norm_tmax"])
    df["lo"] = df["tmin"].fillna(df["norm_tmin"])
    df["rain_pct"] = df["rain_prob"].where(df["kind"] == FCST)
    is_norm = df["kind"] == NORM
    df.loc[is_norm, "rain_pct"] = df.loc[is_norm, "norm_wet"] * 100
    return df


# =============== 3. Three views: calendar / charts / table ===============
CAL_CSS = """
<style>
.mw-cal{width:100%;table-layout:fixed;border-collapse:separate;border-spacing:3px;
        font-size:.8rem;line-height:1.3;margin-bottom:.75rem}
.mw-cal caption{font-weight:600;font-size:1rem;text-align:left;padding:.25rem 2px}
.mw-cal th{font-weight:400;opacity:.6;text-align:center;border:none;padding:2px 0}
.mw-cal td{border:none;border-radius:6px;padding:4px 2px;text-align:center;
           vertical-align:top;height:4.9rem}
.mw-obs{background:rgba(128,128,128,.16)}
.mw-fc{background:rgba(37,125,224,.20)}
.mw-norm{box-shadow:inset 0 0 0 1px rgba(128,128,128,.28)}
.mw-off{opacity:.35}
.mw-today{box-shadow:inset 0 0 0 2px currentColor}
.mw-trip{outline:2px solid #f47230;outline-offset:-2px}
.mw-d{font-size:.7rem;opacity:.7;text-align:left;padding-left:4px}
.mw-today .mw-d{font-weight:700;opacity:1}
.mw-i{font-size:1.1rem;min-height:1.45rem}
.mw-r{font-size:.7rem;opacity:.8}
.mw-legend{font-size:.8rem;display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin:.25rem 0 .5rem}
.mw-key{display:inline-block;width:.9rem;height:.9rem;border-radius:3px;
        vertical-align:-2px;margin-right:.3rem}
</style>
"""
KIND_CLASS = {OBS: "mw-obs", FCST: "mw-fc", NORM: "mw-norm"}


def temp_text(x) -> str:
    return "–" if pd.isna(x) else f"{x:.0f}°"


def rain_text(row, unit: str) -> str:
    """Bottom line of a calendar cell: the actual amount for observed days,
    a chance of rain for forecast and average days."""
    if row.kind == OBS:
        if pd.isna(row.precip) or row.precip < (0.01 if unit == "°F" else 0.1):
            return "dry"
        return f"{row.precip:.2f} in" if unit == "°F" else f"{row.precip:.1f} mm"
    if pd.isna(row.rain_pct):
        return "&nbsp;"
    return f"💧{'≈' if row.kind == NORM else ''}{row.rain_pct:.0f}%"


def calendar_html(table, year, month, today, trip, unit) -> str:
    """One month as a plain HTML table."""
    rows = {r.date.date(): r for r in table.itertuples()}
    html = [f'<table class="mw-cal"><caption>{calendar.month_name[month]} {year}</caption><tr>']
    html += [f"<th>{d}</th>" for d in ("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat")]
    html.append("</tr>")
    for week in calendar.Calendar(firstweekday=6).monthdatescalendar(year, month):
        html.append("<tr>")
        for d in week:
            row = rows.get(d)
            if d.month != month:                    # filler cell from the previous/next month
                html.append("<td></td>")
            elif row is None:                       # in this month but outside the date range
                html.append(f'<td class="mw-off"><div class="mw-d">{d.day}</div></td>')
            else:
                classes = [KIND_CLASS[row.kind]]
                if d == today.date():
                    classes.append("mw-today")
                if trip and trip[0] <= d <= trip[1]:
                    classes.append("mw-trip")
                icon = "&nbsp;" if pd.isna(row.code) else WMO.get(int(row.code), ("", ""))[0]
                approx = "≈" if row.kind == NORM else ""
                html.append(
                    f'<td class="{" ".join(classes)}">'
                    f'<div class="mw-d">{d.day}</div>'
                    f'<div class="mw-i">{icon}</div>'
                    f"<div>{approx}<b>{temp_text(row.hi)}</b> {temp_text(row.lo)}</div>"
                    f'<div class="mw-r">{rain_text(row, unit)}</div></td>'
                )
        html.append("</tr>")
    html.append("</table>")
    return "".join(html)


CAL_LEGEND = (
    '<div class="mw-legend">'
    '<span><span class="mw-key mw-obs"></span>Observed</span>'
    '<span><span class="mw-key mw-fc"></span>Forecast</span>'
    '<span><span class="mw-key mw-norm"></span>≈ Historical average (not a forecast)</span>'
    '<span><span class="mw-key mw-today"></span>Today</span>'
    '<span><span class="mw-key mw-trip"></span>Highlighted</span>'
    "<span><b>Bold</b> high · regular low</span>"
    "</div>"
)


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def date_axis(table) -> alt.X:
    """Both charts share this date axis so they line up vertically."""
    return alt.X("date:T", title=None,
                 axis=alt.Axis(format="%m/%d", labelAngle=0, grid=False),
                 scale=alt.Scale(domain=[table["date"].min(),
                                         table["date"].max() + pd.Timedelta(days=1)]))


def temp_chart(table, today, trip, unit) -> alt.LayerChart:
    """High/low temperature lines. Color = high or low, line style = observed/forecast/average."""
    orange, blue = ("#e76624", "#338ced") if is_dark() else ("#f47230", "#257de0")
    obs, fcst = table[table["kind"] == OBS], table[table["kind"] == FCST]
    if len(obs) and len(fcst):
        fcst = pd.concat([obs.tail(1), fcst])  # start the forecast line where the observed line ends

    def segment(df, hi_col, lo_col, name):
        return df[["date", hi_col, lo_col]].set_axis(["date", "High", "Low"], axis=1).assign(segment=name)

    long = pd.concat([
        segment(table, "norm_tmax", "norm_tmin", NORM),  # the average spans the whole range as a reference
        segment(obs, "tmax", "tmin", OBS),
        segment(fcst, "tmax", "tmin", FCST),
    ]).melt(id_vars=["date", "segment"], var_name="metric", value_name="temp")

    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=date_axis(table),
        y=alt.Y("temp:Q", title=unit, scale=alt.Scale(zero=False)),
        color=alt.Color("metric:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["High", "Low"], range=[orange, blue])),
        strokeDash=alt.StrokeDash("segment:N", title=None, legend=alt.Legend(orient="top", symbolSize=400),
                                  scale=alt.Scale(domain=[OBS, FCST, NORM],
                                                  range=[[1, 0], [6, 4], [2, 3]])),
        opacity=alt.condition(alt.datum["segment"] == NORM, alt.value(0.5), alt.value(1.0)),
    )

    # Hover: a vertical line that follows the mouse, plus all the numbers for that day
    tip = table.assign(
        high=table["hi"].round(), low=table["lo"].round(),
        avg_high=table["norm_tmax"].round(), avg_low=table["norm_tmin"].round(),
    )
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["date"],
                                empty=False, clear="pointerout")
    crosshair = alt.Chart(tip).mark_rule(strokeWidth=1).encode(
        x="date:T",
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%m/%d %a"),
                 alt.Tooltip("kind:N", title="Type"),
                 alt.Tooltip("high:Q", title="High"), alt.Tooltip("low:Q", title="Low"),
                 alt.Tooltip("avg_high:Q", title="Average high"),
                 alt.Tooltip("avg_low:Q", title="Average low")],
    ).add_params(hover)

    layers = []
    if trip:
        band = pd.DataFrame({"start": [pd.Timestamp(trip[0])],
                             "end": [pd.Timestamp(trip[1]) + pd.Timedelta(days=1)]})
        layers.append(alt.Chart(band).mark_rect(color="#888888", opacity=0.15)
                      .encode(x="start:T", x2="end:T"))
        layers.append(alt.Chart(band.assign(label="Highlighted"))
                      .mark_text(align="left", dx=4, dy=-4, baseline="top", color="#888888")
                      .encode(x="start:T", y=alt.value(0), text="label"))
    layers.append(lines)
    if table["date"].min() <= today <= table["date"].max():
        now = alt.Chart(pd.DataFrame({"date": [today], "label": ["Today"]}))
        layers.append(now.mark_rule(color="#888888", strokeWidth=1).encode(x="date:T"))
        layers.append(now.mark_text(align="left", dx=4, dy=-4, baseline="top", color="#888888")
                      .encode(x="date:T", y=alt.value(0), text="label"))
    layers.append(crosshair)
    return alt.layer(*layers).properties(height=340)


def rain_chart(table, unit) -> alt.Chart:
    """Chance-of-rain bars (today onward only; past amounts are in the calendar and the table)."""
    dark, light = ("#338ced", "#0f4a96") if is_dark() else ("#257de0", "#9dc8f7")
    forecast_label, average_label = "Forecast chance", "Historical rain frequency"
    df = table[table["rain_pct"].notna()].assign(
        category=lambda d: d["kind"].map({FCST: forecast_label, NORM: average_label}),
        chance=lambda d: d["rain_pct"].round(),
        end=lambda d: d["date"] + pd.Timedelta(hours=20),  # each bar covers 20 hours, leaving a gap
    )
    # Each bar is a rectangle: x -> x2 is one day wide, y2=0 is the bottom edge
    bars = alt.Chart(df).mark_rect(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    return bars.encode(
        x=date_axis(table),
        x2="end:T",
        y=alt.Y("chance:Q", title="%", scale=alt.Scale(domain=[0, 100])),
        y2=alt.datum(0),
        color=alt.Color("category:N", title=None, legend=alt.Legend(orient="top", labelLimit=300),
                        scale=alt.Scale(domain=[forecast_label, average_label], range=[dark, light])),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%m/%d %a"),
                 alt.Tooltip("category:N", title="Type"),
                 alt.Tooltip("chance:Q", title="Chance %")],
    ).properties(height=260)


def detail_table(table, unit) -> pd.DataFrame:
    return pd.DataFrame({
        "Date": table["date"].dt.date,
        "Day": table["date"].dt.strftime("%a"),
        "Type": table["kind"],
        "Weather": table["code"].map(lambda c: "" if pd.isna(c) else WMO.get(int(c), ("", ""))[1]),
        f"High {unit}": table["hi"],
        f"Low {unit}": table["lo"],
        "Precip": [rain_text(row, unit).replace("&nbsp;", "").replace("💧", "")
                   for row in table.itertuples()],
        f"Avg high {unit}": table["norm_tmax"],
        f"Avg low {unit}": table["norm_tmin"],
    })


# =============== 4. The page (everything below reruns top to bottom on every interaction) ===============
def age_text(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    return f"{minutes // 60} h ago"


def viewer_timezone() -> ZoneInfo:
    """The browser's time zone (falls back to the destination's), used to show "last updated"."""
    try:
        return ZoneInfo(st.context.timezone or PLACE_TZ)
    except Exception:
        return ZoneInfo(PLACE_TZ)


st.set_page_config(page_title=f"{PLACE} weather", page_icon="🌴", layout="wide")
today = pd.Timestamp(datetime.now(ZoneInfo(PLACE_TZ)).date())  # "today" at the destination

# ---- Sidebar: settings ----
with st.sidebar:
    st.header("Settings")
    unit = st.radio("Units", ["°F", "°C"], horizontal=True)
    month_start = today.replace(day=1)
    window = st.date_input(
        "Date range",
        value=(month_start.date(), (month_start + pd.offsets.MonthEnd(2)).date()),  # this month + next
        min_value=(today - pd.Timedelta(days=PAST_DAYS)).date(),
        max_value=(today + pd.Timedelta(days=365)).date(),
    )
    trip = None
    if st.checkbox("Highlight dates", value=bool(TRIP) and today.date() <= TRIP[1]):
        picked = st.date_input("Dates to highlight", value=TRIP or (today.date(), today.date()))
        if len(picked) == 2:
            trip = picked

if len(window) != 2:  # only the start of the range has been picked so far
    st.info("Pick an end date for the date range in the sidebar.")
    st.stop()
start, end = window

# ---- Top row: title, last updated, refresh button ----
st.title(f"🌴 {PLACE} weather")
col_time, col_today, col_button = st.columns([2, 2, 1], vertical_alignment="center")
if col_button.button("🔄 Refresh", width="stretch"):
    load_recent.clear()  # drop the cached observations/forecast (the averages can stay)
    st.rerun()           # rerun the script -> load_recent finds no cache -> requests again

try:
    recent, fetched_at = load_recent(unit)
    normals = load_normals(unit)
except Exception as err:
    st.error(f"Could not load data: {err}\n\nWait a bit and click Refresh to try again.")
    st.stop()

table = build_table(recent, normals, start, end, today)

local_time = fetched_at.astimezone(viewer_timezone())
col_time.metric("Last updated", f"{local_time:%m/%d %H:%M}")
col_time.caption(f"{age_text(datetime.now(timezone.utc) - fetched_at)} · {local_time.tzname()} · "
                 "auto-refreshes once older than 24 h")

today_row = recent[recent["date"] == today]
if len(today_row):
    r = today_row.iloc[0]
    icon, text = ("", "") if pd.isna(r["code"]) else WMO.get(int(r["code"]), ("", ""))
    col_today.metric(f"Today {icon} {text}", f"{temp_text(r['tmax'])} / {temp_text(r['tmin'])}")
    if pd.notna(r["rain_prob"]):
        col_today.caption(f"Chance of rain {r['rain_prob']:.0f}%")

# ---- One-line summary of the highlighted dates ----
if trip:
    days = table[(table["date"] >= pd.Timestamp(trip[0])) & (table["date"] <= pd.Timestamp(trip[1]))]
    if len(days):
        n_real = int((days["kind"] != NORM).sum())
        line = (f"**{trip[0]:%m/%d}–{trip[1]:%m/%d}**  highs {days['hi'].min():.0f}–{days['hi'].max():.0f}{unit}, "
                f"lows {days['lo'].min():.0f}–{days['lo'].max():.0f}{unit}. ")
        if n_real == 0:
            first_forecast = trip[0] - timedelta(days=FORECAST_DAYS - 1)
            line += ("These days are all **historical averages, not a forecast**; "
                     f"the first day enters forecast range around {first_forecast:%m/%d}.")
        elif n_real < len(days):
            line += (f"{n_real} of {len(days)} days have a forecast or observation; "
                     "the rest are still historical averages.")
        else:
            line += "All of these days now have a forecast or observation."
        st.info(line, icon="📌")
    else:
        st.info("The highlighted dates are outside the date range. Widen it in the sidebar to see them.",
                icon="📌")

# ---- Three tabs ----
tab_calendar, tab_chart, tab_table = st.tabs(["Calendar", "Charts", "Table"])

with tab_calendar:
    st.html(CAL_CSS + CAL_LEGEND)
    months = sorted({(d.year, d.month) for d in table["date"]})
    for i in range(0, len(months), 2):  # two months side by side; they stack on a phone
        for col, (year, month) in zip(st.columns(2), months[i:i + 2]):
            col.html(calendar_html(table, year, month, today, trip, unit))
    st.caption("AccuWeather's long-range outlook, for comparison:")
    for col, (year, month) in zip(st.columns(4), months[:4]):
        col.link_button(f"AccuWeather {calendar.month_abbr[month]} ↗",
                        ACCUWEATHER.format(month=calendar.month_name[month].lower()))

with tab_chart:
    st.subheader("High / low temperature")
    st.altair_chart(temp_chart(table, today, trip, unit), width="stretch")
    st.subheader("Chance of rain")
    st.altair_chart(rain_chart(table, unit), width="stretch")
    st.caption("Past days have no chance of rain to show; their actual precipitation is in the "
               "calendar and the table.")

with tab_table:
    whole_numbers = st.column_config.NumberColumn(format="%.0f")
    st.dataframe(
        detail_table(table, unit), hide_index=True, width="stretch", height=560,
        column_config={
            "Date": st.column_config.DateColumn(format="MM/DD"),
            f"High {unit}": whole_numbers, f"Low {unit}": whole_numbers,
            f"Avg high {unit}": whole_numbers, f"Avg low {unit}": whole_numbers,
        },
    )
    st.caption("Precip column: observed days show the actual amount, forecast days the chance of rain, "
               "and values starting with ≈ the share of past years with rain on that day.")

st.caption(
    "Data: [Open-Meteo](https://open-meteo.com/). **Observed** values are weather-model analyses of past "
    "days and can differ slightly from station readings. "
    f"**Forecasts** reach at most {FORECAST_DAYS} days and get less reliable further out. "
    f"**Averages** are the mean for the same calendar day over the past {NORMAL_YEARS} years; "
    f"their rain figure is the share of those years with rain (at least 1 mm) on that day."
)
