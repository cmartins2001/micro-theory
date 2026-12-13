import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    layout_file="layouts/final_project_ai.slides.json",
)


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import polars as pl
    import plotly.graph_objects as go
    import plotly.express as px

    # Static exports (PDF/HTML) render polars frames as plain HTML tables, which
    # polars truncates to ~10 rows by default. Print every row/column there and drop
    # the dtype row + shape caption. Interactive tables in the editor are unaffected.
    pl.Config.set_tbl_rows(-1)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_hide_column_data_types(True)
    pl.Config.set_tbl_hide_dataframe_shape(True)

    return go, mo, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Macro Theory - Connor Martins - 12/12/2026**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 1: The Government Budget Flow Equation
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $$B_{t+1} = (1 + r_{t+1}) B_t + G_t - T_t$$

    $$\frac{B_{t+1}}{Y_{t+1}} \frac{Y_{t+1}}{Y_t} = (1 + r_{t+1}) \frac{B_t}{Y_t} + \frac{D_t}{Y_t}, \qquad D_t = G_t - T_t$$

    $$\frac{B_{t+1}}{Y_{t+1}} = \frac{1 + r_{t+1}}{1 + g_{t+1}} \frac{B_t}{Y_t} + \frac{1}{1 + g_{t+1}} \frac{D_t}{Y_t}$$
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Load the IMF Data
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### IMF Fiscal Monitor via the DataMapper API
    """)


@app.cell(hide_code=True)
def _():
    import json
    import urllib.request

    IMF_API = "https://www.imf.org/external/datamapper/api/v2"


    def imf_get(path: str) -> dict:
        with urllib.request.urlopen(f"{IMF_API}/{path}", timeout=60) as resp:
            return json.loads(resp.read())


    # NOTE: the API advertises /{indicator}/{COUNTRY} path filters and a ?periods=
    # querystring, but it ignores both and always returns every entity and year.
    # So we pull the whole indicator once and filter locally.
    IMF_KINDS = {"countries": "country", "groups": "group"}

    IMF_CATALOG = {
        eid: (meta.get("label"), kind)
        for endpoint, kind in IMF_KINDS.items()
        for eid, meta in imf_get(endpoint)[endpoint].items()
    }
    return IMF_CATALOG, imf_get, json, urllib


@app.cell(hide_code=True)
def _(IMF_CATALOG, imf_get, pl):
    def imf_series(indicator: str) -> pl.DataFrame:
        """Fetch one DataMapper indicator as a tidy long frame."""
        raw = imf_get(indicator)
        meta = raw["indicators"][indicator]
        first_projection = meta.get("projection-year")

        rows = [
            {
                "entity_id": eid,
                "entity": IMF_CATALOG.get(eid, (eid, "unknown"))[0],
                "kind": IMF_CATALOG.get(eid, (eid, "unknown"))[1],
                "year": int(year),
                "value": value,
            }
            for eid, series in raw["values"][indicator].items()
            for year, value in series.items()
            if value is not None
        ]

        return (
            pl.DataFrame(rows)
            .with_columns(
                indicator=pl.lit(indicator),
                unit=pl.lit(meta.get("unit")),
                dataset=pl.lit(meta.get("dataset")),  # e.g. "FM" or "WEO"
                source=pl.lit(meta.get("source")),  # e.g. "Fiscal Monitor (October 2026)"
                is_projection=pl.col("year") >= first_projection,
            )
            .sort("entity_id", "year")
        )


    return (imf_series,)


@app.cell(hide_code=True)
def _(imf_series, pl):
    CAPB = "GGCBP_G01_PGDP_PT"
    capb = imf_series(CAPB)
    capb_countries = capb.filter(pl.col("kind") == "country")
    capb
    return capb, capb_countries


@app.cell(hide_code=True)
def _(capb, capb_countries, mo, pl):
    mo.md(f"""
    **{capb['unit'][0]}** &nbsp;|&nbsp; rows: {capb.height:,} &nbsp;|&nbsp;
    entities: {capb['entity_id'].n_unique()} ({capb_countries['entity_id'].n_unique()} countries,
    {capb.filter(pl.col('kind') == 'group')['entity_id'].n_unique()} aggregates) &nbsp;|&nbsp;
    years: {capb['year'].min()}–{capb['year'].max()}
    (projections from {capb.filter(pl.col('is_projection'))['year'].min()})
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Primary balance over time
    """)


@app.cell(hide_code=True)
def _(imf_series):
    PB = "GGXONLB_G01_GDP_PT"
    pb = imf_series(PB)
    return (pb,)


@app.cell(hide_code=True)
def _(mo, pb):
    pb_entities = pb.select("entity", "entity_id", "kind").unique().sort("kind", "entity")

    entity_picker = mo.ui.dropdown(
        options={
            f"{row['entity']}" + ("" if row["kind"] == "country" else "  (aggregate)"): row["entity_id"]
            for row in pb_entities.iter_rows(named=True)
        },
        value="United States",
        label="Entity",
    )
    entity_picker
    return (entity_picker,)


@app.cell(hide_code=True)
def _():
    # Light-surface palette, validated: single categorical hue, contrast >= 3:1 on surface.
    VIZ = {
        "series": "#2a78d6",
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink_muted": "#52514e",
        "grid": "#e8e7e3",
        "rule": "#b9b8b2",
    }
    return (VIZ,)


@app.cell(hide_code=True)
def _(VIZ, entity_picker, go, pb, pl):
    def pb_chart(entity_id: str) -> go.Figure:
        d = pb.filter(pl.col("entity_id") == entity_id).sort("year")
        actual = d.filter(~pl.col("is_projection"))
        # repeat the handoff year so the dashed projection meets the solid line
        projection = d.filter(pl.col("is_projection") | (pl.col("year") == actual["year"].max()))

        fig = go.Figure()
        fig.add_hline(y=0, line=dict(color=VIZ["rule"], width=1))

        for frame, name, dash in (
            (actual, "Actual", "solid"),
            (projection, "IMF projection", "dash"),
        ):
            if frame.height:
                fig.add_trace(
                    go.Scatter(
                        x=frame["year"],
                        y=frame["value"],
                        name=name,
                        mode="lines",
                        line=dict(color=VIZ["series"], width=2, dash=dash),
                        hovertemplate="%{y:.2f}% of GDP<extra>" + name + "</extra>",
                    )
                )

        label = d["entity"][0] if d.height else entity_id
        fig.update_layout(
            title=dict(
                text=f"<b>{label} — primary balance</b><br>"
                     f"<span style='font-size:12px;color:{VIZ['ink_muted']}'>"
                     f"% of GDP · surplus above the zero line · IMF Fiscal Monitor</span>",
                font=dict(size=16, color=VIZ["ink"]),
            ),
            paper_bgcolor=VIZ["surface"],
            plot_bgcolor=VIZ["surface"],
            font=dict(size=13, color=VIZ["ink_muted"]),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text=""),
            margin=dict(l=60, r=30, t=95, b=50),
            height=440,
        )
        fig.update_xaxes(showgrid=False, showline=True, linecolor=VIZ["grid"], ticks="outside", tickcolor=VIZ["grid"])
        fig.update_yaxes(showgrid=True, gridcolor=VIZ["grid"], zeroline=False, ticksuffix="%")
        return fig


    pb_chart(entity_picker.value)


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Build the country-year panel
    """)


@app.cell(hide_code=True)
def _(imf_series):
    # Gross debt from the Fiscal Monitor, to match the primary balance vintage.
    # WEO's GGXWDG_NGDP is the alternative: history back to 1980 and 4 more
    # countries, but a different source than the balance series.
    DEBT = "G_XWDG_G01_GDP_PT"
    GROWTH = "NGDP_RPCH"
    NGDP = "NGDPD"  # nominal GDP, current prices, billions of USD

    debt = imf_series(DEBT)
    growth = imf_series(GROWTH)
    gdp_usd = imf_series(NGDP)
    return debt, gdp_usd, growth


@app.cell(hide_code=True)
def _(pl):
    def imf_panel(**frames: pl.DataFrame) -> pl.DataFrame:
        """Join tidy indicator frames into one country-year panel."""
        keys = ["entity_id", "entity", "kind", "year"]
        out = None
        for name, frame in frames.items():
            part = frame.select(*keys, pl.col("value").alias(name))
            out = part if out is None else out.join(part, on=keys, how="full", coalesce=True)

        first_projection = min(
            f.filter(pl.col("is_projection"))["year"].min() for f in frames.values()
        )
        return out.with_columns(is_projection=pl.col("year") >= first_projection).sort(
            "entity_id", "year"
        )


    return (imf_panel,)


@app.cell
def _(pl):
    # IMF Fiscal Monitor country groups. The DataMapper API only gives group *labels*
    # (/groups), not who belongs to them, so membership is listed here by ISO code.
    # Source: IMF Fiscal Monitor / WEO statistical appendix (ADVEC = 41 advanced
    # economies; FM_LIDC / SPR_GD_LIDC = 59 low-income developing countries).
    # Every other country is an emerging market / middle-income economy.
    ADVANCED_IDS = (
        "AND AUS AUT BEL CAN CHE CYP CZE DEU DNK ESP EST FIN FRA GBR GRC HKG HRV ISL "
        "IRL ISR ITA JPN KOR LTU LUX LVA MAC MLT NLD NOR NZL PRI PRT SGP SMR SVK SVN "
        "SWE TWN USA"
    ).split()

    LIDC_IDS = (
        "AFG BDI BEN BFA BGD BTN CAF CIV CMR COD COG COM DJI ERI ETH GHA GIN GMB GNB "
        "HND HTI KEN KGZ KHM KIR LAO LBR LSO MDA MDG MLI MMR MOZ MRT MWI NER NGA NIC "
        "NPL PNG RWA SDN SEN SLB SLE SOM SSD STP TCD TGO TJK TLS TZA UGA UZB VNM YEM "
        "ZMB ZWE"
    ).split()

    country_groups = pl.DataFrame(
        {
            "entity_id": ADVANCED_IDS + LIDC_IDS,
            "econ_group": ["advanced"] * len(ADVANCED_IDS) + ["lidc"] * len(LIDC_IDS),
        }
    )
    return (country_groups,)


@app.cell(hide_code=True)
def _(country_groups, debt, gdp_usd, growth, imf_panel, pb, pl):
    _panel_series = dict(
        primary_balance=pb,
        gross_debt=debt,
        real_growth=growth,
        nominal_gdp_usd_bn=gdp_usd,
    )
    panel = imf_panel(**_panel_series)

    # One row per panel column: which IMF indicator and database it came from
    panel_sources = pl.concat(
        _frame.select("indicator", "dataset", "source", "unit")
        .unique()
        .with_columns(column=pl.lit(_name))
        .select("column", "indicator", "dataset", "source", "unit")
        for _name, _frame in _panel_series.items()
    )

    panel_countries = (
        panel.filter(pl.col("kind") == "country")
        .join(country_groups, on="entity_id", how="left")
        .with_columns(pl.col("econ_group").fill_null("emerging"))
    )
    panel_countries
    return (panel_countries,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 2: Country-Level Debt Statistics (selected countries)
    """)


@app.cell
def _(panel_countries, pl):
    # Final country selection (10 advanced, 10 emerging market economies).
    # The first 4 in each group are required by the assignment; the other 6 are my choice.
    panel_country_list = [

        # 10 advanced:
        'United States', 'United Kingdom', 'Japan', 'France',  # required
        'Canada', 'Czech Republic', 'Australia', 'Italy', 'Greece', 'Finland',

        # 10 emerging market economies:
        'Brazil', 'Hungary', 'India', 'South Africa',  # required
        'Mexico', 'Indonesia', "China, People's Republic of", 'Poland', 'Chile', 'Colombia',

        # Every country has primary balance / debt / growth history through 2025 and
        # debt projections to 2030. Data gaps in the required countries are patched:
        # - United States: fiscal history starts in 2001 (vs ~1990 for most advanced
        #   economies), and the IMF CPI dataflow has no 2025 value -> BLS CPI-U (Item 6).
        # - Brazil: the OECD "long-term interest rate" for BRA is the TJLP (an
        #   administered BNDES lending rate), not a bond yield -> Trading Economics
        #   10-year yield (Item 6).
        # Optional picks swapped out for data gaps:
        # Singapore -> Italy, Aruba -> Mexico, Hong Kong SAR -> Australia,
        # Cyprus -> Greece, Türkiye -> China, Egypt -> Colombia (no OECD 10-year yield).
    ]

    panel_countries_agg = (
        panel_countries
        .filter(~pl.col("is_projection")) # exclude projections from summary stats
        .filter(pl.col("entity").is_in(panel_country_list)) # limit to the 20 selected countries
        .group_by(['entity'])

        # Summary statistics:
        .agg(
            avg_primary_balance=pl.col("primary_balance").mean(),
            avg_debt=pl.col("gross_debt").mean(),
            max_debt=pl.col("gross_debt").max(),
            min_debt=pl.col("gross_debt").min(),

            # for first/last, drop rows inside of entity that have NULL debt values:
            first_debt=pl.col("gross_debt").sort_by("year").drop_nulls().first(),
            last_debt=pl.col("gross_debt").sort_by("year").drop_nulls().last(),

            # for readability, track the first/last year by entity:
            first_year=pl.col("year").filter(pl.col("gross_debt").is_not_null()).min(),
            last_year=pl.col("year").filter(pl.col("gross_debt").is_not_null()).max(),

            # count the sample size for the entity to pair with the mean/min/max
            n_obs=pl.col("gross_debt").count(),
        )
        .sort("avg_debt", descending=True, nulls_last=True)
    )

    # Round numerical columns for readability:
    cols_to_round = [
        'avg_primary_balance', 'avg_debt', 'max_debt', 'min_debt',
        'first_debt', 'last_debt'
    ]
    panel_countries_agg.with_columns(
        pl.col(cols_to_round).round(2)
    )
    return (panel_country_list,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 3: Identify countries with unsustainable debt projections

    *Note that "unsustainable" is defined as a debt-to-GDP ratio of at least 80% for developing economies and at least 120% for advanced economies.*
    """)


@app.cell
def _(mo, panel_countries, panel_country_list, pl):
    # Debt-to-GDP thresholds (%): 120 for advanced economies, 80 for emerging market economies
    DEBT_THRESHOLDS = {"advanced": 120, "emerging": 80}

    unsust_by_2030 = (
        panel_countries
        .filter(pl.col("entity").is_in(panel_country_list)) # limit to the 20 selected countries
        .filter(pl.col("is_projection")) # this time we want only the projections
        .filter(pl.col("year") <= 2030) # projections run to 2031; stop at 2030
        .with_columns(
            debt_threshold=pl.when(pl.col("econ_group") == "advanced")
            .then(DEBT_THRESHOLDS["advanced"])
            .otherwise(DEBT_THRESHOLDS["emerging"])
        )
        # second with_columns: these use debt_threshold, created in the step above
        .with_columns(
            unsustainable=pl.col("gross_debt") >= pl.col("debt_threshold"),
            debt_gap=pl.col("gross_debt") - pl.col("debt_threshold"),
        )
        .filter(pl.col("unsustainable")) # keep only years above the threshold
        .group_by("entity", "econ_group")
        .agg(
            debt_threshold=pl.col("debt_threshold").first(),
            first_year=pl.col("year").min(),
            # sort_by("year").first() picks the value from the earliest breaching year
            debt_first_year=pl.col("gross_debt").sort_by("year").first(),
            gap_first_year=pl.col("debt_gap").sort_by("year").first(),
        )
        .sort("first_year", "debt_first_year", descending=[False, True])
        .with_columns(pl.col("debt_first_year", "gap_first_year").round(1))
    )

    mo.vstack([mo.md(f"There are {len(unsust_by_2030)} countries projected to hit unsustainable debt-to-GDP ratios by 2030. The table below details the projected debt levels and the year in which it will occur:"), unsust_by_2030])
    return (DEBT_THRESHOLDS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 4: Min/Max/Mean Real GDP Growth Rates by Country:
    """)


@app.cell
def _(panel_countries, panel_country_list, pl):
    gr_summary = (
        panel_countries
        .filter(pl.col("entity").is_in(panel_country_list)) # limit to the 20 selected countries
        .filter(~pl.col("is_projection")) # exclude projections
        .group_by('entity')
        .agg(
            min_growth=pl.col("real_growth").min().round(2),
            max_growth=pl.col("real_growth").max().round(2),
            mean_growth=pl.col("real_growth").mean().round(2),
        )
    )
    gr_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 5: Calculate Implied Effective Interest Rate
    """)


@app.cell
def _(mo):
    mo.md(r"""
    Rearranging the debt dynamics equation from Item 1 to solve for the implied real effective interest rate:

    $$r_{t+1} = \frac{b_{t+1}\,(1 + g_{t+1}) - d_t}{b_t} - 1$$

    | Term | Intuition |
    |---|---|
    | $b_t$ | debt-to-GDP ratio in year $t$ |
    | $b_{t+1}$ | debt-to-GDP ratio in year $t+1$ |
    | $g_{t+1}$ | real GDP growth in year $t+1$ |
    | $d_t$ | primary deficit-to-GDP ratio in year $t$ |
    """)


@app.cell
def _(mo, panel_countries, panel_country_list, pl):
    import polars.selectors as cs

    # Conduct the interest rate calculation by country:
    int_rates_calculation = (
        panel_countries
        .filter(pl.col("entity").is_in(panel_country_list)) # limit to the 20 selected countries
        .filter(~pl.col("is_projection")) # exclude projections

        # Convert percents to decimals and get next year's gross debt and real GDP growth rate:
        .with_columns(
            b_t=pl.col("gross_debt") / 100,
            b_t1=pl.col("gross_debt").shift(-1).over("entity") / 100,
            g_t1=pl.col("real_growth").shift(-1).over("entity") / 100,
            d_t=-pl.col("primary_balance") / 100, # sign flip: deficit = -primary balance
        )

        # The interest rate calculation:
        .with_columns(
            implied_r_pct=(((pl.col("b_t1") * (1 + pl.col("g_t1")) - pl.col("d_t")) / pl.col("b_t") - 1) * 100).round(2)
        )

        # We solved for r_{t+1}, so move it (and its inputs) down one row to sit on year t+1.
        # Each row then reads: year = t+1, b_t/d_t from the prior year, b_t1/g_t1 from this year.
        .with_columns(
            pl.col("b_t", "b_t1", "g_t1", "d_t", "implied_r_pct").shift(1).over("entity")
        )
        .drop_nulls(subset=['implied_r_pct'])
    )

    # Wide view: one row per country, one column per year, values = implied r (%).
    # Rows are ordered advanced first, then emerging; years before a country's data
    # begin are blank.
    implied_r_wide = (
        int_rates_calculation
        .filter(pl.col("year")>=2001)
        .sort("econ_group", "entity", "year")
        .pivot(on="year", index="entity", values="implied_r_pct")
    )

    mo.vstack(
        [
            mo.md("Implied real effective interest rate (%), by country and year (rounded to two decimals):"),
            implied_r_wide,  # plain frame (not mo.ui.table) so it renders in the PDF export
        ]
    )

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 6: Calculate 2025 Inflation for the 20 Countries
    """)


@app.cell
def _(IMF_CATALOG, json, pl, urllib):
    # Load the IMF CPI data:
    # SDMX 3.0 key = COUNTRY.INDEX_TYPE.COICOP_1999.TYPE_OF_TRANSFORMATION.FREQUENCY
    # `*.CPI._T.IX.A` -> every country, CPI, all items (_T), index level (IX), annual (A).
    # The explorer's `limit=100` param caps the response at 100 series (countries),
    # so it's dropped here to get the full set.
    IMF_SDMX = "https://api.imf.org/external/sdmx/3.0"
    CPI_URL = (
        f"{IMF_SDMX}/data/dataflow/IMF.STA/CPI/5.0.0/*.CPI._T.IX.A"
        "?c%5BTIME_PERIOD%5D=ge:2024-01-01+le:2025-12-31&attributes=all&detail=full"
    )


    def sdmx_get(url: str) -> dict:
        req = urllib.request.Request(
            url, headers={"Accept": "application/vnd.sdmx.data+json;version=2.0.0"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())


    def sdmx_to_polars(msg: dict) -> pl.DataFrame:
        """Flatten an SDMX-JSON 2.0 data message into one row per observation.

        Series keys like "3:0:0:0:0" and observation keys like "1" are positional
        indexes into the structure's dimension value lists; coded attributes are
        indexes into their own value lists, uncoded ones are given inline.
        """
        structure = msg["data"]["structures"][0]
        dataset = msg["data"]["dataSets"][0]
        series_dims = structure["dimensions"]["series"]
        obs_dims = structure["dimensions"]["observation"]
        series_attrs = structure["attributes"].get("series", [])
        obs_attrs = structure["attributes"].get("observation", [])

        def _code(values: list[dict], i: int):
            v = values[i]
            return v.get("id", v.get("value"))

        def _attr(attr: dict, raw):
            if raw is None:
                return None
            if attr.get("values") and isinstance(raw, int):
                return _code(attr["values"], raw)
            return raw

        rows = []
        for series_key, series in dataset["series"].items():
            base = {
                dim["id"]: _code(dim["values"], int(i))
                for dim, i in zip(series_dims, series_key.split(":"))
            }
            base |= {
                attr["id"]: _attr(attr, raw)
                for attr, raw in zip(series_attrs, series.get("attributes", []))
            }
            for obs_key, (value, *raw_attrs) in series["observations"].items():
                row = dict(base)
                row |= {
                    dim["id"]: _code(dim["values"], int(i))
                    for dim, i in zip(obs_dims, obs_key.split(":"))
                }
                row |= {attr["id"]: _attr(attr, raw) for attr, raw in zip(obs_attrs, raw_attrs)}
                row["OBS_VALUE"] = None if value is None else float(value)
                rows.append(row)
        return pl.DataFrame(rows, infer_schema_length=None)


    # Full SDMX frame (every dimension + attribute), kept for reference
    cpi_raw = sdmx_to_polars(sdmx_get(CPI_URL))

    # Tidy frame in the same shape as the DataMapper frames above
    cpi = (
        cpi_raw.select(
            entity_id=pl.col("COUNTRY"),
            entity=pl.col("COUNTRY").replace_strict(
                {k: v[0] for k, v in IMF_CATALOG.items()}, default=pl.col("COUNTRY")
            ),
            coicop=pl.col("COICOP_1999"),
            year=pl.col("TIME_PERIOD").cast(pl.Int64),
            cpi_index=pl.col("OBS_VALUE"),
            # base period differs by country -> levels are NOT comparable across countries
            index_base_period=pl.col("COMMON_REFERENCE_PERIOD"),
        )
        .sort("entity", "year")
    )
    cpi
    return (cpi,)


@app.cell
def _(cpi, json, mo, panel_country_list, pl, urllib):
    # The IMF CPI dataflow has no 2025 value for the United States, so the U.S. uses
    # BLS CPI-U instead (all items, U.S. city average, not seasonally adjusted; series
    # CUUR0000SA0). Period "M13" is the BLS annual average, which matches the IMF annual
    # index used for the other countries. BLS did not collect October 2025 data because
    # of the federal government shutdown, but it still published the 2025 annual average.
    BLS_CPI_SERIES = "CUUR0000SA0"
    BLS_CPI_URL = (
        f"https://api.bls.gov/publicAPI/v1/timeseries/data/{BLS_CPI_SERIES}"
        "?startyear=2024&endyear=2025"
    )
    with urllib.request.urlopen(
        urllib.request.Request(BLS_CPI_URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=60
    ) as _resp:
        _bls = json.loads(_resp.read())
    assert _bls["status"] == "REQUEST_SUCCEEDED", _bls.get("message")

    bls_cpi_us = pl.DataFrame(
        [
            {"entity_id": "USA", "entity": "United States", "year": int(_obs["year"]), "cpi_index": float(_obs["value"])}
            for _obs in _bls["Results"]["series"][0]["data"]
            if _obs["period"] == "M13" and _obs["year"] in ("2024", "2025")
        ]
    )

    _cpi_combined = pl.concat(
        [
            cpi.filter(pl.col("entity_id") != "USA")
            .select("entity_id", "entity", "year", "cpi_index")
            .with_columns(cpi_source=pl.lit("IMF CPI")),
            bls_cpi_us.with_columns(cpi_source=pl.lit("BLS CPI-U")),
        ]
    )

    # Calculate 2025 inflation for the 20 selected countries:
    inflation_by_country = (
        _cpi_combined
        .filter(pl.col("entity").is_in(panel_country_list)) # limit to the 20 selected countries
        .pivot(on="year", index=["entity_id", "entity", "cpi_source"], values="cpi_index")
        .rename({"2024": "cpi_2024", "2025": "cpi_2025"})
        .with_columns(
            cpi_2024=pl.col("cpi_2024").round(2),
            cpi_2025=pl.col("cpi_2025").round(2),
            inflation_pct=((pl.col("cpi_2025") / pl.col("cpi_2024") - 1) * 100).round(2)
        )
        .select("entity_id", "entity", "cpi_2024", "cpi_2025", "inflation_pct")
        .sort("inflation_pct", descending=True)
    )

    mo.vstack(
        [
            mo.md("Inflation Rate by Country (used BLS data for the 2025 United States CPI):"),
            inflation_by_country
        ]
    )

    return (inflation_by_country,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Load OECD 10-year nominal bond interest rate data for selected countried:
    """)


@app.cell
def _(mo, panel_countries, panel_country_list, pl, urllib):
    # OECD long-term interest rates (IRLT): 10-year government bond yields, nominal,
    # % per annum. The "2025" rate is the rate at the end of 2024, so we take the
    # December 2024 monthly value (a monthly average of daily yields).
    LT_RATE_PERIOD = "2024-12"
    OECD_IRLT_URL = (
        "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/"
        f".M.IRLT.PA.....?startPeriod={LT_RATE_PERIOD}&endPeriod={LT_RATE_PERIOD}"
        "&dimensionAtObservation=AllDimensions&format=csvfilewithlabels"
    )
    with urllib.request.urlopen(
        urllib.request.Request(OECD_IRLT_URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=120
    ) as _resp:
        lt_rates_raw = pl.read_csv(_resp.read(), infer_schema_length=None)

    # Brazil override: the OECD IRLT value for BRA is the TJLP (the BNDES administered
    # long-term lending rate; e.g. 7.43% in Dec 2024), not a market bond yield. We use
    # the Brazil 10-year government bond yield from Trading Economics instead.
    # Note: this is the Dec 30, 2024 daily close, not a December monthly average like
    # the OECD values.
    # Source: Trading Economics, https://tradingeconomics.com/brazil/government-bond-yield
    LT_RATE_OVERRIDES = pl.DataFrame(
        {
            "entity_id": ["BRA"],
            "period": ["2024-12-30"],
            "nom_10_yr": [14.895],
            "rate_source": ["Trading Economics (10Y gov. bond yield, Dec 30 2024 close)"],
        }
    )

    _oecd_rates = lt_rates_raw.select(
        entity_id=pl.col("REF_AREA"),
        period=pl.col("TIME_PERIOD"),
        nom_10_yr=pl.col("OBS_VALUE").round(2),
        rate_source=pl.lit("OECD IRLT (Dec 2024 monthly average)"),
    ).filter(~pl.col("entity_id").is_in(LT_RATE_OVERRIDES["entity_id"].implode()))

    # OECD REF_AREA codes are ISO3, same as the IMF entity_id
    lt_rates_2025 = (
        pl.DataFrame({"entity": panel_country_list})
        .join(panel_countries.select("entity_id", "entity", "econ_group").unique(), on="entity", how="left")
        .join(pl.concat([_oecd_rates, LT_RATE_OVERRIDES]), on="entity_id", how="left")
        .sort("econ_group", "nom_10_yr", descending=[False, True], nulls_last=True)
    )

    _missing = lt_rates_2025.filter(pl.col("nom_10_yr").is_null())["entity"].to_list()
    mo.vstack([
        mo.md(
            f"10-year yields found for **{lt_rates_2025.height - len(_missing)} of "
            f"{lt_rates_2025.height}** countries: OECD December {LT_RATE_PERIOD[:4]} monthly averages, "
            "except Brazil, which uses [Trading Economics](https://tradingeconomics.com/brazil/government-bond-yield) "
            "(the OECD series for Brazil is the administered TJLP rate, not a bond yield)."
            + (f" Missing: {', '.join(_missing)}." if _missing else "")
        ),
        lt_rates_2025,
    ])

    return (lt_rates_2025,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Item 7: Ex Ante Real Interest Rate by Country
    """)


@app.cell
def _(inflation_by_country, lt_rates_2025, pl):
    # Ex ante real interest rate: nominal 10-yr int. rate less 2025 inflation:
    rates_2025 = (
        lt_rates_2025.select("entity_id", "entity", "econ_group", nominal_10y_pct="nom_10_yr")
        .join(inflation_by_country.select("entity_id", "inflation_pct"), on="entity_id", how="left")
        .with_columns(
            ex_ante_real_r_pct=(pl.col("nominal_10y_pct") - pl.col("inflation_pct")).round(2)
        )
        .select("entity_id", "entity", "econ_group", "nominal_10y_pct", "inflation_pct", "ex_ante_real_r_pct")
        .sort("econ_group", "entity")
    )
    rates_2025
    return (rates_2025,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 8: Calculate Projected Debt-to-GDP Ratios from 2026-2030
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Rearranging the debt dynamics equation from Item 5 to solve for next year's debt-to-GDP ratio, holding the real interest rate fixed at each country's 2025 ex ante real rate $r$ from Item 7:

    $$b_{t+1} = \frac{(1 + r)\, b_t + d_t}{1 + g_{t+1}}$$

    We start with the debt-to-GDP ratio from 2025, which we have from the IMF data. From there, we insert our 2026 projection as the "actual" debt-to-GDP ratio in the formula for 2027, and so forth, recursively, through 2030:

    $$b_{2026} = \frac{(1 + r)\, b_{2025} + d_{2025}}{1 + g_{2026}}, \quad b_{2027} = \frac{(1 + r)\, b_{2026} + d_{2026}}{1 + g_{2027}}, \quad \dots, \quad b_{2030} = \frac{(1 + r)\, b_{2029} + d_{2029}}{1 + g_{2030}}$$
    """)


@app.cell
def _(panel_countries, pl, rates_2025):
    starting_debt_calcs = (
        rates_2025.select(['entity', 'entity_id', 'ex_ante_real_r_pct', 'econ_group'])
        .join(
            panel_countries.select(
                ['econ_group', 'entity', 'entity_id', 'year', 'real_growth', 'primary_balance', 'gross_debt', 'is_projection']
            ).filter(
                pl.col("year").is_between(2025, 2030)
            ),
            on=['entity', 'entity_id']
        )
        .sort('entity', 'year')
    )

    # starting_debt_calcs
    return (starting_debt_calcs,)


@app.cell
def _(DEBT_THRESHOLDS, mo, pl, starting_debt_calcs):
    # b_{t+1} = a_{t+1} * b_t + c_{t+1}, with a = (1 + r) / (1 + g_{t+1}) and c = d_t / (1 + g_{t+1}).
    # Unrolling the recursion from b_2025 gives a closed form, so no loop is needed:
    #   b_t = A_t * (b_2025 + sum_{k<=t} c_k / A_k),   where A_t = a_2026 * ... * a_t (cumulative product)
    debt_projection = (
        starting_debt_calcs
        .with_columns(
            r=pl.col("ex_ante_real_r_pct") / 100,  # calculated for 2025 in Item 7, it's fixed for every year
            g=pl.col("real_growth") / 100,
            d_prev=(-pl.col("primary_balance") / 100).shift(1).over("entity"),  # d_t: PRIOR YEAR deficit, also have to flip sign
            b_2025=(pl.col("gross_debt").filter(pl.col("year") == 2025).first() / 100).over("entity"), # gross debt 2025
        )
        .filter(pl.col("year") >= 2026)  # 2025 only supplied starting values
        .with_columns(
            a=(1 + pl.col("r")) / (1 + pl.col("g")),
            c=pl.col("d_prev") / (1 + pl.col("g")),
        )
        .with_columns(A=pl.col("a").cum_prod().over("entity"))
        .with_columns(
            projected_debt_pct=(
                pl.col("A") * (pl.col("b_2025") + (pl.col("c") / pl.col("A")).cum_sum().over("entity")) * 100
            ),
        )
        .select(
            "econ_group", "entity", "entity_id", "year", "ex_ante_real_r_pct", "real_growth", "primary_balance",
            "projected_debt_pct", imf_debt_pct="gross_debt"
        )
    )

    final_debt_proj = debt_projection.with_columns(
        pl.col("projected_debt_pct", "imf_debt_pct").round(2)
    ).with_columns(
        debt_threshold=pl.when(pl.col("econ_group") == "advanced")
        .then(DEBT_THRESHOLDS["advanced"])
        .otherwise(DEBT_THRESHOLDS["emerging"])
    ).with_columns(
        unsustainable=pl.col("projected_debt_pct") >= pl.col("debt_threshold"),
        debt_gap=pl.col("projected_debt_pct") - pl.col("debt_threshold"),
    )

    mo.vstack([
        mo.md("The table below shows the derived 2026-2030 debt-to-GDP projections by country compared to the IMF projections of the same metric:"),
        final_debt_proj.select(['entity', 'year', 'projected_debt_pct', 'imf_debt_pct'])
    ])
    return (final_debt_proj,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    My projections are similar to the IMF but often higher. This problem is worse among countries where the real interest rate (which I derived for 2025 and used as a fixed input in the recursion) is particularly higher than the real economic growth rate, $g$. I don't know what went into the IMF projections, but if my assumed $r$ was higher than theirs it could explain part of the disparity.

    However, theoretically, my calculations are conservative for countries with high debt and a high $r$. As debt increases, so does the risk of default, so if we assume an independent central bank, rates should increase as debt becomes a bigger problem in order to reflect this increased risk. My formula fixes $r$ and, therefore, may well understate the debt-to-GDP ratios for these countries.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 9: Identify countries in danger of unsustainable debt by 2030 using hand-calculated projections
    """)


@app.cell
def _(final_debt_proj, pl):
    derived_unsustainable = (final_debt_proj.filter(
        pl.col("unsustainable")
    ).filter(pl.col("unsustainable")) # keep only years above the threshold
        .group_by("entity", "econ_group")
        .agg(
            debt_threshold=pl.col("debt_threshold").first(),
            first_year=pl.col("year").min(),
            debt_first_year=pl.col("projected_debt_pct").sort_by("year").first(),
            gap_first_year=pl.col("debt_gap").sort_by("year").first(),
        )
        .sort("first_year", "debt_first_year", descending=[False, True])
        .with_columns(pl.col("debt_first_year", "gap_first_year").round(1)))

    derived_unsustainable
    return (derived_unsustainable,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 10: Determining the necessary primary balance to avoid unsustainable debt
    """)


@app.cell
def _(derived_unsustainable):
    focus_countries = list(derived_unsustainable['entity'].unique())
    return (focus_countries,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For these countries in danger of debt unsustainability, I find the primary balance that would hold debt at a **sustainable** level in each year from 2026 to 2030.

    I will assume that 5 percentage points below the Item 3 thresholds is considered a "sustainable" debt-to-GDP ratio, implying a $b^* = 115\%$ target for advanced economies and a $b^* = 75\%$ target for emerging market economies.

    Setting $b_t = b_{t+1} = b^*$ in the debt dynamics equation from Item 1 and solving for the primary deficit:

    $$d_t = b^*(1 + g_{t+1}) - b^*(1 + r) = b^*\,(g_{t+1} - r)$$

    The IMF reports the primary *balance* (a surplus is positive), so the required balance is $-d_t = b^*\,(r - g_{t+1})$. As in Item 8, $r$ fixed at the previously calculated 2025 ex ante real interest rate.

    Each row is the year $t+1$ in which debt sits at $b^*$. The required balance is the one that must be run in the year before ($t$), so debt reaches the target in years 2026–2030 using balances from 2025–2029. We compare it with the IMF's projected primary balance for that same year $t$. `adjustment_needed_pct` = required − IMF projected balance: a positive value is the extra consolidation (in % of GDP) the country would need beyond the IMF projection.

    *Caveat:* this is the balance that **holds** debt at $b^*$ when debt is already there. Countries currently above $b^*$ would need an even larger surplus to bring debt down to it.
    """)


@app.cell
def _(DEBT_THRESHOLDS, focus_countries, pl, starting_debt_calcs):
    # Sustainable debt targets: 5 points below the Item 3 thresholds (115% advanced, 75% emerging)
    SUSTAINABLE_DEBT = {group: threshold - 5 for group, threshold in DEBT_THRESHOLDS.items()}

    sustainable_balance = (
        starting_debt_calcs
        .filter(pl.col("entity").is_in(focus_countries))
        .with_columns(
            target_debt_pct=pl.col("econ_group").replace_strict(SUSTAINABLE_DEBT, return_dtype=pl.Float64),
            # option (b): the balance is run in year t, debt hits the target in year t+1 (this row's year)
            balance_year=pl.col("year") - 1,
            imf_balance_pct=pl.col("primary_balance").shift(1).over("entity"),  # IMF primary balance in year t
        )
        .filter(pl.col("year") >= 2026)  # 2025 only supplied the year-t balance for 2026
        .with_columns(
            # required balance = -d_t = b* (r - g_{t+1}); inputs are in %, so b* is divided by 100
            required_balance_pct=pl.col("target_debt_pct") / 100
            * (pl.col("ex_ante_real_r_pct") - pl.col("real_growth")),
        )
        .with_columns(
            # positive = extra consolidation needed beyond the IMF projection
            adjustment_needed_pct=pl.col("required_balance_pct") - pl.col("imf_balance_pct"),
        )
        .select(
            "entity", "econ_group", debt_year="year", balance_year="balance_year",
            target_debt_pct="target_debt_pct", r_pct="ex_ante_real_r_pct", g_pct="real_growth",
            required_balance_pct="required_balance_pct", imf_balance_pct="imf_balance_pct",
            adjustment_needed_pct="adjustment_needed_pct",
        )
        .sort("econ_group", "entity", "debt_year")
    )

    sustainable_balance.with_columns(
        pl.col("required_balance_pct", "imf_balance_pct", "adjustment_needed_pct").round(2)
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item 11: Discussing alternative solutions to managing primary budget balances

    If a government cannot make the adjustments illustrated in Item 10 to the primary balance, it can rely on monetary policy to keep interest rates low. This has the effect of easing the burden of future debt payments, effectively "inflating" away debt. There are historical examples of this. It also seems that the United States was on that path after the GFC, when rates were near-zero. We are likely now experiencing inflation related to that policy which may only get worse as the country fails to employ the discipline in its deficit spending to tame debts.

    Another alternative for a government would be to increase economic growth through investment in research or education which could (but won't necessarily) drive future productivity gains. This could push growth ($g$) above real interest rate ($r$) which we know from the debt equations previously discussed would help bring down debt over time.
    """)


if __name__ == "__main__":
    app.run()
