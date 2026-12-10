import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import polars as pl
    import plotly.graph_objects as go
    import plotly.express as px


    return go, mo, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Write the Government Budget Flow Equation
    """)

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $$B_{t+1} = (1 + r_{t+1}) B_t + G_t - T_t$$
    """)

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $$\frac{B_{t+1}}{Y_{t+1}} \frac{Y_{t+1}}{Y_t} = (1 + r_{t+1}) \frac{B_t}{Y_t} + \frac{D_t}{Y_t}, \qquad D_t = G_t - T_t$$
    """)

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    $$\frac{B_{t+1}}{Y_{t+1}} = \frac{1 + r_{t+1}}{1 + g_{t+1}} \frac{B_t}{Y_t} + \frac{1}{1 + g_{t+1}} \frac{D_t}{Y_t}$$
    """)

    return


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

    return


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

    return IMF_CATALOG, imf_get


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

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Primary balance over time
    """)

    return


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

    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Build the country-year panel
    """)

    return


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


@app.cell(hide_code=True)
def _(debt, gdp_usd, growth, imf_panel, pb, pl):
    panel = imf_panel(
        primary_balance=pb,
        gross_debt=debt,
        real_growth=growth,
        nominal_gdp_usd_bn=gdp_usd,
    ).with_columns(
        # Level = share of GDP x nominal GDP. Current USD: not inflation-adjusted,
        # and moves with the exchange rate as well as with fiscal policy.
        primary_balance_usd_bn=pl.col("primary_balance") / 100 * pl.col("nominal_gdp_usd_bn"),
    )
    panel_countries = panel.filter(pl.col("kind") == "country")
    panel_countries

    return (panel_countries,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Summary Table: Country-Level Debt Statistics
    """)


@app.cell
def _(panel_countries, pl):
    panel_countries_agg = (
        panel_countries
        .filter(~pl.col("is_projection")) # exclude projections from summary stats
        .group_by(
            ['entity']
        )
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

    return


if __name__ == "__main__":
    app.run()
