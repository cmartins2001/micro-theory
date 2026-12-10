import marimo

__generated_with = "0.17.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Write the Government Budget Flow Equation
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    B_t+1 = (1 + r_t+1)B_t + G_t - T
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Re-write by diviging by GDP (denoted Y_t for period t):
    """)
    return


if __name__ == "__main__":
    app.run()
