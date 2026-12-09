"""Bounded Altair views with consistent semantic color roles."""
import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve, precision_recall_curve

TEAL, CORAL, NAVY = "#344DD2", "#B34437", "#353F52"
CLASS_COLOR = alt.Color("Class:N", scale=alt.Scale(domain=["Legitimate", "Fraud"], range=[TEAL, CORAL]), legend=alt.Legend(orient="top", title=None))

def inline(frame):
    return alt.Data(values=frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records"))

def show(chart, key=None, height=250):
    chart = (chart.properties(height=height).configure_view(stroke=None)
             .configure_axis(labelColor="#626875", titleColor="#626875", gridColor="#E8E8E4", domain=False,
                             labelFont="Segoe UI", titleFont="Segoe UI", titleFontWeight="normal", labelFontSize=12,
                             titleFontSize=11, titlePadding=12, labelPadding=8, tickSize=0)
             .configure_axisX(grid=False)
             .configure_axisY(grid=True, gridDash=[3, 4])
             .configure_legend(labelColor="#474F60", labelFont="Segoe UI", labelFontSize=12,
                               symbolType="circle", symbolSize=70, padding=10, columnPadding=20)
             .configure(background="transparent"))
    st.altair_chart(chart, width="stretch", theme=None, key=key)

def trend(data, measure="Fraud", color=CORAL):
    upper = float(data[measure].max()) if data[measure].notna().any() else 0
    base = alt.Chart(inline(data)).encode(x=alt.X("Hour:Q", title="Elapsed hours · bin start", scale=alt.Scale(domain=[0, max(2., float(data['Hour'].max()) + 2)])),
        y=alt.Y(f"{measure}:Q", stack=None, title=measure, scale=alt.Scale(domain=[0, upper * 1.1 if upper else 1]), axis=alt.Axis(format=".1%") if measure == "Fraud rate" else alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("Hour:Q", title="Bin starts at hour"), "Transactions:Q", "Fraud:Q", alt.Tooltip("Fraud rate:Q", format=".2%")])
    return base.mark_area(color=color, opacity=.055) + base.mark_line(color=color, strokeWidth=2.7, point=alt.OverlayMarkDef(color=color, filled=True, size=35))

def distribution(hist, title):
    return alt.Chart(inline(hist)).mark_bar(opacity=.68, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(x=alt.X("From:Q", bin="binned", title=title, scale=alt.Scale(domain=[float(hist['From'].min()), float(hist['To'].max())])), x2="To:Q",
        y=alt.Y("Share:Q", stack=None, title="Share within each class", scale=alt.Scale(domain=[0, max(.01, float(hist['Share'].max()) * 1.1)]), axis=alt.Axis(format=".0%")), color=CLASS_COLOR,
        tooltip=["Class:N", alt.Tooltip("From:Q", format=".3f"), alt.Tooltip("To:Q", format=".3f"), "Count:Q", alt.Tooltip("Share:Q", format=".2%")])

def importance(frame):
    base = alt.Chart(inline(frame)).encode(y=alt.Y("Feature:N", sort="-x", title=None), x=alt.X("Importance:Q", scale=alt.Scale(domain=[0, float(frame['Importance'].max()) * 1.22]), title="Share of total importance", axis=alt.Axis(format=".0%")),
                                  tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".2%")])
    return base.mark_bar(color=TEAL, cornerRadiusEnd=3) + base.mark_text(align="left", dx=5, color=NAVY).encode(text=alt.Text("Importance:Q", format=".1%"))

def roc(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    data = pd.DataFrame({"False positive rate": fpr, "Recall": tpr})
    model = alt.Chart(inline(data)).mark_line(color=TEAL, strokeWidth=2.5).encode(
        x=alt.X("False positive rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        y=alt.Y("Recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")), tooltip=[alt.Tooltip("False positive rate:Q", format=".2%"), alt.Tooltip("Recall:Q", format=".2%")])
    baseline = alt.Chart(inline(pd.DataFrame({"False positive rate": [0, 1], "Recall": [0, 1]}))).mark_line(color="#AAB5C3", strokeDash=[4, 4]).encode(x="False positive rate:Q", y="Recall:Q")
    return baseline + model

def pr(y, scores):
    # Drop only redundant points, preserving the exact curve and both endpoints.
    precision, recall, _ = precision_recall_curve(y, scores, drop_intermediate=True)
    data = pd.DataFrame({"Recall": recall, "Precision": precision, "Order": range(len(recall))})
    return alt.Chart(inline(data)).mark_line(color=NAVY, strokeWidth=2.5).encode(x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        y=alt.Y("Precision:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")), order=alt.Order("Order:Q"),
        tooltip=[alt.Tooltip("Recall:Q", format=".2%"), alt.Tooltip("Precision:Q", format=".2%")])
