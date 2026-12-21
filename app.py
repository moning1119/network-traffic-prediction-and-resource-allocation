
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from src.advanced_experiment import (
    features,
    train_models,
    predict,
    calibrate_offset,
    allocate_online,
    inject_bursts,
    burst_starts,
    STRATEGIES,
    SCENARIOS
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "advanced"

st.set_page_config(
    page_title="Network Traffic Lab",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAMES = {
    "Persistence": "前一期流量",
    "Moving average": "移動平均",
    "Seasonal naive": "季節性基準",
    "Linear regression": "線性迴歸",
    "Random forest": "Random Forest"
}

STRATEGY_NAMES = {
    "Fixed": "固定式",
    "Reactive": "反應式",
    "Moving average": "移動平均",
    "Seasonal naive": "季節性基準",
    "Linear regression": "線性迴歸",
    "Random forest": "Random Forest"
}

SCENARIO_NAMES = {
    "原始流量": "original",
    "+25% 突發流量": "burst_25pct",
    "+50% 突發流量": "burst_50pct"
}


@st.cache_data
def load_results():
    allocation = pd.read_csv(
        OUTPUT / "allocation_by_series.csv"
    )

    forecast = pd.read_csv(
        OUTPUT / "forecast_by_series.csv"
    )

    return allocation, forecast


@st.cache_resource
def get_model_context(series):

    raw = pd.read_csv(
        ROOT / "data" / "processed"
        / f"internet_{series}.csv"
    )

    traffic = raw["traffic"].to_numpy(dtype=float)

    train_end = int(len(traffic) * 0.6)
    test_start = int(len(traffic) * 0.8)

    clean = features(traffic)

    models, cols = train_models(clean, train_end)

    validation = clean[
        (clean.step >= train_end)
        & (clean.step < test_start)
    ]

    validation_pred = predict(
        validation, models, cols
    )

    return (
        traffic,
        train_end,
        test_start,
        models,
        cols,
        validation_pred
    )


@st.cache_data
def build_trace(series, scenario, budget_ratio):

    (
        traffic,
        train_end,
        test_start,
        models,
        cols,
        validation_pred
    ) = get_model_context(series)

    train_traffic = traffic[:train_end]

    budget = train_traffic.mean() * budget_ratio
    ceiling = train_traffic.max() * 1.2
    train_p90 = np.quantile(train_traffic, 0.9)

    starts = burst_starts(
        len(traffic) - test_start,
        int(series[1:])
    )

    stressed, burst_mask, onset_mask = inject_bursts(
        traffic,
        test_start,
        starts,
        SCENARIOS[scenario] * train_p90
    )

    frame = features(stressed)
    test = frame[frame.step >= test_start]

    predictions = predict(
        test, models, cols
    )

    trace = pd.DataFrame({
        "step": test.step.to_numpy(),
        "actual": test.traffic.to_numpy(),
        "original": traffic[test_start:],
        "burst": burst_mask,
        "onset": onset_mask
    })

    trace["offset"] = np.arange(len(trace))
    trace["capacity_Fixed"] = budget

    for name, pred in predictions.items():

        offset = calibrate_offset(
            validation_pred[name],
            budget,
            ceiling
        )

        capacity, _ = allocate_online(
            pred,
            offset,
            budget,
            ceiling
        )

        trace[f"prediction_{name}"] = pred
        trace[f"capacity_{STRATEGIES[name]}"] = capacity

    return trace, starts.tolist()


# =========================
# 載入資料及側邊欄
# =========================

allocation, forecast = load_results()

st.sidebar.header("實驗參數")

series_options = sorted(
    allocation["series"].unique(),
    key=lambda x: int(x[1:])
)

dataset = st.sidebar.selectbox(
    "資料集",
    ["全部"] + series_options
)

scenario_label = st.sidebar.selectbox(
    "流量情境",
    list(SCENARIO_NAMES)
)

scenario = SCENARIO_NAMES[scenario_label]

budget = st.sidebar.select_slider(
    "資源預算",
    options=[0.9, 1.0, 1.1, 1.2],
    value=1.0,
    format_func=lambda x: f"{x:.0%}"
)

st.sidebar.divider()

st.sidebar.caption(
    "資源預算以各組訓練流量平均值為基準。"
)

st.sidebar.caption(
    "流量與容量均為正規化後的相對單位，並非 Mbps。"
)


# =========================
# 資料篩選與彙整
# =========================

a_scope = allocation[
    allocation["scenario"] == scenario
]

f_scope = forecast[
    forecast["scenario"] == scenario
]

if dataset != "全部":
    a_scope = a_scope[
        a_scope["series"] == dataset
    ]

    f_scope = f_scope[
        f_scope["series"] == dataset
    ]

a = a_scope[
    np.isclose(a_scope["budget_ratio"], budget)
]

a_summary = a.groupby("strategy").mean(
    numeric_only=True
)

a_summary = a_summary.sort_values(
    "unmet_demand_pct"
)

f_summary = f_scope.groupby("model").mean(
    numeric_only=True
)

f_summary = f_summary.sort_values("RMSE")

best_model = f_summary.index[0]
best_strategy = a_summary.index[0]


# =========================
# 首頁統計指標
# =========================

st.title("網路流量預測與動態資源配置系統")

st.caption(
    "Machine Learning-Based Network Traffic Prediction "
    "and Dynamic Resource Allocation"
)

st.write(
    f"資料集：{dataset}　｜　"
    f"流量情境：{scenario_label}　｜　"
    f"資源預算：{budget:.0%}"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "最佳預測模型",
    MODEL_NAMES[best_model]
)

c2.metric(
    "最低 RMSE",
    f"{f_summary.loc[best_model, 'RMSE']:.3f}"
)

c3.metric(
    "最佳配置策略",
    STRATEGY_NAMES[best_strategy]
)

c4.metric(
    "最低未滿足需求",
    f"{a_summary.loc[best_strategy, 'unmet_demand_pct']:.3f}%"
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "模型比較",
    "資源配置",
    "流量視覺化",
    "研究資訊"
])


# =========================
# 模型比較
# =========================

with tab1:

    st.subheader("預測模型效能比較")

    model_display = f_summary[
        ["MAE", "RMSE"]
    ].rename(index=MODEL_NAMES)

    chart_data = (
        model_display
        .rename_axis("模型")
        .reset_index()
        .melt(
            id_vars="模型",
            var_name="指標",
            value_name="誤差"
        )
    )

    chart = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X(
            "誤差:Q",
            title="預測誤差",
            axis=alt.Axis(tickCount=6)
        ),
        y=alt.Y(
            "模型:N",
            sort=model_display.index.tolist(),
            title=None
        ),
        yOffset=alt.YOffset(
            "指標:N",
            sort=["MAE", "RMSE"]
        ),
        color=alt.Color(
            "指標:N",
            scale=alt.Scale(
                domain=["MAE", "RMSE"],
                range=["#60A5FA", "#F59E0B"]
            )
        ),
        tooltip=[
            "模型:N",
            "指標:N",
            alt.Tooltip("誤差:Q", format=".3f")
        ]
    ).properties(height=320)

    st.altair_chart(
        chart,
        use_container_width=True
    )

    st.dataframe(model_display.round(3))

    st.info(
        "MAE 與 RMSE 越低越好，"
        "RMSE 對較大的預測誤差更敏感。"
    )

    st.caption(
        "資源預算只影響配置策略，"
        "不會改變模型預測結果。"
    )


# =========================
# 資源配置
# =========================


with tab2:

    st.subheader("資源配置策略比較")

    COLORS = {
        "固定式": "#94A3B8",
        "反應式": "#F59E0B",
        "線性迴歸": "#34D399",
        "Random Forest": "#60A5FA",
        "移動平均": "#C084FC",
        "季節性基準": "#FB7185"
    }

    display = a_summary[[
        "mean_allocation",
        "unmet_demand_pct",
        "utilization_pct"
    ]].rename(
        index=STRATEGY_NAMES,
        columns={
            "mean_allocation": "平均配置量",
            "unmet_demand_pct": "未滿足需求",
            "utilization_pct": "資源利用率"
        }
    )

    display = display.sort_values("未滿足需求")
    order = display.index.tolist()

    chart_data = display.rename_axis(
        "配置策略"
    ).reset_index()

    # 核心指標
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "共同平均資源預算",
        f"{display['平均配置量'].mean():.3f}"
    )

    c2.metric(
        "最佳配置策略",
        order[0]
    )

    c3.metric(
        "最低未滿足需求",
        f"{display['未滿足需求'].min():.3f}%"
    )

    # 統一策略配色
    color_scale = alt.Scale(
        domain=list(COLORS),
        range=list(COLORS.values())
    )

    def make_bar_chart(metric, max_value):

        data = chart_data.copy()

        data["數值標籤"] = data[metric].map(
            lambda x: f"{x:.3f}%"
        )

        base = alt.Chart(data).encode(
            y=alt.Y(
                "配置策略:N",
                sort=order,
                title=None
            ),
            x=alt.X(
                f"{metric}:Q",
                title=None,
                scale=alt.Scale(
                    domain=[0, max_value]
                ),
                axis=alt.Axis(
                    tickCount=5,
                    labelExpr="datum.label + '%'"
                )
            )
        )

        bars = base.mark_bar(
            size=22,
            cornerRadiusEnd=4
        ).encode(
            color=alt.Color(
                "配置策略:N",
                scale=color_scale,
                legend=None
            ),
            tooltip=[
                "配置策略:N",
                alt.Tooltip(
                    f"{metric}:Q",
                    format=".3f"
                )
            ]
        )

        labels = base.mark_text(
            align="left",
            baseline="middle",
            dx=6,
            color="#94A3B8",
            fontSize=12
        ).encode(
            text="數值標籤:N"
        )

        return (bars + labels).properties(
            height=290
        )

    left, right = st.columns(2)

    with left:

        st.markdown("**未滿足需求比例 ↓**")

        max_unmet = max(
            1,
            display["未滿足需求"].max() * 1.25
        )

        st.altair_chart(
            make_bar_chart(
                "未滿足需求",
                max_unmet
            ),
            use_container_width=True
        )

    with right:

        st.markdown("**資源利用率 ↑**")

        st.altair_chart(
            make_bar_chart(
                "資源利用率",
                115
            ),
            use_container_width=True
        )

    st.dataframe(display.round(3))

    st.divider()

    # =========================
    # 資源預算敏感度
    # =========================

    st.subheader("資源預算敏感度分析")

    show_fixed = st.checkbox(
        "顯示固定式配置基準",
        value=True
    )

    trend = a_scope.groupby(
        ["budget_ratio", "strategy"],
        as_index=False
    )["unmet_demand_pct"].mean()

    if not show_fixed:
        trend = trend[
            trend["strategy"] != "Fixed"
        ]

    trend["資源預算"] = (
        trend["budget_ratio"] * 100
    )

    trend["配置策略"] = trend[
        "strategy"
    ].map(STRATEGY_NAMES)

    trend["未滿足需求"] = trend[
        "unmet_demand_pct"
    ]

    trend_chart = alt.Chart(trend).mark_line(
        point=True,
        strokeWidth=2.5
    ).encode(
        x=alt.X(
            "資源預算:Q",
            title="資源預算比例",
            scale=alt.Scale(domain=[90, 120]),
            axis=alt.Axis(
                values=[90, 100, 110, 120],
                labelExpr="datum.label + '%'"
            )
        ),
        y=alt.Y(
            "未滿足需求:Q",
            title="未滿足需求 (%)"
        ),
        color=alt.Color(
            "配置策略:N",
            scale=color_scale,
            legend=alt.Legend(
                orient="top",
                columns=3
            )
        ),
        tooltip=[
            "配置策略:N",
            "資源預算:Q",
            alt.Tooltip(
                "未滿足需求:Q",
                format=".3f"
            )
        ]
    ).properties(height=350)

    st.altair_chart(
        trend_chart,
        use_container_width=True
    )

    st.caption(
        "取消顯示固定式配置，可更清楚比較"
        "其他動態配置方法之間的細微差異。"
    )

    # =========================
    # 突發流量效能
    # =========================

    if scenario != "original":

        st.divider()
        st.subheader("突發流量穩定性分析")

        burst_data = a_summary[[
            "burst_unmet_pct",
            "onset_unmet_pct"
        ]].rename(
            index=STRATEGY_NAMES,
            columns={
                "burst_unmet_pct": "突發期間",
                "onset_unmet_pct": "突發首筆"
            }
        )

        burst_chart_data = (
            burst_data
            .rename_axis("配置策略")
            .reset_index()
            .melt(
                id_vars="配置策略",
                var_name="評估區間",
                value_name="未滿足需求"
            )
        )

        burst_chart = alt.Chart(
            burst_chart_data
        ).mark_bar(
            cornerRadiusEnd=3
        ).encode(
            x=alt.X(
                "未滿足需求:Q",
                title="未滿足需求 (%)",
                axis=alt.Axis(tickCount=6)
            ),
            y=alt.Y(
                "配置策略:N",
                sort=order,
                title=None
            ),
            yOffset=alt.YOffset(
                "評估區間:N"
            ),
            color=alt.Color(
                "評估區間:N",
                scale=alt.Scale(
                    domain=[
                        "突發期間",
                        "突發首筆"
                    ],
                    range=[
                        "#60A5FA",
                        "#F59E0B"
                    ]
                ),
                legend=alt.Legend(
                    orient="top"
                )
            ),
            tooltip=[
                "配置策略:N",
                "評估區間:N",
                alt.Tooltip(
                    "未滿足需求:Q",
                    format=".3f"
                )
            ]
        ).properties(height=320)

        st.altair_chart(
            burst_chart,
            use_container_width=True
        )

        st.dataframe(burst_data.round(3))

    st.divider()

    st.download_button(
        "下載配置實驗結果 CSV",
        data=a.to_csv(index=False).encode("utf-8-sig"),
        file_name="allocation_results.csv",
        mime="text/csv"
    )



# =========================
# 流量視覺化
# =========================

with tab3:

    st.subheader("實際流量與預測結果")

    if dataset == "全部":
        series = st.selectbox(
            "顯示序列",
            series_options
        )
    else:
        series = dataset

    model = st.selectbox(
        "預測模型",
        list(MODEL_NAMES),
        index=3,
        format_func=lambda x: MODEL_NAMES[x]
    )

    with st.spinner("計算選定情境的流量與配置結果..."):
        trace, starts = build_trace(
            series, scenario, budget
        )

    if scenario == "original":

        max_start = max(0, len(trace) - 288)

        if max_start > 0:
            start = st.slider(
                "起始時間步",
                min_value=0,
                max_value=max_start,
                value=0,
                step=12
            )
        else:
            start = 0

        view = trace.iloc[
            start:start + 288
        ].copy()

        view["minute"] = (
            view["offset"] - start
        ) * 5

        x_label = "相對時間（分鐘）"

    else:

        event = st.selectbox(
            "突發事件",
            list(range(len(starts))),
            format_func=lambda x: f"第 {x + 1} 次突發流量"
        )

        onset = starts[event]

        view = trace[
            (trace["offset"] >= onset - 12)
            & (trace["offset"] < onset + 24)
        ].copy()

        view["minute"] = (
            view["offset"] - onset
        ) * 5

        x_label = "相對突發時間（分鐘）"

        st.info(
            "0 分鐘為突發流量開始時間，"
            "事件持續 30 分鐘。"
        )

    forecast_view = view.set_index("minute")[[
        "actual",
        f"prediction_{model}"
    ]].rename(columns={
        "actual": "實際流量",
        f"prediction_{model}": "預測流量"
    })

    forecast_view.index.name = x_label

    st.line_chart(forecast_view)

    st.subheader("網路資源配置結果")

    selected_strategies = st.multiselect(
        "顯示配置策略",
        list(STRATEGY_NAMES),
        default=[
            "Fixed",
            "Reactive",
            "Linear regression",
            "Random forest"
        ],
        format_func=lambda x: STRATEGY_NAMES[x]
    )

    cols = ["actual"] + [
        f"capacity_{name}"
        for name in selected_strategies
    ]

    renamed = {"actual": "實際流量"}

    renamed.update({
        f"capacity_{name}": STRATEGY_NAMES[name]
        for name in selected_strategies
    })

    capacity_view = view.set_index("minute")[
        cols
    ].rename(columns=renamed)

    capacity_view.index.name = x_label

    st.line_chart(capacity_view)

    st.caption(
        "此圖依目前選擇的資料、突發情境與"
        "資源預算重新計算，不是固定範例。"
    )

    st.download_button(
        "下載完整時間序列 CSV",
        data=trace.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{series}_{scenario}_{budget:.0%}.csv",
        mime="text/csv"
    )


# =========================
# 研究資訊
# =========================

with tab4:

    st.subheader("研究目的")

    st.markdown("""
    - 比較不同預測方法的網路流量預測能力。
    - 評估預測結果是否能改善資源配置。
    - 在相同資源預算下公平比較不同策略。
    - 分析突發流量情境下的穩定性。
    """)

    st.subheader("資料集資訊")

    st.markdown("""
    - 資料來源：Network Operator KPIs Time Series Dataset。
    - 使用 10 組 Internet Traffic 時間序列。
    - 總計 107,380 筆資料。
    - 取樣頻率：每 5 分鐘。
    - 資料依時間順序分為訓練 60%、驗證 20%、測試 20%。
    """)

    st.markdown(
        "[原始資料集（Zenodo）]"
        "(https://doi.org/10.5281/zenodo.8147768)"
    )

    st.subheader("研究限制")

    st.markdown("""
    - 流量已正規化，無法直接轉換為 Mbps。
    - 資源配置為離線模擬，並未控制實際網路設備。
    - 額外突發流量為人工注入的測試情境。
    - 預算控制假設已知有限實驗期間的長度。
    - 未滿足需求比例不等同於實際封包遺失率。
    - 目前實驗結果不能直接推論所有網路環境。
    """)

st.divider()

st.caption(
    "Network Traffic Lab | "
    "Network Traffic Forecasting & Resource Allocation"
)
