
# 基於機器學習之網路流量預測與動態資源配置系統

**Machine Learning-Based Network Traffic Prediction and Dynamic Resource Allocation System**

## Project Overview｜專案概述

隨著網路服務與使用者需求持續增加，如何有效分配有限的網路資源已成為重要議題。傳統固定式資源配置可能造成資源浪費或需求不足，而反應式配置在面對突發流量時可能產生反應延遲。

本專案使用真實網路流量時間序列，建立多種流量預測方法，並透過離線模擬比較固定式、反應式及預測式資源配置策略，進一步探討預測準確度與資源配置效能之間的關係。

![Dashboard](docs/images/dashboard.png)

## Project Highlights｜專案重點

- 使用 107,380 筆真實電信網路流量資料
- 比較 5 種流量預測方法
- 實作 6 種資源配置策略
- 完成 720 次等資源預算配置比較
- 模擬不同程度的突發流量情境
- 建立 Streamlit 互動式研究成果展示介面

## System Architecture｜系統架構

```mermaid
flowchart TD
    A[原始網路流量資料] --> B[資料前處理]
    B --> C[特徵工程]
    C --> D[流量預測]
    D --> E[資源配置策略]
    E --> F[效能評估]
    F --> G[Streamlit 視覺化介面]
```

## Dataset｜資料集

本專案使用 Network Operator KPIs Time Series Dataset。

| 項目 | 說明 |
|---|---|
| 資料來源 | 真實網路營運商 |
| 使用資料類型 | Internet Traffic |
| 時間序列數量 | 10 組 |
| 每組資料筆數 | 10,738 |
| 總資料筆數 | 107,380 |
| 取樣間隔 | 5 分鐘 |
| 訓練集 | 60% |
| 驗證集 | 20% |
| 測試集 | 20% |

資料已由提供者匿名化及縮放至相對數值，因此不能直接解讀為實際 Mbps。

資料來源：[Network Operator KPIs Time Series Dataset](https://doi.org/10.5281/zenodo.8147768)

## Methodology｜研究方法

### Feature Engineering

利用歷史流量建立預測特徵：

- 前 5 分鐘、15 分鐘及 1 小時流量
- 前 24 小時同一相對時間的流量
- 過去 15 分鐘及 1 小時的平均流量
- 每日週期性時間特徵

資料依時間順序切分，避免隨機切分可能造成的未來資訊洩漏。

### Forecasting Models

| 模型 | 說明 |
|---|---|
| Persistence | 前一期流量基準 |
| Moving Average | 移動平均基準 |
| Seasonal Naive | 每日週期性基準 |
| Linear Regression | 線性迴歸 |
| Random Forest | 隨機森林迴歸 |

### Resource Allocation

本專案比較三種類型的資源配置方式：

1. Fixed Allocation：固定式配置。
2. Reactive Allocation：依前一期觀測流量調整資源。
3. Predictive Allocation：依流量預測結果調整資源。

預測式配置另比較四種預測方法，合計六種配置策略。

公平預算實驗使用訓練期間平均流量的 90%、100%、110% 及 120% 作為資源預算基準，並透過逐時段預算控制，使不同策略具有相同的全測試期間配置總量。

## Experimental Results｜實驗結果

### Traffic Prediction

以下為原始測試資料中，10 組時間序列的等權平均結果。

| Model | MAE ↓ | RMSE ↓ |
|---|---:|---:|
| Linear Regression | **7.923** | **12.603** |
| Random Forest | 8.242 | 13.485 |
| Persistence | 8.782 | 13.585 |
| Moving Average | 32.869 | 43.043 |
| Seasonal Naive | 37.291 | 53.178 |

在線性迴歸與隨機森林的比較中，線性迴歸在目前的單步流量預測設定下具有較低的預測誤差。

![Traffic Prediction](docs/images/traffic.png)

### Equal-Budget Resource Allocation

在相同的 100% 資源預算下，使用原始測試流量得到以下結果：

| Strategy | Unmet Demand ↓ | Resource Utilization ↑ |
|---|---:|---:|
| Fixed | 12.819% | 75.314% |
| Reactive | **0.567%** | **86.050%** |
| Linear Regression | 0.684% | 85.945% |
| Random Forest | 0.709% | 85.923% |
| Moving Average | 0.807% | 85.839% |
| Seasonal Naive | 1.988% | 84.797% |

![Resource Allocation](docs/images/allocation.png)

![Budget Sensitivity](docs/images/budget_sensitivity.png)

![Traffic Allocation](docs/images/traffic_allocation.png)

### Burst Traffic Simulation

在真實測試流量上額外加入人工突發負載，以模擬短時間內網路需求大幅增加的情況。

每組序列設置六次突發事件，每次持續 30 分鐘，額外流量分別設定為訓練流量第 90 百分位數的 25% 與 50%。

以下為相同 100% 預算下，突發事件期間的未滿足需求比例：

| Strategy | +25% Burst | +50% Burst |
|---|---:|---:|
| Fixed | 28.898% | 41.583% |
| Reactive | **3.472%** | **6.570%** |
| Linear Regression | 3.737% | 7.153% |
| Random Forest | 3.711% | 8.204% |

![Burst Traffic](docs/images/burst.png)

![Burst Allocation](docs/images/burst_allocation.png)

![Burst Summary](docs/images/burst_summary.png)

![Burst Stability](docs/images/burst_stability.png)

上述流量圖展示個別序列的操作範例，表格則為十組序列的等權平均結果。

## Key Findings｜研究發現

- 線性迴歸在目前的實驗設定下具有最低的流量預測誤差。
- 動態配置策略在相同資源預算下，相較固定式配置能有效降低未滿足需求。
- 反應式配置在部分等資源預算與突發流量情境下，表現優於機器學習預測式配置。
- 預測準確度的提升不一定能直接轉化為資源配置效能的提升。

本專案的核心研究問題不僅是如何提升預測準確度，更在於如何將預測資訊轉化為有效的資源配置決策。

## Technologies｜開發技術

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Altair
- Git / GitHub

## Project Structure｜專案結構

```text
network-traffic-allocation/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── images/
├── outputs/
└── src/
    ├── inspect_archive.py
    ├── generate_demo.py
    ├── prepare_data.py
    ├── explore.py
    ├── experiment.py
    ├── run_all.py
    ├── advanced_experiment.py
    └── test_advanced.py
```

## Installation｜安裝方式

```bash
git clone https://github.com/moning1119/network-traffic-prediction-and-resource-allocation.git
cd network-traffic-prediction-and-resource-allocation
python -m pip install -r requirements.txt
```

## Reproduce Experiments｜實驗重現

### 1. Download Dataset

從 Zenodo 下載：

`network_operator_KPIs_time_series_dataset.zip`

放置於：

`data/raw/`

### 2. Data Preprocessing

```bash
python src/prepare_data.py data/raw/network_operator_KPIs_time_series_dataset.zip
```

### 3. Run Forecasting Experiments

```bash
python src/run_all.py
```

### 4. Run Advanced Experiments

```bash
python src/advanced_experiment.py
```

### 5. Run Tests

```bash
python -m unittest discover -s src -p "test_*.py" -v
```

### 6. Launch Dashboard

```bash
python -m streamlit run app.py
```

瀏覽器開啟：

http://localhost:8501

## Limitations｜研究限制

- 本專案使用匿名化及縮放後的網路流量資料。
- 資源配置屬於離線模擬，尚未直接控制真實網路設備。
- 測試時注入的突發流量為人工模擬情境。
- 公平預算控制假設已知有限實驗期間的長度。
- 未滿足需求比例不能直接解讀為實際封包遺失率。
- 目前結果不代表特定策略適用於所有網路環境。

## Future Work｜未來研究方向

- 多步網路流量預測
- 自適應安全裕度
- 多使用者與多節點資源配置
- 無線網路與邊緣運算環境模擬
- 網路延遲、吞吐量與封包遺失率分析

## References

Fondo-Ferreiro, P., Rodelgo-Lacruz, M., González-Castaño, F. J., Gil-Castiñeira, F., & Candal-Ventureira, D. (2023).
*Network operator KPIs time series dataset*.
Zenodo. https://doi.org/10.5281/zenodo.8147768

原始資料集授權為 CC BY-NC 4.0（依資料集內附授權資訊）。本 Repository 不包含原始資料集及完整實驗輸出。

## Author

Wu Jia-Xun (巫佳勳)

Department of Computer Science and Information Engineering,
National Changhua University of Education

Developed as an independent learning project with AI assistance.
