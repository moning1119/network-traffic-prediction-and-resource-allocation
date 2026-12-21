# 網路流量預測與動態資源配置系統
Machine Learning-Based Network Traffic Prediction and Dynamic Resource Allocation System

## 目標
完成一個可重現的概念驗證：使用歷史網路流量預測下一個 5 分鐘時段的需求，再比較固定式、反應式與預測式配置。

## 資料準備
真實資料來源：Network operator KPIs time series dataset (Fondo-Ferreiro et al., 2023)
- https://doi.org/10.5281/zenodo.8147768
- https://zenodo.org/records/8147768
- 下載 network_operator_KPIs_time_series_dataset.zip，放入 data/raw/。
- 資料為匿名化營運商 KPI，原始時間已偏移，數值已個別縮放至 0–1000。以 Internet traffic 時序作為第一版目標變數。
- 已取得 Zenodo v1.0 原始 ZIP，校驗值 MD5 為 8a3bbc403a99a7c175d3a0703a5ca8fe，並確認內含資料及授權說明。
- 不要將真實的資料數值標為 Mbps。初期資源配置也用相同的正規化流量單位，無法據此宣稱真實網路吞吐量或延遲改善。

執行下列指令可檢查 ZIP 檔案內容，不需解壓縮：
    python src/inspect_archive.py data/raw/network_operator_KPIs_time_series_dataset.zip

## 開發環境
已在本機 Python 3.13.5 與 requirements.txt 的對應版本測試 Day 1 程式。
若環境尚未安裝套件，請在專案根目錄執行：
    python -m pip install -r requirements.txt

## 測試（合成資料）
    python src/generate_demo.py
    python src/explore.py data/processed/demo_traffic.csv
檢查 outputs/demo_traffic_overview.png。demo_traffic.csv 是可重現的 14 天合成流量，只用於確認程式流程。

## 標準化資料格式
CSV 欄位：
- step：從 0 開始的連續 5 分鐘時段索引。
- traffic：非負數，流量值。
每份標準化 CSV 只含單一序列。資料前處理不得使用測試時段未來資訊或偷偷補齊未知時間。原始資料若有缺值，先分析缺值再設計處理方法。

## 實驗協議
- 按時間順序分割訓練、驗證及測試集，不使用隨機切分。
- 只以預測當下已知的歷史流量作為特徵；測試時採下一步預測。
- 基準：前一期流量、移動平均、線性迴歸與 Random Forest。
- 預測指標：MAE、RMSE（同一時間區間）。
- 配置方法：固定式（由訓練資料決定固定容量）、反應式（依上一期負載）、預測式（依預測負載）。
- 安全裕度與容量限制須在驗證集設定，所有比較在同一張測試資料上。
- 模擬指標：未滿足需求比例、過度配置、使用率；不直接視為封包遺失率或延遲。
- 如時間充裕，增加排隊模型或網路模擬、突發流量敏感度分析、Streamlit 儀表板。

## 初版預測與配置實驗
    python src/experiment.py data/processed/demo_traffic.csv

此實驗將原始資料依時間分為 60%/20%/20%，用訓練資料擬合線性迴歸與 Random Forest。
驗證資料用於設定非負安全裕度（預測殘差第 90 百分位），測試資料只用於最後評估。
另比較前一期流量、1 小時移動平均與前一天同一時段的季節性基準。
固定容量為訓練流量第 90 百分位，共用容量上限為訓練峰值的 1.2 倍。
結果包含 forecast_metrics.csv、allocation_metrics.csv、predictions.csv、benchmark.png。
注意：策略的平均配置量可能不同，應同時比較資源消耗、未滿足需求與使用率，不能只比較其中一項。
所有 demo_traffic 結果都是合成資料；不可當作真實網路研究成果。internet_s1 至 internet_s10 為真實資料的模擬實驗。


## 真實資料與多序列基準實驗
資料提供者的 README 指出每筆為相對時間（秒）及已縮放至 0–1000 的 KPI。
data_series_info.txt 中 s1–s10 為 Internet traffic；data_real 的 r1 為 Internet traffic 且附有異常區間。
第一輪實驗使用完整的 s1–s10，不事後挑選單一有利序列；r1 等異常標記資料保留供後續分析，不能假設 data_series 所有時間均正常，也不能假設兩組資料完全獨立。
每組 10,738 筆，取樣間隔 300 秒（共 107,380 筆）。個別相對時間從零開始，並非真實日曆時間；不可跨序列直接對齊時間或當作原始 bps。
來源授權：CC BY-NC 4.0（依原始 ZIP 的 README）。研究使用應標明作者及 DOI；不要將原始 ZIP 重新發布到 GitHub。
來源：Fondo-Ferreiro, P., Rodelgo-Lacruz, M., González-Castaño, F. J., Gil-Castiñeira, F., & Candal-Ventureira, D. (2023). Network operator KPIs time series dataset (v1.0). Zenodo. https://doi.org/10.5281/zenodo.8147768

執行：
    python src/prepare_data.py data/raw/network_operator_KPIs_time_series_dataset.zip
    python src/explore.py data/processed/internet_s1.csv
    python src/run_all.py

prepare_data.py 依中繼資料選擇 Internet 系列、檢查原始 ZIP 校驗值、驗證 300 秒間隔與有限且非負的流量，
保留零值及原始尺度；不使用未來資訊做補值。
data/processed/internet_manifest.csv 記錄資料來源、筆數、零值數、最大最小值與 CSV 檔名。
run_all.py 對每一組時序獨立訓練及測試，同樣使用 60%/20%/20% 時間切分。彙整各序列指標的等權算術平均；
不要將其理解為整個營運商總流量或按實際頻寬加權的結果。
比較配置時平均資源量可能不同，需追加 validation-only 預算校準或安全裕度敏感度分析，才可進一步主張同預算下的效益。
真實網路流量紀錄不等同於未受限需求；本實驗假定觀測流量可代理需求，資源配置仍為離線模擬，而非真實網路控制。

## 等資源總預算與突發流量測試
    python src/advanced_experiment.py
    python -m unittest discover -s src -p "test_*.py" -v

保留前一輪 outputs/internet_summary/ 與所有單序列結果；本實驗輸出至 outputs/advanced/。
研究目的：在同樣配置資源數量下比較策略，並檢查遭遇突發需求時的效能。
- 每組序列使用相同的 60/20/20 時序切分及原先五種預測方法。機器學習模型只使用訓練集，配置 offset 只以原始驗證集預測校準。
- 每一組序列的平均資源預算為訓練集平均流量乘 0.9、1.0、1.1、1.2，瞬間容量上限為訓練峰值的 1.2 倍；每個策略使用完全相同的全測試期間總資源預算。
- 固定策略每步分配同額容量；動態策略以預測（反應式為上期流量）加驗證集 offset，再使用累計預算差做因果式回饋修正。
- 以預算帳本及已知的剩餘測試時段確保期末剛好使用完總額，且每期遵守峰值上限。這是有限實驗期間的預算約束；期末可能迫使策略使用剩餘資源或壓縮容量。forced_intervals_pct 紀錄硬性預算界線實際改變建議容量的時間比例。此假設未必符合連續運轉真實設備。
- 以確定隨機種子每組在測試期間六個互不重疊區段各加入 30 分鐘突發流量（每次 6 筆）；幅度為訓練集第 90 百分位流量的 25% 或 50%。突發位置不根據測試流量挑選，所有策略使用相同事件，25% 與 50% 情境使用相同位置。原始及驗證集不變。
- 測試時使用前一刻已觀測到的真實或注入流量重新計算特徵（rolling one-step）。模型事先無法知道第一個突發時間。合成突發事件不代表實際觀測的異常事件。
- 評估整體未滿足需求、配置利用率、資源不足時間比例、突發期間未滿足需求比率以及突發第一筆的未滿足需求比率。所有策略以相同的總預算比較，不使用測試未來需求校準。
- 結果以每組序列的指標等權平均；各序列已個別匿名化及縮放，故不能合併成實際 bps 或推論真實封包遺失。這是離線需求代理與容量分配模擬。
- 圖表主要展示固定、反應式、線性迴歸及 Random Forest，CSV 另包含移動平均與季節性預測配置。

輸出：allocation_by_series.csv、allocation_macro_average.csv、forecast_by_series.csv、forecast_macro_average.csv、burst_events.csv、example_burst_trace.csv、fair_budget_comparison.png、burst_robustness.png、example_burst_trace.png。

### 初步結果（10 組序列平均，100% 訓練平均流量預算）
- 原始測試資料的未滿足需求比例：固定 12.819%、反應式 0.567%、線性迴歸 0.684%、Random Forest 0.709%。
- +50% 突發情境的整體未滿足需求比例：固定 13.769%、反應式 0.955%、線性迴歸 1.103%、Random Forest 1.150%。
- +50% 突發期間的未滿足需求比例：固定 41.583%、反應式 6.570%、線性迴歸 7.153%、Random Forest 8.204%。
- 線性迴歸仍有最低整體 RMSE，但反應式在 100% 預算設定的未滿足需求較低，顯示預測誤差與配置效能不等價。
- 檢查：5 項單元測試通過、720 次配置皆符合精確等額總預算（最大平均配置誤差約 2.16e-12）、原始資料 50 組模型指標與前一輪結果一致。
- 研究限制：已知測試長度、有限期預算帳本、合成突發需求、單步預測、個別縮放流量，且尚未量測真實網路效能。結果僅適用於目前實驗條件，不代表反應式方法普遍優於機器學習。


## Interactive Dashboard

本專案使用 Streamlit 與 Altair 建立即時互動式研究成果展示介面。

### Reproduce the Experiments

1. 安裝所需套件：

   python -m pip install -r requirements.txt

2. 從 Zenodo 下載原始資料集，並將 ZIP 放入 data/raw/。

   https://doi.org/10.5281/zenodo.8147768

3. 執行資料前處理：

   python src/prepare_data.py data/raw/network_operator_KPIs_time_series_dataset.zip

4. 執行基礎實驗：

   python src/run_all.py

5. 執行公平預算與突發流量實驗：

   python src/advanced_experiment.py

6. 執行單元測試：

   python -m unittest discover -s src -p "test_*.py" -v

7. 啟動互動式儀表板：

   python -m streamlit run app.py

本專案不直接包含原始資料集，實驗輸出須依上述流程重新產生。
