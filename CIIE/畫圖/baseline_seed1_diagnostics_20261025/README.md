# Baseline、seed 1：HRL 與條件重排比較

目前圖檔僅輸出 baseline_seed1_comparison.png，另保留來源核對 JSON。已移除 PDF 與 SVG。

已移除整張圖中的週期重排。五個子圖依序為 TD、決策前負 tail slack 工單數、累積 SC、HRL 各事件 SC 分項、條件重排各事件 SC 分項。

SC 分項分成兩張子圖，採用相同 y 軸尺度與 Event 軸，每個事件以一根較寬的堆疊柱呈現，灰、橘、紫三種實色依序表示 0.001 ASD、0.1 Flip、2 MC，不使用紋理。前三張的曲線仍以藍色表示 HRL、綠色表示條件重排。HRL 與 Conditional 名稱合併在各自的左側 y 軸標籤，分項圖例置於 HRL 子圖內左上方。

版面已移除 Event 10 虛線與註記、標題、底部說明、子圖編號及軸標籤中的括號文字，並收窄四周留白。負 tail slack 工單數的量測時點、SC 的累積及單事件定義仍依上述資料定義。

負 tail slack 工單數計算：待排工單交期減去「不早於當前時間的最早機台完成時間」及預估加工需求，小於零即計入。HRL 直接使用事件紀錄；條件重排由工單到達時間、釋放紀錄與機台尾端還原。以絕對到達時間對齊，不混用不同檔案的事件編號起點。

已核對各方法皆有 160 個事件，還原緩衝工單數與原始紀錄一致，普通 slack Q25 與原始欄位一致（容許時間紀錄四捨五入誤差），負 tail slack 判定皆遠離該誤差範圍。每次 SC 三分項加總與累積 SC 皆已核對。

負 tail slack 工單數反映決策前的緩衝區壓力，工單釋放後便不再計入，應與 TD 及 SC 一起解讀。

重製腳本：CIIE/qa/plot_baseline_seed1_diagnostics_20261025.py --seed 1。使用含 Matplotlib 的 newest_environment Python 執行。

已清理舊版六子圖、idle 版、Q25 版及 seed 1～5 舊版四子圖輸出。原始實驗資料保留於原路徑。
