# Visio 繪圖教訓與檢查清單

## 2026-09-27：v9 整張重建後的補充

- 使用 `CIIE/畫圖/rebuild_v9_editable.py` 的原生 Visio COM 流程。30 段一維線條都有兩端黏附，分支水平線各畫一次，轉角由相關方塊的座標公式控制。
- 不可只改 `PinX`、`PinY` 或 `Width` 而留下不一致的 `BeginX`、`BeginY`、`EndX`、`EndY`。此問題曾造成重新開檔後線條跳位。
- 圖層不等於群組；同層物件不會自動一起移動。整圖移動應以包含所有圖形、連線與定位物件的群組處理。
- 有跨圖形座標公式時，群組化會改變座標基準。這次加入原點為 `(0,0)`、等於頁面大小的畫布後再群組，避免公式在局部座標中重複扣除偏移量。
- 不可使用會縮排 XML 的輸出方式重寫 Visio 的 `<Text>`；縮排可能成為真正的文字空白。此次使用 Visio 原生 `Text` 屬性，未直接序列化圖面 XML。
- COM 成功路徑為互動登入工作階段中的 Python `win32com.client.DispatchEx('Visio.Application')`。本次測試中 `Visio.InvisibleApp` 未成功，不要反覆等待同一路徑。
- 驗證必須包含：個別方塊移動、群組移動、存檔重開、PNG 全圖檢查。端點黏附的數值檢查不能取代群組後的圖片檢查。


本文件記錄 CIIE 事件驅動階層式排程架構圖的實作經驗。對應的產生腳本為 [`CIIE/畫圖/build_architecture.ps1`](../CIIE/畫圖/build_architecture.ps1)，目前完成版為 `CIIE/畫圖/CIIE2026_Event_Driven_HRL_Architecture_EN_v5.vsdx`。日後修改其他 Visio 圖時，也應先檢查以下事項。

## 先確認圖要表達的決策語意

- 新工單到達後進入 Buffer；到達事件觸發上層狀態更新與決策。事件標示、Buffer 與上層狀態的箭頭應在同一條垂直軸上。
- 上層決定 HOLD 或釋放；若釋放，**只執行三種下層排程模式中的一種**。分支節點只是路由，不是第二次策略決策；不要把三條分支畫得像同時執行。
- 釋放後形成靜態排程子問題，依選定模式決定可調整範圍，再將結果併回動態排程。避免含糊或不精確的標籤，例如先前的 `Fix existing work`。
- 圖面文字採英文，術語與論文一致；不要為了填滿空間加入沒有決策意義的說明。

## 這次實際踩到的技術問題

1. **看起來接上，不等於真的連接。** 以座標畫線，只能保證當下視覺對齊。移動方框後，箭頭端點不一定跟著移動。每條流程線都要明確指定來源、目的地與邊上的連接位置。
2. **`DrawPolyline($coords, 0)` 產生 2D 圖形。** 它可以顯示折線與箭頭，但不是適合黏附端點的 1D 連接線。先前在這種線上呼叫 `GlueToPos` 時，Visio 停在連接階段。改用 `DrawPolyline($coords, 8)`；`8` 是 `visPolyline1D`，讓線具有 `BeginX`／`EndX` 端點。
3. **先建立所有圖形，再做黏附。** 可先畫線、再畫方框，使方框蓋在線條之上；但必須保留線與方框的 shape 參照，等兩端的圖形都存在後，才呼叫 `GlueToPos`。不要只憑座標推定連接成功。
4. **Visio 的局部 Y 座標與版面座標方向不同。** 本圖的版面座標由上往下增加，Visio 圖形的 `GlueToPos` 則以 `yPercent=0` 表示底部、`yPercent=1` 表示頂部。由上框底部連至下框頂部時，來源用 `(0.5, 0)`，目的地用 `(0.5, 1)`。
5. **抽象線條也要有明確端點。** 時間軸與回饋迴路沒有可見方框可接，因此使用不可見的小型原生圖形作為錨點。這些錨點只是連接目標，不應在匯出的圖中露出。
6. **不要把折線當作文字節點。** 曾嘗試以封閉的 `DrawPolyline` 製作菱形並直接加文字，Visio 在此步驟停住。這張圖改用原生圓角方框作路由節點；若未來需要菱形，應使用經過測試的原生主圖形，而非臨時封閉折線。
7. **避免接管使用者正在操作的桌面。** 之前以畫面自動化控制 Visio 時影響滑鼠。此類交付優先使用背景 Visio COM；不可任意關閉使用者已開啟的 Visio 文件或程序。
8. **MCP 工具清單正常，不代表 Visio COM 可用。** 本機 MCP 的 stdio 初始化與工具列舉曾成功，但一般隔離程序呼叫 Visio 時出現 Windows 登入工作階段錯誤；在目前登入的互動式桌面工作階段執行 `visio/verify_visio_mcp.py --integration` 後，MCP 成功連上既有 Visio，Codex 中的 Visio MCP RPC 呼叫也恢復。若再遇到 RPC 伺服器無法使用，分開檢查 MCP 啟動／工具列舉、整合測試中的 COM 連線，以及 Codex MCP 工具的實際呼叫；確認時只讀取文件清單，不要為了測試關閉使用者文件。Codex 官方排查也建議查看 stdio MCP 程序日誌。[MCP connections](https://developers.openai.com/api/docs/guides/agents-api/tools/mcp)
9. **保留版本與編碼。** 輸出新檔名（例如 `_v5`），不覆寫舊的 `.vsdx`。在 Windows PowerShell 5.1 使用含中文路徑的腳本時，保留 UTF-8 BOM，避免路徑讀取異常。

## 建立真正的連接線

以下示意「由上框底部接到下框頂部」。來源與目的地位置可依實際版面調整；分支線要各自連到對應方法的方框。

```powershell
$line = $page.DrawPolyline($coords, 8)  # visPolyline1D
$line.CellsU('BeginX').GlueToPos($upperBox, 0.5, 0)
$line.CellsU('EndX').GlueToPos($lowerBox, 0.5, 1)
if ($line.Connects.Count -lt 2) {
    throw 'The connector is not glued at both ends.'
}
```

`GlueToPos` 會在指定位置建立 Visio 連接點。不要把「線端剛好落在方框邊上」當成黏附證據。可參考 Microsoft 的 [DrawPolyline](https://learn.microsoft.com/en-us/office/vba/api/visio.page.drawpolyline) 與 [GlueToPos](https://learn.microsoft.com/en-us/office/vba/api/visio.cell.gluetopos) 文件。

## 交付前檢查

- 每條**流程線**都使用 1D 線形，且來源、目的地各有一個黏附關係；此圖目前共 20 條流程線。裝飾性文字與圖示不必強行連接。
- 暫時移動至少一個有連入與連出箭頭的方框，確認兩端跟著移動，然後恢復原位置。移動幅度較大時仍須檢查折線轉角；黏附不等於自動維持完美的直角路由。
- 匯出 PNG 並檢查**整張圖**，再看易出錯的局部：事件觸發線、HOLD 與相鄰方框、三種模式的條件分支、合併與回饋迴路。確認箭頭尖端、文字、留白及對齊，不能只看程式執行成功。
- 確認 `.vsdx`、預覽圖及需要的向量檔都存在且非空；檢查 `.vsdx` 沒有把整張參考圖當成點陣圖片嵌入。交付的主檔必須保留 Visio 原生可編輯圖形與連接線。
- 若 Visio 自動化停住，先判斷卡在哪一步並停止**本次**程序；確認沒有產生半成品後再另存新版。不要因為一次卡住就刪除舊版或終止使用者的 Visio 程序。
