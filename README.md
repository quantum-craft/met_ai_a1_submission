# fabclash · 大範圍數位孿生場域之碰撞檢測

三角網格工廠的三種查詢分別針對拖曳與換位、精密間隙、全廠干涉。[實作報告](docs/實作報告.md)先用一筆機台與樓梯的真實程式輸出說明能判斷什麼，再列三種方法的理由、前提與限制。

**可執行範圍**　可重跑拖曳路徑、批次換位、指定物件間隙、支柱群半徑、全廠政策與正體積稽核。用 `details` 查看全部 12 筆政策違規的位置與量值，或用 `structure` 直接查看樓梯與機台的三個交區。另有 Isaac Sim 視窗，可點選交區、比較方案、拖曳與量測。執行範圍見[需求對照](docs/需求對照.md)。

| 1 Edit · 即時拖曳與換位 | 2 Measure · 精密間隙 | 3 Inspect · 全廠檢查 |
|---|---|---|
| ![搬運途中受阻，終點合格](docs/fig/edit.png) | ![設備與支柱的最近點和實測間隙](docs/fig/measure.png) | ![樓梯與機台的三個交區](docs/fig/inspect.png) |
| 搬運 1,000 mm，終點 CLEAR，路徑 BLOCKED，禁止提交。 | 要求 25 mm，實測 25.001 mm，餘裕 1 µm，判定 CLEAR。 | 樓梯與機台共重疊 880.659 L，白點標示第一區內點。 |

三張圖沿用先前版本的 Isaac Sim 視窗自測，現版選取與攝影機操作已更新。重現步驟見[展示操作手冊 §4](docs/展示操作手冊.md)。

## 換一座工廠驗證

建置步驟見下方。完成後可直接開啟[外部場景](examples/plants/workshop.json)，也可按[格式說明](docs/場景格式.md)換成自己的三角網格。外部檔案不需要注錯清單、參考解或指定攝影機。匯出前請核對[座標原點、中文字型及支承面](docs/場景格式.md#匯入前先核對)。若要讓設備貼樓板並和支柱維持 25 mm 間隙，請參考[三件物件範例](examples/plants/supported.json)。

```powershell
C:\isaacsim\python.bat examples\interview\app.py --plant examples\plants\workshop.json
```

**先從陌生廠房找違規。** 在 `3 Inspect` 按 `Check whole plant`，或選 `Equipment x building` 縮小到設備對建築。兩種查詢都含所有樓層及跨層配對。青色外框表示目前範圍，檢查中為藍色，完成後以綠、紅、金黃分別標出 `CLEAR`、`BLOCKED`、`REVIEW`。完成後按同一範圍會重查，可核對 `Run #` 和耗時。Workshop 初始全廠只有一對，點開即可看到儀器和支柱的 100 L 交集。

**逐筆調查。** 多筆結果可先搜尋，再展開 `Filter results` 分類及排序，點入一列後用 `Previous pair`／`Next pair` 沿結果跨頁查看。`Previous region`／`Next region` 在同一配對有多個交區時出現。亮紅色表示目前交區，白點標出其內點。按 `Back` 回到目前那一列。遇到 `View volume upper bounds`，可直接找出只有體積上界的配對。詳見[檢測狀態與操作步驟](docs/展示操作手冊.md#在-inspect-檢查全廠與追蹤違規)。

**從現場挑一件來編輯。** 若正在查看明細，先按 `Back` 回清單。按 `1 Edit` → `Pick to edit`，在視埠點儀器，從候選列按 `Edit` 確認。也可在 `Find object` 依角色搜尋 `precision`，按 `Locate` 查看位置，再按 `Edit`。選取群組子件會連動整組。背景擋住操作時可切到 `Ghost`，按 `Reveal edit` 暫藏遮擋物，按 `Undo reveal` 恢復顯示。

**比較提案再提交。** 在 Workshop 選 `Layout`，X 位移填 `2000`（mm），Y、Z 為 0，按 `Apply preview`。選 `Whole plant` → `Compare layouts`，預期違規 1 → 0。在 `Resolved` 查看支柱與儀器原有的 100 L 交集。按 `Back to edit`，可用 `Original` 和 `Proposal` 切換兩版。按 `Resume edit` → `Commit layout` 提交設計終點。若要驗證整段搬運，請在提交前改用 `Move` 並重新預覽。

**誤按提交時**，保留目前場景，按 REV 旁的 `Undo` 撤銷，或按 `Redo` 重做。每次成功操作會增加版號並重查全廠，舊違規也可能復現。設計歷史適用於平移、設計換位和管組復位，切換主體仍然有效。重開場景或變更檢測規則會清除歷史。操作步驟見[展示操作手冊](docs/展示操作手冊.md#撤銷與重做已提交的設計)。

**不必先知道物件編號。** 在 `2 Measure` 按 `Reset pair`，依想回答的問題操作。

- **哪根支柱最近？** 展開 `Find nearest / Batch clearance`。以上面的 Workshop 為例，A 選 `Role` → `precision`，B 選 `Asset` → `Browse` → `post`。保留 `Nearest K`、`1`、`Distance`，按 `Find nearest`。若已提交上述換位，儀器與支柱間隙應為 1,900 mm。每台設備各自排名，並列會一起列出。換廠時按實際資產選擇，內建廠房的柱子是 `column`。若要先看哪一對最缺間隙，改選 `Least margin`，再執行查詢。
- **眼前兩件相隔多遠？** 按 `Pick A` 後在視埠點第一件，再按 `Pick B` 點第二件。若同一方向命中多件，從前到後的清單中選一件。也可用 `Find object` 依角色或名稱找物件，按 `Locate` 確認位置，再按 `Choose first (A)` 或 `Choose second (B)`。選好後按 `Measure pair`。

進入明細後，按 `Focus (F)` 拉近間隙或交區。想保留周圍參照物，可從 `Focus` 旁的下拉選單改選 `Ghost`，用 `Opacity (%)` 調淡背景。視線仍受阻時可按 `Reveal pair` 暫時隱藏遮擋物，按 `Undo reveal` 恢復。樓層切面和透明度只影響顯示，批次量測仍涵蓋所選集合的所有樓層。若看到 `REVIEW` 或搜尋半徑內沒有候選，請先依[展示操作手冊的量測步驟](docs/展示操作手冊.md#在-measure-精查合格與不合格配對)核對範圍與判定。

**萬件驗證**　以下命令在本機產生一座 10 層工廠、打亂物件編號並比對 1,000 筆預期違規。啟動視窗後可核對[清單分頁](docs/fig/plant-list.png)和[精密量測](docs/fig/plant-gap.png)。執行細節和限制見[手冊 §4.10](docs/展示操作手冊.md)。

```powershell
.\.venv\Scripts\python.exe examples\verify_generality.py --write-plant build\ten-floors.json --output build\check-plant.json
C:\isaacsim\python.bat examples\interview\app.py --plant build\ten-floors.json
```

## 免編譯核對三個情境

有 Python 3.12 即可從根目錄執行下列命令。它使用標準庫讀取隨附的量測檔，重算四組換位的 P50 與 P95、核對 25 mm 前後各 1 µm 的判定，並用組合數驗算八組固定場景。萬件中有 100 件聚在一起，應有 4,950 對交疊。任一檢查失敗會傳回非零結束碼。

```powershell
python -I -S examples\check_evidence.py
```

[離線核對程式](examples/check_evidence.py)只檢查已記錄的結果。要對三角網格重新做碰撞檢測，請接著建置原生模組。

## Windows 上快速執行

在專案根目錄開啟 PowerShell。準備 x64、支援 AVX2 的 CPU、uv、Python 3.12、Visual Studio 2022 的 C++ x64 工具、Windows SDK、CMake 3.24 以上及 Ninja。讓 `uv`、`cmake`、`ninja` 可由命令列找到。[建置腳本](build.bat)會尋找 MSVC 並讀取 `.venv`。首次安裝套件需要網路或本機套件快取。

```powershell
uv venv --python 3.12 .venv
if ($LASTEXITCODE -ne 0) { throw 'venv failed' }
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'dependencies failed' }
.\build.bat
if ($LASTEXITCODE -ne 0) { throw 'build failed' }
.\.venv\Scripts\python.exe examples\minimal.py
if ($LASTEXITCODE -ne 0) { throw 'minimal example failed' }
```

最短範例的兩台設備由相距 2 m 移到相距 500 mm。要求 600 mm，預期出現 1 筆 `clearance`。正好 600 mm 時為 0 筆。原始碼見 [minimal.py](examples/minimal.py)。

- **只用 CPU**　可將上方建置行改為 `.\build.bat -DFABCLASH_CUDA=OFF`。不需 Isaac Sim。若要恢復 CUDA，請明確加上 `-DFABCLASH_CUDA=ON` 更新 CMake 快取。
- **實體計量**　[requirements.txt](requirements.txt) 安裝 `manifold3d==4.0.0`（Apache-2.0），採用 CPU 的 Mesh64 布林運算。單純距離查詢不載入這個模組。無法載入時，需布林的位置和體積會保留原因與複核狀態。
- **選配 CUDA**　預設會探測 CUDA 編譯器。啟用時需要相容的驅動、GPU、Toolkit 與 MSVC，預設為本機 GPU 編譯。GPU 只協助篩選，主要幾何運算在 CPU。
- **選配 GUI**　使用與擴充模組相容的 Isaac Sim。建置後執行 `C:\isaacsim\python.bat examples\interview\app.py --scenario clean`。依[展示操作手冊](docs/展示操作手冊.md)第 4 節選擇 `1 Edit`（Move 或 Layout）、`2 Measure`（精密間隙）、`3 Inspect`（全廠）。點一筆違規即可看 MAGNITUDE 與 LOCATION，按 F 聚焦，Esc 返回。若要直接操作三維平移，把 `clean` 改為 `move`，按 W 或 `XYZ (W)`，跟著手冊 §4.7 操作。欄位按 Enter 只預覽，放開滑鼠不會提交。文字驗證不依賴視窗。

**從清單逐筆調整**　`3 Inspect` → `11 design errors` 列出 12 筆。選機台 #13626 與推車 #13833，按 `Edit B  #13833`，用 XYZ 把手拖曳或在 Y 欄輸入 `1600`（mm）後套用。預覽全廠 12 → 10 後按 `Commit layout` → `Review list`。機台與工作區兩筆會一起消失。遇到受限管組，按 `Preview restore` 核對設計圖和實測間隙，再決定提交或取消。其餘操作和範例位移見[手冊 §4.9](docs/展示操作手冊.md)。

**單獨試樓梯換位**　在 `3 Inspect` 按 `11 design errors` 載入初始案例。若已有修改，按 `Reload errors` 會重置進度，想保留請直接查詢。按 `Equipment x building`，點唯一一筆違規，再按 `Edit B  #13692`。在 `Offset (mm)` 的 X 欄填 `1000`，Y、Z 保持 0，按 `Apply preview`，機台仍撞到樓梯。將 X 改為 `4000` 再預覽，確認 `12 -> 11` 後按 `Commit layout`，回 `Inspect` 重查。Layout 只改當前場景的設計位置，不驗證搬運路徑。Move 仍檢查整段。詳見[手冊 §4.8](docs/展示操作手冊.md)。

## 驗證三個情境

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py examples\interview\console.py drag layout layout_commit precision columns plant details structure audit
if ($LASTEXITCODE -ne 0) { throw 'scenes failed' }
& $py -m pytest tests -q -ra
if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
& $py docs\check_refs.py
if ($LASTEXITCODE -ne 0) { throw 'references failed' }
```

1. **拖曳與換位**　`drag` 的 1,000 mm 目標沒有違規，路徑仍受阻。`layout` 分別試算機台及推車，再同時移動兩件。雙物件方案由 12 筆降至 9 筆，原版維持 12 筆。另以 `layout_commit` 將機台沿 +X 平移 4,000 mm 並提交，驗證全廠 12 → 11 及設備對建築 1 → 0。
2. **精密間隙**　`precision` 量測設備對支柱，依序短缺 1 µm、達標及多出 1 µm。`columns` 查詢 3 m 內全部支柱，共 334 對，其中 134 對跨樓。見[手冊第 2 節](docs/展示操作手冊.md)。
3. **固定場景**　先用 `plant` 查所有適用配對。原設計 25,483 件，23,794 對候選、0 筆政策違規。注錯後用 `details` 查看全部 12 筆明細。4 筆涉及建築，其中 3 筆為管線。`structure` 限六類設備對建築，剩下樓梯與機台 1 對，三個交區合計 880.659 L。`audit` 另做該範圍的正體積稽核。全類別稽核用 `audit_all`，仍有 1,947 對未決，詳見[實作報告第 4 節](docs/實作報告.md)。

### 匯出與獨立核對

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py examples\interview\console.py details --json > .\build\details.json
if ($LASTEXITCODE -ne 0) { throw 'export failed' }
& $py bench\verify_details.py .\build\details.json
if ($LASTEXITCODE -ne 0) { throw 'verification failed' }
```

`--json` 一次指定一個報表。`details` 核對政策清單中 12 筆的位置及量化大小，其中 8 筆正體積。`audit_all` 忽略豁免，連建築接合和虛擬保留區一起查，執行及輸出成本較高。注錯案例有 1,947 對可能的極薄交疊只取得體積上界，嚴格稽核為 `complete=false`。完整命令與判讀見[展示操作手冊](docs/展示操作手冊.md)。

## 文件

[真人驗收計畫](docs/M7真人驗收與改善計畫.md)列出三個情境的操作順序、萬件測試場景及驗收紀錄。從 [Measure 找最近支柱](docs/展示操作手冊.md#選一件設備找最近支柱)開始，無須先知道物件編號。

[效能驗收與重跑方式](docs/效能驗收.md)包含三種情境、1～1,000 件換位、密集干涉、CPU 與 CUDA 輔助比較及原始樣本。[對照實驗](docs/對照實驗.md)可重跑 334 對設備與支柱的 FCL 對照、曲面壓力案例、1,702 至 75,031 件的全廠掃描、建築分件比較，以及機台已穿入時的搬運限制。

[程式導讀](docs/程式導讀.md)說明查詢流向和測試位置。[決策紀錄](docs/決策紀錄.md)說明選擇及何時改選。[開發日誌](docs/開發日誌.md)記錄Codex開發程式匯入、LLM 協作範圍與本次驗證。
