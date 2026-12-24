# fabclash · 作業一｜大範圍數位孿生場域之碰撞檢測

在同一套三角網格核心上，分別驗證即時拖曳、最小間隙和全廠干涉。**點情境看演算法與取捨，點分頁看操作步驟。** 範例使用合成晶圓廠和獨立方柱試件。

[免編譯核對](#免編譯核對三個情境) · [Windows 建置](#windows-上快速執行) · [CPU 重跑](#重跑三個情境) · [啟動 Isaac Sim](#在-isaac-sim-依序操作)

| 題目與演算法 | Isaac Sim 操作 | 驗證重點 |
|---|---|---|
| **[1 高頻率變動場景](docs/實作報告.md#2-情境一-高頻率變動場景)**<br>**已完成**，[可重跑](#重跑三個情境)<br>增量更新鄰近配對，保守前進檢查搬運路徑 | [1 Edit](docs/展示操作手冊.md#情境一-拖拉設備與更換佈局) → `Move` → `180` → `1000` → `End pose only` | 1,000 mm **終點合格、路徑受阻**，無法提交。另用 [`Layout`](docs/展示操作手冊.md#48-用-layout-修正已穿入樓梯的機台) 比較換位方案 |
| **[2 極高精度需求場景](docs/實作報告.md#3-情境二-極高精度需求場景)**<br>**已完成**，[可重跑](#重跑三個情境)<br>FP64 雙 BVH 求表面最近點及距離上下界 | [2 Measure](docs/展示操作手冊.md#情境二-精密設備與支柱) → `Example only / 25 mm column` → 依序按三個間隙值 | 24.999、25.000、25.001 mm 對應 **短缺 1 µm、剛好達標、多出 1 µm** |
| **[3 超大規模固定場景](docs/實作報告.md#4-情境三-超大規模固定場景)**<br>**已完成**，[可重跑](#重跑三個情境)<br>三維物件樹篩選設備與建築，平行精查 | [3 Inspect](docs/展示操作手冊.md#情境三-全廠設備對建築) → `11 design errors` → `Equipment x building` → 點唯一一列 | 25,486 件中找到 **樓梯 #11496 與機台 #13692**，3 個交區共 **880.659 L** |

[實作報告](docs/實作報告.md) · [效能與計時範圍](docs/實作報告.md#52-完成一份查詢要多久) · [需求對照](docs/需求對照.md) · [程式導讀](docs/程式導讀.md) · [全部文件](docs/README.md)

## 重跑三個情境

完成 [Windows 建置](#windows-上快速執行) 後，在專案根目錄用 PowerShell 執行下列任一行。三組指令都可以只用 CPU 重新計算網格。

```powershell
# 1 即時拖曳、比較換位方案、提交設計
.\.venv\Scripts\python.exe examples\interview\console.py drag layout layout_commit

# 2 檢查 25 mm 邊界，再找距精密設備 3 m 內的所有支柱
.\.venv\Scripts\python.exe examples\interview\console.py precision columns

# 3 比對預置錯誤、列出明細，再用兩種方法檢查設備對建築
.\.venv\Scripts\python.exe examples\interview\console.py plant details structure audit
```

1. **[拖曳與換位](docs/展示操作手冊.md#1-高頻率變動場景)**　`drag` 的 7 個目標逐一與全檢比對。`layout` 同時調整兩件，違規從 12 降至 9，原案不變。`layout_commit` 另測單件換位，全廠 12 → 11，設備對建築 1 → 0。設計換位只檢查終點。
2. **[最小安全間隙](docs/展示操作手冊.md#2-極高精度需求場景)**　`precision` 應依序顯示 `BLOCKED`、`CLEAR`、`CLEAR`。`columns` 以 57 台設備對 2,772 根支柱查詢，3 m 內共 334 對，含 134 對跨樓。
3. **[全廠干涉](docs/展示操作手冊.md#3-超大規模固定場景)**　`plant` 應顯示 `identical to the planted list: True`。全廠規則共 12 筆違規。限定六類設備對建築後，`structure` 的政策檢查與 `audit` 的正體積稽核均為 1 對、`complete=True`。在明細核對物件編號、各區世界座標和體積。

## 在 Isaac Sim 依序操作

建置後，使用與原生模組相容的 Isaac Sim，在專案根目錄啟動一次。下例假設安裝在 `C:\isaacsim`。等終端顯示 `Mesh64 ready` 和 `[app] ready` 再操作。

```powershell
C:\isaacsim\python.bat examples\interview\app.py --scenario move
```

啟動時已選好機台。照上表完成第一題後按 `Cancel`，切到 `2 Measure`。第二題完成後按 `Plant` 回廠房，再切到 `3 Inspect`。詳見[逐步操作](docs/展示操作手冊.md#三個情境的-isaac-sim-操作)。點下圖可查看原尺寸畫面。

| 1 Edit · 路徑與終點 | 2 Measure · 間隙與最近點 | 3 Inspect · 體積與交區位置 |
|---|---|---|
| [![1,000 mm 的路徑受阻，終點合格](docs/fig/edit.png)](docs/fig/edit.png) | [![實測 25.001 mm，餘裕為正 1 微米](docs/fig/measure.png)](docs/fig/measure.png) | [![樓梯和機台相交，白點標示第一區內點](docs/fig/inspect.png)](docs/fig/inspect.png) |

## 免編譯核對三個情境

有 uv 與 Python 3.12 即可從根目錄執行下列命令。它使用標準庫讀取隨附的量測檔，重算四組換位的 P50 與 P95、核對 25 mm 前後各 1 µm 的判定，並用組合數驗算八組固定場景。萬件中有 100 件聚在一起，應有 4,950 對交疊。任一檢查失敗會傳回非零結束碼。

```powershell
uv run --no-project --python 3.12 python -I -S examples\check_evidence.py
```

沒有 uv 時，可將開頭的 `uv run --no-project --python 3.12 python` 換成本機 Python 3.12 的路徑。[離線核對程式](examples/check_evidence.py)只檢查已記錄的結果。要對三角網格重新做碰撞檢測，請接著建置原生模組。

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
- **選配 Isaac Sim**　見[環境與完整視窗測試](docs/展示操作手冊.md#4-isaac-sim-視窗操作清單)。視窗使用相同的幾何查詢，顯示縮放與攝影機只影響呈現。

## 進一步驗證

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -ra
if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
.\.venv\Scripts\python.exe docs\check_refs.py
if ($LASTEXITCODE -ne 0) { throw 'references failed' }
```

純 CPU 建置或未載入 OpenUSD 時，`pytest` 會列出相應的跳過項目。若要核對完整測試，見[補跑 CUDA 與 OpenUSD](docs/展示操作手冊.md#補跑-cuda-與-openusd-測試)及[實測結果](docs/需求對照.md#自訂的工程驗收)。

### 匯出與獨立核對

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py examples\interview\console.py details --json > .\build\details.json
if ($LASTEXITCODE -ne 0) { throw 'export failed' }
& $py bench\verify_details.py .\build\details.json
if ($LASTEXITCODE -ne 0) { throw 'verification failed' }
```

`--json` 一次指定一個報表。`details` 核對政策清單中 12 筆的位置及量化大小，其中 8 筆正體積。另有超出設備對建築範圍的全類別稽核。`audit_all` 忽略豁免，連建築接合和虛擬保留區一起查，執行及輸出成本較高。注錯案例有 1,947 對可能的極薄交疊只取得體積上界，嚴格稽核為 `complete=false`。完整命令與判讀見[展示操作手冊](docs/展示操作手冊.md#匯出所有政策違規與量值)。

### 換一座工廠

- [四件物件的 Workshop](docs/展示操作手冊.md#用四件物件檢查改選主體後的歷史) 可驗證搜尋、換位、復原與重做。[三件物件的支承範例](examples/plants/supported.json) 可驗證貼樓板及 25 mm 的支柱間隙要求。
- [另建十層萬件廠房](docs/展示操作手冊.md#萬件廠房的跨層查詢與修改) 會打亂物件編號，核對 1,000 筆預置違規。可對照[清單分頁](docs/fig/plant-list.png)及[間隙量測](docs/fig/plant-gap.png)。
- [匯入自有網格](docs/場景格式.md#匯入前先核對) 前請確認座標原點、單位與支承面。`--plant` 載入外部資料時，部分內建範例會隱藏。
