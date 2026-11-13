# GrassVIO 重構計畫

先做 `python preview` 和指令清單，再把數值計算拆成符合 pipeline 的獨立入口，最後搬出畫圖程式、移除中央 `run_experiments`。現有的 190 個測試通過，作為重構前的基準。

## 1. 先做錄影預覽和指令清單

```bash
python preview
python preview 20261106_085301
python preview 20261106_085301 --start-frame 0 --end-frame 57
python preview 20261106_085301 --open ide
```

- `python preview` 開編號選單。先選錄影，再選整支或某個已標註片段。選單顯示幀範圍、相機是否移動、是否有可見風吹、是否已複核。要查相機有沒有靜止，可以直接選開頭那段來看。
- 指定錄影 ID 就直接執行。可加 `--start-frame`、`--end-frame` 指定片段，兩端都包含。`--list` 可直接查看有哪些錄影。
- 完成後預設開啟播放器。`--open ide` 嘗試在現有 Cursor 視窗開影片分頁，開不了就用播放器。`--no-open` 只產生檔案。終端會印出影片路徑、原始幀號和時間範圍。
- 有相同預覽就直接開。有抽取好的 RGB 就用它產影片。缺資料時才抽取選中的 bag。新預覽放在 `out/previews/<recording>/`。
- 根目錄新增 `preview` 作為薄入口，實作放在 `scripts/preview.py`。新增 `package.json`，用 `scripts` 指向各個 Python 入口。`npm run` 可以列指令，Easy Complete 可以讀這份清單補全指令名。實作後要在 Cursor 終端實測補全和播放。

## 2. 依 pipeline 拆出計算指令

下表是預定放進 `package.json` 的指令名稱。原本的 Python 模組可以先留在現有位置，用薄入口接到共用函式。

| 指令 | 產出什麼 |
|---|---|
| `recording:extract` | 從 bag 抽取 RGB、深度、IMU、校正和時間戳。 |
| `rgb:match` | 對 RGB 幀做 descriptor matching 和 Lowe’s ratio test，存配對座標與統計。 |
| `rgb:benchmark` | 跑目前 `features.study` 的 ORB、SIFT、HOG、BFM 比較，存模擬評測表。 |
| `rgbd:pose` | 依時間戳配深度、對齊到 RGB、取樣，再跑 PnP + RANSAC。存逐對 `R`、`t`、相機中心位移、內點數和重投影誤差。 |
| `rgbd:reliability:score` | 對特徵計分，存 residual、各項分數與缺值原因。 |
| `rgbd:reliability:validate` | 用合成真值和固定相機的風吹片段驗證分數，存逐點與彙整表。 |
| `imu:pair` | 產出現行 Basic 的逐對 IMU 運動，用於重現 reliability residual。 |
| `imu:trajectory` | 產出連續 IMU 積分結果，記錄初始條件、取樣覆蓋和可用的位置。 |
| `rgbd:compare-imu` | 對**相機移動、無可見風吹**的已複核片段，比較每對幀的 RGB-D 與 IMU 旋轉和平移。 |
| `trajectory:vo` | 累積相鄰幀的 RGB-D 位姿，輸出逐幀軌跡與定位紀錄。 |
| `trajectory:loop:pair` | 直接配準指定的兩個重訪幀，輸出這兩幀的相對姿勢和幾何診斷。 |
| `trajectory:loop:drift` | 累積整段 VO，從同一條軌跡讀出起點、標註重訪幀和末幀的位置差。 |
| `trajectory:wind` | 用標註的風況片段比較有篩點和無篩點的 VO，存軌跡、逐步差異和摘要。 |
| `simulate:motion`、`simulate:loop` | 生成已知運動和已知閉合路線，存合成資料、真值與驗收結果。 |

**選片由標註決定。** `revisits.csv` 決定 loop 候選與重訪幀。`segments.csv` 決定相機運動、風況、光照和是否有已複核的靜止起步。`wind_point_review.csv` 提供可靠度的人工逐點核對。有批次資格規則的指令提供 `--list`、`--bag`、`--all`。歷史診斷片段可以用參數明確指定。

**保留現有估計方式。** 深度依時間戳配對並對齊一次，RANSAC 預設維持 2 px，內點率記清楚分母。逐對 Basic 和連續 IMU 各自標明用途。連續 IMU 缺靜止初始化時，表格保留可用的轉角與 RGB-D 位移，IMU 平移欄寫明缺值原因。圖上的 SfM 和 Sensor Fusion 等有完整實作再加入口。

## 3. 畫圖集中到 `scripts/`

| 指令 | 從什麼資料畫什麼圖 |
|---|---|
| `plot:matches` | 讀已存配對和 RGB 幀，畫匹配與內點。 |
| `plot:motion` | 讀 `pairs.csv`，每種 descriptor 一列，**左欄旋轉、右欄平移**。缺 IMU 平移時，右欄保留 RGB-D 曲線並標示缺值。 |
| `plot:trajectory` | 讀軌跡 CSV 和標註，畫 loop 起點、重訪、末幀，或 wind 區段。有可用且同座標的 IMU 位置時疊上 IMU 路徑，角度另畫。 |
| `plot:reliability` | 讀評分表和原始 RGB，畫分數比較及證據疊圖。 |

例如跑完一次 loop，之後只改圖就執行第二行。

```bash
npm run trajectory:loop:drift -- --bag 20261030_174818
npm run plot:trajectory -- --input out/feature/loop_drift/selected
```

## 4. 遷移順序與驗收

1. **先交付 `preview` 和 `package.json`。** 從 Cursor 終端實跑選單、指定錄影和片段預覽，確認可以播放、可重用已有影片，以及 `npm run` 能補全。
2. **逐條接好數值入口。** 優先接 RGB 配對、深度與 PnP、IMU，再接 reliability、loop 和 wind。保留現有可用的 `python -m ...` 入口，先沿用現有 `out/` 位置，避免一次搬動程式和既有結果。
3. **搬出畫圖，再移除中央 runner。** 用已產生的 CSV 驗證軌跡與運動比較圖可獨立重畫，確認重畫期間沒有重跑估姿。各入口接通後，移除 `run_experiments.py`、它專用的工作清單及文件。
4. **跑回歸驗收。** 用空的輸出目錄從一支短 bag 重建，核對配對數、內點數、`R`、`t`、可靠度分數和 loop 終點。重跑測試、Ruff 和 Pyright。README、CLI 說明和報表維持英文，README 首頁只放使用者會直接跑的指令。