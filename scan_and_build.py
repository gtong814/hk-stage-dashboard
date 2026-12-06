import os
import time
from datetime import datetime, timezone, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 1. 港股通參數設定
# ==========================================
BENCHMARK = "2800.HK"  # 盈富基金作為 Mansfield RS 基準
MIN_AVG_WEEKLY_TURNOVER_HKD = 150_000_000  # 10週均成交額 1.5 億港元 (約日均 3,000 萬)
BATCH_SIZE = 60  # yfinance 每次批量下載股數，避免逾時或限流

# 備用核心名單 (若 akshare 在 GitHub Actions 網路環境暫時限流時自動啟用)
FALLBACK_HK_GGT = [
    ("0700.HK", "騰訊控股"), ("9988.HK", "阿里巴巴"), ("3690.HK", "美團"),
    ("1810.HK", "小米集團"), ("9618.HK", "京東集團"), ("9999.HK", "網易"),
    ("0981.HK", "中芯國際"), ("1347.HK", "華虹半導體"), ("0992.HK", "聯想集團"),
    ("2382.HK", "舜宇光學"), ("2018.HK", "瑞聲科技"), ("0285.HK", "比亞迪電子"),
    ("1211.HK", "比亞迪股份"), ("2015.HK", "理想汽車"), ("9868.HK", "小鵬汽車"),
    ("0175.HK", "吉利汽車"), ("9880.HK", "優必選"), ("2276.HK", "康耐特光學"),
    ("2899.HK", "紫金礦業"), ("1818.HK", "招金礦業"), ("1787.HK", "山東黃金"),
    ("3993.HK", "洛陽鉬業"), ("1378.HK", "中國宏橋"), ("2600.HK", "中國鋁業"),
    ("0883.HK", "中國海洋石油"), ("0857.HK", "中國石油"), ("0386.HK", "中國石化"),
    ("1088.HK", "中國神華"), ("1171.HK", "兗礦能源"), ("0939.HK", "建設銀行"),
    ("1398.HK", "工商銀行"), ("3988.HK", "中國銀行"), ("3968.HK", "招商銀行"),
    ("2318.HK", "中國平安"), ("2628.HK", "中國人壽"), ("0388.HK", "香港交易所"),
    ("0005.HK", "匯豐控股"), ("1299.HK", "友邦保險"), ("0941.HK", "中國移動"),
    ("0728.HK", "中國電信"), ("0762.HK", "中國聯通"), ("6160.HK", "百濟神州"),
    ("1801.HK", "信達生物"), ("2269.HK", "藥明生物"), ("9926.HK", "康方生物"),
    ("9992.HK", "泡泡瑪特"), ("2020.HK", "安踏體育"), ("2331.HK", "李寧"),
]

def hk_code_to_yf(code: str) -> str:
    """將 5 位數港股代碼 (如 00700 / 09880) 轉換為 yfinance 格式 (0700.HK / 9880.HK)"""
    c = str(code).strip().zfill(5)
    return f"{c[1:]}.HK" if c.startswith("0") else f"{c}.HK"

def get_hk_ggt_universe() -> pd.DataFrame:
    """優先透過 akshare 抓取最新全港股通名單，失敗則退回內建核心名單"""
    try:
        import akshare as ak
        df_ggt = ak.stock_hk_ggt_components_em()
        code_col = "代码" if "代码" in df_ggt.columns else df_ggt.columns[1]
        name_col = "名称" if "名称" in df_ggt.columns else df_ggt.columns[2]
        records = []
        for _, r in df_ggt.iterrows():
            code_str = str(r[code_col]).strip()
            if code_str.isdigit():
                records.append({
                    "Ticker": hk_code_to_yf(code_str),
                    "Name": str(r[name_col]).strip()
                })
        meta = pd.DataFrame(records).drop_duplicates(subset=["Ticker"])
        if len(meta) >= 50:
            print(f"成功透過 akshare 取得 {len(meta)} 隻港股通標的")
            return meta
    except Exception as e:
        print(f"akshare 抓取失敗 ({e})，改用內建核心港股通名單")
    return pd.DataFrame(FALLBACK_HK_GGT, columns=["Ticker", "Name"])

# ==========================================
# 2. 核心指標、階段分類與 SATA Score 引擎
# ==========================================
def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """移除時區並統一為日期索引，避免與基準對齊時出現 NaN"""
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()

def calc_hk_weekly_indicators(df: pd.DataFrame, bench_close: pd.Series) -> pd.DataFrame:
    df = normalize_index(df)
    
    # 均線與斜率
    df["SMA10"] = df["Close"].rolling(10).mean()
    df["SMA30"] = df["Close"].rolling(30).mean()
    df["SMA40"] = df["Close"].rolling(40).mean()
    df["SMA30_Slope"] = df["SMA30"].diff()
    df["SMA40_Slope"] = df["SMA40"].diff()
    
    # 漲跌幅與週線收市位置 (WCR: 0 ~ 1)
    df["Pct_Chg"] = df["Close"].pct_change() * 100
    bar_range = df["High"] - df["Low"]
    df["WCR"] = np.where(bar_range > 0, (df["Close"] - df["Low"]) / bar_range, 0.5)
    
    # 10 週 ATR
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR10"] = tr.rolling(10).mean()
    
    # 估算每週成交額 (港元) 與相對成交額
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    df["Weekly_Turnover"] = typical_price * df["Volume"]
    df["AvgTurnover10"] = df["Weekly_Turnover"].rolling(10).mean()
    df["RelTurnover"] = df["Weekly_Turnover"] / df["AvgTurnover10"]
    
    # 未平滑 Mansfield RS (對比 2800.HK，52 週基準，使用 merge_asof 容忍日期微差)
    bench_df_tmp = bench_close.rename("Bench").reset_index()
    bench_df_tmp.columns = ["Date", "Bench"]
    stock_dates = pd.DataFrame({"Date": df.index})
    merged_bench = pd.merge_asof(stock_dates, bench_df_tmp, on="Date", direction="backward")
    aligned_bench = pd.Series(merged_bench["Bench"].values, index=df.index)
    
    rs_raw = df["Close"] / aligned_bench
    rs_ma52 = rs_raw.rolling(52).mean()
    df["MRS"] = ((rs_raw / rs_ma52) - 1) * 100
    df["MRS_MA10"] = df["MRS"].rolling(10).mean()
    
    # 52 週高低點與 13 週 Stage 2 突破位代理
    df["High52"] = df["High"].rolling(52).max()
    df["Low52"] = df["Low"].rolling(52).min()
    df["S2_Level"] = df["High"].rolling(13).max().shift(1)
    df["Dist_S2_ATR"] = (df["S2_Level"] - df["Close"]) / df["ATR10"]
    
    # 0-10 分 SATA Score
    sata_conditions = [
        df["Close"] > df["SMA10"],
        df["Close"] > df["SMA30"],
        df["Close"] > df["SMA40"],
        df["SMA10"] > df["SMA30"],
        df["SMA30_Slope"] > 0,
        df["SMA40_Slope"] > 0,
        df["MRS"] > 0,
        df["MRS"] > df["MRS_MA10"],
        df["Close"] >= (df["High52"] * 0.75),
        df["Close"] >= (df["Low52"] * 1.30),
    ]
    df["SATA"] = sum(c.fillna(False).astype(int) for c in sata_conditions)
    df["SATA_Prev"] = df["SATA"].shift(1)
    df["Above_SMA30"] = df["Close"] > df["SMA30"]
    
    return df

def classify_stage(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cond_s2 = (df["Close"] > df["SMA30"]) & (df["SMA30_Slope"] > 0)
    cond_s4 = (df["Close"] < df["SMA30"]) & (df["SMA30_Slope"] < 0)
    df["Base_Stage"] = np.select([cond_s2, cond_s4], ["2", "4"], default="1/3")
    
    stage_change = df["Base_Stage"] != df["Base_Stage"].shift(1)
    df["Stage_Changed"] = stage_change
    df["Weeks_In_Stage"] = df.groupby(stage_change.cumsum()).cumcount() + 1
    
    def get_substage(row):
        b, w, c, sma10 = row["Base_Stage"], row["Weeks_In_Stage"], row["Close"], row["SMA10"]
        if b == "1/3":
            return "1/3"
        if b == "2":
            if w == 1:
                return "2A"
            if w >= 39:
                return "2B" if c >= sma10 else "2B-"
            return "2" if c >= sma10 else "2-"
        if b == "4":
            if w == 1:
                return "4A"
            if w >= 39:
                return "4B" if c <= sma10 else "4B-"
            return "4" if c <= sma10 else "4-"
        return "1/3"

    df["Sub_Stage"] = df.apply(get_substage, axis=1)
    return df

def to_tv_hkex(tickers):
    return ",".join(f"HKEX:{int(t.replace('.HK', ''))}" for t in tickers)

# ==========================================
# 3. 分批下載與執行掃描
# ==========================================
meta_df = get_hk_ggt_universe()
name_map = dict(zip(meta_df["Ticker"], meta_df["Name"]))
tickers_list = meta_df["Ticker"].tolist()

bench_raw = yf.download(BENCHMARK, period="2y", interval="1wk", progress=False)
if isinstance(bench_raw.columns, pd.MultiIndex):
    bench_raw.columns = bench_raw.columns.get_level_values(0)
bench_raw = normalize_index(bench_raw)
bench_close = bench_raw["Close"].dropna()

results = []
for i in range(0, len(tickers_list), BATCH_SIZE):
    batch = tickers_list[i:i + BATCH_SIZE]
    try:
        batch_data = yf.download(batch, period="2y", interval="1wk", group_by="ticker", progress=False, threads=True)
    except Exception as e:
        print(f"批次 {i} 下載失敗: {e}")
        continue
        
    for ticker in batch:
        try:
            if len(batch) == 1:
                raw = batch_data.copy()
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
            else:
                if ticker not in batch_data.columns.get_level_values(0):
                    continue
                raw = batch_data[ticker].copy()
            raw = raw.dropna(subset=["Close", "High", "Low", "Volume"])
        except Exception:
            continue
            
        if len(raw) < 55:
            continue
            
        df = calc_hk_weekly_indicators(raw, bench_close)
        df = classify_stage(df)
        latest = df.iloc[-1]
        
        if pd.isna(latest["MRS"]) or pd.isna(latest["ATR10"]) or latest["ATR10"] <= 0:
            continue
            
        results.append({
            "Ticker": ticker,
            "Name": name_map.get(ticker, ""),
            "Close": round(float(latest["Close"]), 2),
            "Sub_Stage": latest["Sub_Stage"],
            "Base_Stage": latest["Base_Stage"],
            "Stage_Changed": bool(latest["Stage_Changed"]),
            "Weeks_In_Stage": int(latest["Weeks_In_Stage"]),
            "SATA": int(latest["SATA"]),
            "SATA_Prev": int(latest["SATA_Prev"]) if pd.notna(latest["SATA_Prev"]) else 0,
            "Above_SMA30": bool(latest["Above_SMA30"]),
            "Pct_Chg": round(float(latest["Pct_Chg"]), 2),
            "WCR": round(float(latest["WCR"]) * 100, 1),
            "MRS": round(float(latest["MRS"]), 2),
            "S2_Level": round(float(latest["S2_Level"]), 2),
            "Dist_S2_ATR": round(float(latest["Dist_S2_ATR"]), 2),
            "AvgTurnover10_M": round(float(latest["AvgTurnover10"]) / 1_000_000, 1),
            "RelTurnover": round(float(latest["RelTurnover"]), 2)
        })
    time.sleep(0.5)

res_df = pd.DataFrame(results)
print(f"成功計算 {len(res_df)} 隻股票")

# 過濾 Core Total (10週均成交額 >= 1.5 億港元)
core_df = res_df[res_df["AvgTurnover10_M"] >= (MIN_AVG_WEEKLY_TURNOVER_HKD / 1_000_000)].copy()

# 濾網 A：突破前夕 (< 0.5x ATR)
approaching_s2 = core_df[
    (core_df["Base_Stage"] == "1/3") &
    (core_df["Dist_S2_ATR"] > 0) &
    (core_df["Dist_S2_ATR"] <= 0.5) &
    (core_df["MRS"] > 0)
].sort_values("Dist_S2_ATR")

# 濾網 B：剛轉入 Stage 2A 且收市強勢 (WCR >= 75%)
s2_transition = core_df[
    (core_df["Sub_Stage"] == "2A") &
    (core_df["Stage_Changed"] == True) &
    (core_df["WCR"] >= 75.0) &
    (core_df["Pct_Chg"] > 0)
].sort_values("MRS", ascending=False)

# 強勢個股排行榜 (SATA >= 6 按 SATA 與 MRS 排序)
top_leaders = core_df.sort_values(["SATA", "MRS"], ascending=[False, False]).head(80)

# ==========================================
# 4. 生成 HTML 互動儀表板
# ==========================================
def generate_html_dashboard(core_df, approaching_s2, s2_transition, top_leaders, output_path="docs/index.html"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    
    stage_pct = (core_df["Base_Stage"].value_counts(normalize=True) * 100).round(1) if not core_df.empty else pd.Series(dtype=float)
    s2_pct = stage_pct.get("2", 0.0)
    s13_pct = stage_pct.get("1/3", 0.0)
    s4_pct = stage_pct.get("4", 0.0)
    sata6_pct = round((core_df["SATA"] >= 6).mean() * 100, 1) if not core_df.empty else 0.0
    above30_pct = round(core_df["Above_SMA30"].mean() * 100, 1) if not core_df.empty else 0.0
    
    if s2_pct >= 50:
        env_label, env_color = "正面 (Stage 2 主導)", "#22c55e"
    elif s2_pct >= 30:
        env_label, env_color = "中性 (板塊輪動)", "#f59e0b"
    else:
        env_label, env_color = "負面 (Stage 4 偏弱)", "#ef4444"

    # Plotly 圖表：全市場 SATA Score (0-10 分) 鐘形分佈圖
    sata_counts = core_df["SATA"].value_counts().reindex(range(11), fill_value=0)
    bar_colors = [
        "#ef4444" if s <= 3 else ("#f59e0b" if s <= 5 else "#22c55e")
        for s in range(11)
    ]
    fig = go.Figure(data=[
        go.Bar(
            x=[f"{s} 分" for s in range(11)],
            y=sata_counts.values,
            marker_color=bar_colors,
            text=sata_counts.values,
            textposition="outside",
            hovertemplate="<b>SATA %{x}</b><br>股票數量: %{y} 隻<extra></extra>"
        )
    ])
    fig.update_layout(
        title=f"港股通 Core Total 市場寬度鐘形分佈 (SATA ≥ 6 佔比：{sata6_pct}% ｜ 高於 30W 均線：{above30_pct}%)",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        yaxis=dict(title="股票數量 (隻)"),
        xaxis=dict(title="SATA Score (紅=弱勢 0-3｜橙=中性 4-5｜綠=強勢 6-10)"),
        margin=dict(l=40, r=20, t=55, b=55),
        height=380
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    def df_to_html_table(df, cols):
        if df.empty:
            return "<p style='color:#94a3b8;'>本週暫無符合條件標的。</p>"
        return df[cols].to_html(index=False, classes="data-table", border=0)

    tv_app = to_tv_hkex(approaching_s2["Ticker"]) if not approaching_s2.empty else ""
    tv_s2a = to_tv_hkex(s2_transition["Ticker"]) if not s2_transition.empty else ""
    tv_top = to_tv_hkex(top_leaders["Ticker"].head(30)) if not top_leaders.empty else ""
    display_cols = ["Ticker", "Name", "Close", "Sub_Stage", "SATA", "Pct_Chg", "WCR", "MRS", "S2_Level", "Dist_S2_ATR", "AvgTurnover10_M"]

    html = f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>港股通 Stage Analysis 盤後儀表板</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 12px; margin-bottom: 20px; flex-wrap: wrap; gap: 10px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: #1e293b; padding: 16px; border-radius: 10px; border-left: 4px solid #38bdf8; }}
  .card h3 {{ margin: 0 0 8px 0; font-size: 13px; color: #94a3b8; }}
  .card .val {{ font-size: 24px; font-weight: bold; }}
  .section {{ background: #1e293b; padding: 20px; border-radius: 10px; margin-bottom: 24px; overflow-x: auto; }}
  .section-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 10px; }}
  button.copy-btn {{ background: #22c55e; color: #0f172a; border: none; padding: 6px 12px; border-radius: 6px; font-weight: bold; cursor: pointer; }}
  button.copy-btn:hover {{ background: #16a34a; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .data-table th, .data-table td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid #334155; white-space: nowrap; }}
  .data-table th:nth-child(-n+2), .data-table td:nth-child(-n+2) {{ text-align: left; }}
  .data-table th {{ color: #94a3b8; background: #0f172a; }}
  .data-table tr:hover {{ background: #334155; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1 style="margin:0; font-size:22px;">港股通 Stage Analysis 盤後復盤儀表板</h1>
      <span style="color:#94a3b8; font-size:13px;">基準：2800.HK ｜ Core Total 門檻：10週均成交額 ≥ 1.5億港元 ｜ 更新時間：{hkt_now}</span>
    </div>
    <div style="background:{env_color}; color:#0f172a; padding:6px 14px; border-radius:20px; font-weight:bold;">{env_label}</div>
  </div>

  <div class="cards">
    <div class="card" style="border-color:#22c55e;"><h3>Stage 2 (上升期)</h3><div class="val" style="color:#22c55e;">{s2_pct}%</div></div>
    <div class="card" style="border-color:#f59e0b;"><h3>Stage 1/3 (盤整期)</h3><div class="val" style="color:#f59e0b;">{s13_pct}%</div></div>
    <div class="card" style="border-color:#ef4444;"><h3>Stage 4 (下跌期)</h3><div class="val" style="color:#ef4444;">{s4_pct}%</div></div>
    <div class="card" style="border-color:#22c55e;"><h3>SATA ≥ 6 強勢佔比</h3><div class="val" style="color:#22c55e;">{sata6_pct}%</div></div>
    <div class="card" style="border-color:#38bdf8;"><h3>Core Total 樣本數</h3><div class="val">{len(core_df)} 隻</div></div>
  </div>

  <div class="section">{chart_html}</div>

  <div class="section">
    <div class="section-head">
      <h2 style="margin:0; font-size:18px;">突破前夕：Approaching Stage 2 (&lt; 0.5x ATR)（{len(approaching_s2)} 隻）</h2>
      <button class="copy-btn" onclick="navigator.clipboard.writeText('{tv_app}'); alert('已複製 TradingView 代碼！')">複製 TV 清單</button>
    </div>
    {df_to_html_table(approaching_s2, display_cols)}
  </div>

  <div class="section">
    <div class="section-head">
      <h2 style="margin:0; font-size:18px;">剛轉入上升期：Stage 2A Transition (WCR ≥ 75%)（{len(s2_transition)} 隻）</h2>
      <button class="copy-btn" onclick="navigator.clipboard.writeText('{tv_s2a}'); alert('已複製 TradingView 代碼！')">複製 TV 清單</button>
    </div>
    {df_to_html_table(s2_transition, display_cols)}
  </div>

  <div class="section">
    <div class="section-head">
      <h2 style="margin:0; font-size:18px;">強勢龍頭明細表：Top 80 (按 SATA 與 MRS 排序)</h2>
      <button class="copy-btn" onclick="navigator.clipboard.writeText('{tv_top}'); alert('已複製前 30 名 TradingView 代碼！')">複製前 30 名 TV 代碼</button>
    </div>
    {df_to_html_table(top_leaders, display_cols)}
  </div>
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"儀表板已生成：{output_path}")

generate_html_dashboard(core_df, approaching_s2, s2_transition, top_leaders)
