import os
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

# 範例港股通名單與行業對應 (之後可改用 CSV 或 akshare 匯入完整名單)
HK_GGT_SAMPLE = [
    {"Ticker": "0700.HK", "Name": "騰訊控股", "Sub_Industry": "資訊科技-軟件服務"},
    {"Ticker": "9988.HK", "Name": "阿里巴巴", "Sub_Industry": "資訊科技-軟件服務"},
    {"Ticker": "3690.HK", "Name": "美團",     "Sub_Industry": "資訊科技-軟件服務"},
    {"Ticker": "0981.HK", "Name": "中芯國際", "Sub_Industry": "資訊科技-半導體"},
    {"Ticker": "1347.HK", "Name": "華虹半導體", "Sub_Industry": "資訊科技-半導體"},
    {"Ticker": "2899.HK", "Name": "紫金礦業", "Sub_Industry": "原材料-黃金及貴金屬"},
    {"Ticker": "1818.HK", "Name": "招金礦業", "Sub_Industry": "原材料-黃金及貴金屬"},
    {"Ticker": "0883.HK", "Name": "中國海洋石油", "Sub_Industry": "能源-石油及天然氣"},
    {"Ticker": "0857.HK", "Name": "中國石油", "Sub_Industry": "能源-石油及天然氣"},
    {"Ticker": "9880.HK", "Name": "優必選",   "Sub_Industry": "工業-機器人及自動化"},
]
meta_df = pd.DataFrame(HK_GGT_SAMPLE)

# ==========================================
# 2. 核心指標、階段分類與 SATA Score 引擎
# ==========================================
def calc_hk_weekly_indicators(df: pd.DataFrame, bench_close: pd.Series) -> pd.DataFrame:
    df = df.copy()
    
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
    
    # 未平滑 Mansfield RS (對比 2800.HK，52 週基準)
    aligned_bench = bench_close.reindex(df.index).ffill()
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
    df["SATA"] = sum(c.astype(int) for c in sata_conditions)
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

def build_hk_bell_curve(df: pd.DataFrame, min_stocks: int = 2):
    if df.empty:
        return pd.DataFrame(columns=["Sub_Industry", "Count", "SATA6_Pct", "Above_SMA30_Pct", "Weekly_Net_Chg", "Avg_MRS", "Zone"])
    d = df.copy()
    d["Is_Strong"] = d["SATA"] >= 6
    d["Was_Strong"] = d["SATA_Prev"] >= 6
    d["Cross_Net"] = d["Is_Strong"].astype(int) - d["Was_Strong"].astype(int)
    
    grouped = d.groupby("Sub_Industry").agg(
        Count=("Ticker", "count"),
        SATA6_Pct=("Is_Strong", lambda s: round(s.mean() * 100, 1)),
        Above_SMA30_Pct=("Above_SMA30", lambda s: round(s.mean() * 100, 1)),
        Weekly_Net_Chg=("Cross_Net", "sum"),
        Avg_MRS=("MRS", lambda s: round(s.mean(), 2))
    ).reset_index()
    
    grouped = grouped[grouped["Count"] >= min_stocks].copy()
    grouped["Zone"] = np.select(
        [grouped["SATA6_Pct"] < 40, grouped["SATA6_Pct"] < 60, grouped["SATA6_Pct"] >= 60],
        ["Weak (0-40%)", "Neutral (40-60%)", "Strong (60-100%)"],
        default="Unknown"
    )
    return grouped.sort_values(["SATA6_Pct", "Avg_MRS"], ascending=False)

# ==========================================
# 3. 批量下載與執行掃描
# ==========================================
bench_df = yf.download(BENCHMARK, period="2y", interval="1wk", progress=False)
bench_close = bench_df["Close"].squeeze()

tickers_list = meta_df["Ticker"].tolist()
all_data = yf.download(tickers_list, period="2y", interval="1wk", group_by="ticker", progress=False)

results = []
for _, row in meta_df.iterrows():
    ticker = row["Ticker"]
    try:
        raw = all_data[ticker].dropna(subset=["Close"]) if len(tickers_list) > 1 else all_data.dropna(subset=["Close"])
    except KeyError:
        continue
    if len(raw) < 55:
        continue
        
    df = calc_hk_weekly_indicators(raw, bench_close)
    df = classify_stage(df)
    latest = df.iloc[-1]
    
    results.append({
        "Ticker": ticker,
        "Name": row["Name"],
        "Sub_Industry": row["Sub_Industry"],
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

res_df = pd.DataFrame(results)
core_df = res_df[res_df["AvgTurnover10_M"] >= (MIN_AVG_WEEKLY_TURNOVER_HKD / 1_000_000)].copy()

approaching_s2 = core_df[
    (core_df["Base_Stage"] == "1/3") &
    (core_df["Dist_S2_ATR"] > 0) &
    (core_df["Dist_S2_ATR"] <= 0.5) &
    (core_df["MRS"] > 0)
].sort_values("Dist_S2_ATR")

s2_transition = core_df[
    (core_df["Sub_Stage"] == "2A") &
    (core_df["Stage_Changed"] == True) &
    (core_df["WCR"] >= 75.0) &
    (core_df["Pct_Chg"] > 0)
].sort_values("MRS", ascending=False)

bell_df = build_hk_bell_curve(core_df, min_stocks=2)

# ==========================================
# 4. 生成 HTML 互動儀表板
# ==========================================
def generate_html_dashboard(core_df, approaching_s2, s2_transition, bell_df, output_path="docs/index.html"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    
    stage_pct = (core_df["Base_Stage"].value_counts(normalize=True) * 100).round(1) if not core_df.empty else pd.Series(dtype=float)
    s2_pct = stage_pct.get("2", 0.0)
    s13_pct = stage_pct.get("1/3", 0.0)
    s4_pct = stage_pct.get("4", 0.0)
    
    if s2_pct >= 50:
        env_label, env_color = "正面 (Stage 2 主導)", "#22c55e"
    elif s2_pct >= 30:
        env_label, env_color = "中性 (板塊輪動)", "#f59e0b"
    else:
        env_label, env_color = "負面 (Stage 4 偏弱)", "#ef4444"

    bar_colors = [
        "#22c55e" if x > 0 else ("#ef4444" if x < 0 else "#64748b")
        for x in bell_df["Weekly_Net_Chg"]
    ]
    fig = go.Figure(data=[
        go.Bar(
            x=bell_df["Sub_Industry"],
            y=bell_df["SATA6_Pct"],
            marker_color=bar_colors,
            text=bell_df["SATA6_Pct"].astype(str) + "%",
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "SATA ≥ 6 佔比: %{y}%<br>"
                "高於 30W 均線: %{customdata[0]}%<br>"
                "本週淨變化: %{customdata[1]:+d} 隻<br>"
                "平均 MRS: %{customdata[2]}<extra></extra>"
            ),
            customdata=bell_df[["Above_SMA30_Pct", "Weekly_Net_Chg", "Avg_MRS"]].values
        )
    ])
    fig.add_hline(y=60, line_dash="dash", line_color="#22c55e", annotation_text="強勢區 (60%)")
    fig.add_hline(y=40, line_dash="dash", line_color="#ef4444", annotation_text="弱勢區 (40%)")
    fig.update_layout(
        title="港股通次行業市場寬度 (SATA ≥ 6 佔比｜綠=本週淨轉強，紅=淨轉弱)",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        yaxis=dict(range=[0, 110], title="SATA ≥ 6 佔比 (%)"),
        margin=dict(l=40, r=20, t=50, b=80),
        height=420
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    def df_to_html_table(df, cols):
        if df.empty:
            return "<p style='color:#94a3b8;'>本週暫無符合條件標的。</p>"
        return df[cols].to_html(index=False, classes="data-table", border=0)

    tv_app = to_tv_hkex(approaching_s2["Ticker"]) if not approaching_s2.empty else ""
    tv_s2a = to_tv_hkex(s2_transition["Ticker"]) if not s2_transition.empty else ""
    display_cols = ["Ticker", "Name", "Sub_Industry", "Close", "Sub_Stage", "SATA", "Pct_Chg", "WCR", "MRS", "S2_Level", "Dist_S2_ATR", "AvgTurnover10_M"]

    html = f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>港股通 Stage Analysis 盤後儀表板</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 12px; margin-bottom: 20px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #1e293b; padding: 16px; border-radius: 10px; border-left: 4px solid #38bdf8; }}
  .card h3 {{ margin: 0 0 8px 0; font-size: 14px; color: #94a3b8; }}
  .card .val {{ font-size: 26px; font-weight: bold; }}
  .section {{ background: #1e293b; padding: 20px; border-radius: 10px; margin-bottom: 24px; overflow-x: auto; }}
  .section-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }}
  button.copy-btn {{ background: #22c55e; color: #0f172a; border: none; padding: 6px 12px; border-radius: 6px; font-weight: bold; cursor: pointer; }}
  button.copy-btn:hover {{ background: #16a34a; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .data-table th, .data-table td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid #334155; }}
  .data-table th:nth-child(-n+3), .data-table td:nth-child(-n+3) {{ text-align: left; }}
  .data-table th {{ color: #94a3b8; background: #0f172a; }}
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
    <div class="card" style="border-color:#38bdf8;"><h3>Core Total 樣本數</h3><div class="val">{len(core_df)} 隻</div></div>
  </div>

  <div class="section">{chart_html}</div>

  <div class="section">
    <div class="section-head">
      <h2 style="margin:0; font-size:18px;">突破前夕：Approaching Stage 2 (&lt; 0.5x ATR)</h2>
      <button class="copy-btn" onclick="navigator.clipboard.writeText('{tv_app}'); alert('已複製 TradingView 代碼！')">複製 TV 清單</button>
    </div>
    {df_to_html_table(approaching_s2, display_cols)}
  </div>

  <div class="section">
    <div class="section-head">
      <h2 style="margin:0; font-size:18px;">剛轉入上升期：Stage 2A Transition (WCR ≥ 75%)</h2>
      <button class="copy-btn" onclick="navigator.clipboard.writeText('{tv_s2a}'); alert('已複製 TradingView 代碼！')">複製 TV 清單</button>
    </div>
    {df_to_html_table(s2_transition, display_cols)}
  </div>
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"儀表板已生成：{output_path}")

generate_html_dashboard(core_df, approaching_s2, s2_transition, bell_df)
