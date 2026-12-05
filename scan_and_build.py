import os
from datetime import datetime, timezone, timedelta
import plotly.graph_objects as go

def generate_html_dashboard(core_df, approaching_s2, s2_transition, bell_df, output_path="docs/index.html"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    
    # 1. Core Total 階段比例
    stage_pct = (core_df["Base_Stage"].value_counts(normalize=True) * 100).round(1)
    s2_pct = stage_pct.get("2", 0.0)
    s13_pct = stage_pct.get("1/3", 0.0)
    s4_pct = stage_pct.get("4", 0.0)
    
    # 大市燈號判定 (綠：S2 >= 50%、橙：30%-50%、紅：< 30%)
    if s2_pct >= 50:
        env_label, env_color = "正面 (Stage 2 主導)", "#22c55e"
    elif s2_pct >= 30:
        env_label, env_color = "中性 (板塊輪動)", "#f59e0b"
    else:
        env_label, env_color = "負面 (Stage 4 偏弱)", "#ef4444"

    # 2. Plotly 互動式次行業市場寬度圖 (綠升紅跌：本週淨轉強為綠色，轉弱為紅色，持平為灰色)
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

    # 3. 轉換表格與 TradingView 代碼字串
    def df_to_html_table(df, cols):
        if df.empty:
            return "<p style='color:#94a3b8;'>本週暫無符合條件標的。</p>"
        return df[cols].to_html(index=False, classes="data-table", border=0)

    tv_app = to_tv_hkex(approaching_s2["Ticker"])
    tv_s2a = to_tv_hkex(s2_transition["Ticker"])
    display_cols = ["Ticker", "Name", "Sub_Industry", "Close", "Sub_Stage", "SATA", "Pct_Chg", "WCR", "MRS", "S2_Level", "Dist_S2_ATR", "AvgTurnover10_M"]

    # 4. 組合完整 HTML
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

# 執行生成
generate_html_dashboard(core_df, approaching_s2, s2_transition, bell_df)
