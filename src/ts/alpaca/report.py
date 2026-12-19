"""Generate an offline HTML report from local replay artifacts only."""
from __future__ import annotations

import json
import math

import pandas as pd


def chart(ai, hold, capital):
    paths = [d.equity - capital for d in (ai, hold)]
    lo = math.floor(min(0, *(p.min() for p in paths)) / 100) * 100
    hi = math.ceil(max(1, *(p.max() for p in paths)) / 100) * 100
    def y(v):
        return 20 + (hi - v) * 204 / (hi - lo)

    parts = ['<svg viewBox="0 0 920 270" role="img" aria-label="AI 및 단순 보유 누적 손익, 달러">']
    for value in range(lo, hi+1, 100):
        color = "#8696ab" if value == 0 else "#e4eaf1"
        parts.append(f'<path d="M65 {y(value)} H900" stroke="{color}"/>'
                     f'<text x="54" y="{y(value)+5}" text-anchor="end">{value:,}</text>')
    for i in range(5):
        date = ai.date.iloc[round((len(ai)-1)*i/4)]
        parts.append(f'<text x="{65+835*i/4}" y="255" text-anchor="middle">{date[2:7]}</text>')
    for p, color in zip(paths[::-1], ["#9a6630", "#047a74"]):
        points = " ".join(f"{65+835*i/(len(p)-1):.2f},{y(v):.2f}" for i, v in enumerate(p))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2"/>')
    return "".join(parts) + "</svg>"


def section(root, kind, title, source):
    folder = root / kind
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(folder / "ai_equity.csv")
    hold = pd.read_csv(folder / "hold_equity.csv")
    ai, base = summary["ai"], summary["hold"]
    rows = ""
    for name, data in [("AI 전략", ai), ("단순 보유", base)]:
        rows += f"""<tr><th>{name}</th><td>{data['pnl']:+,.2f}</td><td>{data['cum_return_pct']:+.4f}%</td>
        <td>{data['mdd_pct']:.3f}%</td><td>{data['mean_exposure_pct']:.2f}%</td>
        <td>{data['orders']}</td><td>{data['costs']:.2f}</td></tr>"""
    return f"""<section><small>{summary['start']} — {summary['end']} · {ai['total_bars']}거래일</small>
    <h2>{title}</h2><p>{' · '.join(summary['universe'])}</p>
    <div class="key"><b>━ AI 전략</b>　<strong>━ 단순 보유</strong>　 누적 손익 (USD)</div>
    {chart(daily, hold, summary['initial_cash'])}
    <div class="scroll"><table><thead><tr><th>전략</th><th>손익 ($)</th><th>수익률</th><th>최대낙폭</th>
    <th>평균 투자 비중</th><th>체결 수</th><th>비용 ($)</th></tr></thead><tbody>{rows}</tbody></table></div>
    <p>AI 전략의 편도 비용별 손익　 0% <b>{summary['ai_0bp']['pnl']:+.2f}달러</b>　·　
    0.05% <b>{ai['pnl']:+.2f}달러</b>　·　0.10% <b>{summary['ai_10bp']['pnl']:+.2f}달러</b></p>
    <p>{source}</p><a href="{kind}/ai_trades.csv">체결 기록</a>　<a href="{kind}/ai_equity.csv">일별 자산</a>　
    <a href="{kind}/signals.csv">국면별 확률</a>　<a href="{kind}/summary.json">전체 지표</a></section>"""


def render(root):
    stocks = section(root, "stocks", "미국 개별주 5종목",
                     "프로젝트에 보관된 HyperGraphTrading의 Yahoo Finance 일봉을 사용했습니다. 전일 종가까지 분석하고 다음 거래일 시가에 체결한 것으로 가정했습니다.")
    etfs = section(root, "etfs", "미국 상장 ETF 3종목",
                   "Alpaca SIP 수정 시간봉에서 뉴욕 시간 10시부터 13시 직전까지의 가격을 사용했습니다. 10시 시가에 체결하고 13시 직전 가격으로 평가했습니다.")
    text = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>TradingSystem | 미국 주식 모의매매 실험</title><style>
    body{{background:#f2f5f8;color:#162d47;font:16px/1.65 "Malgun Gothic",sans-serif;margin:0 auto;max-width:1000px;padding:18px}}
    header,section,footer{{border-radius:14px;padding:28px 34px;background:white;margin:18px 0;break-inside:avoid}}
    header{{background:#122c47;color:white}}h1,h2,p{{margin:8px 0}}h1{{font-size:28px}}p{{font-size:14px}}
    small{{letter-spacing:1px}}section small,b,a{{color:#047a74}}strong{{color:#9a6630}}
    .key{{text-align:right;font-size:14px;margin:18px 0 4px}}svg{{width:100%;fill:#526378;font-size:14px}}
    .scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;margin:8px 0 12px;font-variant-numeric:tabular-nums}}
    td,th{{padding:10px;text-align:right;border-bottom:1px solid #dde5ee}}th:first-child{{text-align:left}}
    thead{{background:#eef3f8;font-size:14px}}a{{font-size:14px}}@media print{{body{{padding:0;background:white}}header,section,footer{{padding:12px}}}}
    </style><header><small>TRADING SYSTEM　 /　 LOCAL REPLAY</small><h1>미국 주식 AI 모의매매 실험</h1>
    <p>두 실험은 각각 가상 현금 100,000달러로 시작했습니다. 표의 체결은 모두 과거 데이터로 계산했습니다. Alpaca 계좌의 체결 내역은 포함하지 않습니다.</p></header>
    {stocks}{etfs}<footer><h2>결과 해석</h2>
    <p>각 거래일 직전 250거래일의 가격으로 기존 XGBoost 국면 분류기를 다시 학습했습니다. 다음 시가부터 5거래일 동안의 수익률로 학습 라벨을 만들고, 결과가 확정되지 않은 최근 6개 표본은 학습에서 제외했습니다.</p>
    <p>종목별 0주 또는 1주를 보유합니다. 단순 보유는 첫 거래일에 종목당 1주를 매수합니다. 두 전략의 평균 투자 비중이 달라 손익과 최대낙폭을 함께 살펴봐야 합니다. 보유 중인 주식은 마지막 평가 가격으로 계산했습니다.</p>
    <p>현금 이자와 세금은 제외했습니다. 종목 선정 편향이 있고, 거래 당시의 호가와 미체결은 재현하지 않았습니다. 기간과 데이터가 달라 두 실험의 손익은 합산하지 않습니다.</p></footer></html>"""
    (root / "Alpaca_Replay.html").write_text(text, encoding="utf-8")
