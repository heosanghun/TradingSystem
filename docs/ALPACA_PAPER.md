# TradingSystem 미국 주식 모의투자

프로젝트 루트는 `C:\Project\TradingSystem`입니다. 모든 명령은 해당 폴더의 PowerShell에서 실행합니다.

## 노트북에서 한 번 실행하기

1. [Alpaca 대시보드](https://app.alpaca.markets/)에서 전용 Paper Trading 계정을 선택합니다. 키가 외부에 노출된 경우 API Keys → Regenerate → Generate New Keys로 교체합니다. 기존 키를 쓰던 작업은 새 키가 필요합니다. 계좌번호는 왼쪽 상단에서 확인합니다.
2. 루트의 **AlpacaPaper.cmd**를 더블클릭합니다. 새 모의투자 키, 비밀키, 모의투자 계좌번호를 순서대로 입력합니다. 입력 내용은 화면에 표시되지 않고 파일에도 저장되지 않습니다. 기존 `.env`는 변경하지 않습니다.
3. 계좌를 조회한 뒤 미국 동부 시간 09시 30분부터 10시 사이에 한 번 판단합니다. 그 외에는 다음 개장까지 최대 5일간 대기합니다. 노트북이 절전 상태이면 실행 시각을 놓칠 수 있습니다. 신호가 없으면 주문하지 않습니다. 한 차례 판단 후 프로그램이 종료되며 보유분은 다음 실행까지 유지됩니다.
4. 결과는 `runs/alpaca/events.jsonl`과 `runs/alpaca/orders`에 남습니다. 계좌의 체결 상태가 기준입니다. 창을 닫거나 Ctrl+C로 중지해도 기존 주문은 취소되지 않습니다. DAY 지정가는 정규장 중 미체결로 남을 수 있습니다. 대시보드의 Orders와 Positions에서 확인합니다.

계좌 잔고와 보유 종목이 기록되므로 실행 폴더를 공개하지 마세요. 주문 중복 확인을 위해 주문 원장을 유지하세요. 이 프로그램은 윈도우 자동 시작 및 예약 작업을 등록하지 않습니다.

## 필요한 실행 방식 선택

아래 명령 중 필요한 한 가지를 선택합니다. `--prompt`를 생략하면 기존 수집기와 동일한 환경변수 또는 프로젝트의 Git 제외 파일 `.env`를 읽습니다. 표준 변수는 `APCA_API_KEY_ID`와 `APCA_API_SECRET_KEY`입니다. 새 키를 채팅이나 명령행 인자로 전달하지 마세요.

```powershell
# 계좌와 최신 시세 접근을 각각 검사합니다. 주문은 보내지 않습니다.
.\.venv\Scripts\python.exe -m scripts.run_alpaca_paper check --prompt

# 주문 예정 내역만 확인합니다. 시간대 밖이면 즉시 종료됩니다.
.\.venv\Scripts\python.exe -m scripts.run_alpaca_paper preview --prompt

# 다음 개장부터 최대 5거래일 동안 하루 한 번 자동 판단합니다. 이 명령은 모의 주문을 전송합니다.
.\.venv\Scripts\python.exe -m scripts.run_alpaca_paper paper --prompt --wait --sessions 5

# 오프라인 실험과 보고서를 다시 생성한 뒤 로컬 모의 REST 응답으로 주문을 대조합니다.
.\.venv\Scripts\python.exe -m scripts.run_alpaca_paper replay
.\.venv\Scripts\python.exe -m tools.verify_alpaca_replay
.\.venv\Scripts\python.exe -m pytest tests/test_alpaca_paper.py
```

## 전략과 위험 제한

- 온라인 종목은 AAPL, GOOGL, MSFT, NVDA, TSLA입니다. ETF는 별도 과거 검증에만 사용합니다. 기존 Study 1 XGBoost 분류기를 미국 주식용으로 다시 학습합니다. 기존 암호화폐 PPO 또는 증류 가중치는 사용하지 않습니다.
- 직전 250개 거래일의 수정 일봉에서 1·3·5·10·20·50일 수익률, 시가 대비 종가, 변동성, 고점 및 이동평균 대비 가격을 계산합니다. 다음 거래일 시가에서 5거래일 뒤 시가까지의 수익률이 20일 일간 변동성 × √5 × 0.5 범위를 넘는 방향으로 상승·하락을 분류하고 범위 안은 횡보로 분류합니다. 최근 6일은 라벨 미확정으로 학습에서 제외합니다.
- 상승 확률 45% 이상이고 상승과 하락의 확률 차이가 10%p 이상이면 목표 1주입니다. 하락 또는 횡보 확률 45% 이상이거나 하락 확률이 상승보다 10%p 이상 크면 목표 0주입니다. 매수 조건을 우선하고 나머지는 유지합니다. 실험용 임계값이며 수익성을 보장하지 않습니다.
- 종목당 하루 최대 한 번, 1주씩 거래합니다. 신규 매수는 주당 1,000달러 이하, 현금 범위로 제한합니다. 전일 평가액 대비 계좌 손실이 1% 이상이면 신규 진입을 막습니다. 매도 신호는 유지하며 장중 강제 손절은 없습니다.
- 주문은 모의투자 전용 서버로 보냅니다. 과거 일봉은 SIP, 현재 호가는 IEX입니다. 매수는 매도호가, 매도는 매수호가의 당일 지정가를 씁니다. 호가가 30초보다 오래되거나 스프레드가 0.3%를 넘으면 해당 주문을 건너뜁니다. 1회 조회 방식이며 장중 연속 스트리밍은 사용하지 않습니다.
- 기존 보유분이 로컬 원장과 다르거나 미결 주문이 있으면 중지합니다. 첫 실행은 빈 전용 계좌를 사용하세요. 주문 전 의도를 기록하고 중복 ID를 확인합니다. 제출 후 상태를 최대 6회 조회합니다. 응답 유실 시 같은 주문을 자동 재전송하지 않습니다. 미확정 주문이 있으면 해당 계좌의 주문 ID를 먼저 대조하세요.

## 문제를 구분하는 방법

| 상태 | 의미와 조치 |
|---|---|
| DNS resolution failed | 서버 이름 조회가 실패했습니다. 비밀키 검증 전 단계입니다. 아래 두 명령으로 노트북 환경에서 각각 확인합니다. |
| HTTP 401 | 모의 계좌 선택과 키·비밀키 조합을 확인합니다. |
| HTTP 403 | 계좌 상태와 시세 이용 권한을 확인합니다. |
| outside_window | 다음 거래일 개장을 기다리려면 `--wait`를 사용합니다. |
| Unresolved intent | 주문 접수 여부가 미확정입니다. 원장을 삭제하거나 주문을 반복하지 말고 대시보드와 대조합니다. |

```powershell
Resolve-DnsName paper-api.alpaca.markets
Resolve-DnsName data.alpaca.markets
```

## 실험 기록

`runs/alpaca/replay/Alpaca_Replay.html`에서 결과를 봅니다. 개별주는 `_gh_refs/HyperGraphTrading/data/raw/prices`, ETF는 `data/cache`에 보관된 자료를 사용합니다. 두 폴더는 Git 제외 대상이므로 새로 복제한 환경에는 별도로 준비해야 합니다. 모의 API 검증은 네트워크를 사용하지 않으며 실제 주문 응답을 증명하지 않습니다.

[모의투자 사양](https://docs.alpaca.markets/us/docs/paper-trading) · [계좌 키 보호](https://alpaca.markets/learn/api-key-security-best-practices-for-alpaca-builders) · [거래소 시각](https://docs.alpaca.markets/us/reference/legacyclock) · [주문 조회](https://docs.alpaca.markets/us/reference/getorderbyclientorderid)
