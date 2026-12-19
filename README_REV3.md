# TradingSystem · 박사학위논문 개정 구현 rev3

2026-12-18 명세서 2.0판 기준이다. 실거래 주문 기능이 없으며 원고를 수정하지 않는다.

## 실행 위치

저장소 루트에서 다음 명령을 실행한다. 자료와 모델 캐시 위치는 로컬 환경에 맞게 설정한다.

~~~powershell
$python = Join-Path $PWD '.venv\Scripts\python.exe'
$inputs = Join-Path $PWD 'data'
$weights = Join-Path $HOME '.cache'
& $python -B scripts/run_rev3.py --inventory --data $inputs --weights $weights
~~~

위 명령은 자료의 메타데이터만 진단한다. 단계 완료를 선언하거나 매매 지표를 계산하지 않는다. 원본 tests 전체 실행은 외부 진단 통신으로 중단된 기록이 있다. 해당 동작 검토 전에는 정식 기준 검증이 완료된 것으로 보지 않는다.

## 정식 실행 절차

아래 각 단계는 직전 통과 기록과 실행 커밋, 설정 SHA-256, 자료 경로가 일치할 때 실행된다. 단계 0에서 기존 전체 검사를 수행한다. 1에서 공개 현물 1초 봉을 내려받아 ZIP 체크섬과 열 구조를 검증한다. 2에서 비용 후 매수 후 보유 샤프가 소수 둘째 자리에서 0.25와 일치해야 한다. 이 수치는 과거 기준값이다.

~~~powershell
& $python -B scripts/run_rev3.py --stage 0 --data $inputs --weights $weights
if ($LASTEXITCODE -eq 0) { & $python -B scripts/run_rev3.py --stage 1 --download --data $inputs --weights $weights }
if ($LASTEXITCODE -eq 0) { & $python -B scripts/run_rev3.py --data $inputs --weights $weights }
~~~

단계 번호 없이 실행하면 통과한 단계는 건너뛴다. 시험이 끝난 단계는 재실행을 막는다. 재개할 때 기존 산출물이나 입력을 임의로 교체하지 않는다. 새 설정·데이터로 연구를 재현할 때는 별도 실행 작업 폴더를 사용한다. Git 이력이 없는 경로나 수정된 원본 작업 폴더에서는 정식 수치를 확정하지 않는다.

| 단계 | 구현과 산출물 |
|---|---|
| 0 | 기준 비교, 환경 고정, 동결 가중치·날짜·기존 테스트 |
| 1 | 자산과 뉴스 진단, 월별 검증, 초봉 창 저장 |
| 2 | UTC 9개 창, 경계 제거, 학습 통계, 거래 비용과 무거래 구간 |
| 3 | 발행 시각 검증, 동결 FinBERT, 뉴스별 벡터와 시간별 집계 |
| 4 | 연구 1의 1A·1B·1C, 15개 PPO, 창별 국면과 정책 |
| 5 | 공통 거래 봉에서 방향별 검정, 일별 H·W·P 저장 |
| 6 | HGNN과 대조 5종, 3개 시드, 리스크 및 거래 폭 검증 |
| 7 | 창·구간·시드별 교사 행동 확률, HGNN 은닉 표현 |
| 8 | 학생 S0~S4, XGBoost 정책 증류, 표현 가중치 민감도 |
| 9 | 단일 PPO·정적 앙상블·Reptile, 참고 규칙, 유의성 검정과 지연 |
| 10 | 최종 원장만 읽어 CSV 표와 SVG 그림 생성, 논문 반영 목록 복사 |

## 입력과 실험 구분

- configs/rev3.json이 실험 설정이다. 선택 후보는 docs/DECISIONS.md 끝에 사전등록했다. 공매도 허용 여부, 뉴스 방식, 엣지 기준, 결합 방식, 학생 입력, 과거 LLM 참고 정보는 설정에서 구분한다. learned는 학습 방향 라벨에 대한 최소제곱 위험 계수를 쓴다.
- 기본 초봉은 data/raw/seconds/BTCUSDT-1s-YYYY-MM.zip 및 .CHECKSUM이다. 현물 체결 ZIP은 seconds.source가 spot_trades일 때만 별도로 집계한다. 체결이 없던 초를 거래소의 자료 결손으로 단정하지 않는다.
- 선택 실험 seconds+lob는 data/measured_lob/YYYY-MM.npz의 실측 상위 10호가만 쓴다. source는 measured_spot_l2, time_ns는 UTC 나노초, bid_prices·bid_vols·ask_prices·ask_vols는 N×10, trade_vols·trade_signs는 N개다. 전체 학습·검증·시험 자료가 존재하는 연속 창 중 가장 긴 구간을 쓰고 동률이면 앞 구간을 쓴다. 100초 창에서 필요한 관측이 한 개라도 빠지면 중단한다. 결과는 별도 원장에 두며 8단계에서 끝난다.
- 연구 1의 학습 구간 출력은 표본 내 신호다. 검증과 시험을 별도로 저장한다. 학생 학습 시 시간당 열 개의 창을 열 개의 독립적인 시간 순서로 묶고, 평가에는 결정 직전 창 하나만 쓴다.
- 기존 스크립트는 보존했다. 새 집계기는 src/ts/rev3/reporting.py이며 출력은 reports/tables 및 reports/figures이다. 정식 원장은 ledger/numbers_rev3.csv, 예비 결과는 ledger/provisional_rev3.csv에 둔다. 기존 원장과 runs의 과거 결과는 읽어 옮기지 않는다.
- 증거는 reports/00_baseline_diff.md, 00_weights_sha256.txt, 00_weight_sources.json, 01_inventory.json, 01_data_quality.md, 01_trade_probe.json, rev3_tests.json에서 확인한다. reports/10_thesis_changes.md는 원고 변경 안내 초안이다.
