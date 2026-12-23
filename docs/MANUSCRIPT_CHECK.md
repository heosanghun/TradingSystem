# 원고 검사기

`scripts/check_manuscript.py`는 논문 원고에 다음이 있는지 검사하고 위치를 출력한다. 원고, 원장, 설정은 읽기만 한다.

| 표시 | 뜻 |
|---|---|
| `금지수치` | 설정에 적은 금지 수치가 원고에 있음 |
| `구판용어` | 설정에 적은 구판 용어가 원고에 있음 |
| `원장에없는ID` | 원고에 적은 number_id가 원장에 없음 |
| `값불일치` | number_id 옆에 적은 값이 원장 값과 다름 |
| `값없는ID` | number_id 바로 앞이나 뒤에 대조할 값이 없음 |

## 실행

Python 3.10 이상이면 되고 txt와 md는 추가 패키지가 필요 없다. PDF에는 `pdftotext`(poppler) 또는 `pip install pypdf`가 필요하다. 둘 다 있으면 `pdftotext`를 쓴다.

~~~powershell
Copy-Item configs/manuscript_check.example.json configs/manuscript_check.local.json
# manuscript_check.local.json에 실제 금지 수치와 구판 용어를 적는다.
python scripts/check_manuscript.py 원고.pdf --ledger ledger/numbers_rev3.csv --config configs/manuscript_check.local.json
~~~

실제 금지 수치 목록과 원고는 공개 저장소에 올리지 않는다. `*.local.json`과 `*.pdf`는 `.gitignore`에 있지만 txt와 md 원고는 제외되지 않으므로 저장소 밖에 둔다. 검사 출력에도 원고 문장이 들어 있으므로 공개하지 않는다.

| 종료 코드 | 뜻 |
|---|---|
| 0 | 위반 없음 |
| 1 | 위반 있음 |
| 2 | 검사하지 못함 (파일 없음, 설정·원장 오류, 글자를 추출할 수 없는 PDF 등) |

위치는 txt와 md에서 `파일:줄:칸`, PDF에서 `파일:p쪽:줄:칸`이다. PDF의 줄은 추출한 글자 기준이고, 쪽은 인쇄된 쪽 번호가 아니라 파일에서의 순서다.

## 설정

[configs/manuscript_check.example.json](../configs/manuscript_check.example.json)의 값은 모두 가상이다.

- `forbidden_numbers`: `value`는 문자열로 적는다. 부호와 끝자리 0은 구분하지 않으므로 `123.45`는 `-123.45`와 `123.450`도 찾는다. 반올림한 `123.5`는 찾지 않으므로 필요하면 따로 적는다. `unit`을 `%`로 두면 백분율로 적힌 경우만 찾는다.
- `forbidden_terms`: `term`은 대소문자와 띄어쓰기 차이, `×`와 `x`의 차이, 줄바꿈으로 끊긴 한글을 무시한다. 띄어쓰기 차이까지 찾으려면 `term`에 공백을 넣는다. 더 세밀한 조건은 `term` 대신 `regex`를 쓴다.
- `allow`: 선행 연구 소개처럼 정당한 언급을 넘긴다. `rule`에는 해당 `value`, `term` 또는 `regex`를 그대로 적고, `line_contains`에는 그 줄에 있는 문구, `reason`에는 이유를 적는다. 넘어간 건수는 결과에 표시된다.
- `min_decimals` (선택, 기본 0): number_id 옆 값에 요구하는 최소 소수 자릿수. 원장 값과 정확히 같으면 자릿수가 모자라도 통과한다.
- `id_pattern` (선택): number_id의 형태를 나타내는 정규식. 기본값은 두 원장의 형태(`rev3/...`, `T6.8_...`, `CH6_...`)다.

앞의 두 목록은 반드시 있어야 하며, 빈 목록이면 해당 검사를 하지 않았다는 주의를 출력한다.

## 원고에 number_id 적기

값 바로 앞이나 뒤에 적는다. `[[...]]`로 감싸면 형태가 틀린 ID도 찾으므로 이 방식을 권한다.

~~~text
샤프 지수는 0.12 [[rev3/예시/mean/sharpe]]이다.
| rev3/예시/mean/sharpe | 0.12 |
~~~

한 줄에 여러 개를 적을 때는 순서를 통일한다. 첫 ID 앞에 값이 있으면 그 줄은 모두 `값 ID`로, 아니면 `ID 값`으로 읽는다. `평균 ± 편차 ID`는 평균을 대조한다.

값은 원고에 적은 자릿수로 반올림해 비교한다. 버림한 값이나 부호가 빠진 값은 불일치다. 원고에 `%`가 있고 원장 값이 비율이면 100을 곱해 비교한다. 원장의 `unit`이 `%`이거나 `metric_name`이 `_pct`로 끝나면 그대로 비교한다.

## 한계

- number_id 없이 적은 수치는 원장과 대조하지 않는다. number_id가 하나도 없으면 주의를 출력하고, `--require-ids`를 주면 위반으로 처리한다.
- 그림이나 스캔한 쪽의 글자는 검사하지 못한다. 글자가 없는 쪽은 번호를 출력한다.
- PDF에서 줄바꿈으로 끊긴 number_id는 `원장에없는ID`로 나올 수 있다. number_id 대조에는 txt나 md를 권한다.

## 시험

~~~powershell
python -m pytest tests/test_check_manuscript.py
~~~
