# Public template. Long manuscript passages omitted. Use local source for typesetting.
from pathlib import Path
import publish,re

parts=Path('Defense.md').read_text(encoding='utf8').split('\n---\n')[:5]
pages=['10','10','13~20','21~22','23~26, 45~47','27~30','21, 29','13, 27','28','29, 50','30','30','34~38','34, 54','36~38, 53','39, 42, 50','43','10, 23~38','1~100','전체','본 자료 4~5']
updates={
1:'표 1.1을 두 열로 편집했다. 전이와 비용을 분리하고 식 번호와 참조를 대조했다.',
3:'[원고 본문 생략]',
5:'[원고 본문 생략]',
6:'두 회귀를 분리하고 검증으로 깊이를 선택했다. 추가 위치 예측은 MAE를 낮췄지만 RMSE는 커졌다.',
14:'[원고 본문 생략]',
15:'정시 입력의 직접 회귀와 분포 모사를 추가했다. 두 방식 모두 학습 중앙값을 이기지 못했다.',
19:'개정본은 표지부터 부록까지 100쪽이며 본문은 9~56쪽이다. 학교 원본 양식 대조가 남았다.',
20:'PDF 100쪽의 면수와 본문·쪽번호 영역을 점검했다. 제본 여백과 실제 인쇄 상태는 확인 전이다.',
21:'표 4.1의 교사·학생 추론과 원장 대조를 실행했다. 시연 순서와 예상 질문을 정리했다.'}
def row(m):
    i=int(m[1])
    return '|%02d|%s · %s|%s|'%(i,'부분' if i in [3,7,14,19,20,21] else '반영',pages[i-1],updates.get(i,m[2]))
for i in (1,2):
    parts[i]=re.sub(r'^\|(\d\d)\|[^|]*\|([^|]*)\|$',row,parts[i],flags=re.M)
parts[0]='[원고 본문 생략]'
parts[2]=parts[2].replace('표 4.2','표 4.1')
parts[3]=parts[3].replace('표 4.2','표 4.1').replace('원고 5쪽','원고 10쪽')
parts[4]=parts[4].replace('수익률 예측과 학생 모사의 우월성은 확인하지 못했다.','위치 예측 MAE는 개선되었지만 RMSE와 거래 성과의 우위는 확인하지 못했다.')
parts.append('[원고 본문 생략]')
parts.append('[원고 본문 생략]')
src=Path('Defense_Review.md').resolve()
src.write_text('\n---\n'.join(parts),encoding='utf8')
publish.STYLE+='.cover header{margin-bottom:12mm}.cover blockquote{margin-top:7mm}.cover p{font-size:11pt}.cover h1{font-size:20pt}td:first-child{min-width:13mm}#p2 td:nth-child(2),#p3 td:nth-child(2){width:36mm}'
publish.build(src,'재심 대응 및 재현 지침　·　2026.12.15')
