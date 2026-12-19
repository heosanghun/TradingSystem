# Public template. Long manuscript passages omitted. Use local source for typesetting.
"""Build the review manuscript from frozen base text, function identifiers and calculation ledgers."""
from pathlib import Path
import pandas as pd
import numpy as np
import re
import publish

M=Path('manuscript')
R=Path('results/revision')
read=lambda f: pd.read_csv(R/(f+'.csv'),dtype={'arm':str,'fold':str})
g=read('gates')
pol=read('policies')
tr=read('training')
alpha=read('alpha')
asc=read('alpha_scores')
stu=read('hourly_students')
sc=read('students')
base=pd.read_csv('results/student_predictions.csv',dtype={'fold':str})
const=pd.read_csv('results/student_constant.csv').set_index('utc')
risk=pd.read_csv('results/mae.csv',dtype={'fold':str})
cost=read('costs')
integr=read('integrated')
blocks=read('blocks')
contrast=read('contrasts')
lob=pd.read_csv('results/lob_days.csv')
folds=pd.read_csv('results/folds.csv').iloc[2:]
ref=read('reference_functions')
old=['']+[x.strip().replace('학습 전력','학습 비용').replace('제곱오차 적합과 절대오차 선택의 차이는 후속 실험에서 구분할 필요가 있다.','학습 손실의 변경 효과는 표 6.9에서 별도로 검토한다.') for x in (M/'TradingSystem_v2.md').read_text(encoding='utf8').split('\n---\n')]
arms=['00','10','01','11']
gate={'hard':'0.60 유지','argmax':'최대 확률','adjusted':'빈도 보정','soft':'확률 혼합'}
names={'task':'분류 전용','full':'공유 1D','2d':'공유 2D','split':'분리형','dist':'정시 분포','scalar':'정시 직접','higher':'표현 강화','policy':'정책 추가'}
an={'mean':'훈련 평균','median':'훈련 중앙값','zero':'영 예측','graph':'기존 관계 트리','raw':'기존 원시 트리','ridge':'리지','selected':'검증 선택','absoluteerror2':'절대오차 깊이 2','absoluteerror4':'절대오차 깊이 4','squarederror2':'제곱오차 깊이 2','squarederror4':'제곱오차 깊이 4'}
def f(x,n=2):
    return ('—' if pd.isna(x) else f'{x:.{n}f}').replace('-','−')
def pct(x):return f(x*100)+'%'
def tab(h,rows):
    return '\n'.join(['|'+h+'|','|'+('---|'*(h.count('|')+1))]+['|'+'|'.join(map(str,r))+'|' for r in rows])
def head(t,*p):return '## '+t+'\n\n'+'\n\n'.join(p)
P=[]
def add(t,*p):P.append(head(t,*p))
def note(s):return '> '+s
def section(n):P.extend(old[i] for i in n)
def agg(d,k):return d.groupby(k).mean(numeric_only=True)
def summary(d):return d[d.fold=='all']
def qtr(k):return k[:4]+'년 '+str((int(k[4:])-1)//3+1)+'분기'
def mark(s):return '**'+s+'**'
def fmt(a,n=2):return [f(v,n) for v in a]

ko=old[1].split('\n')[0][2:]
en=old[1].split('\n')[4]
P.append(f'### 공학박사학위논문　·　재심 검토본\n\n# {ko}\n\n{en}\n\n충북대학교 대학원\n\n산업인공지능학과 산업인공지능학전공\n\n**허 상 훈**\n\n2026년 12월　·　개정 연구원고')
add('공학박사학위논문',mark(ko),en,'### 지도교수　황 영 배','위 논문을 공학박사학위 청구논문으로 제출하고자 함.','제출 연월일　____________________','충북대학교 대학원　산업인공지능학과','산업인공지능학전공　허 상 훈',note('재심 검토용 초안이다. 제출일은 학과에서 확정한 날짜를 기입한다.'))
add('인준지　·　미서명 서식',mark(ko),'학위청구자　허 상 훈','학위논문 심사 결과　________________________',tab('구분|성명|서명 또는 날인',[[role,'　　　　　　　　','　　　　　　　'] for role in ['심사위원장','심사부위원장','심사위원','심사위원','심사위원']]),'인준일　________년　____월　____일','충북대학교 대학원',note('재심 결과와 위원 구성은 확정 후 기재한다. 이 서식에는 인준 효력이 없다.'))
add('Doctoral dissertation',mark(en),'### Sang-Hun Heo','Department of Industrial Artificial Intelligence','Graduate School, Chungbuk National University','Cheongju, Republic of Korea','### Advisor','Professor Young-Bae Hwang','December 2026 · Manuscript for review','The empirical results in this revision describe historical development data. The separate prospective evaluation has not yet taken place.')
add('Thesis committee',en,'### Candidate　Sang-Hun Heo','Graduate School, Chungbuk National University',tab('Role|Name|Signature',[[k,'　　　　　　　　','　　　　　　　　'] for k in ['Chair','Vice chair','Member','Member','Member']]),'Date of examination　________________________','Decision　___________________________________',note('Unsigned review copy. Committee names, dates and the decision remain open until officially confirmed.'))
P.extend(['TOC','LIST'])
P.append(old[2].replace('수익률 오차는 학습 평균을 개선하지 못했다.','기존 수익률 모형은 학습 평균보다 오차가 컸다.').replace('실제 호가창 시험 시점은','[원고 본문 생략]'))
section([4,5])
add('I. 평가 단위와 반증 기준','[원고 본문 생략]',
tab('대상|비교 기준|개선을 인정하기 어려운 경우',[
['국면','고정 선택과 최대 확률','분류 손실만 낮아지고 소수 범주 재현율은 그대로인 경우'],
['수익률','학습 평균과 0','차이가 일부 분기나 손실 정의에만 존재하는 경우'],
['하방 손실','원시 다자산 회귀','평균 대비 개선이 관계 요약을 제거해도 유지되는 경우'],
['비중 조정','고정된 현물 비중','거래 횟수를 줄여도 비용 후 성과가 기준에 미달하는 경우'],
['모사','훈련 교사 비중의 중앙값','복잡한 학생의 시점별 오차가 상수 예측보다 큰 경우']]),
'[원고 본문 생략]',
note('분기 수는 9개다. 시험 시장은 한 자산의 한 역사 경로이므로 시장·자산 간 일반화까지 입증하지 않는다.'))
add('I. 연구 설계의 변경 이력','[원고 본문 생략]',
tab('분석|기준판|추가 검증',[
['융합','기본 시드 42','7·42·97을 같은 조건에서 반복'],
['정책','결합 조건 2회','네 조건 각각 8롤아웃'],
['전환','0.60 유지','최대 확률·빈도 보정·확률 혼합'],
['예측','제곱오차 적합','절대오차 후보와 상수 예측 추가'],
['비용','매시 목표 비중','비중 차이로 재조정 제한'],
['학생','6분 학습·정시 평가','훈련과 평가 모두 정시로 정렬']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
section([6])
P[-1]=P[-1].replace('원저자의 동일 버전 소스와 함수별 변경 이력을 확보하지 못했으므로 코드 차용률은 정량화하지 않는다.','후속 논문의 공개 함수와 대조했다. 학위논문 당시 소스와의 동일성 및 코드 차용률은 확정하지 않는다.')
pairs=[
('시간 분할과 입력','libs/data',[
('CoinDataset.__getitem__','encode.image','이미지 파일을 읽는 방식과 달리 시각별 60봉을 렌더링하여 특징 지도를 저장한다.'),
('get_folder_dataset','timeline.folds','날짜 단위 부분집합을 분기별 학습·검증·시험 인덱스로 교체한다.'),
('get_folder_dataframe','timeline.targets','시가 두 개로 정답을 만들고, 공백을 넘는 표본은 제거한다.'),
('get_test_dataset','study1.train_arm','미리 정한 시험 인덱스로 네 조건을 평가한다.')],
'[원고 본문 생략]'),
('시각 표현과 정책망','libs/models',[
('ChannelAttention.forward','CBAMBlock.forward','특징 채널을 재가중한다. 이전 프로젝트에서 사용한 구성이다.'),
('SpatialAttention.forward','CBAMBlock.forward','채널과 공간의 순차적 가중은 양쪽에 공통된다.'),
('AddCBAM.forward','Fusion.forward','동결한 합성곱 출력에 CBAM을 적용하고 기술 및 뉴스 토큰과 결합한다.'),
('ActorPPO.forward','_MLPHead.forward','계좌 특징과 행동 마스크 대신 128차원 상태를 다섯 점수로 사상한다.'),
('CriticPPO.forward','_MLPHead.forward','별도 가치 함수를 사용하며 행동 선택과 상태 평가를 분리한다.')],
'[원고 본문 생략]'),
('전문가 학습','libs/agents',[
('PPO.choose_action','train_on_fold','행동 확률에서 표본을 추출한다. 전문가별로 사용할 국면 표본을 먼저 제한한다.'),
('PPO.get_advantages','train_on_fold','시간을 거꾸로 순회한다. 끊긴 구간 간에는 누적 이점을 전달하지 않는다.'),
('PPO.learn','train_on_fold','클리핑한 확률비와 별도 가치 함수를 사용하며 우선순위 재표집을 적용한다.'),
('PPO.save_models','revision_ppo.run','융합부와 행동망을 저장한다. 최적화기까지 재개하는 파일은 아니다.')],
'[원고 본문 생략]'),
('환경과 포지션','libs/environ',[
('get_legal_actions','ACTION_WEIGHTS','보유 상태별 진입·청산 선택지 대신 부호를 가진 점수 다섯 개를 사용한다.'),
('BitcoinEnv.reset','timeline.groups','관측 공백 이후의 이전 비중은 0이다.'),
('BitcoinEnv.step','timeline.net','현물 목표 비중에 수익률을 곱한 뒤 비중 변화량에 따라 비용을 낸다.'),
('BitcoinEnv.set_ensemble','causal_pool','국면별 다섯 전문가의 확률을 과거 성과에 따라 가중한다.')],
'[원고 본문 생략]'),
('앙상블 의사결정','libs/ensemble',[
('Ensemble._cal_sharpes','causal_pool','전문가별 실현 결과를 두 행 지연해 최대 720개로 집계한다.'),
('Ensemble._cal_weights','compute_boltzmann_weights','점수를 제한한 후 온도 10으로 지수 정규화한다.'),
('Ensemble._get_maximum','train_all_pools','상위 일부를 고르는 대신 각 국면에 전문가 5개를 유지한다.'),
('Ensemble.make_decision','revision_ppo.gates','행동 투표 결과 대신 확률의 기대 점수와 국면별 혼합을 비교한다.')],
'[원고 본문 생략]'),
('성과 측정과 재표집','libs/utilities',[
('ExperienceBuffer.get_batch_indices','SegmentTreePERBuffer.sample','표본 우선순위와 중요도 가중치를 이용한다.'),
('Metrics.sharpe_ratio','timeline.metrics','유효 시간당 수익률의 표준편차와 연간 8,760시간 환산을 적용한다.'),
('Metrics.max_drawdown','timeline.metrics','절대 하락폭의 극점 대신 최고 자산 대비 상대 낙폭의 최솟값을 구한다.'),
('Metrics.cumulative_return','timeline.metrics','시작 자산 1에서 비용 후 수익률을 복리로 누적한다.')],
'[원고 본문 생략]')]
cross=[]
for i,(title,file,entries,body) in enumerate(pairs,1):
    rows=[]
    file='code/'+file+'.py'
    for sym,local,desc in entries:
        r=ref[(ref.file==file)&(ref.symbol==sym)].iloc[0]
        rows.append([sym.replace('.','.​')+' ('+str(r.line)+')',local.replace('.','.​'),desc])
        cross.append([file,r.blob_sha,sym,r.line,local,desc])
    add('II. '+title,'### 공개 구현과의 대응　'+str(i)+' / 6',
        '[원고 본문 생략]'+file+' 파일을 기준으로 한다. 괄호 안 숫자는 함수 시작 행이다.',
        tab('공개 함수|이 연구의 대응 위치|비교 내용',rows),body,
        note('Git 파일 식별자　'+r.blob_sha+'　·　기능상 가까운 위치를 연결하였다. 일대일 코드 복제나 작성자 귀속을 뜻하지 않는다.'))
bench=ref[ref.symbol=='Baseline.buy_and_hold'].iloc[0]
cross.append([bench.file,bench.blob_sha,bench.symbol,bench.line,'policy.main / timeline.net','최초 진입과 마지막 청산의 매수·보유 기준을 관측 공백마다 청산하고 재진입하는 전액 보유로 바꿨다.'])
assert len(cross)==26
pd.DataFrame(cross,columns=['file','blob_sha','symbol','line','local','difference']).to_csv(R/'crosswalk.csv',index=False,encoding='utf-8-sig')
par=read('parent_functions')
add('II. 내부 코드의 재사용 범위','[원고 본문 생략]',
    tab('모듈|함수·메서드|동일한 구문 트리',[[k,len(v),v.same_ast.sum()] for k,v in par.groupby('new')]),
    '[원고 본문 생략]',
    '[원고 본문 생략]',
    '[원고 본문 생략]')
section([7,8,9])
P[-1]=P[-1].replace('11 조건의','기준판은 11 조건의').replace('축소 실행은','기준판은')

add('III. 국면 전환의 세 가지 대안','[원고 본문 생략]',
tab('규칙|시점 t의 처리|검증할 문제',[
['최대 확률','가장 큰 p를 선택한다.','임계값 유지의 영향'],
['빈도 보정','각 p를 해당 훈련 빈도로 나눠 최대값을 고른다.','훈련 범주 구성의 영향'],
['확률 혼합','세 정책 점수에 예측 확률을 곱해 합한다.','이산 선택 경계의 영향']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('III. 정책 최적화와 학습 구간','[원고 본문 생략]',
note('[원고 본문 생략]'),
'[원고 본문 생략]',
tab('항목|값',[
['은닉층·행동','128, 64 · 다섯 가지 방향 점수'],
['할인율·이점 감쇠','0.99 · 0.95'],
['행동망·가치망 학습률','0.0003 · 0.001'],
['미니배치·갱신','1,024 · 롤아웃당 2에폭'],
['재표집','우선순위 지수 0.6 · 중요도 지수 0.4에서 1까지']]),
'국면별 보상은 학습용이다. 시험 시점의 전문가 비중은 현재 시점 이후에 실현될 보상을 이용하지 않는다.')
add('III. 반복 학습과 표본 대응','[원고 본문 생략]',
tab('구성|계산|실제 기록',[
['융합 조건','4 × 9분기 × 3시드','108개'],
['전문가','108 × 3국면 × 5개',f'{len(tr):,}개'],
['롤아웃','전문가별 8회',f'{tr.rollouts.sum():,}회'],
['평가 시각','동일한 외부 시험 관측','19,683개'],
['결정 규칙','기본·최대·보정·혼합','4개'],
['비용','기본·두 배·변동성 연동','3개']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
section([10,11,12,13])
P[-1]=P[-1].replace('표 4.2','표 4.1')
add('IV. 조건부 평균과 중앙값의 차이','[원고 본문 생략]',
note('[원고 본문 생략]'),
tab('예측|절대오차 기댓값|제곱오차 기댓값',[
['−1bp','0.9 × 0 + 0.1 × 20 = 2bp','40bp²'],
['+1bp','0.9 × 2 + 0.1 × 18 = 3.6bp','36bp²']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('IV. 추가 예측 후보의 선택','[원고 본문 생략]',
tab('후보군|선택 범위|후보 수',[
['무정보 예측','0, 훈련 중앙값, 훈련 평균','3'],
['절대오차 트리','최대 깊이 2 또는 4','2'],
['제곱오차 트리','최대 깊이 2 또는 4','2']]),
'[원고 본문 생략]',
'[원고 본문 생략]',
note('[원고 본문 생략]'))
add('IV. 거래비용과 비중 변경의 문턱','[원고 본문 생략]',
tab('직전 비중|목표 비중|차이|5%p 문턱에서의 처리',[
['25%','28%','3%p','25%를 유지'],
['25%','31%','6%p','31%로 조정'],
['31%','27%','4%p','31%를 유지'],
['31%','24%','7%p','24%로 조정']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
section([14,15,16])
add('V. 시간 정렬을 바꾼 추가 검증','[원고 본문 생략]',
'[원고 본문 생략]',
tab('구분|기준 분리형|추가 분포형|추가 직접형',[
['훈련 창','6분','정시','정시'],
['출력','분류·정책·표현','분류·정책','분류·비중'],
['모사 손실','KL과 표현 복원','KL','비중 절대오차'],
['선택 기준','방향 분류 손실','비중 오차','비중 오차'],
['미니배치','192','48','48']]),
'[원고 본문 생략]')
add('V. 전달할 정보와 학생의 한계','[원고 본문 생략]',
tab('교사 목표|현금 확률|절반 확률|전액 확률|분포 기대 비중',[[pct(w),*[pct(a) for a in q],pct(q@[0,.5,1])] for w in [0,.1,.25,.5,.75,.9,1] for v in [np.exp(-(w-np.array([0,.5,1]))**2/.25)] for q in [v/v.sum()]]),
'[원고 본문 생략]',
'[원고 본문 생략]')
section([17,18,19,20,21,22])
for j in range(len(P)-6,len(P)):
    P[j]=P[j].replace('## VI. ','## VI. 기준판 · ')
def gate_table(k):
    a=agg(g[(g.arm=='11')&(g.fold==k)],'mode')
    return tab('규칙|상승|하락|횡보|균형 정확도',[[gate[m],*[pct(r[x]) if pd.notna(r[x]) else '—' for x in ['bull','bear','flat','balanced']]] for m,r in a.iterrows()])
add('VI. 횡보 편중은 어디에서 발생하는가','[원고 본문 생략]',
mark('표 6.6　결합 조건에서 세 기본 시드의 평균'),gate_table('all'),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('VI. 분류 차이와 수익 차이의 재검정','[원고 본문 생략]',
mark('표 6.7　시드 평균의 대응 차이와 95% 구간'),
tab('지표|대조|평균|하한|상한',[[{'ce':'분류 손실','bp':'순수익 bp'}[r.metric],{'news':'10−00','attention':'01−00','both':'11−00','interaction':'상호작용'}[r.effect],*fmt([r.avg,r.lo,r.hi],5)] for r in contrast.itertuples()]),
'[원고 본문 생략]',
'[원고 본문 생략]')
def policy_table(k):
    a=pol[(pol.fold==k)&((pol['mode']=='soft')|(pol.arm=='base'))]
    rows=[]
    for (arm,m),x in a.groupby(['arm','mode']):
        v=agg(x,'cost')
        label={'0':'현금','0.5':'50% 고정','1':'전액 보유'}.get(m,arm)
        rows.append([label,pct(v.loc['fixed','exposure']),*fmt(v.loc[['fixed','double','dynamic'],'pnl_pct']),f(v.loc['fixed','mdd_pct'])])
    return tab('조건|노출|5bp|10bp|연동|낙폭',rows)
add('VI. 네 조건의 전체 정책 비교',mark('표 6.8　확률 혼합 정책의 기간 누적수익률과 낙폭 (%)'),policy_table('all'),
'[원고 본문 생략]',
'[원고 본문 생략]',
note('[원고 본문 생략]'))
def atable(k):
    a=asc[asc.fold==k].set_index('model')
    return tab('예측|MAE|RMSE|평균 대비 MAE 차이',[[an[m],*fmt(a.loc[m,['mae','rmse','delta']],3)] for m in an])
add('VI. 예측 손실을 변경한 결과',mark('표 6.9　동일 시험 시점의 수익률 예측 오차 (bp)'),atable('all'),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('VI. 날짜 의존성에 대한 민감도','[원고 본문 생략]',
tab('대조|일수|평균|하한|상한',[[{'alpha_mean':'위치−평균','alpha_zero':'위치−0','risk_mean':'하방−평균','risk_raw':'하방−원시'}[r.test],r.days,*fmt([r.avg,r.lo,r.hi],3)] for r in blocks.itertuples()]),
'[원고 본문 생략]')

dft=read('drift')
rows=[]
for (model,b),x in cost.groupby(['model','band'],sort=False):
    v=x.set_index('cost')
    y=dft[(dft.model==model+str(b))&(dft.cost=='fixed')].iloc[0]
    rows.append([dict(Teacher='기존',Selected='선택',Quarter='고정')[model],b,f(v.at['fixed','turn'],1),*fmt(v.loc[['fixed','double','dynamic'],'pnl_pct']),f(y.pnl_pct)])
add('VI. 회전량과 비용의 분해',mark('표 6.10　문턱별 누적수익률 (%)과 총 회전량 (배)'),tab('교사|%p|회전량|5bp|10bp|연동|보정',rows),
'[원고 본문 생략]',
'[원고 본문 생략]',
'[원고 본문 생략]')
def itable(b):
    a=agg(integr[(integr.cost=='fixed')&(integr.band==b)],['kind','signal'])
    return tab('수익 입력|국면|회전량|누적|보정|낙폭',[[('평균 회귀' if k=='XGB_graph' else '검증 선택'),gate[m.removesuffix('_score')],f(r.turn,1),*fmt([r.pnl_pct,r.drift,r.mdd_pct])] for (k,m),r in a.iterrows()])
add('VI. 보정한 국면을 교사에 연결한 결과','[원고 본문 생략]',
mark('표 6.11　매시 목표를 반영한 교사'),itable(0),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('VI. 혼합 정책과 주문 억제의 결합',mark('표 6.12　5%p 문턱을 적용한 교사'),itable(5),
'[원고 본문 생략]',
'[원고 본문 생략]',
note('[원고 본문 생략]'))
add('VI. 정시 학생과 상수 예측의 대조',mark('표 6.13　비중 절대오차와 상수 대비 차이 (%p)'),
tab('학생|방향 정확도|오차|차이|하한|상한',[[names[r.arm],pct(r.accuracy),*fmt(100*np.array([r.mae,r.delta,r.lo,r.hi]),3)] for r in sc.itertuples()]+[['훈련 중앙값',pct(const.correct.mean()),f(const.distance.mean()*100,3),'0','—','—']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('VI. 호가창 자료의 관측 범위','[원고 본문 생략]',
tab('구간|쌍이 있는 날|6분 창|정시 창|최대 지연(ms)',[[y,len(x),x.windows.sum(),x.hourly.sum(),f(x.max_lag_ms.max())] for y,x in lob.groupby(lob.day.str[:4])]),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('VII. 본 연구에서 유지할 주장','### 1. 분류의 안정성과 정책의 효용','[원고 본문 생략]',
'### 2. 수익률과 하방 손실','[원고 본문 생략]',
'### 3. 정책 모사','[원고 본문 생략]',
note('[원고 본문 생략]'))
add('VII. 타당성의 한계와 후속 검증','### 4. 시간 순서와 미사용 구간','[원고 본문 생략]',
'### 5. 측정하지 못한 비용','[원고 본문 생략]',
'### 6. 조건을 고정한 검증','[원고 본문 생략]',
'[원고 본문 생략]')
section([24])
P.append(old[26].replace('The individual effects were less conclusive. Return forecasts did not outperform a training-mean benchmark.', 'Across three seeds the difference shrank to −0.00060 and the paired interval included zero. The initial return models failed to beat the training mean. A subsequent validation-selected location forecast reduced mean absolute error from 36.078 to 35.927 basis points but did not reduce root mean squared error.').replace('either student','any of the tested students'))
section([25])
P[-1]=P[-1].replace('실험 버전과 장부','기준판 실험 버전과 장부')
assert len(P)==59
mat=read('matrix')
allstu=pd.concat([base,stu],ignore_index=True)
for j,b in enumerate(folds.itertuples(),1):
    k=b.test_start[:7].replace('-','')
    q=qtr(k)
    sub=g[(g.fold==k)&(g.arm=='11')]
    a=agg(sub,'mode')
    m=mat[(mat.fold==k)&(mat.arm=='11')&(mat['mode']=='adjusted')].filter(regex='^n').sum().to_numpy().reshape(3,3)
    title=f'부록 B{j}　{q}'
    add(title+'의 국면',f'평가는 {b.test_start[:10]}에 시작한다. 훈련 {b.train_n:,}개, 검증 {b.val_n:,}개, 시험 {b.test_n:,}개 시각을 사용했다. 아래는 뉴스와 어텐션을 모두 사용한 11 조건이다.',
        gate_table(k),mark('빈도 보정 후 실제 범주별 예측 분포'),
        tab('실제 범주|상승 선택|하락 선택|횡보 선택|고유 시각',[[name,*[pct(x/r.sum()) for x in r],int(r.sum()/3)] for name,r in zip(['상승','하락','횡보'],m)]),
        f'0.60 기준에 도달한 관측은 세 시드 평균 {pct(a.at["hard","pass60"])}다. 빈도 보정으로 횡보 선택률이 {pct(a.at["hard","flat"])}에서 {pct(a.at["adjusted","flat"])}로 변했다. 균형 정확도의 차이는 {f(100*(a.at["adjusted","balanced"]-a.at["hard","balanced"]))}%p다.',
        '[원고 본문 생략]')
    u=pol[(pol.fold==k)&(pol.cost=='fixed')&(pol['mode']=='soft')]
    z=u.pivot(index='arm',columns='seed',values='pnl_pct')
    v=agg(u,'arm')
    h=pol[(pol.fold==k)&(pol.cost=='fixed')&(pol['mode']=='0.5')].pnl_pct.item()
    add(title+'의 정책',mark('확률 혼합과 기준 정책의 비용별 비교 (%)'),policy_table(k),
        mark('편도 5bp에서 기본 시드별 누적수익률 (%)'),
        tab('조건|시드 7|시드 42|시드 97|평균 회전량',[[arm,*fmt(z.loc[arm]),f(v.at[arm,'turn'],1)] for arm in arms]),
        f'결합 조건과 00 조건의 누적수익률 차이는 {f(v.at["11","pnl_pct"]-v.at["00","pnl_pct"])}%p다. 50% 고정 비중과 비교한 결합 조건의 차이는 {f(v.at["11","pnl_pct"]-h)}%p다. 최종 낙폭 열은 기본 비용에서 계산했다.',
        '[원고 본문 생략]')
    a=alpha[alpha.fold==k].iloc[0]
    sub=asc[(asc.fold==k)&(asc.model=='selected')].iloc[0]
    rr=risk[risk.fold==k].set_index('model')
    add(title+'의 회귀',f'검증 종료 봉은 {b.val_last[:13]}시(UTC)다. 검증 MAE {f(a.val_mae,3)}bp로 선택된 예측은 {an[a.choice]}이다. 모든 오차의 단위는 bp다.',atable(k),
        f'검증 선택과 학습 평균의 시험 MAE 차이는 {f(sub.delta,3)}bp이며 일별 구간은 [{f(sub.lo,3)}, {f(sub.hi,3)}]이다. 상수 기준도 분기마다 같은 훈련 구간에서 계산한다.',
        f'하방 손실 MAE는 학습 평균 {f(rr.at["Mean","risk_mae"],3)}, 원시 트리 {f(rr.at["XGB_raw","risk_mae"],3)}, 관계 트리 {f(rr.at["XGB_graph","risk_mae"],3)}이다. 하방 예측의 차이는 수익률 예측 후보를 바꾸지 않고 측정했다.')
    sub=allstu[allstu.fold==k]
    times=sub.utc.unique()
    c=const.loc[times].distance.mean()
    a=agg(sub,'arm')
    sample=sub[sub.arm=='scalar']
    byday=sample.groupby(sample.utc.str[:10])
    add(title+'의 학생',f'정시 직접형의 훈련 시각은 {int(sample.n_train.iloc[0])}개, 시험 시각은 {len(times)}개다. 모든 모형에 같은 교사 표적을 썼다. 오차와 차이는 %p 단위다.',
        tab('학생|방향 정확도|비중 오차|상수 대비 차이',[[names[n],pct(r.correct),f(r.distance*100,3),f((r.distance-c)*100,3)] for n,r in a.iterrows()]),
        mark('정시 직접형의 월초 관측일별 결과'),
        tab('UTC 날짜|시각 수|교사 평균|학생 평균|오차',[[d,v.utc.nunique(),pct(v.teacher.mean()),pct(v.w.mean()),f(v.distance.mean()*100,3)] for d,v in byday]),
        f'이번 분기 훈련 비중의 중앙값은 {pct(sample["median"].iloc[0])}이며 시험 비중과의 절대오차는 {f(c*100,3)}%p다. 세 날짜만으로 분기 내 모든 거래일의 분포를 대표할 수 없다.')

add('부록 C.1　전문가 학습의 종료 기록','[원고 본문 생략]',
    tab('조건|국면|전문가 수|첫 엔트로피|끝 엔트로피|가치 손실',[[arm,['상승','하락','횡보'][reg],len(x),*fmt([x.start_entropy.mean(),x.end_entropy.mean(),x.value_loss.mean()],4)] for (arm,reg),x in tr.groupby(['arm','regime'])]),
    '[원고 본문 생략]')
add('부록 C.2　검산과 실행 순서',tab('검증 항목|실행 파일|확인하는 내용',[
['기준판','verify.py','분할·회귀·비용·학생 원장 검산'],
['조건별 학습','revision_ppo.py','시드 7, 42, 97을 각각 인자로 입력'],
['정책 평가','revision_eval.py','동일 표본과 전문가 로그 검사'],
['예측·회전','revision_alpha.py','후보별 예측과 비중 원장 작성'],
['정시 학습','revision_student.py','정시 분포와 직접 회귀의 대조'],
['민감도','robustness.py','블록 길이와 보유 비중 변동'],
['장부 재검산','revision_check.py','순수익과 오차 재계산'],
['조판','thesis.py','기준 원고와 계산표 결합']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('부록 C.3　자료 출처와 사용 범위',tab('자료|확인 단위|이용상의 제한',[
['BTC 등 10종','저장된 시가·고가·저가·종가·거래량','시장 시각과 실제 수신 시각은 다를 수 있다.'],
['금융 뉴스','제목 및 발표 시각','정확한 수신 지연과 정정 이력은 미확인이다.'],
['호가·체결','Binance 현물 BTCUSDT','월초 파일만 존재한다. 날짜별 유효 창을 검사했다.'],
['사전학습','FinBERT·ResNet-18','가중치 공개일과 원 학습 종료일을 구분한다.'],
['공개 코드','후속 논문 저장소 10개 파일','함수명·위치·파일 식별자를 기록했다.']]),
'[원고 본문 생략]',
'[원고 본문 생략]')
add('부록 D.1　독립 평가의 시간 경계','[원고 본문 생략]',
    tab('단계|관측 범위|역할',[
    ['준비 구간','2025.11–12','60일 관계 및 지표 준비'],
    ['훈련','2026.01–09','회귀·국면·교사 학습'],
    ['검증','2026.10–12','깊이와 에폭 선택'],
    ['독립 시험 후보','2027.01–03','설정 동결 후 일괄 평가'],
    ['평가 가능 시점','2027.04.01 이후','기간 종료 및 입력 품질 확인']]),
    '[원고 본문 생략]',
    '[원고 본문 생략]')
add('부록 D.2　판정 규칙과 결론','[원고 본문 생략]',
    tab('질문|비교와 결정 규칙',[
    ['하방 예측','[원고 본문 생략]'],
    ['국면','11 조건의 확률 혼합과 00 조건을 같은 시드에서 비교한다. 보정 선택의 균형 정확도는 따로 보고한다.'],
    ['거래비용','[원고 본문 생략]'],
    ['모사','[원고 본문 생략]']]),
    '[원고 본문 생략]',
    note('[원고 본문 생략]'))
assert len(P)==100
P[5]=head('차　례',tab('구분|내용|검토본 쪽',[
    ['초록','국문초록','8'],['I','서론과 평가 단위','9–12'],['II','선행연구와 함수별 기여 대조','13–20'],
    ['III','다중 모달 국면 판별과 정책 학습','21–26'],['IV','수익·하방위험 예측과 비용','27–33'],
    ['V','호가창 정책 증류','34–38'],['VI','기준판 실험과 반복 검증','39–54'],['VII','결론과 타당성의 한계','55–56'],
    ['문헌','참고문헌','57'],['Abstract','영문초록','58'],['부록 A','재현 명세','59'],['부록 B','분기별 분석 9건','60–95'],
    ['부록 C','학습 로그·검산·자료 출처','96–98'],['부록 D','독립 평가 계획과 판정 규칙','99–100']]),'표지부터 연속한 PDF 쪽을 표시한다. 표와 그림의 위치는 다음 쪽에 정리하였다.')
P[6]=head('표와 그림 차례',tab('번호|제목|쪽',[
    ['표 1.1 / 그림 1.1','모형 요소와 학습·운용 구조',10],['표 2.1','선행연구와 변경 단위',13],
    ['표 3.1','융합 요인 설계',22],['표 4.1','BTC 실측 계산 사례',30],['표 5.1','학생망의 구성',35],
    ['표 6.1','평가 표본',39],['표 6.2 / 그림 6.1','분류 결과와 대응 차이',40],['표 6.3','예측 오차',41],
    ['표 6.4 / 그림 6.2','비용별 성과와 누적 경로','42–43'],['표 6.5','학생 모사',44],
    ['표 6.6','국면 편중',45],['표 6.7','세 시드의 대응 차이',46],['표 6.8','네 조건의 정책',47],
    ['표 6.9','수익률 예측 손실',48],['표 6.10','비중 조정과 비용',50],['표 6.11–6.12','통합 교사와 주문 억제','51–52'],['표 6.13','정시 학생과 상수 예측',53]]))
def build():
    src=(M/'TradingSystem_v2_Review.md').resolve()
    src.write_text('\n\n---\n\n'.join(P)+'\n',encoding='utf8')
    publish.STYLE+="""
section{padding:23mm 35mm 23mm;color:#182335}
header{font-size:8pt;margin-bottom:7mm;border-bottom:1px solid #708698}
footer{bottom:13mm;left:35mm;right:35mm;font-size:8pt}
h1,h2{font-size:16pt;margin-bottom:6mm;line-height:1.4}
h3{font-size:11.5pt;margin:4mm 0 2mm}
p,li{font-family:Batang,'Malgun Gothic',serif;font-size:10.8pt;line-height:1.82;margin-bottom:3mm;letter-spacing:-.16pt}
table{font-size:9.1pt;margin:3mm 0 4mm;line-height:1.48}
td,th{padding:1.7mm 1.35mm}
td:first-child{min-width:15mm}
blockquote{margin:4mm 0;padding:2.5mm}
blockquote p{font-size:10pt}
.cover h1{font-size:18pt;line-height:1.6;margin:10mm 0}
.cover p,.cover h3,.cover h1,#p2 p,#p2 h3,#p3 p,#p4 p,#p4 h3,#p5 p,#p5 h3{text-align:center}
.cover header,.cover footer,#p2 header,#p3 header,#p4 header,#p5 header{display:none}
.cover{padding-top:35mm}
.cover p{margin:6mm auto}
#p2 h2,#p3 h2,#p4 h2,#p5 h2{text-align:center;margin:15mm auto 16mm}
#p2 p,#p3 p,#p4 p,#p5 p{margin:8mm auto;font-size:12pt}
#p2 blockquote p,#p3 blockquote p,#p5 blockquote p{margin:0;font-size:9pt}
#p5 td,#p3 td{padding:3.3mm}
#p10 img{max-height:76mm}
#p10 td,#p7 td,#p6 td{padding:1.35mm}
#p10 td:first-child{width:23mm}
#p6 td:first-child,#p7 td:first-child{width:31mm}
#p57 p{font-size:9.6pt;line-height:1.55;margin-bottom:2.7mm}
#p43 img{max-height:168mm}
#p14 td:first-child,#p15 td:first-child,#p16 td:first-child,#p17 td:first-child,#p18 td:first-child,#p19 td:first-child{width:36mm}
#p14 td:nth-child(2),#p15 td:nth-child(2),#p16 td:nth-child(2),#p17 td:nth-child(2),#p18 td:nth-child(2),#p19 td:nth-child(2){width:31mm}
"""
    css=Path('review.css')
    if css.exists():publish.STYLE+=css.read_text(encoding='utf8')
    publish.build(src,'박사학위논문 재심 검토본　·　2026.12.15')
if __name__=='__main__':build()
