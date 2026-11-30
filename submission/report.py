"""Build the Korean PDF with vector figures from measured tables and the pinned dataset."""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from experiment import load_data, NUM, OUT, split

W,H = A4
M, R = 41, W-41
INK, SUB, TEAL, PALE, LINE = "#142B36","#435C65","#006C67","#E9F5F2","#C8D9DA"
BLUE, SAND = "#456A96","#EDF2F6"
CODES = "https://github.com/pnzx/Feature_Engineering/tree/main/submission"
UCI = "https://doi.org/10.24432/C5XW20"
parser = argparse.ArgumentParser()
parser.add_argument("--author", default="")
parser.add_argument("--student", default="")
parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/malgun.ttf"))
parser.add_argument("--bold", type=Path, default=Path("C:/Windows/Fonts/malgunbd.ttf"))
parser.add_argument("--output", type=Path, default=OUT/"adult_feature_engineering.pdf")
args = parser.parse_args()
for key,path in [("K",args.font),("KB",args.bold)]:
    pdfmetrics.registerFont(TTFont(key, str(path)))
args.output.parent.mkdir(exist_ok=True,parents=True)
c = canvas.Canvas(str(args.output), pagesize=A4)
c.setTitle("Adult Income | 특성 공학 파이프라인 비교")
c.setAuthor(args.author)
df = load_data()
y, split_ids = split(df)
metrics = pd.read_csv(OUT/"metrics.csv").set_index(["experiment","model","subset"])
sel = pd.read_csv(OUT/"selected.csv")
imp = pd.read_csv(OUT/"importance.csv")
def value(e,m,key="f1",subset="test"):
    return metrics.loc[(e,m,subset),key]
def rect(x,t,w,h,color):
    c.setFillColor(HexColor(color)); c.rect(x,H-t-h,w,h,fill=1,stroke=0)
def line(x,t,u,v,color=LINE):
    c.setStrokeColor(HexColor(color));c.setLineWidth(.6);c.line(x,H-t,u,H-v)
def txt(x,t,s,size=10,bold=False,color=INK,align="left"):
    c.setFont("KB" if bold else "K",size);c.setFillColor(HexColor(color))
    getattr(c,{"left":"drawString","right":"drawRightString","center":"drawCentredString"}[align])(x,H-t,str(s))
def para(t,s,x=M,width=R-M,size=10.1,leading=16):
    p=Paragraph(escape(s),ParagraphStyle("body",fontName="K",fontSize=size,leading=leading,
                                        textColor=HexColor(INK),wordWrap="CJK"))
    _,h=p.wrap(width,800);p.drawOn(c,x,H-t-h);return t+h
def section(t,s):
    txt(M,t,s,13,True,TEAL)
def begin(n,name,title,lead):
    txt(M,34,"머신러닝 실험 보고서   /   ADULT INCOME",8,True,TEAL)
    txt(R,34,name,8,False,SUB,"right");line(M,44,R,44)
    txt(M,82,title,23,True)
    para(96,lead,size=10.5)
    line(M,799,R,799)
    txt(M,817," · ".join(v for v in [args.author,args.student,"특성 공학 파이프라인"] if v),8,False,SUB)
    txt(R,817,f"{n} / 6",8,False,SUB,"right")
def grid(t,headers,rows,widths,h=24,size=9.2,align=None):
    xs=[M]+list(M+np.cumsum(widths))
    assert xs[-1] <= R+1
    rect(M,t,sum(widths),h,TEAL)
    for j,label in enumerate(headers): txt(xs[j]+6,t+h*.68,label,size,True,"#FFFFFF")
    for i,row in enumerate(rows):
        u=t+(i+1)*h
        if i%2==0: rect(M,u,sum(widths),h,"#F1F6F6")
        for j,s in enumerate(row):
            right=align and j in align
            txt(xs[j+1]-6 if right else xs[j]+6,u+h*.69,s,size,False,INK,"right" if right else "left")
    return t+(len(rows)+1)*h
def link(x,t,s,url):
    txt(x,t,s,9,False,TEAL)
    c.linkURL(url,(x,H-t-3,x+pdfmetrics.stringWidth(s,"K",9),H-t+11),relative=0)
def end(): c.showPage()

begin(1,"데이터와 예측 과제","어떤 전처리가 고소득 분류를 개선했는가",
      "1994년 미국 인구조사 자료에서 개인의 연소득이 5만 달러를 초과하는지 예측했다. 같은 관측치에 두 모델을 적용해 전처리의 효과를 비교했다.")
rect(M,151,R-M,69,PALE)
for x,a,b in [(M+15,"48,842행","원본 관측치"),(M+187,"14개","입력 변수"),(M+350,"23.93%","전체 양성 비율")]:
    txt(x,180,a,18,True,TEAL);txt(x,201,b,9,False,SUB)
section(253,"데이터 구조")
para(265,"원본 shape = (48,842, 15), 입력 X = (48,842, 14), 타깃 y = (48,842,). 수치형 6개와 범주형 8개를 사용했다. income에서 >50K를 1, ≤50K를 0으로 매핑했다.")
columns=[
("age","수치","나이(세)"),("workclass","범주","민간·정부·자영업 등 고용 형태"),
("fnlwgt","수치","표본이 대표하는 모집단 규모를 나타내는 조사 가중치"),
("education","범주","최종 학력 명칭"),("education_num","수치","학력을 순서화한 교육 수준 코드(1~16)"),
("marital_status","범주","혼인 상태"),("occupation","범주","직업군"),("relationship","범주","가구 내 관계"),
("race","범주","조사 자료에 기록된 인종 범주"),("sex","범주","조사 자료에 기록된 성별"),
("capital_gain","수치","자본 이득"),("capital_loss","수치","자본 손실"),("hours_per_week","수치","주당 근로시간"),
("native_country","범주","출신 국가"),("income","타깃","연소득 5만 달러 초과 여부")]
grid(318,["컬럼명","유형","의미"],columns,[129,61,322],h=21.5)
para(686,"출처는 Becker와 Kohavi의 UCI Adult 데이터셋이다. 공식 학습·시험 순서가 유지된 CSV를 사용하고 정규화된 파일의 SHA-256을 검증했다. 모든 비율과 평가는 관측치 단위로 계산했다.")
link(M,759,"UCI Adult 데이터셋 · DOI 10.24432/C5XW20",UCI)
link(M,777,"재현 코드 · github.com/pnzx/Feature_Engineering/tree/main/submission",CODES)
end()

begin(2,"탐색적 데이터 분석","분포, 결측, 이상치","전체 자료의 분포를 요약했다. 아래 통계와 별도로 모델의 대체값·스케일·선택 변수는 학습 표본에서만 추정했다.")
def panel(x,t,w,h,title):
    rect(x,t,w,h,"#F4F8F8");txt(x+11,t+20,title,10,True)
def axis(x,t,w,maxval):
    line(x,t,x+w,t)
gx=M; gy=150; gw=250; gh=133
panel(gx,gy,gw,gh,"나이 분포  /  5세 구간별 빈도")
counts,edges=np.histogram(df.age,bins=np.arange(15,96,5))
x0=gx+33; t0=gy+103; aw=200; ah=62
for k,n in enumerate(counts):
    v=n/float(counts.max())*ah
    rect(x0+k*aw/len(counts),t0-v,aw/len(counts)-1,v,TEAL)
axis(x0,t0,aw,0)
for a in [15,35,55,75,95]: txt(x0+(a-15)/80*aw,t0+13,str(a),7,False,SUB,"center")
txt(gx+5,t0-ah+3,f"{counts.max()/1000:.1f}천",6.7,False,SUB)
txt(gx+12,t0+2,"0",7,False,SUB)
x2=M+262;panel(x2,gy,gw,gh,"타깃 분포  /  관측치 수")
for j,(k,label) in enumerate([("<=50K","≤50K"),(">50K",">50K")]):
    t=gy+44+31*j;n=int((df.income==k).sum())
    txt(x2+10,t+9,label,8);rect(x2+51,t,126*n/37155,12,[BLUE,TEAL][j])
    txt(x2+239,t+10,f"{n:,}명",9,True,INK,"right")
panel(M,294,250,142,"주당 근로시간  /  IQR 상자그림")
hours=df.hours_per_week
q1,med,q3=hours.quantile([.25,.5,.75]);inter=q3-q1
lo=hours[hours>=q1-1.5*inter].min();hi=hours[hours<=q3+1.5*inter].max()
def xx(v):return M+14+2.2*v
line(xx(lo),366,xx(hi),366,TEAL)
for v in [lo,hi]:line(xx(v),359,xx(v),373,TEAL)
rect(xx(q1),355,xx(q3)-xx(q1),22,"#84BDB0");line(xx(med),353,xx(med),379,INK)
for v in hours[(hours<lo)|(hours>hi)].unique():
    c.setFillColor(HexColor(BLUE));c.circle(xx(v),H-366,1.1,stroke=0,fill=1)
for v in [0,20,40,60,80,100]:txt(xx(v),392,str(v),7,False,SUB,"center")
txt(M+11,416,f"Q1 {q1:.0f}  ·  중앙값 {med:.0f}  ·  Q3 {q3:.0f}시간",8.5)
panel(x2,294,250,202,"수치형 6개  /  피어슨 상관계수")
short=["나이","가중","교육","이득","손실","시간"]
cor=df[NUM].corr().to_numpy()
for j,k in enumerate(short):txt(x2+56+j*31,336,k,7,False,SUB,"center")
for i,k in enumerate(short):
    txt(x2+8,352+i*22,k,7)
    for j,r in enumerate(cor[i]):
        xx0=x2+41+j*31;tt=340+i*22
        color=Color(0.94-.85*max(0,r),0.96-.53*abs(r),0.95-.5*abs(r))
        c.setFillColor(color);c.rect(xx0,H-tt-20,29,20,fill=1,stroke=0)
        txt(xx0+14.5,tt+13,f"{r:.2f}",6.6,False,"#FFFFFF" if r>.6 else INK,"center")
para(449,"검정 기준은 Q1−1.5×IQR 미만 또는 Q3+1.5×IQR 초과다. 점은 해당 시간값의 관측이 존재함을 뜻한다.",M,249,8.5,13)
section(525,"데이터 품질과 해석")
grid(538,["결측 컬럼","결측 행","전체 대비","해석"],[(k,f"{df[k].isna().sum():,}",f"{df[k].isna().mean():.2%}",v) for k,v in [
("occupation","직업군 응답 누락"),("workclass","고용 형태 응답 누락"),("native_country","출신 국가 응답 누락")]], [120,72,84,236],h=21)
nout=int(((hours<q1-1.5*inter)|(hours>q3+1.5*inter)).sum())
para(638,f"결측이 하나라도 있는 행은 3,620개(7.41%)였다. 원본의 ‘?’를 결측으로 읽고 행을 유지했다. 주당 근로시간은 {nout:,}건이 IQR 범위 밖이었다. 자본 이득·손실은 Q3도 0이어서 양수만으로 이상치에 해당한다. 실제 자본 활동의 신호가 될 수 있어 값을 유지했다.")
para(703,"입력 수치형끼리는 |r|가 모두 0.15 미만이었다. 교육 수준과 양성 타깃의 상관은 0.333이었다. 반면 학력 명칭은 교육 수준 코드와 일대일 대응한다. 다수 클래스만 예측해도 전체 정확도가 76.07%여서 양성 F1을 주 지표로 삼았다.")
end()

begin(3,"실험 설계","누수를 막는 분할과 전처리","UCI의 독립 시험 세트 16,281행을 유지했다. 원래 학습 자료 32,561행에서 클래스별로 20%를 검증용으로 분리했다(난수 시드 42).")
grid(147,["분할","행 수","양성 수","용도"],[(k,f"{len(i):,}",f"{y[i].sum():,}",s) for (k,s),i in zip([("학습","전처리·변수 선택·모델 적합"),("검증","F1 기준으로 모델 설정 비교"),("시험","고정된 모델의 최종 성능 산출")],split_ids.values())],[73,81,77,281],h=24)
section(279,"필수 실험 네 조합")
grid(293,["실험","수치 대체","범주 대체","인코딩","스케일","변수 선택"],[
("Base","없음","해당 없음","없음","없음","전체 6개"),
("Exp-1","평균","최빈값","One-Hot","Standard","전체 113개"),
("Exp-2","중앙값","최빈값","Ordinal","MinMax","17 → 10개"),
("Exp-3","최빈값","최빈값","One-Hot","Robust","113 → 10개")],[55,69,83,82,85,138],h=24)
para(431,"Base에는 결측이 없는 원본 수치 6개만 투입했다. Exp-1~3은 원본 범주 8개와 파생 변수 3개를 추가했다. Ordinal은 학습 범주를 정수 코드로 바꾸는 Label 방식이며 신규 범주는 −1, One-Hot의 신규 범주는 해당 열 묶음을 모두 0으로 처리했다.")
section(503,"파생 변수와 선택 기준")
grid(516,["파생 변수","생성식 또는 구간","기대 효과"],[
("capital_net","자본 이득 − 자본 손실","순자본 활동의 방향과 크기"),
("capital_any","이득 + 손실 > 0 이면 1","희소한 자본 활동의 발생 여부"),
("age_group","17–25 / 26–35 / … / 56–65 / 66+","연령대별 비선형 효과")],[102,230,180],h=22)
para(619,"변수 선택은 학습 타깃과 변환된 각 열의 피어슨 상관계수 절댓값을 기준으로 상위 10개를 남겼다. 범주 대체·인코딩·스케일링·선택·추정기를 직접 구현한 Python Pipeline 객체에 묶었다.")
section(684,"두 분류기의 학습 조건")
para(697,"로지스틱 회귀(LR)는 L2 규제(C=1)와 감쇠 뉴턴 방법으로 적합했다. 랜덤 포레스트(RF)는 트리 48개, 최대 깊이 10, 최소 잎 크기 6, 트리당 복원추출 6,000행을 사용했다. 분할마다 √p개의 무작위 후보 열과 최대 32개 구간으로 지니 감소량을 비교했다. 두 모델 모두 양성 확률 0.5를 판정 임계값으로 고정했다.")
end()

begin(4,"성능 평가","필수 조합 중 Exp-1 로지스틱 회귀가 1위",
      "양성 클래스는 연소득 5만 달러 초과다. 검증 F1으로 조합을 비교하고, 같은 모델을 독립 시험 세트에 적용해 아래 다섯 지표를 산출했다.")
required=["Base","Exp-1","Exp-2","Exp-3"]
keys=["accuracy","precision","recall","f1","auc"]
rows=[]
for e in required:
    for m in ["LR","RF"]:
        rows.append([e,m,*[f"{value(e,m,k):.4f}" for k in keys]])
grid(151,["실험","모델","Accuracy","Precision","Recall","F1","ROC-AUC"],rows,
     [60,46,84,84,78,72,88],h=24,align={2,3,4,5,6})
para(386,"필수 조합의 검증 F1 최고값은 Exp-1 LR의 0.6808이었다. 시험에서 이 모델의 정밀도는 0.7418, 재현율은 0.6110이었다. 같은 전처리의 RF는 정밀도가 높았지만 고소득자를 더 많이 놓쳤다.")
section(462,"다른 조건을 고정했을 때의 시험 F1")
controls=[("Exp-1","기준 설정"),("Ordinal","One-Hot → 순서형 코드"),("MissingLevel","범주 최빈값 → 별도 결측 범주"),
          ("MinMax","Standard → MinMax"),("Robust","Standard → Robust"),("NoDerived","파생 변수 3개 제거")]
rows=[]
for e,label in controls:
    vs=[value(e,m) for m in ["LR","RF"]]
    ds=[(v-value("Exp-1",m))*100 for v,m in zip(vs,["LR","RF"])]
    rows.append([label,f"{vs[0]:.4f}",f"{ds[0]:+.2f}",f"{vs[1]:.4f}",f"{ds[1]:+.2f}"])
grid(480,["Exp-1에서 바꾼 조건","LR F1","차이(%p)","RF F1","차이(%p)"],rows,[196,76,82,76,82],h=24,align={1,2,3,4})
para(670,"수치형 결측은 0건이어서 평균·중앙값·최빈값 대체는 원자료 값을 바꾸지 않았다. 결측이 실제로 있는 범주형에서 최빈값과 독립 범주를 비교하자 LR은 0.53%p 상승하고 RF는 0.70%p 하락했다.")
para(730,"스케일러에 따른 RF 차이는 표시 정밀도에서 0이었다. 순서가 보존되는 변환이 트리의 분할을 유지한 결과다. LR에서는 규제가 입력 단위의 영향을 받아 Standard가 MinMax보다 0.79%p 높았다.")
end()

begin(5,"변수 선택과 중요도","상위 10개만 남기면 무엇이 달라지는가",
      "각 실험의 학습 세트에서 |r|가 가장 큰 10개 열을 골랐다. 동일한 원변수도 인코딩에 따라 하나의 열 또는 여러 범주 지시 열로 표현된다.")
groups=[sel[sel.experiment==e].reset_index(drop=True) for e in ["Exp-2","Exp-3"]]
rows=[[str(i+1),groups[0].iloc[i].feature,f"{groups[0].iloc[i].abs_r:.3f}",groups[1].iloc[i].feature,
       f"{groups[1].iloc[i].abs_r:.3f}"] for i in range(10)]
grid(147,["순위","Exp-2 · Ordinal","|r|","Exp-3 · One-Hot","|r|"],rows,[40,135,48,240,49],h=20.5,size=8.5,align={2,4})
section(408,"변수 선택 전후  /  Exp-3의 다른 조건 고정")
rows=[]
for m in ["LR","RF"]:
    for e,label in [("Exp3-All","전체 113개"),("Exp-3","상위 10개")]:
        tr,va,te=[value(e,m,subset=s) for s in ["train","validation","test"]]
        rows.append([m,label,f"{tr:.4f}",f"{va:.4f}",f"{te:.4f}",f"{(tr-va)*100:+.2f}"])
grid(422,["모델","사용 변수","학습 F1","검증 F1","시험 F1","학습−검증(%p)"],rows,[51,98,85,85,81,112],h=22,align={2,3,4,5})
para(550,"LR의 시험 F1은 0.6698에서 0.6230으로 낮아졌다. RF는 0.6237에서 0.6226으로 소폭 낮아졌고 학습−검증 격차가 커졌다. 두 모델에서 과적합 완화를 뒷받침하는 일관된 증거는 없었다.")
section(620,"RF가 분할에 가장 많이 사용한 신호  /  Exp-1")
rank=imp.query("experiment == 'Exp-1'").nlargest(5,"importance")
for j,row in enumerate(rank.itertuples()):
    t=638+j*21
    txt(M,t+8,row.feature,8.4)
    rect(M+197,t,220*row.importance/rank.importance.max(),10,TEAL if j==0 else "#69A59D")
    txt(R,t+8,f"{row.importance:.1%}",8.5,False,INK,"right")
para(752,"막대는 학습 중 해당 열이 기여한 지니 불순도 감소량의 비중이다. 서로 연관된 변수는 중요도를 나눠 가질 수 있으며, 이 수치로 소득의 인과관계를 설명할 수는 없다.",size=9,leading=14)
end()

begin(6,"결론과 재현","최종 선택과 해석 범위",
      "필수 조합에서는 Exp-1 LR을 선택했다. 통제 실험까지 포함하면 범주 결측을 별도 값으로 보존한 LR이 검증 F1 0.6825로 가장 높아 최종 모델이 되었다.")
rect(M,151,R-M,79,PALE)
best="MissingLevel"
for j,(k,label) in enumerate([("accuracy","시험 정확도"),("recall","양성 재현율"),("f1","양성 F1"),("auc","ROC-AUC")]):
    x=M+14+j*127;txt(x,181,f"{value(best,'LR',k):.4f}",17,True,TEAL);txt(x,207,label,9,False,SUB)
section(267,"성능 향상의 크기")
para(281,"Base LR에서 최종 모델로 바꾸자 시험 F1은 0.4946에서 0.6754로 18.08%p 상승했다. 이 차이에는 범주형 정보의 추가, 파생 변수, 인코딩, 스케일링이 함께 반영된다. Exp-1에서 파생 변수만 제거하면 0.6701에서 0.6516으로 낮아졌다. 따라서 파생 변수 3개의 독립 비교 효과는 1.85%p였다.")
section(377,"모델에 따라 달라진 선택")
para(392,"One-Hot은 LR에서 순서형 코드보다 F1이 11.80%p 높았다. 직업이나 국가에 임의의 수치 간격을 강제하지 않고 범주별 계수를 학습할 수 있다. RF에서는 순서형 코드가 One-Hot보다 1.18%p 높았다. 이 실험에서는 인코딩의 우위가 모델에 따라 뒤바뀌었다.")
section(484,"한계")
para(499,"단일 학습·검증·시험 분할에서 얻은 점 추정치다. 근소한 차이에는 표본 변동이 포함될 수 있다. 1994년 조사 자료의 인구 구성과 소득 기준은 현재와 다르다. 행 단위 평가라 표본 가중치를 반영한 모집단 성능으로 일반화하기도 어렵다.")
section(578,"소스 코드와 재현")
link(M,604,"github.com/pnzx/Feature_Engineering/tree/main/submission",CODES)
para(620,"Python 3.12 환경에서 submission 폴더의 README에 따라 의존성을 설치한 뒤 아래 명령을 실행한다. 첫 실행은 고정 체크섬의 공개 CSV를 내려받는다. 결과 CSV에는 10가지 전처리 × 2개 모델 × 3개 분할의 60개 지표 행이 기록된다.")
rect(M,685,R-M,51,SAND)
txt(M+12,704,"python experiment.py",9.5,True)
txt(M+12,725,"python report.py",9.5,True)
link(M,765,"Becker & Kohavi (1996), Adult, UCI Machine Learning Repository · CC BY 4.0",UCI)
end()
c.save()
