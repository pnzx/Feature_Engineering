# Adult Income 특성 공학 비교 실험

제출 보고서의 실행 진입점은 이 폴더의 `experiment.py`다. 원본 파일 기준 UCI 학습 32,561행 중 26,049행을 학습에, 6,512행을 검증에 사용한다. 나머지 공식 시험 16,281행은 분할을 유지한다. 검증 세트의 양성 F1으로 설정을 선택하고 시험에서는 임계값 0.5를 사용한다.

## 실행

Python 3.12에서 저장소를 내려받은 뒤 다음 명령을 실행한다.

```sh
cd submission
python -m pip install -r requirements.txt
python experiment.py
python report.py
```

PDF는 `results/adult_feature_engineering.pdf`에 생성된다. Windows에서는 기본 맑은 고딕을 사용한다. 다른 OS에서는 `python report.py --font /path/to/NanumGothic.ttf --bold /path/to/NanumGothicBold.ttf`와 같이 한글 TrueType 글꼴을 지정한다. `--author`, `--student`, `--output`으로 표기와 출력 경로를 선택할 수 있다.

## 데이터와 구현

- [UCI Adult](https://doi.org/10.24432/C5XW20), Becker & Kohavi (1996), CC BY 4.0. 공개 [CSV 미러](https://github.com/jbrownlee/Datasets/blob/master/adult-all.csv)에서 공백과 타깃 표기가 정리된 원본 순서 자료를 내려받는다. 최초 실행에는 인터넷 연결이 필요하다. 이후에는 로컬 CSV를 사용하며 매번 SHA-256을 확인한다.
- `models.py`에서 L2 로지스틱 회귀와 히스토그램 분할 랜덤 포레스트를 NumPy로 구현했다. `experiment.py`의 사용자 정의 Pipeline은 학습 행에서 적합한 인코더·대체값·스케일·선택 열을 검증·시험에 그대로 적용한다.
- Base는 수치형 6개를 그대로 사용한다. Exp-1~3에서는 파생 변수 3개를 추가한다. Exp-2와 Exp-3은 학습 타깃과의 절대 피어슨 상관 기준 상위 10개 열을 사용한다. 나머지 6개 조건은 단일 요소의 효과와 변수 선택 전후를 비교한다.
- `results/metrics.csv`는 모델·조건·분할별 다섯 지표와 입력 차원을 제공한다. `results/selected.csv`는 상위 10개 열과 선택 점수, `results/importance.csv`는 RF 지니 중요도를 제공한다. PDF의 수치와 그림은 이 파일들과 원본 CSV에서 재현된다. 해석 문장은 이 고정 실험의 결과를 기술한다.
