# Changelog

## 0.22.0 (2026-12-28)
수치 변경 + 호환 추가(파괴적 변경 없음). 사용처가 확인할 것:
- `correct_bdf`(`process_images --preprocess`, `ImageMethod.correct_bdf`, `Preprocess.correct_bdf`)의 7DT 선형성 보정 **기본 함수가 LAST 함수에서 공통 7DT 함수(`'common'`)로 바뀐다**.
  기본 호출(`linearity=True`, `--preprocess`만)로 만든 7DT `GAIN` 2750·1x1 처리 영상의 화소가 0.21.0과도, 0.19.0–0.20.0과도 다르다.
  옛 기본은 이름으로 재현한다: 0.21.0 = `linearity='last'`(CLI `--linearity-function last`), 0.19.0–0.20.0 = `linearity='calibration'`(`--linearity-function calibration`),
  0.18.0 이하 = `linearity=False`(`--no-linearity`). `'last'`·`'calibration'`의 화소·헤더 카드·경고는 0.21.0과 같다.
- 적용 범위가 0.21.0 기본과 다르다: 공통 함수는 카메라 16대(아래 「수치 변경」)에만 적용한다. 그 밖의 카메라(2023–2025 구형 카메라 C30002·C30006·C36666·C30193 등)와
  카메라 ID를 정하지 못한 7DT `GAIN` 2750·1x1 프레임은 0.21.0 기본에서 LAST로 보정되었지만 이제 **다시 보정하지 않는다**
  (`LINCOR = F`, `LINWHY = 'camera <id> not in table'` / `'no camera ID'`, 경고 한 줄(`CAM_ID`가 bias 파일명의 카메라와 다르면 두 줄)). 이 프레임들의 화소는 (같은 master일 때)
  0.18.0 이하·0.19.0–0.20.0 기본 결과와 같고 0.21.0 기본 결과와 다르다.
  0.19.0–0.20.0 기본과 비교하면 보정하는 프레임(같은 16대)은 같고 함수만 바뀐다.
- 입력 헤더에 `LINCOR = T`가 있는 영상은 어느 함수를 요청해도 다시 보정하지 않는다(0.19.0 정책 그대로; 경고 `already applied (LINCOR = T, function <이전 함수>); not applied again`).
  그래서 0.19.0–0.21.0으로 만든 처리 영상을 입력으로 다시 돌리면 이전 함수의 보정이 그대로 남는다. 새 함수로 바꾸려면 **raw에서 다시 처리**한다.
  다른 함수로 만든 영상·사이드카를 섞어 비교·스택·차영상하지 않는다: `LINFUNC`(`common`·`last`·`calibration`)로 가르고, `LINCOR = T`인데 `LINFUNC`가 없으면 0.19.0–0.20.0의 카메라별 표다.
- `Preprocess.correct_bdf`를 직접 부르는 스크립트(`ezphot/analysis`의 7DT 전처리 스크립트 포함, 수정하지 않음)도 다음 실행부터 공통 함수로 보정한다.
- 전처리 없이 이미 처리된 영상에서 시작하는 레시피(`--preprocess` 없는 process_images, stack, dia, forced_photometry, target_photometry, qa, visualize)와
  baseline(`tests/baseline/T05785`·`T10796`, `--preprocess` 없이 만든 요약)은 바뀌지 않는다. 7DT가 아니거나 7DT LOW·2x2인 프레임은 이전처럼 보정하지 않는다.
### 수치 변경
- `Preprocess.correct_bdf`·`ImageMethod.correct_bdf`·`process_image`·`process_images`: `linearity=True`(기본)의 뜻이 LAST 함수 → **공통 7DT 함수**. 보정 자리와 L은 0.19.0과 같다
  (dark 빼기 뒤·flat 나누기 앞, 화소마다 ÷ r(L), L = raw − master bias [ADU], dark 포함, flat 전).
  - 함수: 2026-12-28에 받은 7DT 선형성 함수 표(점 241개, log10 L 0.00–4.80, 0.02 간격; 열 `logL`, `L_adu`, `r`, `r_err`, `basis`)를 패키지 데이터
    `ezphot/methods/data/linearity_function_7DT_20261228.csv`(받은 파일 그대로, sha256 `7ba2162c46bd437f781ef960b180163f7522675ef575ed7f8ea9b30141fb38b3`)로 넣었다.
    코드는 `logL`·`r` 열만 읽고 평활·연장·정규화·재정렬을 하지 않는다. 점 사이는 log10 L에서 직선, L < 1 ADU(0·음수 포함)는 1 ADU 값, 마지막 점(63 096 ADU) 위는 끝값,
    NaN 화소는 NaN 그대로다(0.19.0 카메라별 표와 같은 보간). 프로세스마다 처음 쓸 때 한 번 읽고, sha256이 다르면 `ValueError`, 파일이 없으면 `FileNotFoundError`로
    공통 함수를 적용할 프레임의 `correct_bdf`가 실패한다(레시피에서는 그 영상이 `step='correct_bdf'`). 모든 카메라에 같은 함수이고, 카메라는 적용 여부만 정한다.
  - 적용 조건: 7DT(`telinfo` telescope) and `GAIN == 2750` and binning 1 and 카메라가 16대(CAM_ID 31090, 31091, 31093, 31102, 31116, 31145, 31164, 31165, 31166, 31167,
    31204, 31232, 31234, 31235, 31241, 31243) 가운데 하나. 카메라 = raw `CAM_ID`, 없으면 master bias 파일명의 `_C<id>`(둘 다 있고 다르면 `CAM_ID`, 경고 + `LINBCAM`; 0.19.0과 같다).
    이 16대는 0.19.0 카메라별 표의 카메라와 같은 목록이며, 코드 상수로 따로 둔다(카메라별 표를 읽지 않는다).
  - 값(표에서; 인계 문서 2절): r(1, 10, 25, 50, 100, 200, 300, 500, 1 000, 5 000, 20 000 ADU) = 0.9587, 0.9599, 0.9640, 0.9722, 0.9841, 0.9945, 0.9979, 0.9976, 0.9993, 1.0001, 0.9990.
    그래서 화소 값이 (보정하지 않은 값 대비) L ≤ 1 ADU에서 +4.3 %, 10 ADU +4.2 %, 25 ADU +3.7 %, 50 ADU +2.9 %, 100 ADU +1.6 %, 200 ADU +0.56 %, 300 ADU +0.21 %,
    1 000 ADU +0.07 %, 5 000 ADU −0.01 %, 20 000 ADU +0.10 % 바뀐다(표의 r은 0.9587–1.0001).
  - 이전 기본과 비교(같은 L에서 보정한 화소 값의 비): 0.21.0 LAST 대비(r_LAST(1, 3, 10, 30, 100, 300, 10 000 ADU) = 0.9480, 0.9566, 0.9660, 0.9746, 0.9920, 1.0046, 0.9984는
    0.21.0 항목의 값이며, 격리 검증 V2에서 같은 'last' 코드로 4자리까지 재현했다) 공통 ÷ LAST − 1 = −1.1 % (1 ADU), −0.2 % (3), +0.6 % (10), +0.9 % (30), +0.8 % (100), +0.7 % (300), −0.1 % (10 000 ADU)
    — 3 ADU 아래에서는 공통으로 보정한 값이 더 작고 10–300 ADU에서는 더 크다(300 ADU에서 LAST는 값을 0.46 % 줄이고 공통은 0.21 % 키운다).
    0.19.0–0.20.0 카메라별 표(16대 가운데 값 r(10, 32, 100, 1 000 ADU) = 0.914, 0.956, 0.991, 0.997; 인계 문서 2절) 대비 공통 ÷ 카메라별 − 1 = −4.8 %, −1.1 %, +0.7 %, −0.2 %
    — 약 50 ADU 아래에서는 훨씬 덜, 100 ADU에서는 조금 더 고친다. 카메라별로는(패키지의 카메라별 표와 새 표의 같은 격자점에서 계산)
    3.16 / 10 / 31.6 / 100 / 1 000 ADU에서 −13.6…−3.8 / −8.7…−2.1 / −3.6…+0.6 / −0.5…+1.6 / −0.3…−0.1 %이고, 31.6 ADU 아래에서 차이가 가장 큰 카메라는 31145, 가장 작은 카메라는 31090이다.
  - 근거(함수를 만든 쪽의 인계 문서 `LINEARITY_FUNCTION_HANDOVER_20261228.md` 3–5·7절과 검수 h7 요약. 검수 h7(조건부 통과) 뒤 문장을 고친 판이며 표·기준 코드·시험값은 처음 받은 것과 같다.
    아래 숫자는 모두 그쪽 계산이고 ezphot 실행 결과가 아니다):
    - 측정: 100 s 과학 영상 안의 뜨거운 화소(암전류가 일정한 화소)의 신호가 하늘 밝기에 따라 달라지는 정도로 함수의 휘어짐을 구했다. 영상 919장, 카메라 13대, master dark 163개
      (이 가운데 하늘이 2배 이상 다른 영상을 가진 master 50개(414장)가 정보의 약 90 %; 같은 master dark를 쓴 영상끼리만 비교, bias·dark에서 흔들림이 큰 화소(RTN 포함) 제외).
      16대 가운데 31102·31164·31234는 자료가 없어 재지 못했고 별로도 확인하지 못했다(같은 함수를 적용한다).
      잰 13대는 서로 오차 안에서 같다(배율 0.78–1.28, 흩어짐 0.15, 평균 오차 0.20). 약 20 % 차이는 배제하지 못한다.
    - 식(참고): r(L) = 1 − 0.0413 ÷ (1 + (L ÷ 76.2)^1.711) + 0.346 × w(L) ÷ L, w = LAST 곡선(Ofek et al. 2023, 같은 IMX455 센서)의 147 ADU 위 굴곡(0.06 dex로 매끈하게 함).
      ezphot은 식을 다시 계산하지 않고 표를 그대로 쓴다.
    - 크기는 재지 않고 정했다: 뜨거운 화소로는 휘어짐만 정해져, 전체 크기는 0 ADU와 높은 ADU에서 손실이 없다는 가정으로 정했다. 표의 `basis` 열에서 25–700 ADU `measured`는
      휘어짐을 잰 구간이라는 뜻이고 r의 크기는 식이 정한다. 25 ADU 아래는 `formula_only`(식을 이은 값), 700 ADU 위는 `LAST_shape`(LAST 모양을 줄여 쓴 값).
      식과 자료를 달리하면 손실은 25 ADU에서 2.4–5.3 %, 100 ADU에서 1.25–2.0 %로 달라지고(표는 3.6 %, 1.6 %), 아래 별 확인의 하늘 0–30 ADU 값은 +3.8…+6.1(600 nm 미만),
      +5.5…+8.1 mmag(600–724 nm)로 움직인다. `r_err`(코드는 읽지 않음)는 같은 식 안의 통계 오차뿐이라 이 가정의 오차가 없고, 25 ADU 근처(0.34 %)는 작게 잡혀 있으며(약 0.5–0.6 %),
      3 162 ADU부터 빈 칸이다.
    - 700 ADU 위의 굴곡: 함수를 만든 쪽의 자료는 오히려 굴곡이 없는 쪽을 가리키지만(세기 −0.14 ± 0.19, 표는 0.346) 빼도 별 영향이 0.9 mmag 이하라 표를 그대로 두었다.
      ezphot도 받은 표를 그대로 쓴다.
    - 램프로 잰 응답과의 비교: 30–720 ADU에서 직선 하나(상수 + 기울기)를 풀어 주면 모양이 rms 0.09 %로 같고 상수 0.7 ADU가 남는다(램프 값은 그림에서 읽은 것, 카메라·방법 모름).
      이 상수는 평균 수준에 적용하면 배경과 함께 없어지지만 ezphot처럼 화소마다 적용하고 1 ADU에서 자르면, 하늘 30 ADU 미만에서 어두운 별(G 16–17)을 +1.3(600 nm 미만),
      +1.4(600–724 nm), +4.8 mmag(725 nm 이상) 바꾼다. 하늘 30 ADU 이상에서는 0.3 mmag 이하다.
    - 별 확인(G 16–17과 13–14 별의 밝기 차이, 카탈로그 − 측정, mmag, + = 어두운 별이 더 밝게 측정됨; 하늘 0–30 / 30–60 / 60–120 / 120–250 ADU), 이 표를 화소마다 적용(ezphot과 같은 방식, 그쪽 계산):
      600 nm 미만 보정 없음 −1.6 / +2.2 / +7.8 / +10.0 → +5.2 / +6.0 / +6.7 / +7.3, 600–724 nm −3.6 / +1.2 / +10.2 / +11.5 → +6.8 / +6.3 / +9.7 / +8.1.
      (참고: 평균 수준에 적용하면 +5.1 / +5.2 / +6.2 / +6.9, +7.6 / +6.4 / +9.1 / +7.4. 0.21.0 기본인 LAST 함수를 화소마다 적용하면 +0.2 / +1.2 / +2.1 / +5.3, +0.6 / −0.3 / +2.9 / +3.9.)
      하늘 밝기에 따른 차이는 크게 줄지만 **모든 하늘에서 +5…+10 mmag이 공통으로 남는다**. 이 표로는 없어지지 않으며 원인은 정해지지 않았다.
      재지 못한 1 000–10 000 ADU에서 r이 0.3 %만 달라도 모든 하늘의 값이 약 ±1.7 mmag 함께 움직이므로 선형성 몫이 섞여 있을 수 있다. 725 nm 이상 필터에서는 하늘에 따른 차이가 남는다.
    - LAST 함수와 비교: LAST는 카탈로그(Gaia DR4 합성등급)에 대한 등급 추세가 더 작지만 이 카메라들의 뜨거운 화소와 맞지 않는다(χ² LAST 8 529, 보정 없음 8 127, 이 표 6 758).
      하늘에 따른 차이(60–250 빼기 0–30 ADU; 검수 h7 3절)는 600 nm 미만에서 이 표가 더 작고(+1.9 ± 0.6, LAST +4.0 ± 0.6) 600–724 nm는 같다. 카탈로그 자체에도 등급 추세가 있어
      추세의 크기만으로 함수를 고를 수는 없다. **기본값이 LAST에서 이 표로 바뀌므로 카탈로그에 대한 등급 추세는 0.21.0 기본보다 커진다.**
    - 30 s와 100 s 영상의 별 비교: 필요한 보정이 이 방식의 앞선 함수보다 1.12 ± 0.10배였고 모양이 맞지 않는 부분이 있었다(5σ). 그래서 이 함수는 별빛으로 확인된 것이 아니고,
      100 s 영상의 어두운 하늘 보정량은 정해지지 않았다. 이 표는 하늘 0–30 ADU의 어두운 별을 +6.8(600 nm 미만), +10.4 mmag(600–724 nm) 올리는데(위 별 확인의 −1.6 → +5.2,
      −3.6 → +6.8), 30 s 비교에 더 맞는 모양으로는 +3.0, +5.1이다.
    - 평균 수준에서 잰 함수를 잡음 섞인 화소마다 적용하는 차이: G 16–17에서 725 nm 미만 최대 0.9, 725 nm 이상 1.1 mmag, G 17–17.5에서 최대 1.6 mmag.
    - 검수(h7)가 확인하지 못한 것: 뜨거운 화소와 빛을 받은 화소의 응답이 같은지, G 17.5보다 어두운 별, 겹친 영상, ePSF 측광.
  - 영향 크기(`correct_bdf` 경로 실측; 앞 수치 = 보정 없음 대비, 괄호 = 0.21.0 기본 LAST 대비; 하늘 L = 프레임 전체 median(raw − bias), S/N 구간 = 보정 없음 실행 기준).
    격리 검증: 실제 7DT raw 10장(16대 가운데 카메라 7대의 9장 + 표 밖 C30006 1장), i·m600–m875, 100 s, 같은 master, `process_images --preprocess`, 배경 10σ, 10″ = `*_APER_3`.
    - 화소: 보정 없음 대비 정확히 ÷ r(L)(상대 차 ≤ 1.7e-7, NaN·0 유지). 표 밖 카메라 프레임은 보정 없음과 바이트까지 같다.
    - 하늘 10–14 ADU(4장, m825·m875): SKYSIG +3.7…+4.0 %(+0.85…+1.0 %), ZP_APER_3 +4.8…+8.5 mmag(+3.4…+5.7), UL5SKY_APER_3 0.030–0.032 mag 얕아짐(0.001–0.005),
      10″ 등급 S/N 5–10 별 −22…−24 mmag(−3.5…−5.8), S/N 100–300 별 +1.9…+6.0 mmag(+1.4…+4.0).
    - 하늘 20–28 ADU(4장, m675·m700·m775): SKYSIG +2.7…+3.3 %(+0.75…+1.0 %), ZP +2.4…+3.4 mmag(+2.0…+2.7), UL5SKY 0.024–0.029 mag 얕아짐(0.005–0.007),
      S/N 5–10 −13…−22 mmag(−5.7…−6.3), S/N 100–300 +0.8…+1.8(+0.5…+0.9).
    - 하늘 142 ADU(1장, i): SKYSIG −0.45 %(+1.2 %), ZP −1.1 mmag(−0.9), UL5SKY 0.005 mag 깊어짐(0.013 얕아짐), S/N 5–10 +4.9 mmag(−9.5).
    - 표 밖 카메라(C30006, 하늘 34 ADU, m600): 보정 없음과 같다. 0.21.0 대비 SKYSIG −1.7 %, ZP +0.9 mmag, UL5SKY 0.018 mag 깊어짐, S/N 5–10 +9.4 mmag.
    - SKYSIG는 1/r배가 아니라 하늘 L에서의 d(L/r)/dL배로 바뀐다(9장 모두 표에서 계산한 값과 0.1 % 안). 표에서 계산하면 d(L/r)/dL는 하늘 약 90–320 ADU에서 1보다 작아
      (최소 약 0.993, 180–200 ADU) SKYSIG가 줄고 하늘 위 어두운 천체가 어두워진다(실측은 142 ADU 1장). 320–640 ADU에서는 SKYSIG가 최대 +0.4 % 늘고, 그 위는 0.3 % 안이다.
    - UL5SKY가 얕아지는 것은 S/N 손실이 아니다. 하늘 근처의 신호와 잡음이 같은 배율로 커지고 ZP는 덜 커져서, 같은 5σ flux가 더 밝은 등급이 된다.
    - 어두운 별 빼기 밝은 별(S/N 10–30 빼기 100–300): 보정 없음 대비 하늘 10–14 ADU −17…−25 mmag, 20–28 ADU −8…−19, 142 ADU +3.1. 0.21.0 대비 −6.3…−7.5
      (하늘 10–28 ADU, seeing 1.5–3.3″에서 거의 일정), 142 ADU −4.5. 보정 없음 대비 크기는 하늘과 seeing에 따라 달라진다.
    - 시간: `correct_bdf` 장당 약 3.2 s(보정 없음 1.0 s, LAST 2.2 s). process_images 10장 CPU(user+sys) 합 기준 장당 +1.9 s(보정 없음 대비), +0.4 s(LAST 대비). 최대 RSS 같다(2.54 GB).
    - 한계: 10장(표 안 카메라 7대 9장 + 표 밖 1장), 필터 7종(600 nm 미만과 g·r 없음), 100 s 단일 노출. 하늘 30–120 ADU의 표 안 카메라 프레임은 없다. 보정 선택지 사이의 상대 비교이며 카탈로그 대비
      절대 검증이 아니다. 별이 적은 프레임에서는 SEEING·n_ref·ZPERR가 별 선택(CLASS_STAR, 3σ clip)의 흔들림으로 보정과 무관하게 최대 0.17″, 12개, 0.0025까지 움직였다.
### 추가
- `linearity` 값 `'common'`(`Preprocess.correct_bdf`, `ImageMethod.correct_bdf`, `process_image`, `process_images`; `True`와 같다). 허용 값은 `True`·`False`·`'common'`·`'last'`·`'calibration'`
  (numpy bool은 bool로 받음)이고 그 밖은 0.21.0처럼 `ValueError`다. 오류 문구에 `'common'`이 들어간다: `linearity must be True, False, 'common', 'last' or 'calibration', not …`.
- 문자열 `'common'`을 넘기는 사용처는 ezphot ≥ 0.22.0을 요구할 것: 0.21.0은 `ValueError`, 0.19.0–0.20.0은 문자열을 참으로 읽어 조용히 카메라별 함수가 된다.
- CLI `process_images --linearity-function {common,last,calibration}`(`--preprocess`와 함께), 기본 `common`(이전 기본 `last`). `--no-linearity`가 우선하는 것과 summary CSV 열·종료 코드는 그대로다.
  `RECIPES_CONTRACT.md` 갱신.
- 헤더: 공통 함수로 보정하면 `LINCOR = T`, `LINCAM`·`LINSRC`(`'CAM_ID'` 또는 `'BIASPATH'`), `LINBCAM`(`CAM_ID`와 bias 파일명의 카메라가 다를 때만), `LINFUNC = 'common'`,
  `LINTAB` = 표 sha256 `7ba2162c…fb38b3`. 보정하지 않으면 `LINCOR = F`와 `LINWHY`(`no camera ID`, 또는 `LINCAM`·`LINSRC`와 함께 `camera <id> not in table`).
  보정하지 않을 때의 경고 문구는 `'calibration'`과 같고, `CAM_ID`가 bias 파일명의 카메라와 다를 때는 `'last'`처럼 두 카메라만 알린다("linearity function of … used" 없음).
- `MANIFEST.in`에 새 표 CSV 한 줄(sdist·wheel에 포함). `'last'`·`'calibration'`이 쓰는 CSV 두 개는 그대로 남는다.
### 사용처가 확인할 것
- 깊이 기준(`UL5SKY_*`, `qa --depth-min`)과 검출 수는 이전 기본 결과(0.21.0 LAST, 0.19.0–0.20.0 카메라별)와 다시 비교해야 한다(「영향 크기」 참고).
- 카탈로그에 대한 등급 추세(어두운 별 − 밝은 별)는 0.21.0 기본(LAST)보다 커진다(「근거」의 LAST 함수와 비교). 카탈로그 자체에도 추세가 있어 크기만으로 판단할 수 없으므로,
  추세를 쓰는 분석은 함수(`LINFUNC`)를 밝히고 0.21.0 결과와 나란히 본다.
- 보정 크기는 재지 않고 정한 값이며 별빛으로 확인되지 않았다: 손실은 25 ADU에서 2.4–5.3 %, 100 ADU에서 1.25–2.0 % 범위로 불확실하고, 100 s 어두운 하늘의 어두운 별 보정량
  (이 표 +6.8 / +10.4 mmag, 30 s 비교에 맞는 모양 +3.0 / +5.1)은 정해지지 않았다. 어두운 하늘 어두운 별의 절대 등급에는 이만큼의 계통 불확실성이 있다.
- 0.21.0에서 LAST로 보정되던 16대 밖 카메라·카메라 ID 없는 프레임을 계속 보정하려면 `linearity='last'`를 명시해야 한다. 공통 함수는 그 카메라들에 측정 근거가 없어 적용하지 않는다.
- 잡음 모형과 visualize "raw (rebuilt)" 그림의 한계는 0.19.0 「사용처가 확인할 것」 그대로다. 다만 잡음(SKYSIG)은 1/r배가 아니라 하늘 L에서의 d(L/r)/dL배로 바뀐다
  (하늘 10–14 ADU +3.7–4.0 %, 142 ADU −0.45 %; 「영향 크기」).

## 0.21.0 (2026-12-28)
수치 변경 + 호환 추가 + 작은 파괴적 변경 1건. 사용처가 확인할 것:
- `correct_bdf`(`process_images --preprocess`, `ImageMethod.correct_bdf`, `Preprocess.correct_bdf`)의 7DT 선형성 보정 **기본 함수가 카메라별 표에서 LAST 함수로 바뀐다**.
  기본 호출(`linearity=True`, `--preprocess`만)로 만든 7DT `GAIN` 2750·1x1 처리 영상의 화소가 0.19.0–0.20.0과 다르다. 0.19.0–0.20.0 결과는 `linearity='calibration'`(CLI `--linearity-function calibration`),
  0.18.0 이하 결과는 지금처럼 `linearity=False`(`--no-linearity`)다.
- 0.19.0–0.20.0에서 보정되지 않던 7DT `GAIN` 2750·1x1 프레임 — 카메라가 표에 없는 구형 카메라(2023–2025 C30002·C30006·C36666·C30193 등)와 카메라 ID를 정하지 못한 프레임 — 이
  기본 호출에서 **처음으로 보정된다**(`LINCOR = T`, `LINFUNC = 'last'`). 이 프레임들은 0.18.0 이하·0.19.0·0.20.0 어느 판의 기본 결과와도 다르다.
  이 프레임들에 대한 측광 근거는 없다(아래 「수치 변경」의 근거).
- `Preprocess.correct_bdf`를 직접 부르는 스크립트(`ezphot/analysis`의 7DT 전처리 스크립트 포함, 수정하지 않음)도 다음 실행부터 LAST로 보정한다.
- 입력 헤더에 `LINCOR = T`가 있는 영상은 어느 함수를 요청해도 다시 보정하지 않는다(0.19.0 정책 그대로). 그래서 0.19.0–0.20.0으로 이미 만든 처리 영상을 입력으로 다시 돌리면
  카메라별 보정이 그대로 남는다. 두 함수로 만든 영상·사이드카를 섞어 비교·스택·차영상하지 않는다: `LINFUNC`로 가르고, `LINCOR = T`인데 `LINFUNC`가 없으면
  0.19.0–0.20.0의 카메라별 표(`LINTAB = e065e390…c9e6`)다.
- 전처리 없이 이미 처리된 영상에서 시작하는 레시피(`--preprocess` 없는 process_images, stack, dia, forced_photometry, target_photometry, qa, visualize)와
  baseline(`tests/baseline/T05785`·`T10796`, `--preprocess` 없이 만든 요약)은 바뀌지 않는다. 7DT가 아니거나 7DT LOW·2x2인 프레임은 이전처럼 보정하지 않는다.
### 파괴적
- `linearity` 인자(`Preprocess.correct_bdf`, `ImageMethod.correct_bdf`, `process_image`, `process_images`): `True`·`False`·`'last'`·`'calibration'` 밖의 값
  (`None`, `0`·`1`, `''`, 다른 문자열)은 `ValueError`다(레시피에서는 그 영상이 `step='correct_bdf'`로 실패). 0.19.0–0.20.0은 참·거짓으로만 읽어 `None`·`0`이 끔, `1`이 켬이었다.
  numpy bool은 bool로 받는다. deprecation 기간 없이 바로 바꾼다: `None`을 끔이나 기본으로 조용히 해석하지 않기 위해서다.
### 수치 변경
- `Preprocess.correct_bdf`·`ImageMethod.correct_bdf`·`process_image`·`process_images`: `linearity=True`(기본)의 뜻이 카메라별 표 → **LAST 함수**. 보정 자리와 L은 0.19.0과 같다
  (dark 빼기 뒤·flat 나누기 앞, 화소마다 ÷ r(L), L = raw − master bias [ADU], dark 포함, flat 전).
  - LAST 함수: Calibration이 디지털화한 Ofek et al. 2023(LAST) Fig. 12의 점 172개(L 25.7–55 726 ADU, 같은 L에 다른 값이 있는 점 47쌍)를 패키지 데이터
    `ezphot/methods/data/last_fig12_digitized.csv`(원자료 그대로, sha256 `bcaab4b3b25b5c8ce9d98d0b34ade1d405a6bfdea58cd255b587a0610a260c7f`)로 넣고, 코드에서
    파일 순서(L 오름차순, 같은 L은 파일 순서)로 Savitzky–Golay 1차·길이 5 평활(점마다 앞뒤 5점의 직선, 양 끝 두 점은 안쪽 5점) → log10 L에서 직선 보간,
    마지막 점 위는 끝값, 첫 점(25.7 ADU) 아래는 처음 두 평활 점의 log10 L 기울기로 직선 연장, L < 1 ADU(0·음수 포함)는 1 ADU 값, NaN은 NaN →
    1 000–5 000 ADU 로그 간격 30점 평균이 1이 되게 나눈다(정규화 상수 1.00157; 상수 몫은 ZP로 들어간다). 프로세스마다 처음 쓸 때 한 번 읽고, sha256이 다르면 `ValueError`(그 프레임의 `correct_bdf` 실패)다.
    모든 카메라에 같은 함수다. 카메라 교정 자료가 아니라 다른 망원경(LAST) 검출기의 함수를 쓴다는 점에 유의한다.
  - 값: r_LAST(1, 3, 10, 30, 100, 300, 10 000 ADU) = 0.9480, 0.9566, 0.9660, 0.9746, 0.9920, 1.0046, 0.9984. 그래서 화소 값이 (보정하지 않은 값 대비) L ≤ 1 ADU에서 +5.5 %, 3 ADU +4.5 %, 10 ADU +3.5 %,
    30 ADU +2.6 %, 100 ADU +0.8 %, 300 ADU −0.5 %, 10 000 ADU +0.2 % 바뀐다. 0.19.0–0.20.0 카메라별 표(r(3.16) 0.83–0.92, r(10) 0.88–0.94, r(100) 0.98–1.00)보다
    어두운 쪽 보정이 작고 완만하며, 50–300 ADU에서 덜 가파르게 오른다.
  - 적용 조건: 7DT(`telinfo` telescope) and `GAIN == 2750` and binning 1 — 0.19.0 조건에서 "카메라가 표에 있음"을 뺐다. 카메라 ID가 없어도 보정한다.
  - 근거(분석, 이 변경 전; ezphot 실행 아님): 7DT 단일 프레임 236장, 10″ 개구, 배경 10σ. G 16.5–17.5 고립 별(30″ 고립·Gaia G 기준)의 ZP − 영상 ZP를 하늘 준위
    < 10 / 10–15 / 15–25 / 25–40 / 40–100 / ≥ 100 ADU 구간별로 보면 보정 안 함 −18 / −19 / −10 / −5 / +0.5 / +4, 0.19.0 카메라별 함수 +17 / −1 / −3 / −6 / −10 / +1,
    LAST +2 / −5 / 0 / +1 / −4 / +1 mmag이고, 영상 사이 흩어짐(pull σ)은 카메라별 1.45 → LAST 1.27이다. 밝은 별 ZP 산포는 두 함수가 같다(ZP 기준성 σ 카메라별 19.5, LAST 19.8 mmag).
    LAST 값은 다시 측광하지 않고 두 함수의 화소별 차이 영상으로 예측했다(같은 방법으로 카메라별 함수의 결과를 예측하면 실측과 하늘 구간 평균 1 mmag 안).
    카메라별 함수의 하늘 < 10 ADU 과보정(+17)과 25–100 ADU의 −6…−10이 LAST에서 거의 없어지고, 하늘 10–15 ADU에서 −5(파랑 필터 제외 −8) mmag가 남는다.
    하늘 < 10 ADU 구간은 9장(그중 8장이 파랑 필터)이라 그 크기가 불확실하다.
    근거 분석의 카메라는 C31xxx뿐이라 구형 카메라 프레임은 들어 있지 않다(구형 카메라는 V3a 1장으로 화소 변화만 확인).
  - 영향 크기(`correct_bdf` 경로 실측): 0.21.0만으로는 격리 검증하지 않았다(바로 다음 0.22.0에서 기본 함수가 다시 바뀌어, 함수 선택·적용 경로는 0.22.0 검증에서 함께 본다).
### 추가
- `linearity` 인자(`Preprocess.correct_bdf`, `ImageMethod.correct_bdf`, `process_image`, `process_images`)가 문자열도 받는다: `True`·`'last'` = LAST, `'calibration'` = 0.19.0–0.20.0의
  카메라별 표(적용 조건·카메라 결정·경고·헤더 카드가 0.20.0과 같고 `LINFUNC = 'calibration'`만 더 붙는다(`LINCOR = T` 입력 경고 문구는 아래처럼 바뀜); 화소는 0.20.0 기본과 같다), `False` = 끔.
  그 밖의 값은 `ValueError`(위 「파괴적」).
- 문자열 값을 넘기는 사용처는 ezphot ≥ 0.21.0을 요구할 것: 0.21.0 미만(0.19.0–0.20.0)은 문자열을 참으로 읽으므로 `'last'`가 조용히 카메라별 함수가 된다.
- CLI `process_images --linearity-function {last,calibration}`(`--preprocess`와 함께, 기본 `last`). `--no-linearity`를 함께 주면 끔이 우선한다. summary CSV 열·종료 코드는 그대로다. `RECIPES_CONTRACT.md` 갱신.
- 처리 영상 헤더 `LINFUNC`(`'last'` 또는 `'calibration'`, 보정했을 때만). `LINTAB` = 쓴 함수 파일의 sha256(LAST는 위 CSV의 `bcaab4b3…0c7f`, 카메라별은 이전처럼 `e065e390…c9e6`).
  LAST에서 `LINCAM`·`LINSRC`·`LINBCAM`은 카메라를 정했을 때만 정보로 붙고(함수 선택에는 쓰지 않는다), `LINWHY`의 `no camera ID`·`camera <id> not in table`은 나오지 않는다.
  이번 실행이 쓰지 않는 `LINFUNC`가 입력 헤더에 있으면 다른 `LIN*`처럼 지운다.
- 경고 문구: `LINCOR = T` 입력의 경고에 이전에 쓴 함수를 적는다(`LINFUNC`, 없으면 `LINTAB`이 카메라별 표면 `calibration`). LAST에서 `CAM_ID`가 master bias 파일명의 카메라와 다르면
  "linearity function of … used" 없이 두 카메라만 알린다(master가 다른 카메라 것일 수 있다는 경고).
- `MANIFEST.in`에 LAST CSV 한 줄(sdist·wheel에 포함).
### 사용처가 확인할 것
- 잡음 모형과 visualize "raw (rebuilt)" 그림의 한계는 0.19.0 「사용처가 확인할 것」 그대로다(크기는 r 수준에 비례하므로 LAST에서 더 작다).
- 깊이 기준(`UL5SKY_*`, `qa --depth-min`)과 검출 수는 0.19.0–0.20.0 기본 결과와 다시 비교해야 한다(영향 크기 참고).

## 0.20.0 (2026-12-19)
파괴적 + 수치 변경. 사용처가 확인할 것:
- master bias·dark·flat을 직접 넘기지 않는 보정은 이제 master 목록 `CALIBDATA_MASTERDIR/summary.ascii_fixed_width` 대신 **마스터 고르기 표**(JSON, 아래 「추가」)에서 master를 고른다.
  해당 경로: `ImageMethod.correct_bdf`·`correct_bias`·`correct_dark`·`correct_flat`·`get_masterframe`, `Preprocess.get_masterframe_from_image`, `process_images --preprocess`,
  전파 오차 맵(`calculate_bkgrms_from_propagation`·`calculate_errormap_from_propagation`), `Preprocess.generate_masterframe`이 묶음에 bias나 100 s dark가 없을 때 가져오는 기존 master.
  ezphot은 이 summary를 더 이상 읽지도 쓰지도 않는다(파일은 지우지 않는다). 선택 옵션이 아니라 기본 동작이고, summary로 돌아가는 길은 없다.
- 설정 키가 없으면 오류: 실제 `~/ezphot/config/common/calibdata.config`에 `CALIBDATA_MASTERMAP`가 없으면(ezphot은 config 폴더가 없을 때만 패키지 기본을 복사하므로 이 버전 전에 만든 config에는 없다)
  표를 써야 하는 호출이 `ValueError: No master map: set CALIBDATA_MASTERMAP in <config>/common/calibdata.config or …`로 실패한다
  (`…` = 그 호출이 받는 대안: `pass master_map=<path>`, `pass the masters (bias_image=, …)`; 오차 맵·`generate_masterframe`은 `mbias=` 등).
  배포할 때 그 파일에 키 한 줄(표 JSON의 절대 경로)을 넣거나 `master_map=`·`--master-map`을 준다. 키가 없을 때 대신 쓰는 경로는 없다.
  새로 만드는 config와, 망원경 등록 때 다시 쓰는 `calibdata.config`에는 이 서버의 운영 표 경로가 들어간다(아래 「추가」의 설정 키).
  설정 파일은 프로세스마다 한 번 읽으므로(0.12.3), 키를 넣은 뒤 이미 돌고 있는 프로세스는 다시 시작해야 한다.
  처음 쓰는 telkey를 등록하면 `calibdata.config`를 기본값으로 다시 쓰는 것은 예전과 같아서, 이 키를 다른 경로로 바꿔 두었어도 그때 운영 표 경로로 돌아간다.
- 표에 없는 영상은 master를 직접 넘겨야만 보정된다: 표에 없는 망원경(7DT01–16 밖; 예전 summary에 master가 등록돼 있어도 쓰지 않는다), 7DT LOW(`GAIN` 0·1)와 2x2 등 `GAIN` 2750·1x1이 아닌 영상,
  헤더 `CCD-TEMP`가 없거나 −10 ± 2 ℃ 밖인 영상, 표에 flat 목록이 없는 필터, 표의 제외 구간. 이런 영상은 `MasterMapError`(status `excluded`)로 멈춘다.
  다만 헤더에 `DATE-OBS`가 없는 영상은 (표에 없는 망원경이어도) `MasterMapError`가 아니라 `ValueError`(`… no DATE-OBS in the header …`)로 멈춘다 — `except MasterMapError`로는 잡히지 않는다.
  `waiting`(표가 아직 정하지 않은 구간)은 표가 갱신된 뒤 다시 처리할 대상이다. 표는 그 밤부터 7일 뒤까지의 master 가운데 가장 가까운 것을 고르므로,
  표의 `last_master_night`에서 7일 안쪽 밤의 배정은 다음 갱신에서 바뀔 수 있다(다시 처리할지는 사용처가 정한다; 헤더 `MMAPMD5`로 어느 판인지 안다).
- `get_masterframe` 반환 형태: `(영상, 표)` 묶음 → `MasterImage` 하나. `get_masterframe(...)[0]`과 `max_days=`를 쓰는 호출은 고쳐야 한다
  (`[0]`은 `TypeError: 'MasterImage' object is not subscriptable`, `max_days=`는 `TypeError: … unexpected keyword argument 'max_days'`).
  못 찾으면 `None`·`(None, None)` 대신 `MasterMapError`를 낸다 — `is None` 검사로는 더 이상 걸러지지 않는다.
- `MasterMapError`(`ValueError`의 하위, `from ezphot.methods import MasterMapError`): 속성 `status`(`'excluded'`·`'waiting'`·`'error'`), `reasons`(표의 이유 목록), `kind`(찾지 못한 master 종류).
  master를 골라 쓰는 호출자는 이 예외를 잡아 처리한다.
- 표는 파일이 바뀌면 다시 읽는다(요청 단계의 "프로세스마다 한 번 읽기"와 다르다): 경로마다, 읽기 전에 잰 파일 상태(inode·크기·mtime_ns)가 바뀌면 다음 호출에서 다시 읽는다.
  그래서 오래 도는 프로세스도 다시 시작하지 않고 갱신된 표를 쓰고, 한 실행 도중 표가 바뀌면 앞뒤 영상이 다른 판으로 처리될 수 있다(영상마다 헤더 `MMAPMD5`로 가른다).
- 고르는 master가 바뀐다(아래 「수치 변경」). 0.19.0 이하로 처리한 영상과 비교·스택할 때는 헤더 `BIASPATH`·`DARKPATH`·`FLATPATH`로 같은 master인지 확인한다.
- 전파 오차 맵은 master를 넘기지 않으면 처리 영상 헤더의 `BIASPATH`·`DARKPATH`·`FLATPATH`가 아니라 계산할 때의 표가 고른 master를 쓴다(예전 summary 검색도 헤더를 보지 않았다).
  표의 배정이 바뀐 뒤 계산하면 보정에 쓴 master와 다를 수 있다.
- `ezphot/analysis/`의 분석 스크립트(기록용, 고치지 않음) 다수가 `get_masterframe_from_image(…, max_days=…)[0]`이나 `MasterImage.register()`를 써서 이 버전에서 실패한다.
  `docs/example`의 노트북 예제도 옛 호출이다.
### 파괴적
- `ImageMethod.get_masterframe(imagetyp, *, master_map=None)`: 인자 `max_days`·`dark_exptime_fallback` 삭제(넘기면 `TypeError`; 위치 인자로 넘겨도 `TypeError`). 반환 `MasterImage` 하나(이전 `(MasterImage 또는 None, Table 또는 None)`),
  표의 상태가 `ok`가 아니면 `MasterMapError`. `imagetyp`은 BIAS·DARK·FLAT(대소문자 무관).
- `Preprocess.get_masterframe_from_image(target_img, imagetyp='BIAS', *, master_map=None)`: 인자 `max_days`·`**kwargs` 삭제(`get_masterframe_from_image(img, 'BIAS', 30)`처럼 위치로 넘겨도 `TypeError`). 반환·예외는 위와 같다.
- `Preprocess.get_masterframe(observatory, telkey, telname, imagetyp, obsdate, exptime, filter_, max_days, verbose, dark_exptime_fallback)` 삭제(summary 검색 자체), 인스턴스 속성 `_cached_masterframe_tbl`도.
- `ImageMethod.correct_bdf(bias_image=None, dark_image=None, flat_image=None, save=False, verbose=True, *, linearity=True, master_map=None)`:
  인자 `dark_exptime_fallback`·`master_max_days` 삭제(넘기면 `TypeError`). `linearity`와 새 `master_map`은 키워드 전용이라, 6번째 이후를 위치로 넘기면
  (이전 `dark_exptime_fallback` 자리) 다른 인자에 묶이지 않고 `TypeError`가 난다. 0.19.0에서 `linearity`를 위치로 넘기려면 없앤 인자도 위치로 넘겨야 했으므로 따로 깨지는 호출은 없다.
- `recipes.process_image(…, clear=True, bkgrms=None, *, linearity=True, master_map=None)`·`process_images(…, verbose=True, *, linearity=True, master_map=None)`:
  인자 `dark_exptime_fallback`·`master_max_days` 삭제(넘기면 `TypeError`), 새 `master_map`. `linearity`·`master_map`은 키워드 전용이라 옛 자리
  (`process_image` 10번째, `process_images` 11번째 이후)에 위치로 넘기면 `TypeError`.
  CLI `--dark-fallback`·`--master-max-days` 삭제(넘기면 argparse 오류, 종료 코드 2).
- `MasterImage.register()`·`deregister()` 삭제(summary 쓰기). 표는 이 패키지가 만들지 않으므로 대신할 메서드는 없다.
- master가 없을 때의 오류: `correct_bdf`의 `AttributeError: 'NoneType' object has no attribute 'data'`(또는 `ValueError: … Required … frame is missing.`),
  `correct_bias`·`correct_dark`·`correct_flat`의 묶음 관련 오류, 오차 맵의 `ValueError: … required calibration frames are missing.`가 모두 `MasterMapError`가 된다.
- deprecation 없이 지운 이유: summary를 버리기로 했으므로, 인자를 남기면 받아들여지기만 하고 효과가 없어 기간 검색이 계속된다고 오해할 수 있다.
### 수치 변경
- 고르는 master: summary 검색(망원경 이름으로 가장 가까운 그룹 전체, 그룹이 없으면 `max_days` 안; 카메라를 보지 않음) → 표가 그 밤에 정해 둔 master.
  표의 규칙(표를 만드는 쪽의 규칙, 이 패키지는 찾기만 한다): 그 밤 그 망원경에 달린 카메라의 master만, master 헤더 SANITY 참, master `CCD-TEMP` −10 ± 2 ℃,
  그 밤부터 7일 뒤까지 가운데 가장 가까운 것(없으면 가장 가까운 뒤의 것), flat은 flat 기간 안(없으면 기간 밖에서 빌리고 `FLATFLAG = 'outside period'`).
  헤더 `CAM_ID`가 표의 카메라와 다르면 보정하지 않는다(`error`). 그래서 같은 raw에서 `BIASPATH`·`DARKPATH`·`FLATPATH`가 바뀔 수 있고, 처리 영상 화소와 그 하류
  (`.bkgmap`·`.bkgrms`·검출·측광·ZP·깊이)가 따라 바뀐다. 같은 세 master를 직접 넘기면 화소는 0.19.0과 같다(`_correct_bdf`·선형성 코드는 그대로다).
  근거(2026-11-30 밤 7DT 768장, 7개 타일): 이 버전은 768장 모두 표의 master로 보정했다(실패 0, 고른 master = 표 조회 결과; bias·dark는 같은 밤, flat은 같은 밤이나 다음 밤,
  카메라가 헤더 `CAM_ID`와 같다). summary 검색을 같은 규칙으로 옮긴 재현(ezphot 실행 아님)과 비교하면, 이 영상을 처리할 때 쓰인 summary(11-26 상태)로는 768장 모두 bias·dark가 다른 master였다:
  7DT08 48장(r·m450)은 이전 카메라(C31232)의 24일 전 밤(2026-11-06; 영상과 시각 차 23.5–23.9일) master, 나머지 720장은 같은 카메라의 6일 전 밤(2026-11-24; 5.6–5.9일) master.
  flat은 72장(7DT03 m561·m575, 7DT08 m450 각 24장)에서 찾지 못해 `correct_bdf`가 실패했고, 나머지 696장은 다른 master였다(7DT08 r 24장은 이전 카메라).
  그래서 이전 카메라 master로 처리된 것은 7DT08 r 24장, 같은 카메라의 6일 전 밤 master로 처리된 것은 672장이다. 12-18의 summary로 하면 다른 master는 7DT14 m875 flat 24장(같은 카메라)뿐이다.
  영향 크기(한 장 표본): 이전 카메라 master를 받던 7DT08 r 100 s 한 장(`DATE-OBS` 2026-12-01T02:12:41)을 master만 바꿔 두 번 보정하고(표 master / 11-26 summary가 고른 master —
  당시 master 파일은 지워져 같은 밤·같은 카메라로 다시 만든 master로 대신함) 같은 측광(이 버전의 `process_images`, 전처리 없이)으로 비교했다. 표 판 − 이전 판:
  10″ `ZP_APER_3` −2.9 mmag, `ZPERR_APER_3` 21.6 → 16.2 mmag, `n_ref` 376 → 382, `SKYSIG` −0.5 %, `SEEING` 차이 0.001″ 미만.
  같은 별의 10″ 등급(`MAGSKY_APER_3`, 영상 ZP를 더한 등급)은 flat 차이 때문에 시야를 따라 매끄럽게 달라졌다(밝은 별 4×4 구역 중앙값 +10 … −34 mmag, rstd 12 mmag; `MAGPOS_APER_3`로는 rstd 5 mmag).
  `UL5SKY_APER_3`은 0.29 mag 깊어졌고(3″ 0.10 … 15″ 0.46 mag), 거의 전부 빈 조리개 잡음 비 `NOISE_RATIO_APER_3` 1.66 → 1.27에서 온다.
  이전 카메라 bias·dark로 보정한 판에는 듬성듬성한 화소 결함(주로 큰 음수 값)으로 보이는 것이 남았다(카탈로그로 본 것이고 영상 화소로는 확인하지 않았다):
  `FLAGS` = 0 천체 8,910개 가운데 79개의 10″ 플럭스(`FLUX_APER_3`)가 5″ 플럭스(`FLUX_APER_1`)보다 `FLUXERR_APER_3`의 5배 넘게 작았고(표 판 9,020개 가운데 0개), 전체 검출 가운데 1화소 크기 검출(`FWHM_IMAGE` < 1 px)이 114개(표 판 2개)였다.
  같은 카메라의 6일 전 밤 master로 처리된 672장의 영향은 재지 않았다.
- dark: 영상 노출과 상관없이 표의 dark(100 s; 7DT12 카메라 C31164 구간은 10 s, `DARKFLAG`에 표시)를 `EXPTIME` 비율로 맞춰 뺀다(`_correct_dark`는 그대로).
  이전에는 같은 노출의 dark를 요구했다(없으면 실패, `dark_exptime_fallback=True`면 더 긴 노출 가운데 가장 짧은 것). 100 s가 아닌 영상은 쓰는 dark와 그 배율이 바뀐다.
- 전파 오차 맵(`calculate_bkgrms_from_propagation`·`calculate_errormap_from_propagation`): master를 넘기지 않으면 summary 30일 검색 → 표. 맵이 달라질 수 있다.
### 추가
- 새 모듈 `ezphot.methods.mastermap`(`MasterMapError`는 `ezphot.methods`에서 export):
  `read_master_map(path)` → `(표, md5)`; `lookup(표, unit, date_obs, filt, gain, xbinning, ccd_temp, cam_id=None, kinds=('bias', 'dark', 'flat'), check_files=True)` → 상태 사전
  (영상을 열지 않는 순수 함수; 세 종류면 표 작성 측의 기준 찾기 코드와 같은 결과, 한 종류의 실패는 `kind` 키를 더 갖는다; `kinds`는 대소문자 무관, 비었거나 모르는 종류면 `ValueError`);
  `lookup_inputs(image)` → 영상 헤더에서 읽은 `lookup` 인자; `masters_from_map(image, kinds, master_map=None, arg_names=None, map_arg=True)` → `({종류: MasterImage}, 헤더 카드)`,
  `ok`가 아니면 `MasterMapError`(`arg_names`·`map_arg` = 오류 안내에 적을, 그 호출자가 받는 인자).
  - 표 형식 `master_selection v1`: `units.<망원경>`의 `bias`·`dark_100s`·`flat.<필터>` 구간 목록(구간마다 master 한 장, `path` = 절대 경로, `size`·`mtime_ns`)과 `excluded` 구간 목록.
    시각은 UTC, 구간은 시작 포함·끝 미포함, 경계가 16:00 UTC라 영상 `Time(DATE-OBS).isot`의 앞 19자로 바로 찾는다. 영상 밤 = (`DATE-OBS` − 16 h)의 날짜.
    표의 `format`이 `master_selection v1`이 아니면 `read_master_map`이 `ValueError`를 낸다(`MasterMapError`가 아니다; `status` 값은 보지 않는다).
  - 상태: 표에 없는 망원경 → `excluded` `telescope not in the map`. 영상 규칙(`GAIN` 2750·binning 1 `not GAIN 2750 1x1`, `CCD-TEMP` `frame sensor not -10 +- 2 C`, `no flat list`)이나
    제외 구간에 걸리면 `excluded`(걸린 이유 모두). `waiting: …` 구간이면 `waiting`. 종류마다 구간 master가 없으면 `excluded` `no <kind> in the map`,
    master 파일의 크기·mtime_ns가 표와 다르면 `error` `<kind> master changed after the map was built: <path>`, 파일이 없으면 `error` `<kind> master file missing: <path>`,
    헤더 `CAM_ID`가 표의 카메라와 다르면 `error` `header CAM_ID <id> differs from the <kind> camera C<id>`.
  - 필요한 종류만 찾는다: master를 일부만 넘기면 나머지만 표에서 찾는다. flat을 찾지 않을 때는 flat 규칙(그 필터의 flat 목록, 종류가 `flat`인 제외·`waiting` 구간,
    종류가 없으면 필터가 정해진 구간)을 적용하지 않는다. 영상 규칙(`GAIN`·binning·`CCD-TEMP`)과 종류가 `all`이거나 종류도 필터도 없는 구간은 언제나 적용한다.
  - 입력은 영상 헤더를 ezphot 속성대로 읽은 값: `telname`(`TELESCOP`), `obsdate`(`Time(DATE-OBS).isot`, UTC; 헤더에 `DATE-OBS`가 없으면 `ValueError` — JD·MJD·파일 이름으로 넘어가지 않는다),
    `filter`, `gain`, `binning`(`BINNING`/`XBINNING`), `ccdtemp`(`CCDTEMP`/`CCD-TEMP`),
    `CAM_ID`(정수로 읽지 못하면 없음으로 보고 카메라를 확인하지 않는다; 선형성 단계와 같은 해석).
  - master는 표의 `path`를 그대로 연다(`CALIBDATA_MASTERDIR`에 붙이지 않는다). 표와 master는 읽기만 한다.
  - 표 읽기 비용: 프로세스(병렬 작업자)마다 처음 쓸 때 약 17 MB JSON을 한 번 파싱하고, 그 뒤에는 영상마다 표 파일 `stat` 한 번과 master 파일 `stat`(종류마다 한 번)만 한다.
- 설정 키 `CALIBDATA_MASTERMAP`(`config/common/calibdata.config`): 표 JSON의 경로. 패키지 기본 config와 새로 만드는 config(`Configuration` 기본값)에 들어 있다(값은 이 서버의 운영 표 파일).
  파일 경로라서 설정 초기화·망원경 등록 때 디렉터리로 만들지 않는다. 망원경을 새로 등록하면 `calibdata.config`를 기본값으로 다시 쓰므로(다른 키와 같다) 다른 경로를 쓰려면 그 뒤에 다시 넣는다.
  `tests/make_isolated_home.py`는 이 키를 실제 경로 그대로 둔다(`CATALOG_DIR`과 같은 예외; 실제 config에 키가 없으면 격리 config에도 없다).
- 표 경로 인자 `master_map=None`(None = 설정; 키워드 전용): `ImageMethod.correct_bdf`·`correct_bias`·`correct_dark`·`correct_flat`·`get_masterframe`,
  `Preprocess.get_masterframe_from_image`, `process_image`·`process_images`, CLI `process_images --master-map <경로>`(`--preprocess`와 함께).
- 처리 영상 헤더:
  - `correct_bdf`: `MMAPFILE`(표 파일 이름), `MMAPMD5`(읽은 표의 md5), `BIASDAYS`·`DARKDAYS`·`FLATDAYS`(master 밤 − 영상 밤, 일, + = 뒤의 밤; 표에서 찾은 것만),
    `DARKFLAG`·`FLATFLAG`(표의 flag, 없으면 빈 값; 예 `outside period`), `MCAMERA`(표의 카메라, 예 `C31091`). 세 master를 모두 직접 넘기면 `MMAPFILE`·`MMAPMD5`는 빈 값이고 나머지는 쓰지 않는다.
    이번 실행이 쓰지 않는 이 카드들이 입력 헤더에 있으면 지운다(`LIN*`과 같은 방식). `BIASPATH`·`DARKPATH`·`FLATPATH`(표의 `path`)와 `LIN*`은 그대로다.
  - `correct_bias`·`correct_dark`·`correct_flat`(따로 부를 때): 표에서 찾았을 때만 `MMAPFILE`·`MMAPMD5`·`MCAMERA`와 그 종류의 `*DAYS`(dark·flat은 `*FLAG`도)를 더한다. 지우는 카드는 없다.
  - 통로: `Preprocess.correct_bdf`·`correct_bias`·`correct_dark`·`correct_flat`의 새 인자 `master_cards=None`(`**kwargs` 앞).
- `process_images` 요약: 표가 master를 주지 않은 영상은 `success=False`, `step='correct_bdf'`, `error='<status>: <이유들>'`(예외 이름 없이, 이유는 `; `로 잇는다;
  예 `excluded: telescope not in the map`, `waiting: waiting: flat state pending in g …`). 영상 데이터를 읽기 전에 멈추므로 보정 영상은 쓰지 않는다.
  다른 실패의 `error`는 그대로 `"<예외 타입>: <메시지>"`이고 열·종료 코드도 그대로다. 예외 메시지(`str(e)`)는 같은 문자열 뒤에 표 파일 이름과,
  그 호출이 master를 직접 받으면 넘길 인자 이름(`bias_image=` 등, 오차 맵은 `mbias=` 등)을 덧붙인다.
### 수정
- `ImageMethod.correct_bias`·`correct_dark`·`correct_flat`: master를 넘기지 않으면 `(영상, 표)` 묶음을 그대로 `Preprocess`에 넘겨 실패하던 것.
- `ImageMethod.correct_bdf`: master를 못 찾으면 묶음 반환 때문에 `is None` 검사가 걸리지 않아 `AttributeError`가 나던 것 → 어느 master가 왜 없는지 적은 `MasterMapError`.
- `Preprocess.generate_masterframe`: 묶음에 bias(또는 100 s dark)가 없을 때 가져온 기존 master를 `(영상, 표)` 묶음째 넣어 다음 단계에서 실패하던 것. 이제 표의 master 하나를 쓴다.
  가져온 bias는 `save=True`여도 다시 쓰지 않고(이전에는 쓰려다 실패), 가져온 dark는 자기 노출(`str(EXPTIME)`, 보통 `'100.0'`)을 키로 두되
  그 묶음에서 만든 같은 노출 dark가 있으면 그것을 남긴다.

## 0.19.0 (2026-12-18)
사용처가 확인할 것: 7DT raw를 `correct_bdf`로 전처리하면(`process_images --preprocess`, `ImageMethod.correct_bdf`, `Preprocess.correct_bdf`) **기본으로 선형성 보정이 들어간다**.
전처리 없이 이미 처리된 영상에서 시작하는 레시피(`--preprocess` 없는 process_images, stack, dia, forced_photometry, target_photometry, qa, visualize)와
baseline(`tests/baseline/T05785`·`T10796`, `--preprocess` 없이 만든 요약)은 바뀌지 않는다. 7DT가 아닌 망원경과, 7DT라도 조건 밖(아래)인 프레임은 영상 값이 그대로이고 헤더 카드만 붙는다.
### 수치 변경
- `Preprocess.correct_bdf`·`ImageMethod.correct_bdf`(→ `process_images --preprocess`): 새 인자 `linearity=True`(기본 켬; 맨 끝, `Preprocess`는 `verbose` 뒤·`**kwargs` 앞).
  dark 빼기 뒤·flat 나누기 앞에 화소마다 r(L)로 나눈다. L = raw − master bias [ADU](dark 포함, flat 전), r = 그 수준에서 기록된 신호 ÷ 선형 신호.
  flat 나누기가 선형이므로 결과 = 이전 처리 영상 ÷ r(L)이다(float32 반올림 수준). r은 카메라별 표를 log10 L에서 직선 보간하고, L < 1 ADU(0·음수 포함)는 1 ADU 값,
  표 끝(10^4.6 ≈ 39 811 ADU) 위는 끝값, NaN 화소는 NaN 그대로다. 이전 동작은 `linearity=False`(CLI `--no-linearity`).
  - 표: 7DT 카메라 16대(CAM_ID 31090, 31091, 31093, 31102, 31116, 31145, 31164, 31165, 31166, 31167, 31204, 31232, 31234, 31235, 31241, 31243) × log10 L 0.0–4.6(0.1 간격).
    암영상 노출 사다리로 잰 카메라별 최종 함수(2026-12-13 확정, 1 000 ADU 위를 매끄럽게 한 판, `GAIN` 2750·1x1·−10 ℃에서 측정)의 사본을 패키지 데이터
    `ezphot/methods/data/linearity_function_FINAL_smooth.csv`(sha256 `e065e390f75ff30c8dcadb4c674b81daa2e8bf97a5e3bbca0ce5ea26b4d4c9e6`)로 넣었다.
    프로세스마다 처음 쓸 때 한 번 읽고, sha256이 다르면 `ValueError`(그 프레임의 `correct_bdf` 실패)다. HOME의 `~/ezphot/config` 사본을 거치지 않는다. 표가 바뀌면 ezphot 버전과 함께 바뀐다.
  - 적용 조건: 7DT(`telinfo` telescope) and 헤더 `GAIN == 2750` and binning(`BINNING`/`XBINNING`) 1 and 카메라가 표에 있음.
    카메라 = raw 헤더 `CAM_ID`, 없으면 master bias 파일명의 `_C<id>`(master에는 `CAM_ID`가 없다; 2025년 raw에도 없다).
    둘 다 있고 다르면 `CAM_ID`의 함수로 보정하고 경고 한 줄을 낸다(`get_masterframe`은 카메라를 보지 않아 카메라 교체 직후 다른 카메라의 master가 뽑힐 수 있다; 이 변경은 master 선택을 바꾸지 않는다).
  - 조건 밖(보정 안 함, 영상 값은 이전과 같다): 7DT 외 망원경, 7DT LOW(`GAIN` 0·1)와 2x2(경고 없음), 표에 없는 카메라(2023–2025 구형 카메라 C30002·C30006·C36666·C30193 등)와
    카메라를 정하지 못한 7DT `GAIN` 2750 1x1 프레임(경고 한 줄 `[WARNING] <파일명>: camera <id> not in the linearity table; …` / `no camera ID …`). 실패로 만들지 않는다.
    헤더 `LINCOR = F`와 이유 `LINWHY`가 붙는다(아래 「추가」).
  - 바뀌는 값: 처리 영상 화소. r(3.16 ADU) 0.83–0.92, r(10) 0.88–0.94, r(20) 0.91–0.96, r(100) 0.98–1.00, 100–1 000 ADU 0.979–1.014(카메라 31090은 250 ADU 근처 1.014),
    1 259 ADU 위 1.0002–1.0005(상수)이므로, 화소 값이 L 3.16 ADU 이하에서 8–21 %, 10 ADU에서 6–14 %, 100 ADU에서 0–2 % 커지고
    1 259 ADU 위에서는 0.02–0.05 % 작아진다(5만 ADU에서 약 26 ADU 이하).
    그 영상에서 만든 `.bkgmap`·`.bkgrms`·소스 마스크·검출·카탈로그(`FLUX_*`·`MAG_*`·`MAGERR_*`)·`SKYVAL`(레시피 요약에서는 배경을 뺀 영상에서 재므로 0 그대로)·`SKYSIG`·ZP·`K_COLOR_*`·`SEEING`·`UL*SKY_*`·PSF가 모두 바뀐다.
    master 프레임 자체(bias·dark·flat 생성)는 보정하지 않는다(flat은 L 수천 ADU라 r 1.0002–1.0005, dark는 L < 1 ADU 영역).
  - 근거(시험 드라이버, 이 변경 전): 7DT 단일 프레임 9장의 아카이브 처리 영상을 같은 정의(÷ r(raw − bias), 카메라 = bias 파일명)로 나눈 판과 나누지 않은 판을 0.18.0 코드로 측광해
    카탈로그 등급 대비 플럭스(밝은 별 ZP로 맞춤)를 비교했다. 하늘 < 15 ADU인 붉은 단일 4장(m825·m875)에서 ZP 별 등급 범위의 어두운 끝 + 2.75 mag(S/N ≈ 10) 별의 플럭스 부족이
    10″ 개구 −48 → −6 ± 7 mmag, PSF(전역 배경) −37 → −7 ± 6 mmag(4장 가중 평균; +1.75 mag에서 10″ −28 → −3 ± 5)로 줄었다.
    같은 별의 보정 효과(보정 후/전 플럭스 비)는 하늘 수준과 함수로 만든 앞 모형 예측과 0.15.0 코드에서 0–5 mmag, 0.18.0 코드에서 2–13 mmag 차이였다.
    같은 시험에서 하늘 약 20 ADU인 m675 1장(카메라 31166, 별이 많아 오차가 작다)은 보정 전에도 +2.75 mag 구간의 10″ 하락이 작았고, 그 구간이
    10″ −9 → +15 ± 6 mmag(과보정 쪽), PSF(전역 배경) −16 → +4 ± 4 mmag였다(원인 미확인; +1.75 mag에서는 10″ −16 → −2 ± 3).
    0.15.0 코드 시험에서 하늘 141 ADU i 프레임은 10″ +22 → +9 ± 5, PSF +24 → +16 ± 4 mmag로 남았고, 밝은 별 ZP는 −5…+5 mmag, 어두운 프레임의 하늘 준위는 약 +10 %(10.0 → 11.0 ADU) 바뀌었다.
  - 영향 크기(`correct_bdf` 경로 실측; 위 근거의 7DT 단일 9장을 raw에서 다시 처리, 하늘 L 10–14 ADU m825·m875 4장 / 20–28 ADU m675·m700·m775 4장 / 142 ADU i 1장 순; 10″ = `*_APER_3`):
    `linearity=True` 결과 × r(L) = `linearity=False` 결과(최대 상대 차 1.8e-7, NaN 위치 같음), `linearity=False` 결과 = 기존 아카이브 처리 영상(|값| > 1 ADU 화소에서 값 동일).
    하늘의 r 0.89–0.91 / 0.92–0.95 / 1.003, L < 10 ADU 화소 비율 32–49 / 5–16 / 0 %.
    `process_images --preprocess` 켬 − 끔(`--no-linearity`): `SKYSIG` +7–9 / +2–4 / −2 %, `ZP_APER_3` +2.6…+10.9 / −1.6…0 / −0.8 mmag
    (레시피 ZP 별이 범위의 어두운 쪽에 몰려 있어 `ZP_APER_3` 변화가 S/N ≥ 50 별 중앙값보다 1.3–2배 크다),
    `UL5SKY_APER_3` −0.06…−0.08 / −0.02…−0.05 / +0.02 mag(음수 = 얕아짐), 검출 수 −2…−3 / −1 / +0.3 %(S/N < 10·FLAGS > 0 원천), `n_ref` −12…+3,
    `SEEING` |Δ| ≤ 0.8 %(별 선택이 바뀐 1장 −5 %), `K_COLOR_APER_3_g-r` −0.008…+0.002 / |Δ| ≤ 0.0003 / +0.0005(장별로 유의하지 않음).
    위치로 맞춘 같은 별의 10″ 보정 등급(음수 = 밝아짐)은 기준성 등급 범위 안 −1…+11 mmag(범위 밝은 끝과 그보다 밝은 비포화 별은 거의 `ZP_APER_3` 변화만큼 어두워진다), 범위 어두운 끝 +2.75 mag에서 −32…−46 / −4…−25 / +16 mmag이고,
    보정 후/전 플럭스 비는 위 근거의 시험 드라이버 값과 8장 1.6 mmag, m875 1장 5.6 mmag 안에서 같다. 기준성 대비 잔차는 이 경로에서 다시 재지 않았고 위 근거의 값을 따른다.
    한계 근처 원천도 플럭스가 4–5 % 커져 S/N은 약 3 %만 준다.
    시간: `correct_bdf` 프레임당 약 +1.5 s(끔 1.0 s, 켬 2.1–2.7 s).
### 추가
- 처리 영상 헤더(`correct_bdf`가 쓰는 모든 영상): `LINCOR`(T = 보정함, F = 안 함), `LINCAM`(쓴 카메라 ID, 정했을 때), `LINSRC`(`'CAM_ID'` = raw 헤더, `'BIASPATH'` = master bias 파일명),
  `LINBCAM`(bias 파일명의 카메라, `CAM_ID`와 다를 때만), `LINTAB`(표 sha256, 보정했을 때만), `LINWHY`(안 한 이유, 안 했을 때만: `off`, `not 7DT`, `GAIN <값> (table: 2750)`,
  `binning <값> (table: 1)`, `no camera ID`, `camera <id> not in table`). 이번 실행이 쓰지 않는 `LIN*` 카드가 입력 헤더에 있으면 지운다. `.info` JSON과 summary CSV 열에는 넣지 않았다.
- 두 번 적용 방지: 입력 헤더에 `LINCOR = T`가 있으면 선형성 보정을 다시 하지 않고 기존 `LIN*` 카드를 그대로 둔다(`linearity=True`면 경고 한 줄). bias·dark·flat은 이전처럼 다시 적용된다.
- `process_image`·`process_images(..., linearity=True)`(맨 끝; 병렬 작업 튜플도 끝), CLI `process_images --no-linearity`(`--preprocess`와 함께). summary CSV 열·종료 코드는 그대로다. `RECIPES_CONTRACT.md` 갱신.
- `MANIFEST.in`에 표 CSV 한 줄(sdist·wheel에 포함).
### 사용처가 확인할 것
- 이 버전의 `--preprocess`로 만든 영상·사이드카(`.bkgmap`·`.bkgrms`·`.srcmask`·`.cat`·`.refcat`·ZP 헤더)를 보정 전 버전에서 만든 것과 섞어 비교·스택·차영상하지 않는다. `LINCOR`로 가른다(키가 없으면 0.18.0 이하 또는 아래 경로).
- `correct_bd` + `correct_flat`(또는 `correct_bias`·`correct_dark`·`correct_flat`)을 따로 부르는 경로에는 보정이 없다. `correct_bdf`만 바뀐다.
- `Preprocess.correct_bdf`의 기본도 켬이라, 그것을 직접 부르는 스크립트(`ezphot/analysis`의 7DT 전처리 스크립트 포함, 수정하지 않음)도 다음 실행부터 7DT 프레임을 보정한다.
- 잡음 모형은 그대로다: 오차 맵의 포아송 항(`signal / EGAIN`)은 보정된 신호로 계산되고 r(L)을 따로 고려하지 않으므로, 어두운 화소에서 실제 분산과
  r 수준(L 10 ADU에서 6–14 %)만큼 어긋날 수 있다. 경험적 `.bkgrms`는 영상에서 직접 재므로 이 문제가 없다. 측광 오차에 주는 크기는 재지 않았다.
- 깊이 기준: 어두운 하늘(L 10–14 ADU) 프레임은 `UL5SKY_*`가 0.06–0.08 mag 얕아지고(10″ `UL5SKY_APER_3` 실측) 검출 수가 2–3 % 준다(위 「영향 크기」). 그래서 `qa --depth-min` 같은 깊이 기준을 쓰면
  이런 프레임이 조금 더 걸릴 수 있다. 실제 S/N 변화는 약 3 %다(위 「영향 크기」).
- 화소별 적용의 잔여 치우침: 함수는 평균 수준끼리의 비로 잰 것이라 잡음 섞인 화소마다 적용하면 S/N 10–30 별이 하늘 수준에 따라 0.3–1.6 mmag(±1 mmag) 밝게 나올 수 있다(모형값, 자료로 확인 안 함).
  3.16 ADU 아래는 3.16 ADU 값 유지, 3.16–10 ADU는 r 불확실성 약 1–2 %.
- visualize 갤러리 전처리 그림의 "raw (rebuilt)"는 처리 영상에서 raw를 거꾸로 만든다(`data × flat_norm + dark × scale + bias`). 보정된 영상에서는 진짜 raw와
  (raw − bias − dark)(1/r − 1)만큼 어긋난다(어두운 화소의 신호 대비 수–20 %; 이번에는 그대로 둠).
- master 선택이 카메라를 보지 않는 문제는 그대로다. `LINBCAM`이 있는 프레임은 bias·dark·flat이 다른 카메라의 master일 수 있다.

## 0.18.0 (2026-12-18)
기본 설정의 레시피(process_images·stack·target_photometry·qa·visualize, `--psf` 없는 forced_photometry, dia)와 baseline 결과는 바뀌지 않는다:
`forced_photometry_psf`는 기본 꺼짐이고 dia는 그 섹션을 넘기지 않는다. `PSFPhotometry.build_epsf`를 직접 부르거나, `psf_photometry`를 `psf=None`으로 부르거나
(안에서 `build_epsf`를 기본값으로 부른다), forced_photometry에서 PSF를 켠 경우(`--psf`, config `forced_photometry_psf`; dia가 만든 `sub_` 차영상에 돌린 것 포함)만
ePSF와 PSF 측광값이 바뀐다.
### 수치 변경
- `PSFPhotometry.build_epsf`(`model='grid'`·`'poly'`, 차수 사다리 끝의 중앙값 ePSF 포함): ePSF 후처리에서 **2 FWHM 밖 음수 픽셀을 더 이상 0으로 만들지 않는다**.
  후처리는 이제 R 밖 0과 합 1 정규화뿐이다. 0.10.0 「추가」의 `model='poly'` 설명에 있는 후처리 "2 FWHM 밖 음수 0, R 밖 0, 합 1"을 이 항목이 대체한다.
  Moffat 타일(별 < `min_stars`)은 음수가 없어 그대로다. 이전 동작으로 되돌리는 인자는 없다.
  - 왜: ePSF의 2 FWHM 밖 날개는 별빛이 작고 잡음·별 하늘 값 오차가 커서 0 근처에서 양·음으로 흔들린다. 음수만 0으로 자르면 날개 합이 양으로 치우쳐,
    합 1로 정규화한 ePSF의 빛이 실제 별보다 바깥으로 부푼다(중심부 비중이 작아진다). 치우침은 잡음에 비례해 별이 어둡거나 적을수록, R이 클수록 크다.
    실제 영상(아래 「영향 크기」)에서 2 FWHM < r ≤ R 날개 합의 네 구석 타일 평균 / 중심 타일 평균은 붉은 단일 m825 3장에서 자르면 2.6–3.4배, 안 자르면 1.3–2.1배였다(별 많은 T14250 i 2.2 → 1.9,
    T04885 m650 1.4 → 1.3); 가장 나쁜 T11579 m825 구석 타일은 자르면 0.189(중심 0.045), 안 자르면 순합 0.021(중심 0.035). 어느 쪽이 맞는지는 직접 확인하지 못했다(|ΔZPERR_PSF| > 1 mmag인 4장 중 3장 작아짐, 약한 지지).
  - 바뀌는 값: 반환 `psf`(Moffat이 아닌 타일). 새 ePSF에서 R 안·2 FWHM 밖 음수 픽셀 합의 크기를 n이라 하면, 이전 ePSF에서 0이 아니던 픽셀은 새 값의 1/(1 + n)이었다
    (`recenter_iter=0`에서 타일마다 정확히; 잘리던 픽셀은 이제 음수로 남는다). 그 ePSF로 잰 `.psf.cat`의 `FLUX_PSF`·`FLUXERR_PSF`·`MAG_PSF`·`MAGERR_PSF`·`UL3_PSF`·`UL5_PSF`·`CHI2_PSF`·`PSF_EE`,
    `background='fit'`·`'plane'`의 `BACKGROUND`, `recenter`의 `DX_PSF`·`DY_PSF`, 기준성을 거친 `ZP_PSF`·`ZPERR_PSF`·`MAGSKY_PSF`·`UL3SKY_PSF`·`UL5SKY_PSF`, forced_photometry 요약의 PSF 값 열,
    차영상의 `noise_ratio_psf`가 바뀌고 `FLAG_PSF` 비트 16(recenter 'offset' 한도)과 `n_ref_psf`(ZP 클립)도 경계에서 바뀔 수 있다. 시그니처·반환 형태·열 이름·헤더 키·`info`의 `psf_model`·`source`·`nstars`는 그대로다.
  - 방향(코드에서 유도): 같은 별의 `FLUX_PSF`는 대체로 1/(1 + n)배(`MAG_PSF` 약 +2.5 log10(1 + n) mag; 적합 반경 안 2–2.5 FWHM 고리에 남는 음수가 같은 쪽으로 조금 더한다)가 되고,
    기준성도 같이 움직여 `ZP_PSF`가 그만큼 작아지므로 `MAGSKY_PSF`에서는 상당 부분 상쇄된다(n이 타일마다 달라 다 상쇄되지는 않는다). `PSF_EE`(적합 픽셀의 P 합)는 코어가 (1 + n)배라
    대개 커진다(그 고리의 음수가 반대로 작용해 보장은 아니다; 아래 실측 18장은 모두 커짐).
  - 근거(psfmatch 시험, 7DT 스택 22장, poly 4차, `radius_pixel` 37 = 18.5″; EE 비교는 시험 드라이버): 시험 별과의 5″ EE 차(별 − ePSF)가 라이브러리 `build_epsf`(자름) +1.4…+12.9 %p,
    자르지 않게 흉내 낸 드라이버 −0.65…+0.86 %p(ePSF 별 하늘을 시험 별과 같은 25–40″ 평균으로 바꾼 값; 둘 다 라이브러리의 고리 중앙값이면 −1.41…+1.39 %p).
    합성(Moffat, R 37 px, 흉내 드라이버)에서 5″ EE 차(ePSF − 무잡음 ePSF)는 σ 20에서 자름 −1.31 %p, 안 자름 +0.13 %p.
  - `recenter_iter` > 0(기본 0, forced_photometry 기본도 0)에서만 더 바뀌는 것: 회마다 PSF를 1차 모멘트 중심으로 옮기는 3차 스플라인 shift의 링잉 음수도
    2 FWHM 밖에서 그대로 남는다(전에는 이것도 0이 됐다). 1차 모멘트에 2 FWHM 밖 음수가 들어가므로 PSF 중심 맞춤과 별 중심 갱신(`info['recenter']`)도 조금 달라질 수 있다.
  - 영향 크기(실측, 0.15.0 = 642d4de 대비): 격리 HOME 시험 드라이버가 forced_photometry PSF 기본 설정으로 `build_epsf` → `psf_photometry` → `calibrate_zp`를 옛·새 코드로 실행했다.
    7DT 9개 타일의 스택 9장·단일 프레임 9장(seeing 1.5–4.4″), 그 기본인 `model='poly'` 4차 사다리(4차 14장·2차 4장)와 `grid=1`(중앙값 ePSF 하나), 기본 R(16–27 px), `recenter_iter=0`.
    영상마다 PSF 후보 별의 80 %로 ePSF를 만들고(아래 ePSF 별 수는 이 기준) 20 %를 시험 별로 남겼다. 별 선택·차수·타일은 옛·새 같다. 보정 등급 변화 = ΔMAG_PSF + ΔZP_PSF(mmag).
    - poly: S/N ≥ 50 시험 별에서 `MAG_PSF`(보정 전) 영상 중앙 +0.02…+30, `ZP_PSF` −29…0(중앙 −1.5)이라 영상 평균은 ZP가 상쇄하고, 보정 등급 영상 중앙은 −1.0…+2.4(18장 중앙 +0.1)다.
      18장을 합친 S/N 구간별 중앙에 체계적 쏠림은 없고(S/N 컷 없는 시험 별 2248개, S/N < 20 중앙 +0.5, 어두울수록 산포만 커짐), 영상별로 위치항을 뺀 등급 기울기는 17장이 |·| ≤ 0.5 mmag/mag(T11579 m825 +4.1)다.
    - 남는 것은 영상 안 위치 차다. 1 + n은 poly가 외삽하는 맨 구석·가장자리 타일에서 가장 크고(영상별 최대 1.005…1.21), 타일 보정 등급(2.5 log10(1 + n) + ΔZP_PSF로 계산한 값)은
      최대 +0.19 mag(T11579 m825 단일; 스택 +57…+67)이다. 실측 구석 시험 별은 +156, +95(T11579 m825, T12809 m825). 붉은 단일 4장(ePSF 별 46–100)은 타일의 17–26 %가 +20 초과
      (최저 −19.5), 나머지는 12 % 이하, ePSF 별이 400개 이상인 5장은 0 %다.
    - `ZPERR_PSF` −2.9…+1.1(11장 작아짐, 7장 커짐), `PSF_EE` 18장 모두 커짐(+0.0001…+0.019), `CHI2_PSF` 영상 중앙 +1.9 % 이내. d = 2.5 log10(PSF로 예측한 10″ 플럭스 / 10″ 개구 플럭스)의
      영상 중앙은 |Δ| ≤ 0.22(시험 별 3개 영상 −1.7)로 그대로다(코어 맞춤은 그대로이고 바뀐 것은 R 안 합으로 정한 전체 플럭스).
    - `grid=1`: `ZP_PSF` −10…0, 보정 등급 |·| ≤ 0.02(타일이 하나라 ZP가 다 상쇄). 합성(실제 `build_epsf`, 별 300개, Moffat β 3, 기본 R, σ 20, poly 4차): 무잡음 ePSF 대비 5″ EE 차 옛 −0.007 %p, 새 0.000 %p.
  - 사용처가 확인할 것: PSF를 켜지 않은 기본 레시피는 바뀌지 않는다(위). PSF를 쓰는 사용처는 `FLUX_PSF`·`MAG_PSF`·`PSF_EE`의 절대값이 움직이고, `ZP_PSF`로 보정한 `MAGSKY_PSF`는
    영상 평균으로는 거의 그대로다. 크게 바뀌는 곳은 ePSF 별이 적거나(≲ 100개) 별빛이 약한 붉은 단일 프레임, seeing이 나쁜 영상의 구석·가장자리(poly가 외삽하는 타일), 큰 `radius_pixel`이고
    그런 위치의 타겟은 0.1–0.2 mag 움직일 수 있다. 그런 위치는 PSF 모형 자체의 오차가 이 변화보다 클 수 있다(T12809 m825 구석에서는 PSF가 예측한 10″ 플럭스가 개구보다 영상 전체에서보다
    약 8 % 더 작다: d 구석 − 전체 −88 mmag, 옛·새 같음). 이 변경 전 버전에서 잰 PSF 측광값과 섞어 비교하지 않는다.

## 0.17.0 (2026-12-04)
사용처가 확인할 것: source mask(`.srcmask`)가 기본으로 위성 궤적 띠를 함께 가린다. 궤적이 있는 프레임은 `.srcmask` → `.bkgmap`·`.bkgrms` → 측광·ZP·깊이가 바뀌고
(주로 띠 근처지만 띠에서 먼 곳의 배경·측광도 아주 조금 바뀔 수 있다; 아래 「영향 크기」), 궤적을 찾지 못한 프레임은 0.16.0과 같다(헤더 `NTRAIL = 0`만 붙는다). 끄려면 `mask_trails=False`(레시피 config `{'sourcemask': {'mask_trails': False}}`).
stack 레시피는 스택 영상에서 기본으로 끈다. 궤적 찾기는 7DT 1×1 100 s 단일 프레임에서만 시험했다(스택은 DIA용 코애드 1장에서 켜 본 것뿐; 아래 「한계」).
### 수치 변경
- `MaskGenerator.mask_sources`·`ImageMethod.calculate_sourcemask`(process_images의 sourcemask 단계 포함): 새 인자 `mask_trails=True`(기본 켬).
  소스 검출과 같은 배열(`target_img.data`)에서 `ezphot.methods.trailfinder.find_trails`(기본 파라미터, 라돈 1 스레드)로 직선 궤적을 찾아,
  측정된 구간 × 반폭의 띠를 소스 원 마스크에 OR한다. 소스 검출 문턱과 검출은 띠를 쓰지 않으므로 기존 원 마스크는 그대로이고 마스크는 띠만큼 늘기만 한다.
  하류: `.srcmask`를 mask로 쓰는 배경 맵(`calculate_bkg`·`calculate_bkgrms`의 Background2D — 띠가 지나는 메시는 궤적 화소를 빼고 추정되거나, 가려진 비율이 메시 제외 문턱을 넘으면 보간된다),
  그 맵을 쓰는 검출·측광·`SKYVAL`·기준성 선택·ZP·`n_ref`·`FLUXERR_*`·`MAGERR_*`, 빈 구멍 깊이(`NOISE_RATIO_*`·`UL*SKY_*`; 빈 구멍이 띠를 피한다).
  궤적을 찾지 못한(`NTRAIL = 0`) 프레임의 마스크·배경·카탈로그는 0.16.0과 같다.
  영향 크기(통합 뒤 실제 프레임 검증 V3: 같은 입력을 0.16.0과 0.17.0으로 처리해 비교; 범위는 프레임별 값의 「최소 .. 중앙 .. 최대」; 10″ = `*_APER_3`):
  7DT 1×1 100 s 궤적 프레임 23장(망원경 13대, 필터 16종, 하늘 18.9–1689 ADU, 0.16.0 마스크 0.3–20.9 %), `--no-platesolve`.
  측광 수치는 22장이다(1장은 두 버전 모두 기준성 0개로 photometric_calibration 실패).
  마스크 +0.0144 .. +0.0854 .. +0.2734 %(8 782 .. 52 264 .. 167 218 px), 줄어든 프레임 없음, 23장 모두 `.srcmask`(0.17.0) == `.srcmask`(0.16.0) OR 띠(화소 단위).
  `NTRAIL`은 1이 21장, 2와 3이 1장씩. 마스크 동등성 시험 34장(위성 열차 포함): 띠 면적 0.028 .. 0.125 .. 2.489 %, 마스크 증가 0.014 .. 0.102 .. 2.163 %(최대는 위성 열차).
  `.bkgmap` 변화(0.17.0 − 0.16.0, 16 px 간격 표본, 띠 가장자리까지 거리별 프레임 중앙값; σ = 0.16.0 `.bkgrms` 중앙값): 띠 안 −0.633 .. −0.129 .. −0.029 ADU
  (−0.046 .. −0.005 .. −0.0014σ; 최저 −4.55 ADU = −0.37σ), 근처(192 px 안) −0.252 .. −0.069 .. −0.010 ADU(최저 −5.44 ADU = −0.45σ),
  192–512 px −0.005 .. −0.0002 .. +0.0002 ADU(프레임 최대 |Δ| 0.06 .. 0.19 .. 1.77 ADU), 512 px 밖 0(23장 모두; 아래 「먼 곳」). 영상 전체 평균 −0.018 .. −0.0024 .. −0.00004 ADU.
  `.bkgrms` 비(0.17.0/0.16.0) 구역 중앙값: 띠 0.897 .. 0.999 .. 1.0005, 근처 0.962 .. 0.9995 .. 1.0002, 512 px 밖 1.0000(23장 모두).
  변화가 가장 큰 것은 밝은 궤적(봉우리 10–15σ) 2장이다: 7DT10 m615(15.1σ)는 근처 최저 −5.44 ADU(−0.45σ), 띠 `.bkgrms` 비 최저 0.60
  (0.16.0에서는 궤적 빛이 띠와 그 근처의 메시 배경을 최대 약 +5.4 ADU, rms를 약 1.7배 올렸다); LDS749B m710w(10.1σ)는 띠 중앙값 −0.63 ADU(−0.046σ), `.bkgrms` 비 중앙값 0.90.
  측광(22장): `ZP_APER_3` −0.0009 .. 0.0000 .. +0.0002 mag, `ZPERR_APER_3` ±0.0001 mag, `n_ref` −2 .. 0 .. +1,
  `UL5SKY_APER_3` −0.0031 .. +0.0009 .. +0.0054 mag(중앙이 양수 = 조금 깊어짐; 빈 구멍이 띠를 피한다), `NOISE_RATIO_APER_3` 비 0.9951 .. 0.9993 .. 1.0028,
  `SEEING` −0.015 .. 0 .. +0.001″(−0.015″는 `n_ref` 85 → 84인 1장), `SKYVAL` 변화 0, `SKYSIG` 비 0.99991–1.00002, 검출 수 비 0.9972 .. 1.0000 .. 1.0013(23장, −5…+3개).
  10″ `MAG_APER_3`(1.5 px 일대일 매칭, 양쪽 FLAGS 0, 22장 51 393개; ZP 변화가 1 mmag 이하라 보정 등급도 같다), 띠 가장자리까지 거리별:
  10 px 안 256개, 10–256 px 2 096개. 프레임별 중앙값의 최소 .. 중앙 .. 최대(드라이버 요약; photometric_calibration이 실패한 1장의 기기 등급 포함)는
  10 px 안 −0.0254 .. −0.0040 .. +0.0110 mag(n = 21장; 띠 위 별이 없는 2장 제외), 최대 |Δ| 0.144 mag(희미한 별);
  10–256 px −0.0084 .. −0.0018 .. +0.0000 mag(n = 23장), 최대 −0.46 mag(LDS749B, MAGERR 0.40), |Δ|/MAGERR 최대 1.8; 256–512 px 2 280개 중앙값 0.0000(|Δ| > 0.05 mag 3개); 512 px 밖 46 761개 중앙값 0.0000.
  14 mag보다 밝은 별은 모든 거리에서 |Δ| ≤ 0.011 mag. 3″ 개구는 비교하지 않았다.
  궤적이 있는 프레임에서는 먼 곳(띠에서 512 px 밖)도 0은 아니다. 프레임별 중앙값은 0이지만 표본 일부가 작게 바뀐다: 프레임 최대 |Δ| 0.023 .. 0.065 .. 5.96 ADU(0.0016 .. 0.0039 .. 0.24σ),
  표본 p99 |Δ| 0.0002 .. 0.0012 .. 0.019σ; 0.01 ADU 넘게 바뀐 표본은 0.4–54 %(중앙 2.7 %)이고 그 비율은 0.16.0 마스크 비율과 함께 커진다(Spearman ρ 0.72).
  |Δ| 5.96 ADU(0.24σ)와 `.bkgrms` 비 극값 0.915–1.066은 bkgrms가 프레임 중앙값의 2–10배인 넓은 밝은 구조가 있는 1장(7DT11 m500, 원래 `ZPERR_APER_3` 0.132 mag)이다.
  그 결과 먼 곳 별 46 761개 중 0.37 %가 0.01 mag, 7개가 0.05 mag 넘게 바뀌었다(대부분 S/N이 낮거나(최대 1.03 mag는 S/N < 1) 바로 옆 검출이 한쪽 버전에만 있는 별(0.17 mag)).
  원인은 photutils 2.2 `Background2D`가 제외된 메시(가려지거나 클립된 화소 10 % 이상·가장자리)를 이웃 10개 역거리 가중으로 채울 때 같은 거리 이웃의 선택이 메시 전체 구성에 따라 바뀌고,
  업샘플 결과를 메시 전체 최소·최대로 자르기 때문이다(합성 영상으로 재현; 실제 프레임에서는 위 마스크 비율과의 상관으로만 확인).
  소스 마스크가 어디서든 바뀌면 생기는 기존 동작이고, 이번 변경에서 배경 추정 코드를 바꾼 것은 아니다.
  궤적 없는 프레임(T05785 8장): 영상·`.srcmask`·`.invalidmask`·`.bkgmap`·`.bkgrms` 화소, `.cat`·`.refcat`, 요약 행이 0.16.0과 같고,
  영상·`.srcmask`·`.bkgmap`·`.bkgrms` 헤더에 `NTRAIL = 0` 카드만 더해진다(`.invalidmask`에는 없다).
  스택(T05785 7DT03 m500 N=3, stack 레시피 기본): 코애드 산출물·카탈로그·요약 행이 0.16.0과 같고 코애드 헤더에 `NTRAIL`이 없다(입력 3장은 `NTRAIL = 0`).
  DIA(T20479 m575 코애드, 0.17.0만): 1/1 성공, `sub_`의 `NTRAIL` = science 코애드의 `NTRAIL` = 0(이 코애드는 process_images로 다시 처리해 궤적 찾기가 켜졌다).
  참고(통합 전 시제품 시험, 7DT 1×1 100 s 단일 프레임): 문턱을 정한 표본 65장 중 11장에서 궤적 13개, 독립 시험 68장 중 13장에서 14개, 궤적 없는 대조 40장에서 0개,
  외부 시험 96장(위성 열차·평행 궤적 사례 포함) 중 29장에서 43개. 그 가운데 12개(평행 궤적·희미한 부분 궤적 등)는 원본 해상도 단면으로 다시 확인했다
  (범위 안 4등분 구간별 1.9–21σ(위성 열차 117–174σ), 범위 밖 800 px −2.0…+3.4σ; +3.4σ는 끝 쪽이 줄 문턱 아래로 흐려져 끝까지 가리지 못한 희미한 부분 궤적 하나, 아래 「한계」).
- 동작 변경 — 소스가 하나도 검출되지 않은 영상: 이전에는 마스크를 만들지 않고 돌아갔다(`No sources detected to mask.`). 이제 궤적이 있으면 띠만으로 마스크를 만들고
  헤더 갱신·저장·그림을 그대로 진행한다. 소스도 궤적도 없으면 마스크는 이전처럼 만들지 않는다(`NTRAIL`은 아래 「추가」대로 영상 헤더에 붙는다).
- 밝은 궤적(픽셀이 소스 검출 문턱을 넘는 것)은 전처럼 소스 검출에 긴 성분으로 잡혀 그 중심에 큰 원 마스크가 생긴다. 그 원은 그대로 남고 띠가 더해질 뿐이다.
  V3 23장 중 6장(궤적 봉우리 2.9–15σ)에 이 원이 있었다: 반지름 129–406 px(406 px = 205″), 프레임 대비 면적 0.094–0.847 %(원이 둘인 1장은 합), 포화된 궤적은 없었다.
  이 원 아래는 두 버전 모두 배경 추정에서 빠진다.
- 기존 아카이브의 `.srcmask`·`.bkgmap`·`.bkgrms`는 다시 처리하기 전까지 궤적을 가리지 않은 값이다. 사이드카를 읽어 쓰는 경로(forced_photometry, photcal이 `target_bkg=None`일 때 읽는 `.bkgmap`, stack 입력)는 0.16.0 이하에서 만든 사이드카면 이전 값을 쓴다.
### 추가
- 새 모듈 `ezphot.methods.trailfinder`: `find_trails(image, make_mask=True, return_debug=False, **kwargs)` → `(mask, trails, info)`.
  `mask`는 bool 배열(True = 궤적), 궤적이 없거나 `make_mask=False`면 None. `trails`는 궤적마다 dict(`theta` [deg], `rho` [px, 영상 중심 기준], 끝점 `x0`,`y0`,`x1`,`y1` [px, 0-based],
  `length`, `fwhm`, `half_width` [px], `snr`, `persistence`, `source` 등). `info`는 단계별 시간과 시험한 후보. 파라미터 기본값은 `trailfinder.DEFAULTS`(길이는 모두 원본 px)이고 `**kwargs`로 바꾼다.
  `source`는 찾은 경로: `'segment'`(밝고 가는 연결 성분), `'radon'`(라돈 봉우리), `'neighbour'`(받아들인 궤적의 띠를 다시 재서 찾은 옆 궤적), `'faint'`(희미한 부분 궤적).
  `'faint'`에는 `win_snr`·`ridge_snr`가, 측정을 마친 기록에는 `open0`·`open1`(측정 띠 끝에 닿음)이 붙는다. `info['extra']`는 희미 후보 수(`n_faint_peaks`, `n_faint_pre`).
  찾는 것: 받아들인 궤적은 곧바로 가리고 같은 띠를 다시 재서(`max_neighbours=4`회까지) 탐색 반폭 72 px 안의 평행 궤적(위성 열차, 정지위성 무리)과 같은 직선의 다른 구간을 찾는다.
  라돈 문턱(6.5) 아래 봉우리(3.5 이상) 가운데 선의 일부 구간(1504–6000 px)이 같은 선의 나머지와 양옆 평행선 20개보다 두드러진 것을 최대 2개 재서,
  길이 ≥ 1500 px이고 persistence ≥ 0.75면 희미한 부분 궤적으로 받아들인다(평행 궤적에도 같은 기준). 밝은 궤적은 궤적 밝기의 20 %로 올린 문턱으로 구간을 정한 뒤,
  끝을 잡음 문턱(`row_snr`) 위로 끊김 없이 이어지는 곳까지 늘려 가린다(선을 따라 밝기가 크게 변하는 궤적도 끝까지 가린다). 영상 가장자리 `edge_px`(32 px) 안에만 있는 선은 버린다.
  `ezphot.methods`에서 export하지 않는다(`from ezphot.methods.trailfinder import find_trails`). 출처: acstools findsat_mrt(Stark et al. 2022)의 라돈 변환 방식을 7DT용으로 다시 구현.
  새 의존성 없음(numpy·scipy·opencv·numba·bottleneck은 이미 requirements).
- 헤더 `NTRAIL`(궤적 찾기 직후 영상 헤더에 쓴다. source mask 헤더는 같은 객체라 함께 실리고, photometric_calibration이 영상을 저장할 때 영상 파일에도 들어간다;
  DIA `sub_`는 science 헤더를 물려받으므로 science 프레임의 값이다): 궤적을 찾아봤으면 찾아서 가린 궤적 띠 수(0 포함) — 소스가 하나도 없어 마스크를 만들지 않는 영상도 마찬가지다.
  같은 직선의 다른 구간도 새 궤적으로 받아들이므로, 한 궤적이 두 구간(띠)으로 나뉘어 잡히면 2로 센다. 끊기지 않은 궤적도 그럴 수 있다
  (합성 1.0σ 평행 3줄: 셋 다 100 % 가렸지만 셋째 줄이 1824 px와 4728 px 두 띠로 나뉘어 4로 셌다).
  놓친 궤적은 세지 않으므로 `NTRAIL = 0`은 "궤적 없음"이 아니라 "찾은 궤적 없음"이다(아래 「한계」의 회수율).
  `mask_trails=False`이거나 찾기가 실패하면 키가 없다(이전 실행이 남긴 값은 지운다). 마스크 `.info` JSON과 summary CSV 열에는 넣지 않았다.
  스택(코애드)은 입력 프레임의 `NTRAIL`을 물려받지 않는다(`Stack`의 코애드 헤더 정리 목록에 추가). 스택에서 궤적을 찾았을 때만(stack 레시피 기본은 끔) 붙는다.
- `recipes.defaults.SOURCEMASK`: 새 키 `mask_trails=True`. stack 레시피는 스택 영상의 process 설정에 `mask_trails=False`를 기본으로 넣는다(`config={'sourcemask': {'mask_trails': True}}`로 켠다).
  `ImageSet.stack()` 등으로 만든 스택에 직접 `calculate_sourcemask()`·`mask_sources()`를 부르면 기본은 켜져 있다(끄는 것은 stack 레시피뿐).
- 찾기(`trailfinder` import 포함)가 예외를 내면 `[WARNING] <영상 파일명>: trail search failed (<Type>: <msg>): continuing without trail mask` 한 줄(verbose와 무관)을 출력하고, 궤적 없이 마스크를 완성해 처리를 계속한다.
### 한계 (시제품 시험과 통합 뒤 V3 기준)
- 시험 범위는 7DT 1×1 100 s 단일 프레임뿐이다(임계값 조정 65장, 독립 확인 68장, 대조 40장, 외부 시험 96장, 주입 궤적 8장 × 225회;
  통합 뒤 V3: 실제 프레임 궤적 23장 + 궤적 없는 8장을 0.16.0과 전후 처리, 42장(궤적 34장)에서 모듈 결과 == 시제품, 켠 마스크 == 끈 마스크 OR 띠).
  외부 시험 96장에는 하늘 30–343 e⁻/px 32장(최대 343 e⁻/px는 보름 근처)과 12–30 e⁻/px 32장이 들어 있고, 외부 검수(이 릴리스 직전의 개발 판을 시험)에서 잘못 잡은 띠는 보고되지 않았다.
  황혼 영상, 다른 망원경·비닝·노출은 시험하지 않았다. 스택에서 궤적 찾기를 켠 실측은 DIA용 코애드 1장(찾은 궤적 0개)뿐이다.
  `DEFAULTS`의 길이가 원본 px 단위라 픽셀 스케일이 다른 망원경에도 같은 px 값이 쓰인다.
- 대각선이 1500 px(`min_path_px`)보다 짧은 영상에서는 라돈 경로가 경고 없이 아무것도 찾지 않는다(밝고 가는 연결 성분 경로만 남는다).
  binned 대각선 `hypot(nx // 16, ny // 16)`이 25 이하인 영상(원본 대각선 약 410 px 미만; 예 200×300, 280×280)이나 한 변이 16 px 미만인 영상에서는 `cv2.error`가 나고,
  `mask_sources`는 위 `[WARNING]` 한 줄 뒤 궤적 없이 계속한다(290×290, 300×300, 350×500은 정상).
- 희미한 부분 궤적은 일부만 찾는다. 주입 시험(8장 × 225회): 단일 궤적 회수 546/1176, 봉우리 0.3σ(픽셀 잡음)·2000 px 14/24, 0.5σ·1500 px 15/24;
  0.3σ·2000–3000 px 부분 궤적의 회수율은 20–60 %. 짧고 어두운 궤적(약 1000 px 이하, 봉우리가 픽셀 잡음 1σ 미만 — 짧은 노출의 정지위성 궤적)은 대부분 놓친다.
  같은 시험에서 25–200 px 떨어진 평행 쌍을 둘 다 찾은 것 460/480, 절반이 5–20배 어두운 궤적의 어두운 절반을 90 % 넘게 가린 것 116/144.
  추가 검출이 있었던 시행은 1656회 중 3회(4개), 밝기 변화 시행 144회에서 2회 더.
  희미한 부분 궤적은 끝 쪽이 줄 문턱 아래로 흐려지면 끝까지 가리지 못할 수 있다(시험 표본 하나: 측정 길이 1800 px, 시작 쪽 800 px에 +3.4σ).
  반대로 가린 띠가 궤적보다 500 px 넘게 길 수 있다(주입 단일 궤적 1176회 중 80회, 최대 2356 px; 하늘만 더 가린다).
  궤적은 선을 따라 200 px 이동 중앙값 창의 절반 넘게 밝아야 하므로, 밝은 비율이 낮게 깜빡이는 궤적은 놓친다(시험 안 함). FWHM 40 px 넘는 넓은 궤적은 버린다.
  회절 스파이크·블리딩 같은 직선 인공물도 궤적으로 가리고 `NTRAIL`에 센다. 살짝 휜 궤적은 직선 띠로 덮는다.
  정확히 수평·수직이고 영상 전체 폭인 줄(검출기 행·열 무늬 포함)은 밝기와 상관없이 찾지 않는다: 행·열 무늬 빼기가 행(열)의 절반 넘게 덮는 축 방향 줄을 지운다
  (합성 30σ도 0개, 기울기 0.1°부터 찾는다).
  평행 궤적(받아들인 궤적의 띠를 다시 재서 찾는 옆 궤적·남은 구간)도 길이 1500 px(`faint_min_length_px`) 이상이어야 받아들이므로, 그보다 짧은 남은 구간은 뚜렷해도 가리지 않는다
  (합성 25 px 간격 0.8σ 평행 2줄: 둘째 줄의 21 %가 남음 — 그 구간은 snr 40.7이지만 길이 1424 px라 `short`).
  영상 가장자리의 밝은 행·열 옆 72 px(`search_halfwidth`) 안을 얕은 각도로 지나는 궤적은 측정이 밝은 줄에 붙어 `edge`로 버려질 수 있다
  (합성: 밝은 0–2행 옆 0.6° 궤적은 놓치고, 1.5° 궤적은 찾는다).
- 시간: 시제품 단독(9576×6388, 1 스레드, 첫 호출 이후, 프레임마다 3회 중 최소) 궤적 없는 40장 중앙값 0.128 s(0.112–0.182 s),
  궤적 있는 23장 중앙값 0.242 s(0.167–0.530 s; 위성 열차 영상 0.53 s).
  V3(ezphot 모듈, 8 프로세스 동시, 그 밖의 조건은 같음): 궤적 없는 8장 0.182 .. 0.218 .. 0.356 s, 궤적 있는 34장 0.234 .. 0.344 .. 0.609 s가 sourcemask 단계에 더해진다
  (그 단계 전체는 끔 4.97 .. 6.62 .. 8.60 s, 켬 5.30 .. 6.67 .. 8.81 s, 42장). process_images 벽시계(0.16.0 → 0.17.0: 23장 `--n-proc 16` 1:42 → 1:38,
  8장 `--n-proc 8` 0:45 → 0:42)로는 차이가 보이지 않았다.
  프로세스 첫 호출의 추가 시간: 시제품 단독(4000×6000 합성 영상, 한 프로세스) 컴파일 약 +1.65 s, 캐시 읽기 약 +0.17 s; ezphot 모듈(같은 크기, 빈 캐시, 한 프로세스, import 포함) +1.55 s;
  V3(8 프로세스 동시, 빈 캐시) 켬 − 끔 벽시계 −0.58 .. +0.52 .. +2.00 s(8개)로 sourcemask 단계 시간의 변동에 묻혔다.
  `n_threads`(기본 1)는 라돈 변환에만 쓰인다. `cv2.resize`·`cv2.dilate`·`cv2.fillPoly` 같은 OpenCV 호출은 OpenCV 자체 스레드 설정을 따르고 모듈은 이를 바꾸지 않는다
  (V3 서버에서 잰 `cv2.getNumThreads()` = 128(워커당)).
- numba 커널은 `cache=True`로 컴파일된다. 캐시 파일(`.nbi`·`.nbc`) 위치는 `NUMBA_CACHE_DIR`(있으면) → `ezphot/methods/__pycache__/`(editable 설치면 소스 작업 트리 안) → 사용자 캐시 디렉터리(예: `~/.cache/numba`) 순이다.
  `MaskGenerator`는 궤적을 찾을 때만 `trailfinder`를 import하므로 `import ezphot`은 영향이 없고, 쓸 수 있는 캐시 위치가 없으면 궤적 찾기가 위 `[WARNING]` 한 줄 뒤 생략된다(마스크는 궤적 없이 만든다).
  프로세스마다(레시피 `--n-proc` 워커마다) 첫 호출에 numba 캐시 읽기 또는 컴파일 시간이 든다.

## 0.16.0 (2026-12-03)
사용처가 확인할 것: `correct_global_offset`을 넘기는 호출과 설정(레시피 config `bkgmap` 섹션 포함)은 이제 `TypeError`로 실패한다 — 인자를 빼면 된다.
배경 맵 `.bkgmap`·`.bkgrms`(Background2D 메시 sigma clip 5σ → 10σ, 전역 오프셋 없음)와 그 맵을 쓰는 검출·측광·ZP·오차가 바뀐다. 0.15.0 이하가 만든 배경 사이드카·카탈로그와 섞지 않는다.
### 파괴적
- `ImageMethod.calculate_bkg`, `BackgroundGenerator.estimate_with_photutils`, `BackgroundGenerator.estimate_with_sep`: 인자 `correct_global_offset`을 지웠다
  (이전 기본값: `calculate_bkg` True, `estimate_with_sep` True, `estimate_with_photutils` False). 넘기면 `TypeError: … unexpected keyword argument 'correct_global_offset'`.
  마이그레이션: 인자를 뺀다. 전역 오프셋 보정(소스·invalid 마스크 밖 픽셀에서 영상 − 맵의 5σ 클립 평균 상수 하나를 맵에 더하던 것)은 어떤 옵션으로도 남아 있지 않다.
  deprecation 없이 지운 이유: 보정 자체를 없애기로 했으므로, 인자를 남겨 두면 `True`가 아무 효과 없이 받아들여져 사용처가 보정이 계속된다고 오해할 수 있다.
- `recipes.defaults.BKGMAP`: `correct_global_offset` 키를 지웠다. 레시피 config의 `bkgmap` 섹션에 이 키를 넣으면 process_images·stack 등에서 그 영상이 `step='bkgmap'` 실패 행이 된다.
  설정 파일에서 키를 지운다.
- 비공개 `BackgroundGenerator._estimate_global_offset`도 지웠다. `ezphot/analysis/`의 옛 분석 스크립트(기록용, 고치지 않음)는 `correct_global_offset`을 넘기므로 지금 버전에서 돌리면 실패한다.
### 수치 변경
- `ImageMethod.calculate_bkg`·`calculate_bkgrms`·`calculate_sourcerms`(`ErrormapGenerator.calculate_errormap_from_image`; process_images·stack·forced_photometry와
  `AperturePhotometry`·`PSFPhotometry`가 오차 맵이 없을 때 만드는 bkgrms 포함): photutils Background2D 메시 sigma clip 5σ → 10σ(`maxiters=10` 그대로).
  같은 clip이 메시 평균(`MeanBackground`)과 rms(`StdBackgroundRMS`)에 함께 쓰이므로 `.bkgmap`과 `.bkgrms`가 모두 바뀐다.
  이유: 7DT 영상에는 노이즈가 큰 픽셀이 많아 픽셀값 분포에 양의 쪽(한쪽) 꼬리가 있고, 5σ clip은 그 꼬리를 잘라 메시 평균(배경)을 낮게 만든다
  (사용자가 7DT BIAS 영상의 픽셀값 히스토그램을 보고 내린 결정, 2026-12-03). 0.15.0 코드(같은 소스 마스크, 오프셋 없음)에서 σ10 맵과 σ5 맵 차이의 픽셀 중앙값이
  T05785 29장(하늘이 밝은 7DT02 m475 3장 제외, 그 3장은 +0.000…+0.001 ADU) +0.017…+0.048 ADU, 7DT-GC 8장 +0.012…+0.053 ADU였고, 이 차이의 일부는 bias 꼬리가 아니라 마스크 밖 별 wing일 수 있으나 이번 자료로는 나누지 못했다.
  `BackgroundGenerator.estimate_with_photutils`를 직접 부를 때의 기본 `sigma`도 5.0 → 10.0(기본 `bkg_estimator='sextractor'`는 그대로).
  소스 마스크 검출 문턱(`recipes.defaults.SOURCEMASK` `sigma=5`)과 forced 고리 배경(5σ 클립)은 그대로다.
- `ImageMethod.calculate_bkg`(기본이 보정 켬)와 `calculate_sourcerms`: 전역 오프셋을 더하지 않는다(위 「파괴적」). 맵 전체가 그 상수만큼 움직이던 것이 없어진다.
  `calculate_bkgrms`의 rms 맵은 오프셋과 무관했고 위 10σ만 반영된다. `BackgroundGenerator.estimate_with_sep`도 기본으로 더하던 오프셋이 없어져 SEP 맵 그대로다.
- 하류: `.bkgmap`을 빼는 측광(SExtractor `MANUAL` 배경, `FLUX_*`·`MAG_*`, 포화 문턱 `saturation_level − BKGVALU`, 잔차 배경 `SKYVAL`)과
  `.bkgrms`를 weight로 쓰는 검출(문턱, 검출 수)·`FLUXERR_*`·`MAGERR_*`, 그에 따른 기준성 선택·ZP·`n_ref`, 빈 구멍 깊이(`NOISE_RATIO_*`·`UL*SKY_*`),
  스택(입력 `.bkgmap`·`.bkgrms`와 코애드 배경), forced 차영상의 bkgrms가 따라 바뀔 수 있다.
  영향 크기(0.15.0과 같은 입력을 두 버전으로 처리해 비교; 7DT T05785 2024-10-30 단일 프레임 32장(7DT02·03·04·05·07·08),
  T10796 2025-10-24 21장(유닛 11, 필터 19), T05785 7DT03 m500 N=3 median 스택 1장, forced 4개 위치 × (3장 + 코애드); 10″ = `*_APER_3`):
  `.bkgmap` 평균 +0.006…+0.042 ADU(중앙값 T05785 29장 +0.019, T10796 21장 +0.029) — 위 10σ 몫(T05785 +0.017…+0.048)에서 없어진 오프셋
  (+0.001…+0.013)을 뺀 값. 하늘이 밝고 기울기가 큰 7DT02 m475 3장(하늘 약 520 ADU)은 −0.40…−0.46 ADU로 거의 전부 오프셋 제거 몫이고
  (10σ 몫 +0.001 이하), 이 3장은 0.15.0과 마찬가지로 기준성 0개로 photcal에 실패한다.
  `.bkgrms` ×1.013…×1.103(중앙값 T05785 ×1.041, T10796 ×1.051), 하늘이 어두운 프레임일수록 크다(m400 하늘 4 ADU ×1.10, 하늘 34–46 ADU ×1.01–1.02).
  10″ 개구 플럭스 −1.9…−12.8 ADU(하늘 잡음의 0.7–9%, 7DT02 m475는 +123…+142 ADU). 매칭 소스 `MAG_APER_3` 중앙값: 14 mag보다 밝으면 +0.0001 이하,
  18–19 mag +0.002…+0.005, 19 mag 이상 +0.003…+0.011(어두워짐). `MAGERR_*` 밝은 별 그대로, 18 mag 이상 ×1.02…×1.05. 검출 수 ×0.92…×0.99
  (중앙값 T05785 ×0.978, T10796 ×0.964; 위 `.bkgrms`와 검출 수 범위는 7DT02 m475 3장 제외: `.bkgrms` ×1.000, 검출 ×0.99…×1.005). `ZP_APER_3` 50장 중 45장 |Δ| ≤ 0.001 mag(중앙값 −0.0001…−0.0002); 기준성이 적거나 산포가 큰
  프레임은 별 선택이 바뀌어 −0.0071(7DT12 m850, n_ref 31→30, ZPERR 0.037→0.030), −0.0028, +0.0026. `n_ref` −2…+3, `SKYSIG`·`NOISE_RATIO_APER_3`
  ±0.3% 안, process_images `UL5SKY_APER_3`(빈 구멍) −0.003…+0.003 mag(ZP가 움직인 프레임은 그만큼), `SEEING` −0.08…+0.04″(중앙값 0).
  스택: ZP −0.0001, `UL5SKY_APER_3` −0.003, 매칭 소스 `MAG_APER_3` +0.0007 이하(코애드 배경이 입력 배경 변화를 흡수하고 코애드 `.bkgrms` 수준은 그대로).
  forced_photometry(`calibrate='header'`, 새 사이드카): 13.6·16.6 mag 별 |Δ| ≤ 0.001(3장 + 코애드), 18.2 mag 별 단일 프레임 +0.004…+0.005 mag
  (MAGERR ×1.035)·코애드 +0.0002 mag(MAGERR 그대로), 빈 하늘 위치 플럭스 −10…−16 ADU(단일 프레임), 코애드 약 −3 ADU; forced `UL5SKY_APER_3`(bkgrms 잡음 모형)은 단일 프레임에서 0.042…0.049 mag 얕아지고 코애드는 ±0.003 안.
  0.15.0 사이드카가 있는 영상의 forced 결과는 0.15.0과 바이트 단위로 같다(위 3장 + 코애드).
  측정하지 않은 것: 밀집 필드. 7DT-GC 8장은 0.15.0 코드로 배경 맵만 쟀고(10σ 몫은 위, 없어지는 오프셋 +0.14…+3.5 ADU로
  보통 필드보다 배경이 훨씬 크게 낮아진다) 그 필드의 플럭스·ZP·검출 영향은 재지 않았다. DIA(sub_) forced, PSF forced, 0.15.0 사이드카로 하는 stack도 재지 않았다.
- 기존 아카이브의 배경 사이드카(`.bkgmap`·`.bkgrms`, 5σ + 오프셋)는 다시 계산하기 전까지 이전 값이다. 사이드카를 읽어 쓰는 경로(forced_photometry 개구 측광,
  photcal이 `target_bkg=None`일 때 읽는 `.bkgmap`, stack 입력)는 0.15.0 이하에서 만든 사이드카면 이전 값을 쓴다. 새 처리와 옛 처리를 섞은 광도곡선에는 계단이 생길 수 있다.
- `estimate_with_photutils`의 직전 결과 재사용(calculate_bkg 다음 calculate_bkgrms)은 그대로다. 재사용 키에서 오프셋 항목만 빠졌다.

## 0.15.0 (2026-11-30)
사용처가 확인할 것: forced_photometry 요약에서 한 영상의 타겟 행들이 이제 `success`·`step`·`error`가 다를 수 있다(영상 밖 타겟만 `step='position'`).
영상 밖 타겟이 섞인 실행의 종료 코드는 1이다(전에는 위치가 유한하면 0). `.circ.cat`·`.psf.cat`에는 잰 타겟만 들어간다.
photcal 깊이 `UL3SKY_*`·`UL5SKY_*`가 빈 구멍 실측 잡음으로 얕아진다(10″ 단일 프레임 0.07–0.20, 스택 0.21–0.26 mag; 새 `NOISE_RATIO_*`).
### 파괴적
- `recipes.forced_photometry`(`forced_image`, CLI): 영상 밖 타겟은 그 영상에서 재지 않는다. 영상 밖 타겟은 영상 WCS로 바꾼 위치(`skycoord_to_pixel`, 0-based)가 유한하지 않거나
  가장 큰 구멍(`aperture_diameter_arcsec` + `SEEING` × `aperture_diameter_seeing`)이 픽셀 격자와 전혀 겹치지 않는 타겟이다. 이 판정은 photutils가 NaN 합을 내는 bounding-box 규칙과 같다.
  그 타겟 행만 `success=False`, `step='position'`, `error='ValueError: target not on the image: position not finite in the image WCS'`
  (또는 `largest aperture outside the image (x=…, y=… px, image NX x NY)`)이고, 값 열(개구·`noise_ratio`·`host_source`·PSF)은 비어 있다.
  `.circ.cat`·`.psf.cat`에는 잰 타겟만 들어간다(SIP 영상에서는 0.14.0의 같은 섞인 입력과 위치가 1e-4 px 미만 다를 수 있다). 영상에 걸친 타겟이 하나도 없으면 그 영상의 모든 행이
  `step='position'`이고 카탈로그를 쓰지 않는다. 가장자리에 조금이라도 걸친 타겟은 전처럼 잰다. progress는 영상의 행 하나라도 성공하면 성공으로 센다.
  파괴적으로 분류한 이유: 유한하지만 영상 밖인 타겟은 0.14.0까지 `success=True`에 값 NaN(`ZP_APER_3`·`ZPERR_APER_3`은 헤더 값, `.circ.cat`에 NaN 행)이었다.
  이제는 실패 행이 되고, 그런 타겟이 섞인 실행의 CLI 종료 코드가 0에서 1로 바뀐다(실패 표현·종료 코드 계약).
  요약에서 `success` 행만 쓰는 코드는 영향이 없다. 타겟 행의 `step`이 영상마다 같다고 가정한 코드는 `step='position'`을 따로 본다.
  천구 WCS가 없거나 쓸 수 없는 영상도 이제 `step='position'`에서 실패한다(이전 `step='forced_photometry'`, 오류 문구도 다를 수 있다).
- `recipes.dia`(`ra`/`dec`): 타겟이 차영상 밖이면(위 규칙) dia 행은 실패하지 않는다. forced 값 열·`noise_ratio`·`host_source`는 비고 `sub_*.circ.cat`은 쓰지 않는다.
  0.14.0까지는 위치가 유한하지 않으면 `step='forced_photometry'` 실패였고, 유한하지만 밖이면 성공에 값 NaN·`ZPERR_APER_3`(헤더 값)·NaN 행 `.circ.cat`이었다.
### 수치 변경
- `PhotometricCalibration.photometric_calibration`(process_images·stack 포함): SExtractor 카탈로그(`SKYSIG` 열이 있는 카탈로그)의 깊이 `UL3SKY_<k>`·`UL5SKY_<k>`
  (카탈로그·`.refcat` 열, 영상 헤더)가 얕아진다. 이전에는 SKYSIG × √mean(`NPIX_<k>`)였고, 이제 같은 영상의 무작위 빈 구멍 최대 3000개에서 잰 잡음을 쓴다.
  r_k = σ_빈구멍,k / (SKYSIG × √`NPIX_<k>`)이고 UL = 이전 식 − 2.5 log10(r_k)다.
  SKYSIG(SExtractor 전역 RMS)는 비가우시안 하늘에서 픽셀 σ보다 3–9 % 낮다. 또 픽셀 상관(단일 프레임의 CMOS 행 잡음·저주파 구조, 스택의 LANCZOS3 리샘플링)을 담지 않는다.
  그래서 구멍 합의 잡음을 과소평가해 깊이가 실제보다 깊게 나왔다.
  조사 실측(10″, 단일 14장·스택 6장): 단일 프레임 r 1.07–1.20(UL5 0.07–0.20 mag 얕아짐, 평균 0.14), 스택 1.21–1.27(0.21–0.26 mag).
  구멍이 클수록 r가 크다(단일 3″ 1.10 → 15″ 1.17, 스택 1.17 → 1.26). baseline(T05785·T10796) 비교: V3(격리 HOME, 0.14.0 대비): 단일 5장(T05785 7DT03 m500 ×3, T10796 7DT14 m500, T08635 7DT12 m675) 10″ 비 1.126–1.227, `UL5SKY_APER_3` −0.129…−0.223 mag(평균 −0.178); N=3 스택 10″ 비 1.261, −0.252 mag. 헤더·카탈로그 `UL*SKY_*` 차이 = −2.5 log10(비)(잔차 3e-15), SKYSIG·ZP·ZPERR·MAG·MAGERR·MAGSKY·ZPPOS·MAGPOS·영상·마스크·배경·요약의 다른 열은 동일. 1·2차 패스 APER…APER_4 비 동일. DIA 차영상 forced(`sub_*.circ.cat`)·dia 요약은 바이트 동일(이중 보정 없음); `sub_`·`sci_` 헤더·`sci_*.refcat`은 science 값을 물려받아 함께 바뀐다.
  `SKYSIG` 헤더·열, `ZP_*`, `MAG*_*`, `MAGERR_*`는 그대로다(`MAGERR` 배경 항은 이번 범위 밖).
  빈 구멍 위치 규칙은 forced 차영상의 `NOISE_RATIO_APER_k`와 같다(예측 잡음은 bkgrms 맵이 아니라 SKYSIG 스칼라, 고리 배경 빼기 없음 — 같은 이름이지만 기준이 다르다)(`AperturePhotometry._empty_aperture_ratios`).
  위치 조건은 이렇다: 가장 큰 구멍이 영상 안에 있고, 그 안에 소스 마스크·invalid 마스크·비유한·|값| < 1e-20 픽셀이 없다. seed가 고정이라 같은 shape의 영상은 같은 위치를 쓴다.
  r_k는 4σ 클립 std다. 차이는 측정 대상(영상 − 배경, 고리 배경 없음)과 예측 잡음(bkgrms 맵 대신 SKYSIG)뿐이다.
  process_images·stack은 그 실행의 bkgmap·소스 마스크·invalid 마스크를 메모리에서 넘긴다.
  원 구멍(`APER`…`APER_6`, seeing 구멍 포함)은 직접 잰다. `UL*SKY_AUTO`는 평균 Kron 면적(`NPIX_AUTO`)에서 원 구멍 r를 면적에 대해 선형 보간한다(양끝은 끝값으로 고정).
  재지 못하면 r = 1(이전 값)로 두고 `[WARNING]` 한 줄을 남기며 photcal은 계속한다. 재지 못하는 경우는 셋이다: 배경이나 소스 마스크가 없을 때,
  구멍마다 빈 위치가 max(n // 4, 10) = 750개 미만일 때, 측정 중 예외가 날 때.
  사용처 영향: 깊이로 프레임을 고르거나 비교하는 코드는 값이 얕아지고 순위가 바뀔 수 있다(target_photometry dedupe의 가장 깊은 UL5, visualize 등).
  어두운 하늘 프레임의 깊이 우위(최대 0.13 mag)와 스택 깊이 이득(약 0.09 mag)이 과장되어 있던 것이 줄어든다. 0.14.0 이하 산출물의 깊이와 섞어 비교하지 않는다.
  DIA 차영상 `sub_`는 science 헤더를 물려받으므로 `NOISE_RATIO_APER_k`·`UL5SKY_APER_k` 헤더도 science 값이다(차영상 자신의 잡음 아님).
  영향 없는 경로: DIA 내부 재투영 science·reference의 rough photcal(헤더에 쓰지 않고 깊이를 쓰지 않음, `n_empty_apertures=None`으로 끔),
  forced `.circ.cat`(`SKYSIG` 열 없음, 이미 자기 `UL3/UL5_APER_k` + ZP)과 PSF `calibrate_zp`. 그래서 forced 차영상의 r_k에 이중으로 곱해지지 않는다.
  비용: process_images는 프레임마다 photcal을 두 번(1·2차 패스) 부르고, 그때마다 빈 구멍을 잰다. 추정은 호출당 약 1 s(조사 실측: 구멍 5종 × 3000개에 0.6 s), 프레임당 약 2 s다.
  임시 메모리는 프로세스마다 최대 약 0.5 GB(61 Mpx 기준)다. V3 실측: 측정 호출당 0.76–0.92 s, 프레임당 1.5–1.8 s(process_images 1장 wall 31–35 s → +0.8–1.8 s), 스택 +4 s; 최대 RSS 변화 없음, 쓰기량 변화 없음.
### 추가
- `PhotometricCalibration.photometric_calibration`·`ImageMethod.photometric_calibration`: 마지막에 새 인자 4개가 붙는다.
  `target_bkg=None`, `target_srcmask=None`, `target_ivpmask=None`, `n_empty_apertures=3000`(위 「수치 변경」).
  배경·마스크가 `None`이면 영상 savepath의 `.bkgmap`·`.srcmask`·`.invalidmask` 사이드카가 있을 때 그것을 읽는다(읽는 시간이 든다).
  `n_empty_apertures=None`(또는 0)이면 이전 동작이다(깊이는 SKYSIG만으로 계산하고 새 열·키를 쓰지 않는다).
- 새 열·헤더 키: 카탈로그·`.refcat` 열 `NOISE_RATIO_<k>`(`NPIX_<k>`가 있는 등급 열마다; `APER`…`APER_6`, `AUTO`, NaN = 재지 못함).
  헤더 `HIERARCH NOISE_RATIO_<k>`(재지 못하면 1)와 `HIERARCH NOISE_RATIO_OK`(재지 못한 열이 하나라도 있으면 `F`)도 쓴다. 이름은 forced 차영상 `.circ.cat`의 `NOISE_RATIO_APER_k` 열과 같고,
  뜻도 같다(측정 잡음 / 예측 잡음). 다만 여기서는 예측 잡음이 SKYSIG × √면적이다.
- `Stack`: 코애드 헤더에서 첫 입력의 `NOISE_RATIO*` 키를 지운다(`UL*`·`SKYSIG`처럼). 코애드 photcal이 실패한 경우 입력 프레임 값이 남지 않게 하려는 것이다.
### 수정
- `recipes.forced_photometry`: 영상 밖 타겟이 하나라도 섞이면 그 영상의 모든 행이 실패하던 문제를 고쳤다(여러 타일의 좌표를 함께 넘긴 경우 등).
  원인은 WCS 변환이 비유한 위치를 내고, photutils `CircularAperture`가 그 위치를 받지 않아 `ValueError: 'positions' must not contain any non-finite …`가 나는 것이었다.
  이제 나머지 타겟은 그 타겟들만 넘긴 실행과 같은 값으로 잰다. 개구·`--psf`·차영상(`sub_`의 개구와 PSF) 경로 모두 같은 타겟 집합을 쓴다.
  모든 타겟이 영상에 걸친 입력은 전과 같다(같은 위치 배열, 같은 호출).

## 0.14.0 (2026-11-29)
(0.14.0: 파괴적 변경 셋(DIA 카탈로그 구멍 열의 뜻, 기준성이 모자란 photcal의 예외, photcal save_image가 헤더만 쓰는 경우)과 수치 변경 여러 개, 속도 개선(소스 마스크 문턱이 1e-6 수준으로 움직이는 것 하나 말고는 수치·출력 동일).) 사용처가 확인할 것:
DIA `sub_*.cat`·`.candidate`·`.transient`의 `*_APER_k`를 읽는 코드(열 뜻 변경), IMAGE 방향 차영상의 ZP, median 스택의 오차·검출 수·`EGAIN`,
기준성이 모자란 프레임의 처리(이제 실패), DIA 후보 수(0이 아닌 값이 나옴),
photcal `save_image=True`가 savepath의 자기 파일에는 헤더만 쓰는 것(배열을 메모리에서 제자리 수정했다면 photcal 전에 `write()`).
### 파괴적
- `Subtract.find_transients`·`ImageMethod.DIA`(dia 레시피 포함): 개구 기본값 `aperture_diameter_arcsec` `[5, 7, 10]` → `[3, 5, 7, 10, 15]`,
  `aperture_diameter_seeing` `[3.5, 4.5]` → `[2.5, 3.5]`(science 측광 `AperturePhotometry.sex_photometry`·`recipes.defaults.PHOTOMETRY`와 같은 목록).
  DIA SExtractor 카탈로그(`sub_<name>.fits.cat`, `.candidate`, `.transient`)의 `MAG_APER_k`·`MAGSKY_APER_k`·`UL*_APER_k` 등의 k가 science 목록의 인덱스가 되어
  차영상 헤더 `ZP_APER_k`(science 값)와 같은 구멍을 가리킨다: `APER_3` = 10″, 열이 `APER_6`까지 7개(이전 5개; 아래 「수정」의 마스크 param 수정과 함께).
  이전에는 `APER` = 5″ … `APER_2` = 10″, `APER_3` = 3.5 × seeing, `APER_4` = 4.5 × seeing에 science의 같은 인덱스 ZP(3″, 5″, 7″, 10″, 15″의 ZP)가 붙어,
  예컨대 `MAGSKY_APER_3`(3.5 × seeing 구멍에 10″ ZP)은 감사 표본에서 중앙값 +42 mmag(IMAGE 방향 +72, 최대 +278) 어긋나 있었다.
  0.13.x 이하가 만든 DIA 카탈로그는 옛 구멍 그대로이니 섞지 않는다. 같은 기본값을 쓰는 DIA 내부 재투영 science·reference의 rough 측광(transient 기준·hotpants 인자용)도
  구멍 목록이 바뀐다(그 ZP는 헤더에 쓰지 않음). forced `sub_*.circ.cat`(`defaults.FORCED_PHOTOMETRY`)은 그대로. reverse pass(`[6, 9, 12]`, 기본 꺼짐)는 목록은 그대로이고
  카탈로그 구멍 열이 3개가 된다(이전에는 param 벡터 5개와 구멍 3개가 어긋났다; 위치 매칭에만 쓰여 결과와 무관).
- `PhotometricCalibration.photometric_calibration`: 새 인자 `strict=True`(마지막). 재시도 5회 뒤에도 기준성이 `min_number_of_sources`보다 적으면
  새 예외 `ezphot.error.InsufficientReferenceStarsError`(`ValueError` 하위)를 낸다. 기본값으로 부르던 기존 호출이 이런 프레임에서 이제 예외를 받는다(그래서 파괴적).
  이전에는 별 1–9개로 ZP를 정하고 성공(1개면 `ZPERR` 0; 감사: 운영 5699행 중 4행 n_ref=1, 동료 대비 ZP −1.20…+0.50 mag), 0개면 그림을 켰을 때 `ZeroDivisionError`,
  껐을 때 ZP 키 없이 성공해 헤더의 이전 ZP가 요약에 남았다. 틀린 결과를 내는 경로라 deprecation 없이 바꿨다. `strict=False`면 이전 동작.
  `ImageMethod.photometric_calibration`도 같은 인자를 넘긴다.
  예외는 ZP 계산·헤더 갱신·그림·파일 쓰기 전에 난다. 그래서 photcal 자신은 헤더·FITS·카탈로그 ZP 열·`.refcat`을 쓰지 않는다.
  다만 그림을 켰으면 재시도 중 별 선택 그림은 이미 저장돼 있을 수 있고, 같은 영상의 앞 단계 산출물은 그대로 남는다.
  레시피 영향: process_images·stack(스택 영상)·forced_photometry `reference_stars`·`--psf`의 `ZP_PSF`(`PSFPhotometry.calibrate_zp`)는 그 영상이 실패 행이 된다
  (`error='InsufficientReferenceStarsError: …'`). process_images에서 남는 것은 그 패스의 `.cat`(ZP 열 없음)·마스크·배경이고,
  2차 패스에서 실패하면 1차 photcal이 쓴 영상 헤더 ZP·`.refcat`·1차 그림도 남는다(실패 행이라 이후 레시피는 쓰지 않는다).
  DIA 내부 재투영 science·reference의 rough photcal 두 곳은 `strict=False`로 이전처럼 진행한다.
- `PhotometricCalibration.photometric_calibration(save_image=True)`(기본)이 ScienceImage를 저장할 때, 그 영상이 savepath의 자기 파일이고 data setter로 바꾸지 않았으면 헤더만 쓴다(`ScienceImage.write_header`, 아래 「추가」). 그래서 photcal 전에 배열을 제자리에서 고치고(`img.data[...] = …`) 저장하지 않은 경우, 이전과 달리 그 데이터 변경은 디스크에 쓰이지 않는다. 데이터를 바꿨다면 photcal 전에 `write()`를 부른다. ezphot 레시피·내부 호출에는 해당 경우가 없다(speed7 호출자 조사).
### 수치 변경
- `Subtract.find_transients`: convim `i`(`CONVOL00=IMAGE`, science가 reference보다 선명할 때 auto가 고름)이면 `sub_`를 만든 직후, 측광 전에
  차영상 헤더 `ZP_APER_k`에 ΔZP_k = 2.5 log10(중앙값 F_conv,k / F_sci,k)를 더한다. hotpants `-n i`(기본 normim)는 `sub_`를 science 플럭스 스케일로 두지만 PSF는
  reference PSF라서, science PSF의 구멍 손실로 정한 science ZP를 그대로 쓰면 `sub_`의 구멍 등급이 어둡게 나왔다(감사: forced 10″ 중앙값 +9–12 mmag, 최대 약 +29).
  F는 `conv_<name>`(hotpants가 convolve한 science, science 플럭스 스케일)과 `sci_<name>`에서 같은 별(DIA 내부 재투영 science rough photcal이 고른 기준성: 밝고 고립·FLAGS 0;
  상자 안 픽셀이 유한하고 hotpants 채움값이 없는 별)의 구멍 합 − 고리(15″ 또는 최대 반경 + 5″부터 10″ 폭) 3σ 클립 평균 × 면적.
  구멍 지름은 DIA 구멍 목록(seeing 배수는 science `SEEING`). 헤더 새 카드: `HIERARCH ZPSCI_APER_k`(보정 전 science 값), `HIERARCH DZPCONV_APER_k`(ΔZP),
  `ZPCONVN`(잰 별 수), `ZPCONV`(`APPLIED` 모두 보정 | `PARTIAL` 일부 | `SKIPPED` 없음; 빠진 구멍·이유는 주석). 구멍마다 별 10개 미만이거나 중앙값 비가
  [0.5, 1.05] 밖이면 그 구멍만 science ZP를 두고(그 구멍의 `ZPSCI_`/`DZPCONV_` 카드 없음) 경고 한 줄. 측정 중 오류는 `SKIPPED`와 경고로 남고 DIA는 계속한다.
  `ZPERR_APER_k`는 그대로. 반영되는 곳: `sub_*.cat`·`.candidate`·`.transient`의 ZP 열과 `MAGSKY_*`, dia·forced(`calibrate='header'`)의 차영상 `MAGSKY_APER_k`·`UL5SKY_APER_k`(밝아짐).
  예(V3, T20479 7DT14 m575 IMAGE, KSUM00 1.4956, 별 413개, `ZPCONV='APPLIED'`): ΔZP 3″ −374, 5″ −142, 10″ −15.4, 15″ −2.3 mmag(구멍이 클수록 0에 가까움, seeing 구멍도 같은 곡선 위);
  forced `MAGSKY_APER_3`이 정확히 `DZPCONV_APER_3`만큼 밝아졌다. convim `t`(같은 V3의 m450)는 바뀌지 않는다.
  옛 `sub_` 파일(헤더에 `ZPCONV` 없음)은 고치지 않는다.
- `Subtract.find_transients`의 음수 검출 pass: 반전 영상이 늘 새로 쓰이고(`inv_<name>`; 강제 종료로 남은 옛 파일은 덮어쓰며, 끝에 지움) 그 영상에서 SExtractor가 돈다.
  이전(894fc6d부터)에는 `ScienceImage.savepath`가 init 때 고정된 `filename`을 써서 반전 데이터가 디스크에 쓰이지 않고 양수 `sub_`로 SExtractor가 돌아,
  후보가 자기 자신과 매칭되어 `.candidate`·`.transient`가 늘 비었다(감사: DIA 549건 모두 0). 이제 후보·transient 수(dia 요약 `n_candidates`·`n_transients`)가 0이 아닐 수 있다
  (V3 예: T20479 m575 30·19, m450 7·1; 실제 천체인지는 스탬프로 확인하지 않았고 음수 플럭스 행·가장자리 몰림이 일부 있다).
  DIA 1회당 약 5 s 늘어난다(`inv_` 쓰기와 음수 pass SExtractor).
  부수 수정: `save=False`인 음수 pass가 `sub_*.fits.cat`을 지우던 것도 없어진다.
  걸러진 뒤 후보가 0개여도 `save=True`면 `.candidate`(그리고 `reject_variable_sources`면 `.transient`)를 0행으로 다시 써서, 음수 pass 전 후보가 든 파일이 남지 않는다.
- `Stack.stack_multiprocess`(`ImageSet.stack`, stack 레시피; median): 결합 bkgrms = sqrt(c(N)/N) × median(σ_i), c(N) = N·Var(median of N) / Var(단위 정규)의 정확값(정규 순서통계 수치적분,
  N ≤ 100 표, 그 위 근사식, N → ∞에서 π/2). N은 픽셀마다 클립 전 유한값 수(대칭 extrema 클립은 median을 바꾸지 않으므로), 그 밖의 클립은 클립 후 수.
  이전 median(σ)/√n(n = 클립 후 수)에 대한 비: N=3 ×1.160, 4 ×1.092, 5(extrema) ×0.928, 6 ×0.927, 8 ×1.004, 10 ×1.052.
  바뀌는 것(V3, N=3 스택): bkgrms 맵(×1.160), 그 맵을 쓰는 검출 문턱(`THRESHOLD` ×1.160) → 카탈로그 행 수(4236 → 3842, −9 %), `FLUXERR_*`/`MAGERR_*`(등급 분위별 비 0.96–1.13,
  어두울수록 1.16 쪽), 그에 따른 기준성 선택(`n_ref`, ZP는 수 mmag 이내). `SKYSIG`·`UL5SKY_*`는 SExtractor 전역 RMS에서 오므로 bkgrms 맵 계수로는 바뀌지 않는다(ZP·SEEING이 움직인 만큼만).
  스택 헤더 `EGAIN`(median): 첫 프레임 EGAIN × 2N/π → × N/c(N). 곱하는 배율: N=3 1.910 → 2.229, 4 2.546 → 3.353, 5 3.183 → 3.486, 6 3.820 → 4.657
  (V3 N=3 스택 실측: `EGAIN` 0.4893 → 0.5710, ×1.167). mean·weighted·sum은 그대로.
  같은 함수로 median 결합하는 master bias·dark·flat(`preprocess`)도 헤더 `EGAIN`만 같은 식으로 바뀐다(N=9 배율 5.73 → 6.02; bkgrms 없음).
- `MaskGenerator.mask_sources`(`ImageMethod.calculate_sourcemask`, process_images·stack의 소스 마스크; 속도): 검출 문턱을 photutils `detect_threshold`와 같은 뜻
  (마스크 밖 유한 픽셀의 sigma-clip 평균 + nsigma × sigma-clip 표준편차, σ·반복 횟수 그대로)으로 계산하되, sigma-clip을 float64 1-D 사본에서 astropy C 경로(axis 지정)로 돈다
  (이전: float32 영상 그대로의 느린 경로). 문턱값이 아주 조금 움직인다: T05785 1장 벤치에서 상대 −5.5e-7(약 0.00002 ADU), 문턱 위 픽셀 판정 6개 차이.
  그 때문에 소스 하나의 면적·중심이 바뀌면 마스크 원 반경이 달라져 소스 마스크(`.srcmask`)가 몇 픽셀 다를 수 있고, 그 마스크를 쓰는 배경·오차 맵과
  카탈로그·ZP가 따라 아주 조금 움직일 수 있다(V3: T05785·T10796 7DT m500 각 1장에서는 srcmask를 포함한 모든 산출물·요약이 바이트 동일 — 문턱 차이가 결과에 나타나지 않았다; T05785 8장(7DT03 m500·m525, 7DT02 m450) 0.13.5 대비: 2장에서 srcmask 6·90픽셀 차, 그중 1장(m525)만 하류로 번져 n_ref 193 → 192, SEEING +0.0005″, ZP_APER_3 +3.2e-5 mag, forced MAGSKY 약 +3e-5 mag, 나머지 6장 동일). 문턱 비교는 float32 영상 대 float64 스칼라(이전: float64 문턱 배열 — 벤치에서 photutils detect_threshold 반환 dtype float64 확인; 차이의 원인은 비교 방식이 아니라 클립 통계 경로). 이 단계 약 7.5 → 3 s(벤치, 네이티브 대비 5.6 → 3.2 s).
### 추가
- `ScienceImage.write_header(verbose=True)`: 영상 파일의 헤더만 쓴다. savepath에 파일이 있고 그것이 이 객체의 파일(`path`)이며, 데이터를 메모리에서 바꾸지 않았고(data
  setter 이후 `write()` 전이 아님), 파일이 HDU 1개이고, `write()`가 쓸 구조 카드(SIMPLE, BITPIX, NAXIS, NAXISn, EXTEND, BZERO, BSCALE, BLANK, GROUPS, PCOUNT, GCOUNT)가
  파일과 같으면, `fits.writeto`가 만드는 것과 같은 헤더(`fits.PrimaryHDU(self.data, self.header).header`)로 디스크의 primary 헤더를 바꾼다(`fits.open(mode='update')`,
  화소는 읽거나 쓰지 않음; 헤더가 2880 B 블록을 더 필요로 하면 astropy가 파일을 다시 쓴다). 그 밖에는 `write()`. `.info`·`path`·'Saved' 출력은 `write()`와 같다.
  배열을 제자리에서 고친 것(`img.data[...] = …`)은 알아채지 못하므로 그때는 `write()`를 쓴다.
### 수정
- `PhotometryHelper.run_sextractor`: `target_mask`(FLAG_IMAGE)를 주면 `sexflag.param`(구멍 벡터 `[5]` 고정)을 그대로 써서 구멍 수가 5개로 잘리거나
  (구멍이 더 많을 때) 빈 열이 생기던(더 적을 때) 것을 고쳤다. 이제 마스크가 있으면 `sexflag.param`을, 없으면 `sex.param`을 바탕으로 같은 방식으로 `PHOT_APERTURES` 수에 맞춘
  임시 param을 쓴다(구멍 1개 이하면 이전처럼 바탕 파일 이름). 마스크를 준 `photometry_sex`/`sex_photometry` 전부가 해당한다(DIA `sub_*.cat`·음수·reverse pass,
  마스크를 넘긴 사용처의 호출). 그래서 `NPIX_APER_k`/`PIXSIZE_APER_k`가 실제 구멍 열과 짝이 맞는다(이전 DIA는 구멍 7개 중 MAG/FLUX 열이 5개뿐이라 `NPIX_APER_5`/`_6`·`PIXSIZE_APER_5`/`_6`이 짝 없이 남았다).
  마스크 없는 경로(process_images·stack)의 명령·param 내용은 그대로다. 호출자가 `sex_params['PARAMETERS_NAME']`를 주면 마스크가 있어도 이제 그 값을 쓴다(이전: `sexflag.param`으로 덮어씀).
- `Subtract.find_transients`: 재투영 science의 rough photcal이 예외로 실패하면 이어지는 `NameError`로 원인이 가려지던 것을 고쳤다(transient 기준 CLASS_STAR 하한 0.0, ELONGATION 상한 2.0 사용).
- `Subtract.find_transients`: reference로 `ScienceImage`를 넘기면 임시 사본이 원래 파일 이름으로 target 폴더에 쓰이고 끝에 지워져, 같은 폴더의 원본 reference와 사이드카가
  지워질 수 있던 것을 고쳤다(임시 사본은 uuid 이름). `ReferenceImage`(레시피)는 이전에도 영향 없음.
- `PhotometryHelper.run_astrometry`(in-place, `target_outpath`가 입력과 같은 경로; `Platesolve.solve_astrometry`·`ImageMethod.platesolve`·process_images platesolve 단계):
  rename 직후부터 명령 조립·solve-field 실패·타임아웃·실행 파일 없음·출력 없음 등 어떤 예외든 `<stem>_tmp.fits`로 옮겨 둔 입력을 원래 이름으로 되돌린다(`os.replace`). 이전에는 성공 여부와 무관하게 지워 입력이 사라졌다
  (감사: 운영 112장). 성공 판정은 `.solved`와 함께 출력 파일(`--new-fits`)이 있어야 한다(이전: `.solved`만). 성공 경로의 명령·파일 이름은 같다.
- `recipes.process_images`/`process_image`: 헤더 값(`telname`·`filter`·`obsdate`·`exptime`)을 try 안에서 읽어, 파싱 실패는 그 영상만 `step='load'` 실패 행이 된다(이전: 배치 전체 중단, 요약 없음).
  요약 열 순서는 그대로.
- `recipes.process_images`·`recipes.target_photometry`: DataBrowser 검색에서 버리는 파생 접두어 `DERIVED_PREFIXES`에 `sci_`·`ref_`(DIA가 남기는 재투영 science·reference) 추가.
  dia를 돌린 아카이브 폴더를 다시 process_images하면 이들이 원본처럼 처리되어 stack에 같은 노출이 두 번 들어가고, target_photometry 광도곡선에도 섞일 수 있었다. `--paths`로 준 파일은 이전처럼 거르지 않는다.
### 변경 (성능 — 수치·출력 동일)
- process_images 계산 단계 중복 제거. 영상·카탈로그·마스크·배경·오차 맵·헤더(키·값·순서)·요약 CSV는 바뀌지 않는다(V3 T05785·T10796에서 `.fits`·`.cat`·`.refcat`·마스크·bkgmap·bkgrms·요약 CSV 바이트 동일; `.info`는 경로 문자열만 다름).
  wfm 1장, `--n-proc 1`: 그림 켬 82 → 69 s / 79 → 67 s, `--no-figures` 66 → 53 s / 65 → 52 s(프레임당 약 12–13 s).
  - BackgroundGenerator.estimate_with_photutils: 바로 앞 호출과 픽셀·마스크(sha1)·설정이 정확히 같으면 Background2D와 global offset을 한 번 재사용한다(calculate_bkg 다음 calculate_bkgrms / calculate_errormap_from_image). 맵 보간, 헤더 갱신, 저장, 그림은 그대로 실행된다. 재사용된 호출에서는 Background2D 생성 경고가 다시 나오지 않고, 반환되는 Background2D는 앞 호출에서 만든 것의 사본이다. 호출마다 영상 해시 비용(61 Mpx에서 약 0.2 s)이 추가된다.
  - BaseImage.wcs: WCS가 읽는 헤더 카드(키·타입·값)가 바뀌지 않으면 WCS(header)를 다시 만들지 않고 캐시의 deep copy를 반환한다. 반환값을 바꿔도 캐시에 영향이 없고, 헤더를 제자리에서 고치거나 교체해도(platesolve 등) 바로 반영된다. WCS 생성 경고는 다시 만들 때만 나온다. 이미지 객체를 pickle할 때 캐시는 빠진다.
  - MaskGenerator.mask_sources: SourceCatalog 표를 쓰는 열(area, max_value, centroid)만 계산한다.
  - SkyCatalogUtility.get_catalogs: 같은 인자이고 요약표·카탈로그 파일(inode, 크기, mtime)이 그대로이면 마지막 아카이브 결과의 복사본을 반환한다(photometric_calibration 1·2차). Vizier 조회 결과는 캐시하지 않는다. 적중한 호출에서는 verbose 출력이 생략된다.
- 계산 단계 추가 정리(위 「수치 변경」의 `mask_sources` 문턱 말고는 출력 동일 기대; V3 T05785·T10796(wfm, n-proc 1): process_images 영상·카탈로그·마스크·배경·요약 바이트 동일, 2장 105 → 71 s(그림 끔, 장당 약 −17 s, 최대 RSS 3.57 → 3.90 GB); forced 개구 4.3–4.6 → 3.4–3.9 s, `--psf` 6.5–8.1 → 5.8–5.9 s(wall, 결과 동일, 최대 RSS 3.07 → 2.0–2.6 GB)):
  - MaskGenerator.mask_sources: 소스 분할을 photutils `detect_sources`와 같은 규칙(문턱 초과 & 마스크 밖, 8-연결, `DETECT_MINAREA` 이상, 남은 라벨을 원래 순서대로 1..n)으로
    scipy `ndimage.label` 한 번 + 픽셀 수(bincount) + 번호표로 만든다(이전: 성분마다 Python 루프). 같은 문턱에서 분할 배열이 같다(T05785 벤치 4.0 → 0.66 s).
    소스가 없을 때 photutils의 `NoDetectionsWarning`은 더 나오지 않는다(기존 "No sources detected to mask." 출력은 그대로).
  - BackgroundGenerator.estimate_with_photutils: 재사용하는 호출(calculate_bkgrms)이 배경 지도 보간(zoom, 61 Mpx 약 3.5 s)을 다시 하지 않는다. 캐시에 오프셋·NaN 적용 전 지도를 함께 둔다
    (프로세스마다 지도 1장, 61 Mpx float32 약 245 MB가 재사용되거나 다음 호출까지 남는다). `BKGVALU`·`BKGSIG` 등 헤더 값은 같다.
  - BackgroundGenerator의 전역 오프셋(`_estimate_global_offset`, 비공개): sigma-clip 뒤 쓰는 평균만 계산한다(중앙값·표준편차 생략; 이 함수가 돌려주는 std는 sigma-clip 모드에서 NaN, 쓰는 곳 없음).
  - AperturePhotometry.sex_photometry: 배경을 뺀 영상의 잔차 통계(`[BKG] residual …` 출력용)를 verbose일 때만 계산한다.
  - SkyCatalog·SkyCatalogUtility: sky catalog 요약표(`CATALOG_DIR/summary.ascii_fixed_width`) 파싱을 파일 상태(inode, 크기, mtime, 읽기 전에 잰 값)마다 한 번만 하고 사본을 돌려준다
    (get_catalogs, objname·좌표로 카탈로그 정보 찾기). Vizier 조회 뒤 요약표를 고쳐 쓰는 경로는 그대로 읽고 쓴다.
  - AperturePhotometry.circular_photometry(forced): 픽셀 오차(`calc_total_error`)를 모든 구멍을 담는 상자 안에서만 계산한다(상자 밖은 0, aperture_photometry가 읽지 않음;
    위치가 유한하지 않으면 이전처럼 영상 전체). 배경을 빼는 경우 원본 영상의 바이트 순서 변환 사본을 더 만들지 않는다.
  - recipes.forced_photometry(`--psf`): ePSF·PSF 측광에 쓰는 영상·배경·오차 맵(차영상이면 `sub_`·`conv_`도)의 빅엔디안 데이터를 메모리에서 한 번만 네이티브로 바꿔 둔다
    (`build_epsf`·`psf_photometry`·잡음 비가 각자 사본을 만들던 것). 파일은 건드리지 않는다.
- 계산 단계 정리 3(출력 동일 기대, 전역 오프셋은 아래 조건; V3: 전역 오프셋 평균은 차이가 난 두 장에서도 이전 경로와 비트 동일(차이는 위 문턱에서 시작); T05785 8장 그림 끔 0.13.5 → 이 버전: n-proc 1 537 → 245 s(장당 67 → 31 s, 2.2배), n-proc 8 80 → 43 s(1.9배), 프로세스 트리 PSS 최고 n1 3.57 → 3.44 GB, n8 25.4 → 20.8 GB; forced 16행 n1 21.0 → 9.1 s, n8 5.7 → 6.1 s, PSS 최고 n1 2.89 → 1.55 GB, n8 15.5 → 7.5 GB):
  - BackgroundGenerator의 전역 오프셋(`_estimate_global_offset`, 평균 경로): 같은 sigma-clip(중앙값 중심·표준편차 폭, σ, 반복 5)을 astropy C 경로(axis 지정)로 돌리고,
    `SigmaClippedStats.mean()`과 같은 nanmean으로 평균을 낸다(T05785 벤치 4.9 → 2.4 s, 평균 비트 동일). 중앙값 경로는 그대로.
    단, C 경로는 마지막 경계를 원래 데이터 전체에 다시 적용하고 이전 경로는 반복마다 줄인 데이터에서 판정하므로, 잘리는 픽셀이 드물게 달라져
    평균(→ 배경 지도)이 마지막 자리에서 다를 수 있다(V3 바이트 비교로 확인; 다르면 이 항목을 「수치 변경」으로 옮긴다).
  - BackgroundGenerator.estimate_with_photutils(2D, 캐시 미스): Background2D를 만든 직후 두 저해상도 mesh를 만들고, `background_rms`의 전체 크기 보간(zoom)을
    프로세스당 스레드 1개에서 시작해 배경 보간·전역 오프셋과 겹친다(scipy zoom은 GIL을 놓는다). 그 결과는 같은 Background2D를 받은
    다음 `ErrormapGenerator.calculate_errormap_from_image`(calculate_bkgrms, 재사용 호출 포함)가 쓴다. 다른 호출자와 `Background2D.background_rms` 값은 그대로다.
    오차 맵을 만들지 않는 실행(bkgrms를 받은 stack 경로 등)에서는 이 보간이 쓰이지 않고 CPU만 쓴다(장당 약 3.5 s). 결과 1장(61 Mpx float32 약 245 MB)이 다음 호출까지 남는다.
    스레드가 실패하면 그 자리에서 이전처럼 다시 계산한다. fork한 자식 프로세스는 부모의 스레드·결과를 쓰지 않는다.
  - Catalog.data: 첫 줄이 Catalog.write(`'ascii'`)가 쓰는 평범한 공백 구분 머리줄이면(아래 조건) `'ascii.basic'`을 먼저 시도한다. 실패하면 이전 순서
    (fits, ascii.sextractor, ascii, …). 이런 파일은 이전 순서에서도 'ascii' 추정이 같은 FastBasic 리더로 읽으므로 열·dtype·값이 같다
    (실제 `.cat`·`.refcat`·`.circ.cat` 20개 벤치 동일, 2.3배). 첫 줄이 `#`(SExtractor ASCII_HEAD, ECSV, 주석)나 `SIMPLE`(FITS)로 시작하거나,
    `,`·`|`·탭·따옴표가 있거나, 이름이 2개 미만이거나, 숫자로 읽히는 이름이 있거나, 둘째 줄의 문자가 한 종류뿐이면 이전 순서 그대로다.
- 쓰기량·import 정리(출력 동일 기대; speed6 V3 T05785(wfm, 헤더 갱신은 이전 자동 판정 방식): 산출물·요약·forced 바이트 동일(.info 경로만); 32장 n-proc 16 130 → 103 s, 디스크 쓰기 61.0 → 39.0 GB(장당 1.91 → 1.22 GB; subbkg_ 0.49 + 헤더만 쓰기 약 0.20 GB), 프로세스 트리 PSS 최고 40.3 → 46.1 GB; 2장 n-proc 1 69.0 → 63.9 s; forced 1회 4.7 → 4.2 s, forced_photometry import 2.46 → 1.66 s. write_header로 바꾼 뒤(speed7 V3, 이전 자동 판정 대비): 산출물·요약·forced·DIA(T20479 m575) 동일(T20479 재처리·DIA 헤더의 DATE·iso 경로 카드만 다름), 32장 n16 쓰기량 동일(39.0 GB), 시간·PSS는 측정 잡음 범위):
  - AperturePhotometry.sex_photometry(`target_bkg` 맵을 줄 때): SExtractor 입력으로만 쓰고 지우는 `subbkg_<name>` 영상(과 `.info`)을 영상 폴더 대신
    `/dev/shm`(쓰기 가능하고 여유가 영상 크기의 2배 이상일 때), 아니면 시스템 임시 폴더(같은 조건)의 새 하위 폴더(`ezphot_subbkg_*`)에 쓰고,
    끝나면 예외·SExtractor 실패 때도 그 폴더를 지운다(이전: 실패하면 영상 폴더에 남음). 둘 다 안 되면 이전처럼 영상 폴더에 쓴다(실패 때 남는 것도 이전과 같음).
    카탈로그·sidecar 위치와 내용은 그대로.
    `save_fig=True`면(그 그림이 영상 옆에 남으므로) 이전처럼 영상 폴더에 쓴다. 병렬 실행에서는 영상당 약 245 MB(61 Mpx)가 잠깐 RAM(`/dev/shm`)을 쓴다.
  - PhotometricCalibration.photometric_calibration(`save_image=True`, 기본): 영상은 헤더만 바뀌므로 ScienceImage면 새 `ScienceImage.write_header()`로 쓴다(아래 「추가」).
    그 영상의 파일이 이미 savepath에 있고(`path` = savepath) 데이터가 메모리에서 바뀌지 않았으면 헤더만, 아니면 이전처럼 영상 전체를 쓴다(process_images·stack 1·2차 photcal,
    DIA 재투영 science의 rough photcal). ReferenceImage 등 다른 클래스는 이전처럼 전체 쓰기. 사용처 확인: 이 영상을 savepath의 파일에서 읽은 뒤 `img.data[...] = …`처럼
    배열을 제자리에서 고치고 `save_image=True`로 그 데이터까지 저장되기를 기대했다면, 이제 헤더만 쓰이므로 photcal 전에 `write()`를 부른다(`img.data = …`로 바꾼 경우는 알아채고 전체를 쓴다).
  - `ezphot.dataobjects`: `PhotometricSpectrum`·`LightCurve`·`Spectrum`(과 그 모듈)을 처음 쓸 때 import한다(PEP 562; specutils·pyphot 등을 import 시점에 불러오지 않음).
    `ezphot.recipes`: 레시피 함수(`process_images`, `stack`, `dia`, `forced_photometry`, …)를 처음 쓸 때 그 모듈에서 import한다. `from ezphot.recipes import X`,
    `ezphot.recipes.X`(함수), `import ezphot.recipes.dia`, `python -m ezphot.recipes.<recipe>`는 이전과 같다(함수와 이름이 같은 모듈이 import되어도 `ezphot.recipes.<name>`은
    이전처럼 함수). `ezphot.recipes.defaults`·`.status`도 이전처럼 바로 접근된다. 레시피 모듈의 HOME 기반 경로(`status.LOG_ROOT`, `visualize.VIZ_ROOT`)는 그 모듈을
    처음 import할 때 정해진다(이전: `ezphot.recipes` import 때). `python -m ezphot.recipes.<recipe>`의 runpy "found in sys.modules" 경고는 더 나오지 않는다.
    `import ezphot.dataobjects`만으로 `ezphot.utils`(LightCurve·PhotometricSpectrum이 쓰는 CatalogQuerier)가 불러와지던 부수 효과가 없어진다(필요하면 직접 import).

## 0.13.5 (2026-11-27)
(속도.) 기본 설정에서는 시그니처·반환값·카탈로그 열·헤더·레시피 요약·남는 산출물 파일·측광 수치가 그대로다.
공개 기본값 하나(`recipes.defaults.PHOTOMETRY['save_fig']`)가 바뀐다(아래, 호환).
측정(0.13.4, 7DT 100초 프레임 1장, `process_images --n-proc 1`, 그림 포함, flock을 지원하지 않는 NFS 호스트): 175 s 중 아래 락 대기 약 90 s, `.subbkg.png` 약 4 s.
변경 후(같은 프레임·호스트): 그림 포함 175 s → 80 s, `--no-figures` 160 s → 65 s. `.fits`·`.cat`·`.refcat`·마스크·배경 파일은 바이트 단위로 같고 요약 CSV도 같다.
### 수정
- `PhotometryHelper.run_sextractor`: 개구 수를 맞춘 임시 `sex.param`을 만들 때 기본 param 파일(`SEX_DIR/sex.param`)을 `portalocker` 락 없이 읽는다.
  flock을 지원하지 않는 NFS에서는 락이 30 s 재시도 뒤 실패하고 나서야 락 없이 읽었으므로(0.4.17부터; 그 전에는 30 s 뒤 측광 실패) 이 파일을 읽는 SExtractor 실행마다 30 s를 기다렸다
  (process_images 1장 = seeing 추정 1회 + 본측광 2회 = 약 90 s). 실행 중 ezphot은 이 파일을 쓰지 않고
  (`Configuration.initialize`의 설정 복사뿐이며 그것도 락을 잡지 않았다), 같은 함수가 바로 앞에서 이 파일을 락 없이 임시 폴더로 복사하고 있었다.
  읽는 내용과 임시 param 파일은 같다. `photometryhelper`는 더 이상 `portalocker`를 import하지 않는다(`requirements.txt`의 `portalocker`는 그대로).
- `recipes.defaults.PHOTOMETRY`: `save_fig` 기본 `True` → `False`(process_images와, process_image를 쓰는 stack의 `photometry` 섹션).
  `visualize=False`(기본)에서 이 값이 만드는 그림은 `subbkg_<img>.subbkg.png` 하나뿐이고 측광 끝에 `subbkg_<img>*`와 함께 늘 지워졌다(갤러리 미사용). 이제 그리지 않는다.
  `config={'photometry': {'save_fig': True}}`로 예전처럼 그릴 수 있다. `photometry` 섹션에 `visualize=True`를 준 호출은 카탈로그 그림 `<img>.fits.cat.png`도
  `save_fig=True`일 때만 저장된다. photcal(1차 포함)·sourcemask·bkgmap·bkgrms 그림은 그대로다. `--no-figures` 설명에서 photometry subbkg 그림을 뺐다.

## 0.13.4 (2026-11-27)
(내부, 그림만.) 카탈로그·헤더·`update_kwargs`·반환값·인자·레시피 요약은 바뀌지 않는다. 바뀌는 것은 `zp_map`을 켠(기본) photcal의 `.zp_2d.png` 내용과 갤러리 표시뿐이다.
### 수정
- `PhotometricCalibration.photometric_calibration`(`visualize` 또는 `save_fig`일 때): `zp_map`이 켜져 있으면 `.zp_2d.png`가 실제 `ZPPOS_<k>` 보정 그림이 된다.
  지도를 맞춘 측광 열마다 한 줄 3칸(mmag, RdBu_r, 줄마다 대칭 색 범위 = 맞춤에 쓴 별의 보정 전 잔차 |값|의 98 백분위, 최소 5 mmag):
  왼쪽 지도 별의 보정 전 잔차 r = 기준 등급 − `MAG_<k>` − `ZP_<k>`(채운 점 = 맞춤에 쓴 별, 회색 x = 클립 등으로 빠진 별),
  가운데 영상 전체의 `ZPPOS_<k>`(clamp 포함) 연속 지도 + 등고선 + clamp 범위 점선, 오른쪽 보정 후 잔차 r − `ZPPOS_<k>`(색 항·c0는 빼지 않음).
  잔차 두 칸은 맞춤에 쓴 별의 중앙값을 빼서 보이고, 줄 제목에 모형·별 수·`RMS0`→`RMS`·보정 전후 robust σ(1.4826·MAD), 후퇴(`const`) 열은 그 사실을 적는다.
  dpi 150(이전 300). 이전 그림(ZP 기준성에 따로 맞춘 픽셀 좌표 `Polynomial2D(degree=2)`)은 실제 보정 모형과 달랐다.
  `zp_map=None`이면 이전 그림 그대로다. 그림을 만들다 실패하면 `[WARN]` 한 줄만 남기고(verbose와 무관하게) 계산은 그대로 진행한다.
- `recipes.visualize`: 측광 탭의 `.zp_2d.png` 캡션 'ZP 공간 분포' → '2D ZP 지도'(0.13.2 이하·zp_map=None의 옛 그림에도 맞는 중립 문구), 이 그림만 4:3 상자 대신 한 줄 전체 폭·원래 비율로 보이고
  썸네일 높이 제한을 6000 px로 둔다(다른 그림 1400 px 그대로). 옛 `.zp_2d.png`(0.13.2 이하나 `zp_map=None`)도 같은 캡션·배치로 보인다.

## 0.13.3 (2026-11-26)
시그니처·반환값·카탈로그 열·출력 파일 이름과 위치는 그대로다. 기본 설정에서 예전에 성공하던 프레임의 결과도 그대로다.
예전에 실패하던 프레임 중 일부가 이제 처리되어 결과가 생긴다. 기본이 아닌 `dynamic_mag_range=True`에 그림을 켠 실행은 성공하던 프레임도 바뀔 수 있다(아래).
### 수정
- `photometric_calibration`: `save_fig=True` 또는 `visualize=True`일 때 seeing·ZP·ZP 오차가 NaN이면
  `ValueError: Axis limits cannot be NaN or Inf`로 실패하던 것을 고쳤다.
  - 고친 곳은 `select_stars`의 seeing 축(선택 뒤 별이 0개이거나 FWHM 열이 없을 때)과 `determine_reference_mag_range`의 ZP·ZP 오차 축이다.
  - 이제 값이 유한할 때만 그 축 범위를 정하고, 그림은 그대로 저장한다. 계산과 반환값은 바뀌지 않는다.
  - 결과가 바뀌는 프레임: 그림을 켜고 실패하던 프레임은 `photometric_calibration`의 재시도(`mag_max` +0.5, `classstar_lower` −0.1, 최대 5회)가
    끝까지 돌아, 그림을 끈 실행과 같은 ZP·기준성으로 처리된다. 그림을 켠 실행과 끈 실행의 결과가 같아진다.
  - **수치 변경**(기본이 아닌 옵션) `dynamic_mag_range=True`(기본 False)에 그림을 켠 경우: `determine_reference_mag_range`의 시도(bin 폭 × 클리핑 9가지) 중 ZP가 NaN인 시도는
    예전에는 그림 단계의 예외로 버려졌다. 이제는 그림을 끈 실행처럼 평가되어, 범위 조건을 통과하면 선택될 수 있다
    (그러면 거친 ZP가 NaN이 된다). 이 옵션을 쓰는 사용처는 그림을 끈 실행과 같은 결과가 되는지 확인한다.
    영향 크기: 측정하지 않음. 기본 설정(레시피·DIA)과 baseline에는 해당 없음.
- `PhotometryHelper.run_sextractor`: 명령줄의 파일 경로가 길면(SExtractor 2.28에서 약 256바이트 이상) SExtractor가
  `buffer overflow detected`로 중단(exit −6)하던 것을 고쳤다.
  - 200바이트를 넘는 경로만 호출마다 고유한 임시 디렉터리(실행 cwd) 안의 짧은 이름으로 넘긴다.
    - 대상: 위치 인자 영상, `-c`, `WEIGHT_IMAGE`, `FLAG_IMAGE`, `PARAMETERS_NAME`, `CATALOG_NAME`. 쉼표로 나열한 경로는 하나씩 본다.
    - 입력은 원래 파일 이름의 심볼릭 링크로 넘긴다. 이름이 겹치면 `1_` 같은 번호를 앞에 붙인다.
    - 카탈로그는 임시 디렉터리에 쓰고, 성공하면 원래 경로로 옮긴다.
  - 같은 함수를 쓰는 `run_scamp`·`run_psfex`의 SExtractor 단계도 함께 고쳐진다.
  - 경로가 200바이트 이하면 명령은 0.13.2와 똑같다. 긴 경로에서는 로그의 `RUN COMMAND` 줄만 짧은 이름으로 바뀐다.
  - 긴 카탈로그 경로에서 SExtractor가 실패하면 그 경로에 아무것도 쓰지 않는다.
    0.13.2까지는 그 경로에 0바이트 `.cat`이 남았고, 같은 이름의 기존 카탈로그가 있으면 0바이트로 덮였다
    (합성 시험과 0.13.0 실제 사례 LDS749B m375w로 확인). 지금은 기존 파일이 그대로 남는다.
    짧은 경로는 예전과 같다(실패하면 0바이트 `.cat`이 남을 수 있다).
  - 사용처 확인: 경로가 길어 실패하던 프레임(긴 격리·작업 디렉터리 등)이 이제 처리된다.
    0바이트 `.cat`이 있는지로 실패를 판단하던 사용처는 예외(`ExternalToolError`)로 판단해야 한다.
  - SCAMP·SWarp·hotpants·solve-field 본체는 바꾸지 않았다. 같은 길이 한계가 있는지는 확인하지 않았다.

## 0.13.2 (2026-11-26)
기존 열·헤더 값과 레시피 요약은 바뀌지 않는다(`ZP_*`, `ZPERR_*`, `MAGSKY_*`, 색·등급 항, `SEEING` 등). 별로 ZP를 맞추는 카탈로그에 열 두 종류와
헤더 키 `ZPM2D_*`가 **기본으로** 붙는다(호환 추가).
### 추가
- `PhotometricCalibration.photometric_calibration` / `ImageMethod.photometric_calibration(..., zp_map='plane+r2+r4', zp_map_min_stars=30)`(시그니처 끝):
  측광 열 `MAG_<k>`마다 2D ZP 지도를 맞춰 카탈로그와 기준성 카탈로그(`.refcat`) **맨 뒤에** `ZPPOS_<k>`(mag, 더하는 위치 보정량)와
  `MAGPOS_<k>` = `MAGSKY_<k>` + `ZPPOS_<k>`를 붙인다. 영상은 고치지 않는다.
  - 지도용 별: ZP 기준성과 같은 품질 컷(최종 `mag_upper`·`classstar_lower` 포함)에서 영역 컷(`ra_deg`/`dec_deg`·`radius_arcsec`, `inner_fraction`)만 뺀
    영상 전체의 별 → 기준 카탈로그와 매칭. ZP 기준성 선택과 `ZP_*`는 그대로다.
  - 모형: r = (기준 등급 − `MAG_<k>`) − `ZP_<k>` = c0 + 위치 항 + k·색. u = (`X_IMAGE` − xc)/s, v = (`Y_IMAGE` − yc)/s(0-based 영상 중심,
    s = max(NAXIS1, NAXIS2)/2). `'plane+r2+r4'`(기본) u, v, u²+v², (u²+v²)²; `'plane+r2'` u, v, u²+v²; `'plane'` u, v; `'quad'` u, v, u², v², uv; `None` 끔(새 열·헤더 키 없음, 0.13.1과 같은 산출물 — 코드상; 실행 확인은 0.13.1 트리 대비 켬 실행으로만).
    색은 방해 변수(기준 카탈로그 g−r, 없으면 색 항 목록에서 가용한 첫 쌍; 색이 없는 별은 맞춤에서 뺌)이고 보정량에는 넣지 않는다.
    가중 1/(`MAGERR_<k>`² + 0.01²), 3σ 반복 클립.
  - `ZPPOS_<k>` = 위치 항만(u, v는 지도 별 범위로 clamp) − 그 열의 ZP 기준성(클립 뒤) 평균 → ZP 기준성에서 평균 0이라 `ZP_<k>`의 뜻은 그대로다.
  - 후퇴: 클립 뒤 지도 별이 `zp_map_min_stars`개 미만이거나 맞춤이 특이하면 `ZPPOS_<k>` = 0, `MAGPOS_<k>` = `MAGSKY_<k>`, 헤더 모형 `const`.
    `X_IMAGE`/`Y_IMAGE`가 없는 카탈로그는 열을 만들지 않는다(경고 한 줄). `zp_map`이 위 값이 아니면 `ValueError`.
  - 헤더(`update_header=True`일 때, 다른 키 뒤에; 대부분 HIERARCH(`ZPM2D_XC`/`ZPM2D_YC`는 일반 키)): `ZPM2D_MODEL`, `ZPM2D_XC`/`ZPM2D_YC`/`ZPM2D_SCALE`, clamp 범위 `ZPM2D_UMIN`/`UMAX`/`VMIN`/`VMAX`,
    `ZPM2D_COLOR`, `ZPM2D_NMIN`, 열마다 `ZPM2D_<k>_MODEL`·`_N`·`_C1`…`_Cn`(위치 항 계수, mag)·`_OFF`·`_RMS0`·`_RMS`(맞춘 별의 r / 지도+색 맞춤 잔차 표준편차 — 감소분에 색 항 몫 포함).
    `ZPPOS_<k>` = Σ Cᵢ·항ᵢ(clamp된 u, v) − OFF. 반환 `update_kwargs`에도 같은 키가 들어간다.
- 레시피: `defaults.PHOTCAL`에 `zp_map='plane+r2+r4'`, `zp_map_min_stars=30`. process_images·stack(`.cat`/`.refcat`), forced_photometry `reference_stars`
  (`.circ.cat`/`.circ.refcat`), PSF를 켠 forced의 `ZP_PSF` 카탈로그(`.psf.cat`의 `ZPPOS_PSF`/`MAGPOS_PSF`)에 새 열이 생긴다.
  끄기: `config={'photcal': {'zp_map': None}}`. 요약 CSV 열과 값, target_photometry·qa·visualize·dia는 그대로(새 열을 읽지 않는다).
  - forced `reference_stars`와 `ZP_PSF`는 카탈로그에 있는 refcat 별(process_images의 영역 컷 안)로만 맞추므로 지도 범위가 영상 전체가 아니다(clamp).
- 새 기본 `'plane+r2+r4'`의 근거(Calibration v13 별 표, 10″, 2,381장, S/N ≥ 50, 프레임당 별 중앙 126, 프레임마다 맞춤에 안 쓴 별로 교차검증;
  `'plane+r2'` → `'plane+r2+r4'`): 가운데(r < 1500 px) 평균 −2.6 → −0.3 mmag(상수 ZP −4.5), 구석(r > 4750 px) 영상별 rms 11.5 → 6.2 mmag,
  전체 별 흩어짐 18.82 → 18.95 mmag(상수 21.32). 맞춤 별을 60개로 줄이면 흩어짐 19.2 → 19.6이지만 가운데·구석은 여전히 나아진다.
  3·4차 전체 다항식은 흩어짐 19.6·20.1로 과적합이다. 남는 것: 대칭이 아닌 몫이 바깥 고리에 약 4 mmag(사분면 비대칭 rms 6.6 대 잡음 5.0).
  새 기본 재검증(격리 HOME, T05785 60장 / T10796 63장 / CALSPEC 40장): 레시피 요약이 baseline과 같고(차이 0), 후퇴(`const`) 0건.
  10″(`APER_3`) 별 ZP 흩어짐 21.9 → 15.3 / 19.7 → 16.5 / 23.8 → 19.2 mmag(`'plane+r2'`일 때 16.2 / 16.7 / 19.9), 교차검증 15.7 / 17.0 / 19.9.
  가운데(r < 1500 px, 맞춤 별 포함 영상별 평균) −7.2 → 0.8 / −2.7 → −1.9 / −5.7 → −0.3 mmag(`'plane+r2'` −1.7 / −2.1 / −4.0),
  모서리(r > 4750 px 중앙값) −4.7 → −0.3 / 0.0 → −1.6 / −1.3 → −0.1 mmag(`'plane+r2'` −6.6 / −1.3 / −4.3).
  맞춤에 안 쓴 별로 본 가운데 평균은 −4.2 → +3.9 / −1.4 → −1.6 / −2.7 → +3.6 mmag(`'plane+r2'` +1.2 / −1.7 / −0.6)로, T05785·CALSPEC에서 가운데를
  3–4 mmag 과보정하는 경향이 있다(영상별 rms는 13.3 → 10.1 / 6.7 → 4.8 / 13.3 → 11.3 mmag로 줄어든다).
  r² 계수(`C3`)와 r⁴ 계수(`C4`)는 상관이 약 −0.96이라 하나씩은 별 300개·잡음 10 mmag에서 약 6 mmag씩 흔들린다 — 두 계수를 합친 지도(평가값)로만 해석한다.
  forced `reference_stars --psf` 2장: 대상 주변 별로 맞춘 `ZPPOS` 범위가 전체 영상 지도보다 좁고(−19…+34 / −9…+12 mmag), 이상 값 없음.
- 개발 중 비교한 `'plane+r2'`의 검증(격리 HOME): T05785·T10796 process_images 산출(카탈로그 243, 헤더 123)에서 새 코드(켬)와 0.13.1의 기존 열(값·순서)과 헤더 키 값이 같고
  (헤더 키 순서는 비교 안 함), 레시피 요약도 baseline과 같다. CALSPEC 40장·stack·forced는 켬으로만 실행했다. 10″(`APER_3`) 별 ZP 흩어짐
  21.9 → 16.2 / 19.7 → 16.7 / 23.8 → 19.9 mmag(T05785 / T10796 / CALSPEC), 평면 기울기 제거; 교차검증(맞춤에 안 쓴 별)에서도 같은 크기.
  후퇴(`const`) 0건, process_images 벽시간 +0.9 %(T05785) / 0 %(T10796).
- 개발 중 비교한 `'plane+r2'`의 한계(`'plane+r2+r4'`를 기본으로 정한 이유):
  - 반지름 방향 구조를 다 잡지 못한다. 가운데(r < 1500 px) 잔차는 데이터에 따라 약 −2~−5 mmag(V3 카탈로그 값, 맞춤 별 포함: T05785 −1.7, T10796 −2.1,
    CALSPEC −4.0; Calibration v13 2,381장 교차검증 평균 −2.6, 상수 ZP −4.5).
  - 모서리(r > 4750 px) 롤오프가 남는다. 데이터에 따라 다르다: V3(r > 4750 px 중앙값, T05785 −4.7 → −6.6, T10796 0.0 → −1.3, CALSPEC −1.3 → −4.3)에서는 `MAGPOS`가 `MAGSKY`보다 1–3 mmag 더 치우쳤고,
    Calibration v13 교차검증 평균으로는 −8.2(상수 ZP) → −1.0으로 나아졌다.
  - 3″·5″ 열(`APER`, `APER_1`)은 PSF에 따른 개구 손실이 위치마다 달라 일부만 보정된다(보정 뒤 흩어짐 30 mmag대).
### 사용처 확인
- 카탈로그 열 개수·순서로 읽는 코드: 새 열은 기존 열 **뒤에** 붙는다(기존 열의 순서·값은 같다). 열 이름을 접두어로 모으는 코드는
  `ZPPOS_`/`MAGPOS_`가 `MAG_`·`MAGSKY_`·`ZP_` 접두어에 걸리지 않으니 그대로다.
- 헤더 키 수가 늘어난다(`'plane+r2+r4'`, 측광 열 n개면 10 + 9n개). 헤더를 복사해 다른 격자로 옮기는 사본(예: stack의 scale·reproject 사본)에는 원래 격자의
  `ZPM2D_*`가 따라간다 — 다른 격자에서 계수를 쓰지 않는다.
- 헤더 방식 `apply_zp`(dia, forced `header`)와 `Subtract` 내부 재격자 photcal(`zp_map=None`)은 지도를 만들지 않는다.
- `MAGPOS_<k>`는 photcal 때의 `MAGSKY_<k>` 기준으로 고정된 값이다. 이후 `apply_zp`·`apply_color_terms`·`apply_mag_terms`는 `MAGPOS_<k>`를 갱신하지 않으므로,
  그 뒤에는 필요하면 `MAGSKY_<k>` + `ZPPOS_<k>`로 다시 계산한다.
- `update_header`는 키를 지우지 않으므로 이전 실행의 `ZPM2D_*`가 헤더에 남을 수 있다(끔으로 재처리, 모형 변경 — 예: `quad` → `plane`이면 `_C4`/`_C5`가 남음).
  열마다 `ZPM2D_<k>_MODEL`(공통 `ZPM2D_MODEL`)로 항 수를 판단한다. coadd 결과 헤더에서는 stack의 `ZP*` 키 제거로 `ZPM2D_*`가 지워지고 coadd photcal이 새로 쓴다.
- 색 항: `K_COLOR_*`/`C_COLOR_*`는 이전처럼 `MAGSKY_*` 기준 잔차로 맞춘 값이라 위치 효과를 일부 흡수했을 수 있다. `MAGPOS_*`에 그대로 얹으면
  어긋날 수 있다(필드마다 수 mmag/mag).

## 0.13.1 (2026-11-25)
출력과 docstring만 바뀐다. 측광 수치·카탈로그·파일·시그니처·반환값은 그대로다.
### 추가
- `AperturePhotometry.sex_photometry` / `ImageMethod.photometry_sex`: `target_bkg=None`이고 실효 `BACK_TYPE`(`sex_params`의 값, 없으면 sexconfig 값)이
  `MANUAL`이 아니면 호출마다 `[CRITICAL]`로 시작하는 두 줄을 `verbose`와 상관없이 출력한다. SExtractor 자체 배경(AUTO)은 최빈값형 추정
  (≈ 2.5·median − 1.5·mean)이라 광자 통계로 치우친 하늘을 덜 빼서 어두운 소스를 밝게 만든다(구경 면적에 비례). 배경을 뺀 영상·차영상에서는 영향이 작다.
  - 사용처 확인: `target_bkg`(예: `ImageMethod.calculate_bkg`, 5σ 클리핑 평균)를 넘기거나 `sex_params={'BACK_TYPE': 'MANUAL', ...}`이면 출력되지 않는다.
  - `Subtract`(DIA)는 과학·기준 영상과 차영상 검출(양수·음수·역방향)에서 `target_bkg` 없이 부르므로, dia 레시피 로그에 영상당 약 5회
    (줄로는 약 10줄; 기준 영상 후보·부분 영역이 여럿이면 그만큼 더) 이 메시지가 생긴다.
    process_images·stack은 배경 맵을 넘기므로 해당 없다. 로그를 `[CRITICAL]`로 거르는 사용처는 확인이 필요하다.

## 0.13.0 (2026-11-24)
기본 설정의 레시피와 baseline 결과는 바뀌지 않는다: `forced_photometry_psf`는 그대로 기본 꺼짐이다. PSF를 켠(`--psf`) forced_photometry 값만 바뀐다.
### 수치 변경
- forced_photometry `forced_photometry_psf`(`defaults.FORCED_PHOTOMETRY_PSF`)의 기본 `poly_order` 3 → **4**(위치 4차 다항식 ePSF). 라이브러리
  `PSFPhotometry.build_epsf(poly_order=3)`의 기본은 그대로다. 0.12.3 동작은 config `forced_photometry_psf={'poly_order': 3}`.
  - 차수 사다리는 그대로: 4차는 별 75개(계수 15 × 5)와 3×3 구역마다 별이 필요하고, 못 채우면 3·2·1차·중앙값 ePSF로 내려간다(경고 한 줄).
    S/N 재선택 기준은 `poly_order` 차수의 별 수라, 피크 S/N > 50 별이 75개 미만이면 S/N 30으로 다시 고른다(이전: 50개 미만). 그래서 S/N > 50 별이 50–74개인
    영상은 3차로 내려가도 별 집합이 0.12.3과 다르다.
  - 요약 열 `psf_model`에 새 값 `poly4`(`.psf.cat` 메타 `PSF_SOURCE`에는 `model poly order 4`). `psf_model`로 거르는 사용처는 확인한다.
  - 근거(격리 HOME, 7DT 실측 53장(스택·단일), 별 ≤ 1000/장, `poly_order` 3·4·5 설정 실행; 지표 = PSF − 15″ 개구 등급에서 프레임 중앙값을 뺀 mmag, 세 차수 모두
    다항식인 50장의 프레임 중앙값): 중심(r < 1500 px) +9.1 → +3.3, 중간(2000–3500 px) −1.9 → −0.3, 모서리(r > 4000 px) +0.5 → −2.5; 별 산포 21.6 → 19.7,
    `ZPERR_PSF` 0.0230 → 0.0214. poly3·poly4가 실제로 쓰인 45장 중 위치 편향을 잴 수 있는 44장에서 30장이 줄고(반경 5구간 rms 중앙값 7.4 → 5.2 mmag)
    4장(T18499·T16230·T21659·T16294)은 뚜렷이 늘었다; 별 산포 31/45장, `ZPERR_PSF` 29/45장 개선. 시상 > 3″ 6장은 3장만 개선(rms 중앙값 10.5 → 11.6).
    별도 CALSPEC 12장 시험의 중심 편향 +9.8 → +3.0과 같은 방향이다.
    0.10.0의 "4차는 별 75개가 필요해 기본으로 두지 않는다"(sci_ 12장, 산포 0.017 → 0.016)는 판단을 이 위치 편향 근거로 바꾼다.
  - 남는 것: 모서리가 과보정 쪽으로 바뀌고(4500 px 밖 −3.9), 단일 영상의 중심 편향 개선은 작다(+11.0 → +10.1; 스택 +8.6 → +3.1).

## 0.12.3 (2026-11-24)
수치·산출물·공개 API는 바뀌지 않는다. 설정 파일을 읽는 횟수만 준다.
### 내부 (속도; 수치·산출물 불변)
- `Configuration`: `config/common/*.config`와 `config/specific/<telkey>/*.config`(JSON)를 파일(절대 경로)마다 프로세스 안에서 한 번만 읽어
  모듈 캐시에 두고, 생성할 때마다 그 깊은 사본을 병합한다(인스턴스의 `.config`를 바꿔도 캐시·다른 인스턴스에 번지지 않는다).
  읽기 실패(파일 없음·JSON 오류)는 캐시에 넣지 않고 이전처럼 예외가 난다. 같은 프로세스가 설정 파일을 쓰면(`register_telescope`,
  `initialize`의 기본 설정 복사) 캐시를 비운다. `observatory_info.dat` 등 `.config`가 아닌 설정 파일 읽기는 그대로다.
  - 주의: 실행 중에 다른 프로세스나 손으로 바꾼 `.config`는 그 프로세스를 다시 시작해야 반영된다(이전: 다음 `Configuration` 생성부터).
    fork로 만든 워커는 부모의 캐시를 이어받는다.
  - 근거: forced_photometry 영상 1장에 `Configuration` 생성 30–38회, `.config` open 405–509회; 설정 디렉터리가 NFS일 때 회당 약 155 ms라
    22–84초(벽시간의 40–60 %). 구현 후 실측(같은 3장, 배경 사이드카 사용, 대상 150개): `.config` open 5회,
    `_load_configuration` 누적 22–47초 → 0.3–1.2초, 1장 벽시간 46–72초 → 21–34초(프로파일러 켬; 끄면 T20840 13.5초),
    요약 행 값은 0.12.2와 모두 같음. 절대 시간은 NFS 부하에 따라 달라진다.

## 0.12.2 (2026-11-23)
기본 설정의 레시피와 baseline 결과는 바뀌지 않는다: 새 인자·설정 키는 기본 꺼짐이고, 꺼져 있으면 `psf_photometry`의 연산은 이전과 같다
(PSF를 켠 forced_photometry 요약에 빈 열 두 개가 붙을 뿐).
### 추가
- `PSFPhotometry.psf_photometry(..., neighbor_x=None, neighbor_y=None, neighbor_flux=None, neighbor_extended=None, max_neighbors=6)`
  (시그니처 끝): 겹친 별 동시 맞춤. 주어진 0-based 픽셀 위치(예: 그 영상의 SExtractor `.cat` `X_IMAGE`/`Y_IMAGE`; `unit`과 무관, 고정 — `recenter` 오프셋을
  더하지 않는다) 가운데 소스마다 적합 위치에서 적합 픽셀 반경 + 2 FWHM 안인 것(1 FWHM 안에서 가장 가까운 하나는 소스 자신의 검출로 보고 뺀다 — 확장이어도
  같음; 그 밖에 0.5 FWHM보다 가까운 것은 분리되지 않는 거리라 맞추지도 플래그하지도 않는다(.cat 중복 항목·deblend 조각); 0.5–1 FWHM의 다른 것은 이웃)을, `neighbor_flux`가 밝은 순(없으면 가까운 순)으로
  `max_neighbors`개까지 PSF 열로 같은 선형 최소제곱에 넣는다(배경 항 뒤; 이웃 진폭은 출력하지 않음). 적합 픽셀 = 소스와 이웃의 적합 원 합집합(`NPIX_PSF`,
  `CHI2_PSF` 자유도에서 이웃 수만큼 뺌), 기본 분산의 Poisson 항에 이웃 모형 포함, `FLUXERR_PSF`는 이웃 공분산을 담은 소스 오차, `NMASK_PSF`·비트 2·4는 소스 자신의 원.
  `recenter='each'`의 위치 맞춤에서 이웃은 고정 선형 열, `'offset'`의 첫 단계에도 같은 이웃. `neighbor_extended`가 참인 이웃은 맞추지 않고 `FLAG_PSF` 비트 32.
  목록에 없는 이웃은 플래그하지 않는다 — `CHI2_PSF`로 본다. 이웃을 켜면 `NMASK_PSF` 뒤에 `NNEIGHBOR_PSF`(맞춘 이웃 수) 열과 메타 `NEIGHBORS` 줄.
  **꺼져 있으면(기본, `neighbor_x=None`) 이전과 같은 연산이다.**
  - 크기(11-21 주입 시험, 같은 밝기 이웃): 독립 맞춤의 대상 치우침 0.5 FWHM +58–72 %, 1.0 FWHM +15 %, 1.5 FWHM +4 %, 3 FWHM 0; 동시 맞춤 ≤ 1 %(그 시험의 드라이버 구현).
  - 검증(라이브러리 구현, 실제 영상 6장(|은하 위도| 12–79°, `.cat` 572–4.1만 소스) × 60곳, 대상 S/N 100, 주성분·동반성 모두 목록, 목록 위치 지터 0.2 px):
    동반성 ≥ 1 FWHM에서 대상 치우침 영상별 |≤ 1.6 %|(밝기비 ≤ 1)·|≤ 3.2 %|(5배); 꺼짐은 1 FWHM +35 %·+176 %, 1.5 FWHM +14 %·+73 %(같은 밝기·5배),
    0.75 FWHM +53 % → +0.1 %(같은 밝기), 5배 +2.3 %(영상별 ≤ +5.7 %). 0.5 FWHM 근처는 맞춤 경계(0.5 FWHM보다 가까우면 뺀다)라 값이 불안정하다(치우침이
    꺼짐에 가깝거나 일부만 줄고 `FLUXERR_PSF`가 크게 과소). 고립 별은 켬/끔이 같고(비 1.000), 실제 기준성은 이웃 0이라(고립 컷) `ZP_PSF` 변화 0(기준성에 이웃이
    붙는 경우는 실데이터로 확인하지 않음); 꺼짐은 0.12.1과 바이트 단위로 같다.
    `FLUXERR_PSF`는 고립 별보다 1.5 FWHM +2–14 %, 2 FWHM 이상 ≤ +5 % 크고, 이웃 위치 오차를 담지 않아 같은 밝기 이상 이웃이 1.5 FWHM 안이면 실제 산포보다
    작다(영상별 pull: 1 FWHM 같은 밝기 1.6–2.3, 5배 1 FWHM 3.9–7.4·1.5 FWHM 1.9–4.0). SExtractor `.cat`은 1 FWHM보다 가까운 쌍을 거의 나누지 않는다
    (6장 7.4만 소스 중 28개, 0.5–0.75 FWHM 2개) — 그런 쌍은 한 소스로 빠져 맞추지 않는다.
  - 주의: 확장 이웃은 맞추지 않아 치우침이 남는다(2 FWHM 같은 밝기 +10–14 %; 점광원으로 맞춰도 +9–11 %). 레시피의 확장 판정(`FWHM_IMAGE` > 1.5 × seeing)은 실제 `.cat`에서 주로 어두운
    소스에 걸려(S/N < 10의 44–65 %) 붐비는 필드에서는 무작위 위치의 9–12 %에 비트 32가 선다. 대상이 `.cat`에 없으면(어두운 transient) 1 FWHM 안 가장 가까운
    다른 소스가 자기로 빠져 그 이웃은 맞추지 않는다(다른 이웃이 없으면 꺼짐과 같은 값; 설계상 동작이며 시험하지 않음). 목록에 없는 이웃은 시험하지 않았다(`CHI2_PSF`로 본다).
- forced_photometry `forced_photometry_psf` 새 키 `neighbors`(기본 False)·`neighbor_extended_seeing`(기본 1.5; `psf_photometry`로 넘기지 않음), `max_neighbors`는
  `psf_photometry`로 그대로. 켜면 잰 영상 옆 SExtractor `<img>.fits.cat`의 `FLUX_AUTO` > 0 소스를 이웃으로(`FWHM_IMAGE` > 1.5 × 헤더 seeing(px)이면 확장),
  과학 영상은 대상과 `ZP_PSF` 기준성 같은 호출, 차영상은 `psf_sub` 단계에서 `sub_` 자신의 `.cat`으로 대상과 잡음비 빈 자리에만(`sci_`/`conv_` 기준성은 이웃 없이).
  `.cat`이 없으면 경고 한 줄 + 이웃 없이. 요약 열(PSF를 켰을 때, `noise_ratio_psf` 뒤): 영상별 `psf_neighbors`(`cat` | `missing`, 꺼져 있으면 빈 칸),
  타겟별 `NNEIGHBOR_PSF`. 기존 열의 순서·뜻은 그대로다.

## 0.12.1 (2026-11-23)
기본 설정의 레시피와 baseline 결과는 바뀌지 않는다: `forced_photometry_psf`는 기본 꺼짐이고 dia는 그 섹션을 넘기지 않는다. 차영상이 아닌 영상의
`--psf` 연산·값은 그대로다(요약에 빈 열 두 개가 붙을 뿐).
### 추가
- forced_photometry `--psf`(`forced_photometry_psf`)가 차영상 `sub_<name>`도 잰다(0.12.0까지는 `step='psf'`에서 `NotImplementedError`로 실패).
  ePSF·`ZP_PSF`·recenter 오프셋은 차영상과 PSF·플럭스 단위가 같은, 같은 폴더의 영상에서 구한다: 헤더 `CONVOL00=TEMPLATE`면 `sci_<name>`,
  `IMAGE`면 `conv_<name>`(메모리 헤더 `SEEING`을 `ref_<name>` 값으로; 파일은 그대로). 기준성은 `sci_<name>.fits.refcat`(아래 dia), 배경·설정은 직접 영상의
  `--psf`와 같다. 그다음 `sub_`에서 대상만 같은 ePSF로 잰다: 위치 = 차영상 WCS 위치 + 그 영상에서 잰 `DX_PSF`/`DY_PSF`(고정, `recenter=False`; 차영상에는
  기준성이 지워져 오프셋을 잴 수 없다), 고리 반경 = 같은 차영상 개구 측광(`forced_photometry_sub`)의 고리, 호스트 Poisson = 개구와 같은 `conv_`(TEMPLATE),
  오차 = 아래 PSF 잡음비를 곱한 bkgrms 항. `IMAGE`면 차영상도 메모리 `SEEING` = `ref_` 값인 별도 객체로 재서 대상과 기준성이 같은 FWHM(적합 반경)을 쓴다
  (넘겨받은 `target_img`와 개구 값은 그대로).
  - 산출물: `sub_<name>.fits.psf.cat`(대상 행만; `X/Y_IMAGE`·`X/Y_WORLD` = 요청 위치, `DX_PSF`/`DY_PSF` = 적용한 오프셋, `FLAG_PSF` 비트 16 = PSF 영상
    측광의 그 비트, 메타 `PSF_IMAGE` 줄). PSF 영상의 측광표는 쓰지 않는다.
  - 요약 열: PSF를 켜면 `DY_PSF` 뒤에 영상별 `psf_image`(`sci` | `conv`)와 `noise_ratio_psf`(차영상만, 그 밖은 빈 칸). 기존 열의 순서·뜻은 그대로다.
  - 새 실패 단계 `psf_sub`(차영상 잡음비·대상 측광). `psf`는 이제 차영상의 PSF 영상을 고르거나 열지 못한 경우(`sci_`/`conv_` 없음, `CONVOL00`이
    `TEMPLATE`·`IMAGE`가 아님, `ref_`에 `SEEING` 없음, 그 영상 배경 계산 실패), `psf_refcat`은 차영상에서 `sci_<name>.fits.refcat`이 없는 경우도 뜻한다 —
    이 버전 전 dia가 만든 차영상은 dia를 다시 돌리거나 science `.refcat`을 그 이름으로 복사해야 한다. 어느 PSF 실패든 개구 값은 행에 남는다.
  - PSF 잡음비(`noise_ratio_psf`, 레시피 비공개 `_psf_noise_ratio`): 개구 `NOISE_RATIO_APER_k`의 PSF판. 같은 차영상의 무작위 빈 자리 최대
    `n_empty_apertures`(기본 500)개(고정 시드, 적합 반경과 고리가 영상 안, 적합 반경 안에 무효 픽셀 없음 — 정확히 0은 정상, `host_img`가 있으면(`host_poisson=True`, `CONVOL00=TEMPLATE`) `conv_` 소스 자리 제외)에서
    대상과 같은 설정으로 잰 PSF 플럭스 / 배경만의 오차(`10^(−0.4 UL5_PSF)/5`)의 4σ 클립 표준편차. 쓸 자리가 max(N/4, 10)(기본 125)개 미만이면 빈 칸, 비를 곱하지 않음.
    **상관 잡음(재투영·convolve)은 이 경험적 비로만 반영하고, 디코릴레이션은 하지 않는다(별도 작업).** PSF 가중은 개구와 다른 공간 규모의 잡음을
    모으므로 `noise_ratio_psf` ≠ 10″ `noise_ratio`일 수 있다.
  - 검증(7DT11 T08635 m650 100 s 3장, TEMPLATE와 IMAGE(convim='i' 강제, science 3.0″ > reference 1.85″) DIA; ePSF poly3, 별 302–426):
    실제 차영상 빈 자리 주입(3–100σ, 수준당 30, 레시피 ePSF)의 PSF 회수율(20·100σ, 세트 묶음) TEMPLATE 0.988/0.998, IMAGE 0.987/0.988(주입 위치와 적용 오프셋의
    0.2–0.4 px 차이를 보정하면 1.00); 10″ 개구는 0.958–0.963(10″ EE; 같은 영상의 `ZP_APER_3 − ZP_PSF`와 TEMPLATE 세트마다 1–13 mmag 안). WCS를 1 px
    밀면 적용 오프셋이 −1.00/−1.01 px 바뀌고 회수율은 같다(비 1.001).
    `noise_ratio_psf`: 백색 잡음 1.00/1.04, 1 px 평활 상관 잡음 3.29/3.17(Gauss 이론 3.29/2.98), 비 적용 pull 0.99/0.94(미적용 2.9/2.7). 실제 차영상 TEMPLATE
    1.14–1.22(10″ 1.19–1.33), IMAGE 0.91–0.97(10″ 0.79–0.85; sharpening 커널의 반상관 잡음으로 보인다), 비 적용 pull 0.98/0.97(미적용 1.11/0.93).
    TEMPLATE 빈 하늘 대조점만 보면 비 적용 pull 0.91 — 비가 약 10 % 보수적이다(무작위 자리에 차감 잔차가 들어가기 때문으로 보인다). 빈 자리 깊이는 10″보다 0.65–0.75 mag 깊다. `ZP_PSF` `sci_` 대 `conv_` ±4 mmag.
    호스트 위 AT 2026ajdg PSF − 10″(점광원 기대값 보정 뒤): TEMPLATE −0.06–+0.04 mag(CHI2_PSF 0.9–1.2), IMAGE −0.12–+0.01(CHI2_PSF 2.5–3.2) —
    IMAGE에는 호스트 Poisson이 없어 호스트 위 오차가 과소일 수 있고, 강제한 sharpening 방향(science 시상 > reference)은 호스트 잔차가 남을 수 있다.
    `convim`을 IMAGE로 강제하지 않는다(science 시상이 나쁘면 auto가 TEMPLATE을 고른다; 이 프레임들에서 3/3). auto가 고른 IMAGE(science가 더 선명,
    smoothing 커널)는 시험하지 않았고, 거기서도 호스트 Poisson은 없으므로 호스트 위 대상은 `CHI2_PSF`·`MAGERR_PSF`를 확인한다.
- dia: DIA 직후 science 영상 옆 `<img>.fits.refcat`(process_images/stack ZP 기준성)을 `sci_<name>.fits.refcat`로 복사한다(있던 것은 덮어씀; 원본이
  없거나 복사가 실패하면(OSError) 경고 한 줄만 출력하고 계속). 차영상 폴더에 파일이 하나 늘 뿐 dia 요약·값은 그대로다.

## 0.12.0 (2026-11-23)
기본 설정의 레시피와 baseline 결과는 바뀌지 않는다: `psf_photometry`·`forced_photometry_psf`의 기본 `background='annulus'`, 새 인자 `bkg_radius_fwhm` 기본 None.
### 추가
- `PSFPhotometry.psf_photometry(..., background='plane', bkg_radius_fwhm=None)`(`bkg_radius_fwhm`는 시그니처 끝; 은하 위 대상의 국소 배경): `background`에
  `'plane'`이 늘었다 — 진폭 F와 평면 C + Cx·(x − x₀) + Cy·(y − y₀)(픽셀, (x₀, y₀) = 소스 위치)을 한 선형 최소제곱으로 함께 맞춘다. `BACKGROUND` = C(소스
  위치의 배경값, `recenter='each'`면 맞춘 위치), `UL3_PSF`·`UL5_PSF`(배경 오차)는 배경 세 항을 포함한 공분산, `CHI2_PSF` 자유도에서 4개를 뺀다.
  `recenter`(`'each'`, `'offset'`의 첫 단계) 위치 맞춤도 같은 평면 항을 함께 맞춘다. `host_img`(자체 고리 평균을 뺀 Poisson)·`noise_ratio`·`weighting` 규칙은 `'fit'`과 같다.
  적합 영역 안 픽셀이 한 열이나 한 행뿐이면(평면을 정할 수 없음) `FLAG_PSF` 비트 8, 플럭스 NaN.
  `bkg_radius_fwhm`(`'fit'`·`'plane'`에서만; 그 밖, 0 이하, NaN·inf면 `ValueError`): 적합 픽셀 반경(FWHM 단위)을 `fit_radius_fwhm` 대신 쓰고 PSF 배열 반경에서
  자르지 않는다 — 상자를 넓히고 배열 밖 픽셀은 P = 0으로 배경만 제약한다(`NPIX_PSF`·`NMASK_PSF`·`FLAG_PSF` 비트 2·4와 recenter 위치 맞춤도 이 픽셀; 위치 이동 한도는
  적합 반경 그대로). 메타 `FIT_RADIUS_PIX`는 실제 적합 픽셀 반경, `meta['comments']`의 `BACKGROUND_MODE` 줄에 `'plane'`이거나 `bkg_radius_fwhm`을 주면 `within <반경> px`가 붙는다.
  **기존 동작은 그대로다**: `'annulus'`·`'none'`, `bkg_radius_fwhm=None`인 `'fit'`은 이전과 같은 연산이다(합성 시험에서 배열 139개·메타 같음).
  - **`'plane'`과 `'fit'`은 거의 같다**: 소스를 중심으로 한 대칭 적합 영역에서는 x·y 항이 PSF·상수와 거의 직교해, 빠진 픽셀이 없으면 같은 반경의 `'plane'`과 `'fit'`의
    플럭스·오차가 거의 같다(순수 기울기에서도 `'fit'`이 이미 편향이 없다). 평면이 다른 것은 영역이 한쪽으로 치우칠 때(마스크·무효 픽셀·영상 가장자리; 합성 반원
    마스크 + 기울기에서 `'fit'` 0.22σ, `'plane'` 0)와 recenter 위치 맞춤이다 — 실제 영상에서는 아직 시험하지 않았다.
  - **은하 위 대상**: 은하 빛 누설(점광원이 없는 자리에서 읽히는 PSF 플럭스)의 본체는 적합 영역 안의 곡률(핵·팔·봉우리)이다. 곡률이 아래로 휜 곳(봉우리 위, 핵·팽대부의
    대략 변곡점 반경 안)에서는 밝게, 위로 휜 곳(그 밖의 측면, 팔 사이)에서는 어둡게 들어가고, 크기는 (배경 반경 / 은하 구조 크기)²에 비례한다. 그래서 배경을 PSF 가까이에서
    맞출수록 작고, 평면 항은 이것을 줄이지 못한다.
    크기(7DT 큰 은하 43개(REGALADE R1 ≥ 60″), 10타일 × 2필터 20장(코애드 14, 단일 6), 은하 위 4,080자리; 누설 F0를 그 영상 S/N 20 별 플럭스 F20 단위로;
    |F0| > 0.2 F20인 자리 비율):

    | 배경 | 0.1 R1 | 0.2 R1 | 국소 SB 20–21 | SB 21–22 | 빈 하늘 FLUXERR (annulus 대비) |
    | --- | --- | --- | --- | --- | --- |
    | `'annulus'`(기본) | 95 % | 61 % | 99 % | 72 % | 1 |
    | `'fit'` / `'plane'` 2.5 FWHM(`fit_radius_fwhm`) | 38 % | 16 % | 47 % | 20 % | 1.08 |
    | `'fit'`, `bkg_radius_fwhm=2.0` | 32 % | 10 % | 35 % | 16 % | 1.13 |
    | `'fit'`, `bkg_radius_fwhm=1.5` | 23 % | 7 % | 26 % | 11 % | 1.25 |
    | `'plane'` 4 / 5 FWHM | 58 / 66 % | 27 / 34 % | 66 / 71 % | 32 / 41 % | 1.03 / 1.02 |

    0.35 R1 밖이나 국소 SB 22 mag/arcsec²보다 어두운 곳에서는 `'fit'`(1.5–2.5 FWHM)이 ≤ 5 %(annulus는 0.75 R1·23 mag/arcsec²부터 ≤ 10 %).
    핵(0 R1)은 어느 모드에서도 F20의 2–5배가 남는다 — 차영상을 쓴다. 반경을 2.5 FWHM보다 키우면 빈 하늘 오차는 조금 줄지만 은하 위에서 불리하다.
    작은 반경의 대가: 밝은 별(S/N > 50) 플럭스가 2.5 FWHM 대비 2.0에서 ±0.2 %, 1.5에서 ±0.6 %(프레임 중앙값; 별마다 산포 0.2–0.3 % / 0.5–1 %) 달라진다 — PSF 모형
    오차가 좁은 배경 영역으로 샌다. 레시피는 대상과 기준성을 같은 모드로 재고 `ZP_PSF`로 보정하므로 공통 몫은 상쇄된다. 빈 하늘 주입 별의 반응은 모든 모드에서 1.003–1.006.
    (SB는 메시 배경을 뺀 영상의 국소값, R1 ≥ 60″ 은하라 흔한 작은 호스트에서는 같은 r/R1에서 누설이 더 크다 — SB 경계를 쓴다.)
  - forced_photometry 레시피는 `forced_photometry_psf` 섹션의 `background`·`bkg_radius_fwhm`을 그대로 `psf_photometry`로 넘긴다(대상·기준성 같은 모드);
    레시피 기본은 `background='annulus'` 그대로다. 은하 위 대상에는 `background='fit'`(필요하면 `bkg_radius_fwhm` 1.5–2.0)을 설정으로 준다.

## 0.11.0 (2026-11-22)
기본 설정의 레시피(process_images·stack·dia·forced_photometry)와 baseline 결과는 바뀌지 않는다: 레시피의 `annulus_width_arcsec` 기본값은 None이고
`elliptical_photometry`는 레시피에서 부르지 않는다.
### 파괴적
- `AperturePhotometry.sex_photometry` / `ImageMethod.photometry_sex`: `annulus_width_arcsec`에 None이 아닌 값을 주면 이제 SExtractor를 돌리기 전에
  (파일 쓰기·배경 빼기 전에) `ValueError`를 낸다. 이전에는 SExtractor `BACKPHOTO_TYPE LOCAL`(`BACKPHOTO_THICK` = 이 값)을 켜고, 예상 편향이
  `local_bkg_bias_limit`을 넘으면 경고만 출력했다. 배경은 이제 언제나 `BACKPHOTO_TYPE GLOBAL`이다(`sex_params`의 `BACKPHOTO_TYPE`도 지금처럼 덮어쓴다).
  - deprecation 없이 막는 이유: 틀린 결과. SExtractor LOCAL은 바꿀 수 없는 최빈값형 추정(≈ 2.5·median − 1.5·mean)이라 광자 통계로 치우친
    낮은 하늘에서 하늘을 덜 빼고 어두운 별을 밝게 만든다. 이번 실측에서 배경 맵을 뺀 하늘 잔차의 평균 − 최빈값이 +1.2–1.5 ADU/pix이고,
    10″ 구경이면 별마다 +380–460 ADU가 더해진다(구경 면적에 비례).
  - 레시피: process_images·stack의 config `photometry` 섹션에 `annulus_width_arcsec`를 주면 그 영상 행은 이제 `success=False`,
    `step='photometry'`, `error='ValueError: …'`로 실패한다(종료 코드 1). 이전에는 LOCAL 배경으로 측광했다.
  - 사용처 확인: `annulus_width_arcsec`를 넘기던 호출은 지우거나(배경 맵만, 레시피 기본값과 같음) 국소 배경이 필요하면 `circular_photometry` /
    `photometry_forced_circular`(5σ 클리핑 평균 어널러스)로 옮긴다. 그쪽 `annulus_width_arcsec`는 어널러스 안쪽 지름(가장 큰 구경 + 1.5 seeing)에
    더해 바깥 지름을 만드는 값이라 의미가 다르다.
  - 인자 이름 `annulus_width_arcsec`·`local_bkg_bias_limit`은 시그니처에 남는다. `local_bkg_bias_limit`은 이제 쓰이지 않는다.
    `[BKG] residual after bkgmap` 진단 출력은 그대로다.
### 수치 변경
- `AperturePhotometry.elliptical_photometry` / `ImageMethod.photometry_forced_elliptical`, `annulus_ratio`를 주고 `target_bkgrms`는 주지 않을 때:
  어널러스 하늘값이 "어널러스 합 × (구경 면적 / 어널러스 기하 면적)"(클리핑 없음, 마스크된 픽셀·영상 밖 부분도 면적에 셈)에서
  `circular_photometry`와 같은 5σ 클리핑 평균(`SigmaClip(sigma=5, maxiters=5)`, 마스크 적용, 유한하지 않은 픽셀 제외) × 구경 면적으로 바뀐다.
  `.ellip.cat`의 `FLUX_EANNULUS`·`MAG_EANNULUS`·`FLUX_ELIP`·`MAG_ELIP` 4열이 바뀐다. 소스·마스크 없는 상수 하늘에서는 같은 값이고
  (잡음이 있으면 픽셀 표본 차이만큼), 레시피 경로에는 없어 실제 영상에서의 크기는 재지 않았다.
  - 어널러스에 이웃 별·결함이 있으면 이전 값은 하늘을 높게 잡아 별을 어둡게 했다. 어널러스 일부가 마스크되었거나 영상 가장자리에 일부 걸쳐 있으면
    이전 값은 하늘을 낮게 잡았다(합은 줄고 면적은 기하값).
  - 경계 동작: 어널러스가 전부 마스크되면 그 소스의 `FLUX_EANNULUS`·`FLUX_ELIP`·`MAG_ELIP`은 이제 NaN이다(이전: 하늘 0, `FLUX_ELIP` = 구경 합).
    반대로 마스크되지 않은 NaN·inf 픽셀이 어널러스에 있으면 이전에는 NaN이었고 이제는 그 픽셀을 빼고 유한값이 나온다.
    구경까지 영상 밖인 소스는 이전과 같이 구경 플럭스부터 NaN이다.
### 수정
- `elliptical_photometry` / `photometry_forced_elliptical`, `target_bkgrms`를 줄 때: 이전에는 소스가 하나 이상이면 언제나
  `ValueError`(`SKYSIG`에 빈 리스트가 들어가 열 길이가 맞지 않음)로 실패했다. 이제 동작하며 다음 열을 낸다.
  - `SKYSIG`: 구경 안 하늘 잡음의 **픽셀당** 값 [ADU/pix] = sqrt(Σ bkgrms² / 구경 면적). 다른 ezphot 카탈로그의 `SKYSIG`와 같은 의미다
    (구경 적분 잡음이 아니다).
  - `FLUXERR_ELIP`: 구경의 `aperture_sum_err`(bkgrms + Poisson). `annulus_ratio`를 주면 어널러스 평균의 불확도
    `구경 면적 × std / sqrt(어널러스 유효 면적)`(클리핑·마스크 뒤 픽셀 수)을 제곱합으로 더한다(`circular_photometry`와 같은 방식).
  - `MAGERR_ELIP`: `2.5/ln10 × FLUXERR_ELIP / FLUX_ELIP`. `annulus_ratio`를 주면 어널러스를 뺀 플럭스 기준이고, 그 플럭스나 오차가 0 이하면 NaN.
- `annulus_ratio` docstring(`elliptical_photometry`, `photometry_forced_elliptical`): 실제 모양으로 고침 — 안쪽 = 구경 타원,
  바깥 = 구경을 `annulus_ratio`배 한 타원.

## 0.10.0 (2026-11-22)
### 파괴적
- **`ezphot.methods.psfphotometry.PSFPhotometry`를 새로 작성해 교체**(같은 모듈·클래스 이름). 옛 메서드 `select_psfstars`, `extract_sources`,
  `build_epsf_model`, `build_epsf_model_psfex`, `psf_photometry`(옛 시그니처)와 옛 출력(`<img>.fits.psfcat` 카탈로그, 모델·잔차 영상 `<img>.model`·`<img>.residual`)이 없어진다. 새 `psf_photometry`는 이름만 같고
  인자·반환·출력 파일(`.psf.cat`)이 다르다.
  - deprecation 기간 없이 바꾸는 이유: 옛 클래스는 패키지가 export하지 않았고(`ezphot.methods`에 없음) 패키지 안 호출처도 없었다.
    PSFEx 경로는 `mask`를 주면 정의되지 않은 `sex_params`로 실패했고(알려진 버그), 내부 ePSF 경로는 코드에 obsolete로 표시돼 있었다.
  - **사용처 영향**: `from ezphot.methods.psfphotometry import PSFPhotometry`로 옛 메서드를 부르던 코드는 `AttributeError`/`TypeError`가 난다.
    옛 동작이 필요하면 0.9.0 이하를 쓰거나 git 이력의 파일을 가져간다. `ScienceImage.savepath.psfcatalogpath`(`.psfcat`)는 그대로 있지만 이제 ezphot이 쓰지 않는다.
### 추가
- `PSFPhotometry`(이제 `ezphot.methods`에서 export): forced PSF 측광.
  - `build_epsf(target_img, ...)` → `(psf, info)`: 영상의 고립·비포화 Gaia 별(기본 `GAIAXP`, 12.5 < G < 15.5, 15″ 안에 다른 카탈로그 별 없음,
    순 피크 < 0.5 `SATURATE`, 피크 S/N > 50)의 잘라낸 영상을 부픽셀 재중심(3차 spline)·정규화해 중앙값. 반경 R = max(3 FWHM, 8″)(FWHM = 헤더 seeing),
    `grid=N`이면 N×N, `grid=(nx, ny)`면 x로 nx·y로 ny개 타일마다(반환 `(ny, nx, n, n)`, 타일 [j, i] = 행 j·열 i; 타일 하나면 2-D). 별이 20개 미만인 타일은
    Moffat β=3(`info['source']`가 `'moffat'`, 경고 출력). 영상·파일은 읽기만 한다.
    - 별 상자(하늘을 뺀 반폭 R+11)에 두 번째 봉우리나 뾰족점이 있는 별은 뺀다(`grid`·`poly` 공통, 공개 인자 없음, 모듈 상수).
      두 번째 봉우리: 상자를 FWHM 가우스로 평활한 영상의 지역 최대가 1.5 FWHM < r ≤ R+11(하늘 고리 포함, 상자 테두리 제외)에서
      max(5 × 평활 영상의 R+4 밖 MAD std, 0.05 × 1.5 FWHM 안 평활 최고값)을 넘으면(이웃 별·은하·남은 흔적, 별의 5 % 이상).
      뾰족점: r ≤ R의 화소가 8이웃 평균 a보다 a(즉 a의 2배 초과)와 8 × √(noise² + a/EGAIN)을 모두 넘으면(우주선·불량 화소).
      헤더 seeing과 무관한 고정 비율이다: PSF 화소가 이웃 평균을 넘는 곳은 오목한 중심부뿐이고, FWHM ≳ 3 px 별의 중심은 이웃 평균의 2배보다
      작다(2.5 px에서는 정상 별이 몇 % 빠짐; 7DT 0.505″/px에서 시상 ≥ 1.5″). 이웃 중앙값은 가파른 날개에서 낮은 쪽으로 치우쳐 쓰지 않는다.
      그보다 심하게 언더샘플된 영상에서는 정상 별도 빠질 수 있다. **EGAIN이 없거나 양의 유한값이 아니면 뾰족점 컷은 하지 않고 경고한다**
      (EGAIN 없이는 잡음 조건에 들어갈 별 Poisson 잡음을 정의할 수 없어 보수적으로 생략한다). 고립 15″ 검사는 G ≲ 17.6 카탈로그(기본 GAIAXP) 별만 보고 상자(R+11)가 15″보다 클 수 있으며,
      DIA 격자로 재표본화한 우주선은 최고값 S/N 컷을 쉽게 통과하기 때문이다.
      두 컷이 빼는 별의 비율(7DT 한 필드 실측, 컷 전에 통과하던 별 대비): DIA 격자로 재표본화한 12장(0.8.0 DIA `sci_`)에서 1–21 %(합계 5.7 %), 원 검출기 격자 2장에서
      15 %·32 %. 거의 모두 뾰족점 컷(12장 230개 중 201개)이고, 대부분 별 날개나 하늘의 8–16σ 한 화소가 걸린 정상 별이다. 다양한 7DT 필드에서는
      단일 프레임 9장 6–42 %(합 14 %, 409개 중 뾰족점 318개), 스택 9장 0–14 %(합 7.6 %, 373개 중 두 번째 봉우리 362개)였다. 탈락률은 상자 면적
      (∝ 헤더 FWHM²)과 검출기 불량 화소 밀도에 따라 커지며, 별이 적은 영상은 다항식 하한(50)에 더 빨리 닿는다.
    - `model='poly'`(기본 `'grid'`): PSFEx·Piff식 픽셀 기저 다항식. 같은 별 선택·컷으로 이미지 전체에서 최대 `max_stars_total`(기본 1000)개를 모아,
      잘라낸 영상의 픽셀마다 위치(x, y를 영상 첫·끝 픽셀 → −1·+1로 변환)의 `poly_order`(기본 3)차 다항식(x^a·y^b, a+b ≤ 차수)을 선형 최소제곱으로 적합한다
      (중앙값이 아니라 평균형, 모은 별을 모두 쓰고 이상치 제거는 없다). 첫 적합은 가중 없이 하고, 그 모형 M에서 별마다 정규화 컷의 분산
      var = (noise/S)² + max(M, 0)/(EGAIN·S)(noise = 별 상자 바깥 MAD std, S = 컷 합; EGAIN이 없거나 양의 유한값이 아니면 Poisson 항을 빼고 경고)를 구해
      별마다 가중 1/mean_{r≤R}(var)로 한 번 다시 적합한다. 결과를 `grid` 타일 중심에서 평가해
      격자와 같은 후처리(2 FWHM 밖 음수 0, R 밖 0, 합 1)를 한 `(ny, nx, n, n)`을 돌려주므로 `psf_photometry`·`effective_psf`가 그대로 받는다(타일 사이는 같은
      tent 보간). `grid`가 1이면 타일 약 512 px 자동 격자(축마다 round(크기/512), 7DT 9522×6393 px → 19×12).
      `info['nstars']`는 적합에 쓴 별 수(전 타일 같은 값), 가장 바깥 별 밖은 외삽(플래그 없음).
    - **차수 사다리**(`model='poly'`, 공개 인자 없음, 모듈 상수 `_POLY_ZONES = {1: 2, 2: 2, 3: 3}`·`_POLY_ZONE_STARS = 1`): `poly_order`는 상한이다.
      k차(k ≥ 1)는 쓸 수 있는 별이 5 × 계수 수(3차 50, 2차 30, 1차 15, 4차 75; `min_stars`는 쓰지 않는다) 이상이고, 구역마다 별이 1개 이상일 때만 쓴다
      — 3차(와 그 위)는 영상을 x·y로 3등분한 3×3 구역, 2차·1차는 2등분한 2×2 구역. 못 맞추면 한 단계씩 내려가고(3 → 2 → 1), 어느 차수도 안 되면 같은 별로
      `model='grid'`, grid 1 결과(중앙값 ePSF 하나, **2-D 반환**, 별 < `min_stars`(20)면 Moffat)를 낸다. 0차는 `poly_order=0`일 때만(별 5개 이상, 구역 조건 없음).
      내려가면 `poly_order` 차수의 이유(별 수·빈 구역 수)를 담은 경고 한 줄을 찍는다.
      **수치에 영향(이 절의 이전 작업본은 3차 고정 + 별 50개 미만이면 중앙값 ePSF)**: 별 30–49개 영상은 2차(2×2 구역이 덮일 때), 15–29개는 1차(2×2 구역이 덮일 때),
      별이 50개 이상이어도 3×3 구역에 빈 곳이 있으면 2×2가 덮이는 한 2차, 그것도 안 되면 중앙값 ePSF(별 15–19개면 Moffat)가 된다. 크기(7DT 시험 30장, 2차에도 3×3을 걸었던 작업본 대비, 아래 S/N 폴백 포함):
      26장은 3차로 값이 같고, 4장(T14459 m661·m725, T10796 m825·m875)이 바뀌어 모두 2차다(T10796 m875는 그 전에도 2차, 별 수만 바뀜).
      사다리만으로 바뀐 T14459 m661은 1차 → 2차로 hold-out 산포 0.052 → 0.019 mag, ZPERR_PSF 0.036 → 0.016.
      (근거: 3×3을 2차에도 걸었던 작업본에서 7DT 30장 중 4장이 사다리로 바뀌었고, 그중 왼쪽 위 칸에 후보 별이 없던 T14459 m661이 3차 → 1차로
      산포 0.018 → 0.052, ZPERR_PSF 0.011 → 0.036으로 나빠져 2차는 2×2로 정했다.)
    - **S/N 문턱 폴백**: `build_epsf(..., snr_lower_fallback=30.0)`(시그니처 끝, None이면 끔). `snr_lower`(기본 50)로 고른 별이 `poly_order` 차수의
      별 수(3차 50, 모형 `'poly'`) 또는 타일의 `min_stars`(모형 `'grid'`)에 못 미치면 같은 별 순서로 `snr_lower_fallback` 문턱으로 다시 고르고(경고 한 줄),
      그 별로 사다리를 진행한다. `info['snr_lower_used']`(타일마다 쓴 문턱, `nstars`와 같은 모양). 50으로 충분한 영상은 이전과 같다.
      근거(7DT 30장): 문턱을 일괄 30·20으로 낮추면 전체로는 변화가 없고(18장 산포 0.0216 → 0.0222, ZPERR 0.0207 → 0.0205) 이득은 별이 모자란 영상(T10796 m825
      0.131 → 0.063 → 0.038)에 몰리고 다른 영상(T14250 i·T11579 m825·sci_ m400)은 손해라, 모자랄 때만 낮춘다. 이 규칙의 크기: 바뀌는 것은 S/N 50 별이 3차 문턱(50)에 못 미친
      영상뿐이다. 시험 30장 중 3장(T10796 m825 23 → 46, T10796 m875 31 → 46, T14459 m725 48 → 90개; 시험의 별 수는 hold-out 별을 뺀 수),
      레시피 T10796 2장(m825 24 → 51, m875 36 → 57개, 둘 다 3차). ZPERR_PSF는 T10796 m825 0.13 → 0.06(시험)·0.13 → 0.03(레시피, 기본 `recenter='offset'` 포함),
      T14459 m725 0.013 → 0.008, T10796 m875 0.048 → 0.045(시험)·0.047 → 0.050(레시피, 기본 `recenter='offset'` 포함).
    - **`SATURATE`가 없을 때 5e4 ADU 가정**은 그대로다(7DT 단일 9장 중 8장은 피크 컷이 걸리지 않고, T14250 i만 749개 중 19개).
    - `info`에 `'model'`(사다리가 끝까지 내려가면 `'grid'`), `'poly_order'`(실제로 쓴 차수, 격자는 None), `'psf_model'`(`'poly3'`·`'poly2'`·`'poly1'`
      (`poly_order=0`이면 `'poly0'`)·`'grid'`(중앙값 ePSF, 타일 하나 이상이 `'epsf'`)·`'moffat'`(모든 타일 Moffat)), `'recenter_iter'`, `'recenter'` 키가 늘었다.
  - `build_epsf(..., recenter_iter=0)`(시그니처 끝, 기본 0 = 지금과 같은 결과): n > 0이면 PSF를 만든 뒤 n회 반복한다. 매 회 지금 PSF(격자: 그 타일,
    다항식: 그 별 위치의 다항식 PSF)를 1차 모멘트(무게중심)가 배열 중심에 오도록 옮기고, 별마다 그 PSF로 위치·플럭스를 Gauss-Newton으로 맞춰(r ≤ R,
    균일 가중) 중심을 갱신해 잘라 낸 영상을 다시 만든 뒤, 같은 별로 PSF를 다시 만들고 다시 무게중심을 배열 중심에 둔다(중심 표류 방지).
    별 컷 판정은 처음 한 번뿐이고, 다항식 기저 위치는 카탈로그 위치 그대로다. 맞춤이 실패하거나 한 회에 1 px(`_EPSF_RECENTER_LIMIT`) 넘게
    움직인 별은 그 회에서 이전 중심을 유지한다. Moffat 타일은 다시 만들지 않는다. `info['recenter']`는 회마다
    `n_fit`(새 중심), `n_kept`(이전 중심 유지), `median_shift`·`max_shift`(px). **기본 0**: 7DT 실측(16장)에서 2회에 수렴하지만 16장 중 9장은
    PSF−개구 산포가 나빠지고 ZPERR_PSF는 약 0.001 좋아지는 데 그치며 시간이 2.4배라 켜지 않는다(켠다면 2회).
  - `moffat_psf(fwhm_pixel, radius_pixel, beta=3.0)`, `effective_psf(psf, psi)`: 필터 커널(예: 차영상 decorrelation 필터 ψ)을 거친 영상의 실효 PSF
    = psf ⊗ ψ(`fftconvolve` 'full', 타일 배열끼리는 타일별; 둘 다 타일이면 `(ny, nx)`가 같아야 한다).
  - `psf_photometry(target_img, x_arr, y_arr, psf=None, ...)`: 위치 고정(좌표 또는 0-기반 픽셀), PSF 진폭 선형 최소제곱(기본 균일 가중 = Σ P·d / Σ P²,
    선택 `weighting='inverse_variance'`), 기본 배경 = 차영상 forced와 같은 고리 5σ 클립 평균(선택 `'fit'` 진폭+상수 동시 적합, `'none'`), 마스크·무효
    (NaN·inf, 0이 아닌 |값| < 1e-20) 픽셀 가중 0, 음수 플럭스 허용. 분산은 `variance=` 배열(예: 영상의 분산 평면) 또는 기본 bkgrms² × `noise_ratio`² + 소스 Poisson
    (+ `host_img` Poisson). 기본 모형의 소스 Poisson은 적합한 PSF 모형으로 계산한다: max(F·P, 0)/EGAIN.
    개구 측광의 `calc_total_error`처럼 잘린 데이터 max(d, 0)/EGAIN을 쓰지 않는 이유가 있다. 그 방식은 빈 하늘에서 잡음을
    0에서 자르기 때문에 픽셀마다 σ_pix/(√(2π)·EGAIN)만큼 분산이 늘어 어두운 소스의 오차를 키운다(EGAIN 0.256, σ_pix 12 ADU에서
    분산 +13 %). 그래서 `FLUXERR_PSF`와 `FLUXERR_APER_k`는 분산 정의가 다르다. 출력 `<img>.fits.psf.cat`: `FLUX_PSF`, `FLUXERR_PSF`, `MAG_PSF`, `MAGERR_PSF`, `UL3_PSF`, `UL5_PSF`, `BACKGROUND`,
    `CHI2_PSF`, `NPIX_PSF`, `NMASK_PSF`, `PSF_EE`, `FLAG_PSF`, `X_IMAGE`/`Y_IMAGE`(0-기반), `X_WORLD`/`Y_WORLD`; `zp_psf=`를 주면(차영상에 science 영상의
    ZP_PSF) `MAGSKY_PSF`, `ZP_PSF`, `ZPERR_PSF`, `UL3SKY_PSF`, `UL5SKY_PSF`. 메타 `PSF_SOURCE`는 N×N 격자면 타일마다 한 단어,
    비정사각 격자나 다항식이면 개수 요약(예: `epsf x 228 (12 x 19 tiles, ny x nx; model poly order 3)`).
    `CHI2_PSF`는 PSF가 맞는 점광원이면 약 1이고, ≳ 3이면 확인해 볼 만하다(겹친 소스, 퍼진 소스, PSF 불일치, 위치 어긋남; 경험값, 플래그 아님).
  - `psf_photometry(..., recenter=False, recenter_snr=50.0, recenter_max_shift=0.5)`(시그니처 끝; `recenter`는 `False` | `'offset'` | `'each'` | `True`(= `'each'`)):
    기본 False면 열·값·메타가 지금과 같다. 켜면 `X_IMAGE`/`Y_IMAGE`·`X_WORLD`/`Y_WORLD`는 입력 위치 그대로이고 새 열 `DX_PSF`·`DY_PSF`(px)를
    `FLAG_PSF` 뒤에 두며, 메타에 `RECENTER = ...` 줄이 붙는다.
    - `'offset'`(레시피 기본): 고정 위치 적합의 S/N(`FLUX_PSF`/`FLUXERR_PSF`) ≥ `recenter_snr`인 소스마다 위치를 맞춘 뒤(아래 `'each'`의 첫 단계),
      그 이동량으로 영상 전체의 부드러운 오프셋(축마다 a + b·u + c·v, u·v = x·y를 영상 −1…+1로, MAD 3σ 클립 한 번 뒤 남은 소스로 재맞춤; 맞춘 소스 10개 이상이면 평면,
      3개 이상이면 중앙값 상수, 그보다 적으면 오프셋 0과 경고)을 맞추고, 그 오프셋을 **모든 소스**(대상·기준성, S/N과 무관)의 위치에 더해 보통의
      선형 적합을 한다(적합 픽셀·타일 보간·고리 배경 모두 새 위치). `DX_PSF`·`DY_PSF` = 적용한 오프셋(모든 소스에 값), 그 크기가
      `recenter_max_shift`보다 크면 `FLAG_PSF` 비트 16(`FLAG_RECENTER`). 이 모드의 비트 16은 맞춤이 나쁘다는 뜻이 아닌 **장 단위 경고**다: 오프셋이
      영상 하나의 모형이라 한 장에서 많은 행에 함께 서므로, `FLAG_PSF == 0`으로만 거르면 그 장의 소스를 대량으로 잃을 수 있다. 메타에 계수·쓴 소스 수·잔차 rms. 소스마다 S/N 문턱을 넘나드는 계단이 없다.
      보정하는 것은 측정 소스의 입력 위치에 대한 PSF 중심의 부드러운 어긋남(중심 정의·좌표 왕복 차이)이다. 입력 좌표가 하늘 목록 좌표이고 측정 소스의
      좌표도 목록 좌표면 WCS 어긋남도 포함되지만, 측정 소스 위치를 그 영상에서 잰 경우(레시피: `.refcat` = 영상 카탈로그 위치) 목록 좌표 대상의 WCS
      자체 오차는 기준성 위치에도 들어 있어 보정되지 않는다. 크기(7DT 시험 30장, 위치 고정 대비): 영상별 적용 오프셋 중앙값은 29장에서 x·y 모두
      0.15 px 미만, 1장(T12809 m825) y −0.49 px. `ZP_PSF` −0.0004…+0.011 mag(`'each'`와 차 ≤ 0.005), `ZPERR_PSF` 중앙값 0.0190 → 0.0176(단일 프레임 18장)·
      0.0193 → 0.0195(DIA `sci_` 12장), 오프셋이 큰 T12809 m825는 0.062 → 0.034. hold-out PSF−개구 산포는 짝 비교 중앙 −0.0003(18장 중 값이 있는 16장)·−0.0001 mag(12장)로
      그대로이고, 한 장(T24282 m675)은 0.014 → 0.023으로 나빠졌다(ZP 영향 없음, 원인 미확정). 비트 16은 30장 중 28장에서 0행, 2장에서 12 %·53 %, 레시피 T10796 m825 2/27행.
    - `'each'`: S/N ≥ `recenter_snr`인 소스만 같은 PSF·픽셀·가중으로 위치와 플럭스를 함께 맞추고(Gauss-Newton, `build_epsf` 반복과 같은 함수,
      적합 반경 안), 그 위치에서 선형 적합을 다시 해 모든 값 열을 낸다(적합 픽셀은 입력 위치 둘레, 타일 보간은 입력 위치 것, `CHI2_PSF` 자유도에서
      위치 2개를 뺀다). `DX_PSF`·`DY_PSF` = 맞춘 위치 − 입력 위치(맞추지 않은 소스 NaN). 이동이 `recenter_max_shift`보다 크면 맞춘 위치 값과 비트 16,
      위치 맞춤이 실패하면 입력 위치 값·NaN·비트 16.
      7DT 실측(28장): PSF−개구 산포가 24장에서 줄고(0.0216 → 0.0181) PSF 등급이 위치 어긋남 손실만큼 밝아지지만(중앙 +0.004, 최대 +0.048 mag),
      기준성은 거의 모두 맞춰져 `ZP_PSF`가 0…+0.016 커지고 S/N < 50 대상은 위치 고정이라 그만큼 어둡게 보정된다 — 광도곡선이 S/N 50을 넘나들면
      계단이 생기므로 한 광도곡선에서 섞지 않는다. 비트 16은 4–57 %. 그래서 레시피 기본은 `'offset'`이다.
  - `calibrate_zp(target_img, catalog, **photcal_kwargs)` → `(catalog, zp, zperr, n_ref)`: 카탈로그에 함께 잰 기준성에서 `photometric_calibration`을
    `MAG_PSF`로 돌려 `ZP_PSF`(3σ 클립 중앙값)·`ZPERR_PSF`를 구한다. 헤더·FITS는 바꾸지 않는다.
  - `ZP_PSF`는 `ZP_APER_k`와 다르다(PSF 진폭 = PSF 배열 안 총 플럭스). PSF 등급은 `ZP_PSF`로만 보정한다.
  - 무효 픽셀(`build_epsf`는 별 상자에 하나라도 있으면 그 별을 빼고, `psf_photometry`는 가중 0·`FLAG_PSF` 비트 2) = NaN·inf와 0이 아닌
    |값| < 1e-20(hotpants가 무효 픽셀에 쓰는 1e-30). **정확히 0인 픽셀은 정상 데이터로 쓴다**: 정수값 master bias·dark로 보정한 하늘이 낮은 프레임에는
    raw − bias − dark가 정확히 0인 픽셀이 흩어져 있다(7DT 2025 단일 100 s 프레임에서 0.2–2.5 %, 덩어리 ≤ 5 px; 7DT `coadd_scaled_subbkg_*` 스택에도
    있다). 0은 잘라 낸 하한이 아니다(같은 프레임에 음수 픽셀이 있다). 0까지 무효로 두면 별 상자(반폭 R+11, 한 변 약 55–63 px)에 하나만 있어도 별이 빠져,
    다양한 7DT 필드 18장 중 8장(단일 100 s 프레임, 2025–2026)에서 PSF 별이 0–13개로 줄어 Moffat으로 폴백했다(ZPERR_PSF 0.03–0.14, 개구 0.01–0.04).
    확인한 7DT coadd(`coadd_scaled_subbkg_*.com.fits` 9장)의 빈 곳은 NaN, hotpants 차영상의 빈 곳은 1e-30이라 계속 무효다.
    이 규칙에서 그 8장은 모두 ePSF다(별 24–544개; 6장은 3차, T10796 m825·m875는 50개 미만이라 중앙값 ePSF — 차수 사다리 이전 측정). ZPERR_PSF는 m675·m700·m775 4장
    0.015–0.023(개구 0.011–0.020), m825·m875 4장 0.047–0.134(개구 0.017–0.042)다. 붉은 쪽이 큰 것은 0 픽셀이 아니라 붉은 단일 프레임의 별 부족
    (피크 S/N 컷)과 시야 PSF 변화 때문이다. ZP_PSF − ZP_APER_3는 Moffat 때 −0.05…+0.26에서 +0.04…+0.09가 됐다.
    차영상 forced의 빈 구멍 위치 판정과 dia photcal 스탬프 규칙은 0도 무효로 보는 그대로다.
    빈 곳이 0인 영상(예: 0.8.0 이하 재투영 출력과 DIA `sci_`·`ref_` 영상 — SWarp 가중치 0 영역; 0.9.0부터 `Reproject.reproject`는 기본으로 NaN,
    `weight0_tonan=False`·`run_swarp(fill_zero_tonan=False)` 결과, 다른 소프트웨어 산출물)은 그 영역이 데이터로 쓰이므로 `build_epsf`·`psf_photometry`에 그 영역을 `target_mask`로 넘겨야 한다.
- forced_photometry 레시피: config 섹션 `forced_photometry_psf`(`defaults.FORCED_PHOTOMETRY_PSF`: `enabled=False`, `grid=1`, `model='poly'`,
  `poly_order=3`, `fit_radius_fwhm=2.5`, `background='annulus'`, `weighting='uniform'`, `recenter='offset'`; `grid`·`model`·`poly_order`·
  `max_stars_total`·`snr_lower`·`snr_lower_fallback`·`recenter_iter`는 `build_epsf`로, 나머지(`recenter`·`recenter_snr`·`recenter_max_shift` 포함)는
  `psf_photometry`로 간다; 기본값에 없는 키는 라이브러리 기본: `snr_lower` 50, `snr_lower_fallback` 30, `recenter_iter` 0), CLI `--psf`(격자·모형 CLI 옵션은 없음). 켜면 차영상이 아닌 영상마다 ePSF → 타겟 + `.refcat` 기준성 PSF 측광 → `ZP_PSF`
  (`reference_stars`와 같은 photcal 규칙)을 해서 `<img>.fits.psf.cat`을 쓰고, 요약에 `psf_catalog`, `psf_source`, `psf_model`(`build_epsf` `info['psf_model']`, 영상마다 하나), `psf_nstars`, `n_ref_psf`,
  `MAGSKY_PSF`, `MAGERR_PSF`, `ZP_PSF`, `ZPERR_PSF`, `UL5SKY_PSF`, `CHI2_PSF`, `FLAG_PSF`, `DX_PSF`, `DY_PSF`(그 대상에 적용한 recenter 오프셋, px) 열을 더한다. PSF 단계 실패는 그 영상 행을 `success=False`
  (`step` `psf_refcat`·`psf_epsf`·`psf_photometry`·`psf_zp`)로 만든다(개구 값은 남음). `sub_` 영상은 `step='psf'`로 실패(science 영상의 PSF·ZP_PSF가 필요).
  레시피는 `target_mask`를 넘기지 않으므로 빈 곳이 0인 영상(0.8.0 이하 DIA가 쓴 `sci_` 등 — SWarp 가중치 0 영역; 0.9.0부터 재투영의 가중치 0 픽셀은 NaN)은
  `--psf` 입력에 쓰지 않는다(그 0 영역이 데이터로 쓰인다).
  - 켰을 때 기본 PSF는 위치 3차 다항식(`model='poly'`, `poly_order=3`, `grid=1` = 약 512 px 자동 평가 격자)이다. 별이 50개(3차 계수 10 × 5) 미만이거나
    구역에 빈 곳이 있는 영상은 위 차수 사다리로 2차·1차·중앙값 ePSF 하나(grid 1)로 내려가고(그 전에 별이 50개 미만이면 S/N 30으로 다시 고른다),
    어느 것인지는 `psf_model` 열에 있다. 라이브러리 `build_epsf`의 기본은 그대로 `model='grid'`, `grid=1`이다.
    근거(격리 HOME, 7DT 실측 sci_ 12장(0.8.0 DIA `sci_`), 적합에서 뺀 별로 평가): PSF−개구 등급 차의 로버스트 산포 중앙값이 중앙값 ePSF 하나 0.052 → 3차 다항식
    0.017 mag, 모서리 편향(묶음) −0.037 → 0.000, ZPERR_PSF 중앙값 0.074 → 0.020. 3차는 2차보다 12장 중 11장에서 작다. 4차(0.016)는 별 75개가
    필요해 기본으로 두지 않는다.
    3×2보다 촘촘한 격자(4×3, 6×4)는 7DT 별 밀도로 Moffat 타일이 많아 쓰지 않는다.
  - **레시피 기본 `recenter='offset'`(수치에 영향, `--psf` 결과)**: 모든 대상·기준성 위치에 같은 영상 오프셋 모형을 더하므로 `MAGSKY_PSF`·`ZP_PSF`가
    이전 작업본(위치 고정)과 달라진다. 오프셋은 `.refcat` 기준성의 영상 측정 위치에 대한 PSF 중심의 어긋남이다(목록 좌표 대상의 WCS 자체 오차는
    보정되지 않는다). 위치 고정이 필요하면 config `recenter=False`. 크기(레시피 T10796 m825·m875 2장): 대상에 적용한
    오프셋 성분 0.15–0.22 px. 장 전체에 공통인 성분은 기준성에도 같이 더해져 `ZP_PSF`와 상쇄되므로, 대상 등급에 남는 차이는 장 안에서
    오프셋이 달라지는 성분(기울기)에서만 온다(T10796 m825 dy 장 끝↔끝 약 0.9 px). 등급 영향 크기는 위 `'offset'` 항목의 시험 값 참고;
    레시피 T10796 대상은 비검출이라 등급 변화는 측정하지 않았다.
  - **기본 꺼짐: 켜지 않으면 요약 열·카탈로그·값이 0.9.0과 같다.** `FORCED_CONFIG_KEYS`에 섹션이 하나 늘었을 뿐이다. dia는 이 섹션을 넘기지 않는다.
- target_photometry: DataBrowser 검색(`load_catalogs`)이 forced PSF 카탈로그 `*.psf.cat`도 `*.circ.cat`처럼 버린다(`--pattern`이 `.psf.cat`으로 끝나면 남김).
  그러지 않으면 새 `.psf.cat`이 단일 영상 카탈로그로 섞여 같은 epoch가 두 번 들어가고, `--dedupe`가 진짜 `.cat`을 버릴 수 있다. `.psf.cat`이 없는 아카이브에서는 결과가 같다.
### 수정
- `CODEBASE_GUIDE.md` 알려진 버그 목록에서 `build_epsf_model_psfex()`의 `sex_params` 항목을 뺐다(메서드 삭제).

## 0.9.0 (2026-11-22)
### 수치 변경
- **DIA hotpants stamp**(`Subtract.find_transients`, `ImageMethod.DIA`, dia 레시피): hotpants에 `-ssf` stamp 목록을 주지 않고 hotpants가 stamp를 스스로 고른다.
  0.8.0까지는 재격자 science에 `photometric_calibration`을 돌려 고른 기준별(G 12.5–15.5, 영상 안쪽 70 %, 10개 넘을 때)을 `Catalog.to_stamp`로 목록에 써서 줬다.
  이 목록이 0.8.0 T08635 DIA의 정규화 실패 3장(m650 f0, m675 f1·f2; `norm_flag`, norm_resid 약 −4 %/+6 %/+5.5 %)의 원인이었다: 같은 목록으로 KSUM00 6/6을
  헤더 4자리까지 재현했고, 목록 없이(자동 stamp) 또는 다른 목록이면 정상(KSUM 비 약 0.99)이었다. photcal 호출은 남는다(후보 선택 기준이 그 카탈로그에서 온다).
  - 대상 보호: 자동 stamp가 변광 천체를 stamp로 고르지 않도록, 새 인자 `exclude_coords`(`[(ra, dec), ...]` deg)·`exclude_radius_arcsec`(기본 10″)의 원판에 닿는
    stamp를 쓰지 않는다(hotpants 전용 `-imi` 마스크 **사본**에 값 1로 넣고 실행 뒤 지운다; `.invalidmask`·차영상 마스크는 그대로). hotpants 5.1.11은 `-imi` 값 > 0
    픽셀이 들어간 stamp 상자를 거부하고, 그 픽셀을 출력에서 채움값으로 바꾸지 않는다(채움은 마스크 비트 0x80/0x8000일 때만). dia 레시피는 `ra`/`dec`를 주면
    그 좌표를 자동으로 넣고, `config['dia']['exclude_coords']`의 좌표를 더한다. `ra`/`dec`가 없으면(그리고 config에 없으면) 제외 없음.
    hotpants 헤더 통계 중 "good pixel" 기준(`DMEAN00`·`DSIG00`·`X2NRM00` 등)은 원판 픽셀을 빼고 센다.
  - 바뀌는 것: `sub_*`·`conv_*` 픽셀 값, hotpants 헤더 지표(`KSUM00` 등), dia의 후보·트랜지언트 카탈로그, dia 요약의 forced 값(`MAGSKY_APER_3` 등)과
    정규화 QA 열(`norm_resid`, `ksum`, `ksum_ratio`, `norm_flag`). 크기는 T08635 DIA 60장 격리 검증(0.8.0 대비)으로 채운다: **(V3 실측 후 기입)**.
- **hotpants 잡음 모형**(`Subtract.find_transients`): `-ig` = 재투영 science의 `EGAIN`, `-tg` = 재투영 reference의 `EGAIN`,
  `-tp` = −`SKYSIG_ref`² × `EGAIN_ref`(하늘을 뺀 reference에서 빠진 하늘, ADU). `SKYSIG_ref`·`SKYVAL_ref`는 재투영 reference 헤더, 없으면 그 영상의 photcal 측정값.
  0.8.0까지는 셋 다 주지 않아(hotpants 기본 gain 1) X2NRM이 시험에서 5.7–21이었고, 주면 1.4–4.9(KSUM·배경·지표는 시험에서 그대로).
  - 값을 믿을 수 없으면 그 옵션만 빼고(hotpants 기본) 경고 한 줄(`[Subtract] Warning: hotpants -tp left out: …`)을 출력하고 이유를 사이드카 `noise.omitted`에 남긴다:
    `EGAIN`이 없거나 숫자로 읽히지 않거나 유한한 양수가 아니면 `-ig`(science) 또는 `-tg`·`-tp`(reference); `-tp`는 `SKYSIG_ref`가 측정값이 아닐 때
    (헤더·photcal 둘 다 없어 기본 50)나 유한한 양수가 아닐 때, `SKYVAL_ref`가 측정값이 아니거나 유한하지 않을 때,
    |`SKYVAL_ref`| > `SKYSIG_ref`(하늘을 빼지 않은 reference — pedestal을 주면 하늘 잡음을 두 번 센다)일 때도 뺀다.
  - 역방향 차감(`reverse_subtraction=True`, 기본 꺼짐): `-ig` = `EGAIN_ref`, `-tg` = `EGAIN_sci`, `-tp` 없음(template이 하늘을 빼지 않은 science).
  - **convim `t`(reference를 convolve, `conv_` 헤더 `CONVOL00=TEMPLATE`)일 때 `-tp`는 hotpants가 `conv_*`에 상수 KSUM × |tp|(ADU/pix)를 더한 채로 쓴다**
    (되돌리지 않음; `sub_*`에서는 배경 항이 흡수). convim `i`(science를 convolve)에서는 `conv_`에 더해지지 않고 `sub_`의 배경 항이 흡수한다. 그래서
    `conv_`를 읽는 차영상 forced의 호스트 Poisson 항: 기본 `forced_photometry_sub`(고리 60″)는 호스트 플럭스에서 자기 고리 평균을 빼므로 상쇄되지만,
    **`annulus_width_arcsec=None`에 `host_poisson=True`인 설정**(고리 없이 호스트 항만 쓰는 경우)에서는 상수 × 개구 면적이 `HOST_FLUX_APER_k`와
    `FLUXERR`/`MAGERR`에 들어가 오차가 커진다(크기: V3 실측 후 기입). 0.7.12 값을 내는 설정(`host_poisson=False`)은 `conv_`를 읽지 않아 해당 없다.
    빈 개구 소스 회피는 중앙값 기준이라 상수에 영향받지 않는다. 갤러리 `conv_` 패널은 그만큼 밝게 보인다.
- `Subtract.subtract(target_stamp=...)`를 직접 주는 호출: `-ssf` 목록을 hotpants가 읽는 1-기반 subframe 픽셀로 쓴다(0.8.0까지 0-기반이라 stamp 중심이 1 px
  어긋났다). `target_stamp` 파일의 뜻(전체 격자의 0-기반 픽셀, `Catalog.to_stamp` 출력)은 그대로다. dia·`find_transients`는 이제 목록을 주지 않으므로 해당 없다.
- **재투영의 빈 곳: 0 → NaN**(`Reproject.reproject`·`ImageMethod.reproject` 기본 동작 — DIA의 science·reference 재투영(`Subtract.find_transients`,
  `ImageMethod.DIA`, dia 레시피)과 stack의 프레임 재투영(`Stack`, stack 레시피) 모두). SWarp가 영상을 재표본화하며 쓰는 가중치 출력이 0 이하이거나
  유한하지 않은 픽셀의 **영상 값**을 NaN으로 고쳐 쓴다(가중치 파일은 그대로, errormap 재투영 출력도 그대로, dtype 유지). 그런 픽셀은 주로 입력 영상이
  덮지 않는 곳이지만, errormap 입력의 가중치가 0인 곳이나 `fill_zero_tonan`(기본 True)이 NaN으로 바꾼 입력의 0 덩어리(아래) 위치도 SWarp 가중치가 0이 되면 포함될 수 있다.
  출력 영상이 실수형이 아니면(또는 가중치 출력이 없거나 shape가 다르면) 그 영상은 건너뛰고 경고한다.
  0.8.0까지는 SWarp가 그 픽셀에 쓴 0이 그대로 남아, 빈 곳이 정상 데이터의 정확한 0(정수값 master bias·dark로 보정한 프레임)과 구별되지 않았다
  (T08635 7DT11 m650 한 장: DIA `sci_`의 0 139,725개가 모두 가중치 0 위치, 가중치 0이면서 값이 0이 아닌 경계 픽셀 11,118개, NaN 0개).
  끄려면 새 인자 `weight0_tonan=False`(아래 `### 추가`). 이 인자는 `Reproject.reproject`·`ImageMethod.reproject`를 직접 부를 때만 줄 수 있고,
  DIA(`find_transients`·`ImageMethod.DIA`)·`Stack`·레시피에는 넘기는 통로가 없다(늘 켜짐).
  - DIA: 재투영 science·reference를 자른 `sci_<name>`·`ref_<name>`의 빈 곳이 NaN이다. hotpants `-inim`/`-tmplim`에는 같은 폴더의 임시 사본
    (`<subframe>.hotpantsin`·`<subframe reference>.hotpantsref`: NaN → 0, 같은 헤더)을 주고 실행 직후 지운다. 호출자가 넘긴 `target_img`·`reference_img`의
    data를 더는 바꾸지 않는다(0.8.0은 subframe이 그 배열의 view라 그 배열의 NaN을 0으로 바꿨다).
  - 무효 픽셀 마스크: `Reproject.reproject(return_ivpmask=True)`가 돌려주고 쓰는 `<재투영>.invalidmask`는 이제 재투영 영상이 유한하지 않은 픽셀(NaN·inf)만이다.
    0.8.0은 `MaskGenerator.mask_invalidpixel`(NaN + 10만 px 넘게 이어진 0 영역)이었다. 그래서 정상 데이터의 큰 0 영역은 더 무효가 아니고, `weight0_tonan=False`면
    빈 곳(0)이 마스크에 들어가지 않는다. DIA의 hotpants `-imi`/`-tmi` 마스크와 subframe 범위도 이 마스크에서 온다. 경로·헤더(`TGTPATH`, `MASKTYPE`)·
    형식은 그대로다. `MaskGenerator.mask_invalidpixel` 자체는 바뀌지 않았다.
  - **DIA 결과도 바뀔 수 있다**: 경계 픽셀(가중치 0인데 값 ≠ 0)이 무효(위 마스크가 NaN을 모두 무효로 봄)가 되어 subframe 범위
    (`subframe_origin`)와 hotpants 입력·stamp 격자가 달라질 수 있고, 재투영 영상의 SExtractor 측광·`SKYVAL`/`SKYSIG`(hotpants `-ig`/`-tg`/`-tp`, 후보 기준)도
    빈 곳이 NaN인 영상에서 계산된다. 그래서 `sub_*`·`conv_*` 픽셀, `KSUM00` 등 hotpants 지표, 후보·트랜지언트 카탈로그, 차영상 forced 값, 정규화 QA 열이
    바뀔 수 있다. 크기(격리 HOME, T08635 7DT m650 3장, 이 변경 전 0.9.0 코드 대비): 3장 모두 성공, `sci_`의 빈 곳 NaN 약 14만 px(남은 0 픽셀 0),
    `*.weight.fits`·임시 사본 0개, 무효 마스크와 subframe 원점 x +5 px(subframe 각 축 −5 px), 대상 `MAGSKY_APER_3` 변화 ≤ 0.0008 mag,
    `MAGERR_APER_3` ≤ 0.0005, `KSUM00` ±0.0003, `UL5SKY_APER_3`·`noise_ratio` ±0.02(원점이 옮겨져 같은 시드의 빈 개구 위치가 바뀜),
    `norm_resid` ≤ 0.0006. 이전 가중치 0에는 옛 `fill_zero_tonan`이 흩어진 입력 0마다 만든 구멍 약 1.1만 px가 들어 있었고 이제는 없다(아래).
  - stack: 일부 프레임만 덮는 가장자리에서 덮지 않는 프레임의 0이 결합에 섞이지 않는다. 그러려면 결합이 NaN을 건너뛰어야 해서 `combine_patch`
    (`Stack.stack_multiprocess`, `ImageSet.stack`, stack 레시피)를 픽셀마다 유한값만 쓰도록 바꿨다(그대로 두면 0.8.0의 `bn.median`이 NaN을 퍼뜨려
    덮는 영역이 모든 프레임의 교집합으로 줄어든다). 결합 방식·기본값(레시피 median + extrema 1/1, `ImageSet.stack` median,
    `Stack.stack_multiprocess` mean + 클립 없음)은 그대로다. `combine_patch`를 쓰는 `Combiner.combine_images_parallel`과
    `Preprocess.generate_masterframe`(master bias·dark·flat, 기본 median + extrema)도 같은 규칙을 따른다(아래 mean 규칙은 mean을 고를 때).
    - median: NaN을 무시하는 중앙값. 0.8.0의 median + `sigma` 클립은 클립된 값이 하나라도 있는 픽셀이 NaN이었다 — 이제 남은 값의 중앙값.
    - mean: 클립 설정과 무관하게 늘 NaN을 무시하는 시그마 클립 평균(`sigma`, 기본 3; 유한값의 평균·표준편차로 |x − 평균| < sigma × 표준편차만 남김,
      extrema를 함께 주면 extrema 뒤에 시그마). **모든 프레임이 덮는 곳에서도 mean 결과가 바뀐다**(의도). `Stack.stack_multiprocess`의 기본
      (mean, 클립 없음)도 이제 시그마 클립 평균이다. 클립 없는 단순 평균이 필요하면 `sigma=np.inf`를 준다.
    - extrema: 픽셀마다 유한값만 정렬해 아래 `nlow`·위 `nhigh`개를 버린다. 유한값이 `nlow + nhigh + 1`개보다 적으면 그 픽셀은 클립하지 않고 유한값을 모두 쓴다
      (0.8.0은 모든 픽셀에서 같은 개수를 버렸다).
    - 시그마 클립이 한 픽셀의 값을 모두 버리게 되면(표준편차 0, 값 하나) 그 픽셀의 유한값을 모두 쓴다(0.8.0은 NaN).
    - weighted: 영상이 NaN인 프레임의 가중치를 합에서 뺀다(0.8.0은 그 가중치가 분모에 남아 값이 작아졌다). 가중치 합이 0인 픽셀은 0이 아니라 NaN.
    - 결합 rms의 장수 N은 픽셀마다 결합에 쓴 유한값 수 n이다: mean √(Σσ²)/n, median nanmedian(σ)/√n(0.8.0은 전체 장수, extrema면 N − nlow − nhigh;
      mean + sigma 클립은 클립된 장도 셌다). 결합에 쓴 값이 없는 픽셀(n = 0, 어떤 프레임도 덮지 않음)은 영상·rms 모두 NaN. 값의 inf도 NaN처럼 뺀다.
    - 모든 프레임이 덮고 유한한 곳에서 median(클립 없음·extrema)·weighted·sum은 0.8.0과 같은 값이어야 한다. 단위 시험(`combine_patch`, N 3·5·8, 결합·클립 조합)에서
      모든 장이 덮는 픽셀은 옛 코드와 영상·rms가 같았고, 가장자리는 덮는 장만으로 결합됐다(합성 40×40 띠 예: 유효 픽셀 옛 median 880 → 새 1360 px).
      빅엔디언 입력·정수 합·inf 처리도 확인했다. 실제 스택의 가장자리 값 변화는 실측 없음(시험대 입력에 `.bkgrms` 사이드카가 없어 stack 레시피가
      옛·새 모두 `AttributeError` — 이 변경 전부터 있던 문제).
  - 바뀌는 기록: 차영상 헤더에서 hotpants가 쓰는 `TARGET`·`TEMPLATE` 카드와 `hotpants.json` `hotpants_command`의 `-inim`/`-tmplim`은 이제 실행 직후 지운
    임시 사본(`*.hotpantsin`/`*.hotpantsref`)을 가리킨다(사이드카 `hotpants_inputs_note`가 그 사실을 적는다). `find_transients`·DIA 경로에서는 0.8.0에도
    `sci_`/`ref_`로 이름이 바뀌기 전 subframe 경로라 남지 않는 파일이었지만, `Subtract.subtract`를 직접 부르면 0.8.0 카드는 남아 있는 subframe을
    가리켰다. 같은 hotpants 명령을 다시 돌리려면 `sci_`/`ref_`(또는 남은 subframe)의 NaN을 0으로 채운 파일을 그 자리에 쓴다.
  - **입력 쪽 `fill_zero_tonan`(기본 True, `PhotometryHelper.run_swarp`·`Reproject.reproject`·`ImageMethod.reproject`)은 이제 정확히 0인 픽셀 중
    3×3 이상 모인 덩어리만 NaN으로 바꾼 사본을 SWarp에 준다**(`data == 0`을 3×3 정사각형으로 binary opening). 흩어진 0과 폭 3 px 미만의 선은 0 그대로다.
    0.8.0은 모든 0을 NaN으로 바꿔, 흩어진 정상 0(정수값 master bias·dark로 보정한 7DT 단일 프레임에서 0.2–2.5 %)마다 출력에 SWarp 가중치 0 픽셀이
    생겼고, 위 가중치 0 → NaN과 함께 NaN 구멍이 됐다(합성: 흩어진 0 2 % + 8×8 0 블록, 같은 격자 정수 이동 재투영에서 출력 가중치 0 픽셀
    102,105 → 169(8×8 블록 주변만), 영상 값은 옛 = 새).
    이제 그 0은 정상 데이터로 재표본화된다. 인자 이름·기본값은 그대로다. 정수형 입력(스케일 없음)은 이전처럼 NaN 대입에서 `ValueError`가 난다.
  - 남지 않는 파일: errormap 없는 재투영(DIA science·reference 등)이 남기던 SWarp 가중치 출력 `coadd_*.weight.fits`(7DT 한 장 약 277 MB)는 NaN을
    쓴 직후 지운다 — 빈 곳은 영상의 NaN과 invalidmask에 있다. `weight0_tonan=False`이거나 NaN 쓰기를 건너뛴 경우(경고)에는 이전처럼 남는다.
  - **사용처 영향**: 재투영 출력·DIA `sci_`·`ref_`·스택 가장자리의 0을 빈 곳으로 읽던 코드는 `np.isfinite`로도 걸러야 한다(NaN과의 비교는 늘 거짓).
    0.8.0 이하 산출물은 여전히 빈 곳이 0이다. DIA는 실행 중 subframe 크기 사본 두 개를 잠시 더 쓴다.
### 추가
- 차영상 사이드카 `sub_<name>.fits.hotpants.json`(`Subtract.subtract`, `save=True`일 때): `hotpants_command`(argv), `hotpants_inputs_note`(`-inim`/`-tmplim`이
  저장 subframe의 NaN → 0 임시 사본이라는 설명), `hotpants_version`(헤더 `SOFTVERS`), `convim`,
  `subframe_origin`(`x_min`, `y_min`: subframe 0-기반 픽셀 (i, j) = 전체 격자 (i + x_min, j + y_min)), `stamps`(`source` `auto`|`ssf`, `ssf_file`, `n_ssf`,
  `used` = hotpants `-savexy`가 적은 실제 stamp 중심 — convim `t`면 1-기반 subframe 픽셀, hotpants 5.1.11은 convim `i`에서 1 px 크게 적는다 —, `box_px`),
  `exclude`(`radius_arcsec`, `radius_pix`, `positions`: ra·dec·1-기반 subframe x·y·`n_pix`), `noise`(`ig`, `tg`, `tp`, `omitted`).
  차영상 헤더 카드 `HPJSON`(사이드카 파일 이름), `HPSTAMP`, `HPNSTAMP`, `HPXMIN`, `HPYMIN`, `HPEXCLN`(원판이 subframe에 걸린 위치 수), `HPEXCLR`(″).
  DIA의 정리 단계는 이 파일을 지우지 않는다. hotpants `-savexy` 임시 파일(`*.hotpants.xy`, `.all`, `.skipped`), 마스크 사본(`*.hotpantsmask`)과
  입력 사본(`*.hotpantsin`, `*.hotpantsref`)은 실행 직후 지운다.
  - 이유: 0.8.0 차감은 stamp 목록이 지워지고 명령도 남지 않아 재현할 수 없었다. 헤더 `DIFFCMD`는 hotpants 5.1.11에서 마지막 인자 하나만 담는다
    (그래서 0.9.0 차영상의 `DIFFCMD`는 지워진 `-savexy` 경로다) — 명령은 사이드카에서 읽는다.
  - **사용처 영향**: `sub_*` 옆에 파일 하나가 늘고 헤더 카드 7장이 늘어난다. `sub_*`를 지우거나 옮길 때 함께 다룬다. 차영상 하나에 마스크 사본 하나
    (subframe 크기 int16, `.invalidmask`와 같은 크기)를 잠시 더 쓴다.
- `PhotometryHelper.run_hotpants(..., ig=None, tg=None, tp=None, savexy=None)`(맨 끝): None이면 명령에 넣지 않으므로 기존 호출의 명령은 바이트 단위로 같다.
  마지막 호출의 argv는 `last_hotpants_command` 속성에 남는다.
- `Subtract.subtract(..., ig=None, tg=None, tp=None, exclude_coords=None, exclude_radius_arcsec=10.0, hotpants_notes=None)`(맨 끝),
  `Subtract.find_transients(..., exclude_coords=None, exclude_radius_arcsec=10.0)`·`ImageMethod.DIA(..., exclude_coords=None, exclude_radius_arcsec=10.0)`(맨 끝),
  `defaults.DIA`에 같은 이름의 키 `exclude_coords=None`, `exclude_radius_arcsec=10.0`(config `dia` 섹션으로 바꾼다).
  `Subtract.subtract`는 이제 hotpants에 늘 `-savexy`를 준다(출력 전용 옵션, 계산에 영향 없음).
- `Reproject.reproject(..., weight0_tonan=True)`·`ImageMethod.reproject(..., weight0_tonan=True)`(맨 끝): 위 `### 수치 변경`의 가중치 0 → NaN.
  `False`면 0.8.0과 같은 출력. SWarp 가중치 출력이 없거나 영상과 shape가 다르거나 영상이 실수형이 아니면 그 영상은 건너뛰고 경고 한 줄
  (`[Reproject] Warning: weight0_tonan skipped …`)을 출력한다.
### 변경
- `Subtract._prepare_subtract_region`(비공개)이 원소 하나(subframe 원점·마스크 사본·hotpants 입력 사본·제외 위치 dict)를 더 돌려주고, subframe의 NaN을 0으로 채우지 않는다.
- `ScienceImage.remove`의 DIA 정리 skip 목록에 `*.hotpants.json`을 넣었다(`find_transients` 안, 차영상 두 곳).
- 0.8.0 항목의 T08635 정규화 실패 3장 설명은 0.8.0 결과로 그대로 둔다(원인과 0.9.0 결과는 위 `### 수치 변경`).

## 0.8.0 (2026-11-16)
### 파괴적
- dia(`ra`/`dec`를 준 실행): 차영상 헤더에 유한한 `ZP_APER_3`가 없으면 그 행은 이제 `success=False`, `step='apply_zp'`(오류 문구는 forced_photometry와 같음)이고
  값 열은 비어 있다. 0.7.12는 성공에 빈 값이었다. 같은 입력에서 `success`·`step`과 CLI 종료 코드(0 → 1)가 바뀌므로 계약의 실패 표현 변경이다.
  `ra`/`dec` 없이 돌린 dia는 그대로다(그때는 ZP를 보지 않는다).
  deprecation 기간 없이 바꾸는 이유: 사용자 결정(D4)이고, 값이 빈 행을 성공으로 두면 하류가 NaN을 측정값으로 받는다. 옛 동작을 고르는 인자는 두지 않는다.
  - 갤러리: `visualize --dia`는 그런 프레임의 dia.png를 그리지 않고 상태에 "DIA failed at apply_zp: …"를 적는다(0.7.12는 그림만 그리고 점은 없었다).
  - **BRIDGE 영향**: ZP 없는 차영상 행을 실패로 받는다(종료 코드 1). 성공 행만 쓰는 처리라면 결과는 같고, 실패 집계가 늘 수 있다.
### 수치 변경
- **차영상(`sub_*`) forced 측광**(dia 레시피, forced_photometry 레시피에 차영상을 줄 때): 새 config 섹션 `forced_photometry_sub`
  (`defaults.FORCED_PHOTOMETRY_SUB = dict(annulus_width_arcsec=60, annulus_errors=False, n_empty_apertures=500, host_poisson=True)`)을
  `forced_photometry` 위에 얹는다(같은 키는 이쪽이 이긴다). 차영상이 아닌 영상의 forced 측광, dia의 후보·트랜지언트 카탈로그, 차영상 자체는 바뀌지 않는다.
  - 국소 배경: 타겟마다 고리(안쪽 지름 = 가장 큰 개구 + 1.5 seeing, 바깥 = 안쪽 + 60″; seeing 2.5–4.9″에서 반경 약 9–12″ … 39–42″)의
    5σ 클립 평균 × 개구 면적을 플럭스에서 뺀다. hotpants의 1차 평면 배경이 남긴 차영상 pedestal(T08635 고리 평균 −1.56 … +1.52 ADU/pix)을 없앤다.
    고리는 플럭스에만 쓰고 `SKYSIG`·`UL3`/`UL5`·`FLUXERR`의 배경 항은 고리 std가 아니라 지금처럼 bkgrms 적분이다.
  - 배경 잡음 실측 비 r_k: 같은 영상의 무작위 빈 개구(최대 500, 고정 시드)에서 타겟과 같은 방식으로 잰 값의 산포 ÷ bkgrms 예측.
    `SKYSIG_APER_k`·`UL3/UL5_APER_k`(→ `UL3SKY`/`UL5SKY`)·`FLUXERR_APER_k`의 배경 항에 곱한다(상관 잡음). 빈 개구의 소스 회피는 `conv_`가
    convolve된 reference일 때만 한다(그 밖에는 무효 픽셀 회피와 4σ 클립뿐, 계약 3절). `host_poisson=False`이면 `conv_`를 열지 않으므로
    소스 회피도 없다.
  - 호스트 Poisson: 같은 폴더 `conv_<name>`(convolve된 reference, `CONVOL00=TEMPLATE`)의 개구 플럭스(자기 고리 평균을 뺀 값) ÷ EGAIN을
    `FLUXERR`/`MAGERR` 분산에만 더한다. 한계 등급에는 넣지 않는다. `conv_`가 없거나 convolve된 science이거나 그 타겟에서 유한하지 않으면 넣지 않고
    요약 `host_source`(`missing`/`not template`/`not finite`)와 카탈로그 `HOST_FLUX_APER_k`(NaN)에 남긴다.
  - 정의는 `RECIPES_CONTRACT.md` 3절. 0.7.12 값을 다시 내려면(기본 `forced_photometry` 섹션 기준) `config={'forced_photometry_sub':
    dict(annulus_width_arcsec=None, n_empty_apertures=None, host_poisson=False)}`. `forced_photometry` 섹션에 `annulus_width_arcsec=X`를 직접 주던 호출은
    차영상에서 이제 그 값이 이 섹션 값으로 덮이므로, 0.7.12 값은 `forced_photometry_sub=dict(annulus_width_arcsec=X, annulus_errors=True,
    n_empty_apertures=None, host_poisson=False)`로 낸다.
  - 호스트 항은 T08635에서 `FLUXERR` 분산의 0.07/0.31/0.43(최소/중앙/최대)을 차지한다. `host_source`가 `conv`가 아닌 행(`missing`·`not template`·
    `off`·`not finite`)은 이 항이 없어 오차가 작게 나오므로, 한 광도곡선에 섞으면 오차가 일관되지 않는다.
  - 자원(T08635 실측, 60.9 Mpx 차영상 60장, 4개씩): 워커 최대 RSS는 변하지 않았다(3.4–3.7 GB). 시간은 영상당 약 +1.5 s(+4 %)이고,
    60장 forced가 540 s에서 562 s가 됐다.
  - **BRIDGE 영향**: `sub_*.fits.circ.cat`과 dia 요약에서 바뀌는 열. 숫자는 T08635 DIA 60장·20필터 격리 검증의 실측(새 − 0.7.12, 최소/중앙/최대)이다.
    | 열 | 변화 |
    | --- | --- |
    | `MAGSKY_APER_3` 프레임(`MAG`·`FLUX_APER_3`, 다른 구멍도) | 국소 배경만큼. 청·녹(m400–m725, r; 42장) −0.078/−0.009/+0.071 mag(\|Δ\| 중앙 0.017), 적색(m750–m875; 18장) −0.122/+0.015/+0.478 mag(\|Δ\| 중앙 0.066, 프레임 SNR 1.7–12). 새 프레임 오차 단위로 −1.40/−0.13/+1.16σ |
    | `MAGSKY_APER_3` 3장 결합(플럭스 역분산 가중) | 20필터 −0.100/−0.008/+0.228 mag. m800 −0.100, m825 −0.039, m850 +0.103, m875 +0.228(등급 가중이면 −0.101, −0.031, +0.086, +0.166). 적색은 SNR이 낮아 결합 방식에 따라 0.1 mag 넘게 달라진다 |
    | `BACKGROUND`(새 열, 타겟별 고리 평균) | −1.56/−0.19/+1.52 ADU/pix |
    | `FLUXERR_APER_3` | ×1.188/1.356/1.448(r_3와 호스트 항). 3장 결합 오차 ×1.185/1.360/1.544 |
    | `MAGERR_APER_3` | ×1.134/1.353/1.940(= FLUXERR 비 × FLUX_0.7.12 / FLUX_new; 최대는 m875 f1, SNR 1.7) |
    | `SKYSIG_APER_3` | × noise_ratio = 1.117/1.214/1.376(r 표본 오차 약 3 %, N = 500) |
    | `UL5SKY_APER_3`·`UL3SKY_APER_3`(`UL5`/`UL3_APER_3`) | 0.120/0.211/0.346 mag 얕아짐(= 2.5 log10 r_3, 호스트 항은 넣지 않음) |
    | `X_WORLD`, `Y_WORLD`, `ZP_APER_3`, `ZPERR_APER_3` | 그대로 |
    | 새 열 | `BACKGROUND`(ADU/pix), `NOISE_RATIO_APER[_k]`(r_k), `HOST_FLUX_APER[_k]`(호스트 항에 쓴 `conv_` 플럭스, ADU) |
    검증 전 이 항목에 있던 기대값(지난 QA 기준의 결합값과 FLUXERR·MAGERR 비)은 지웠다. 지난 QA의 3σ 클립 pedestal이 0.13 ADU/pix 낮게 편향돼 있었고,
    새 5σ 클립 고리 평균은 대상 근처 빈 개구 평균과 편향이 없다(+0.000 ± 0.018 ADU/pix).
    정규화 잔차는 값에 보정하지 않고 `norm_*` 열로만 알린다(아래 `### 추가`).
    BRIDGE는 수용 검사에서 위 열의 분포를 다시 보고, 한계 등급(`UL5SKY_APER_3`)이 빈 개구 실측 기준으로 얕아진 것을 반영해야 한다.
### 추가
- `AperturePhotometry.circular_photometry`·`ImageMethod.photometry_forced_circular`에 새 인자(맨 끝, 기본 = 이전 동작): `annulus_errors=True`
  (False면 고리를 배경 수준에만 쓰고 오차·한계 등급은 bkgrms로), `n_empty_apertures=None`(N이면 빈 개구 실측 잡음 비 r_k로 `SKYSIG`/`UL`/`FLUXERR`
  배경 항을 키우고 `NOISE_RATIO_APER_k` 열을 쓴다), `host_img=None`(주면 그 영상 개구 플럭스의 Poisson 잡음을 `FLUXERR`/`MAGERR`에 더하고
  `HOST_FLUX_APER_k` 열을 쓴다; 고리가 없으면 그 영상의 배경이 0이라고 본다).
  뒤의 둘은 bkgrms 오차에만 적용되며, 고리와 함께 쓰면서 `annulus_errors=True`이면 `ValueError`.
- dia 요약 끝에 새 열: `ra`, `dec`(넘긴 좌표), `noise_ratio`, `host_source`(차영상 forced, forced_photometry와 같은 뜻), 정규화 QA
  `norm_resid`(필드 별 10″ 플럭스 비 차영상/science의 중앙값), `norm_resid_n`(쓴 별 수, 정수), `norm_resid_mad`, `ksum`(헤더 `KSUM00`),
  `ksum_exp`(=10^(−0.4(ZP_ref−ZP_sci)), `CONVOL00=TEMPLATE`일 때만), `ksum_ratio`, `norm_flag`(|`norm_resid`| > `defaults.DIA_NORM_RESID_MAX` = 0.035).
  별은 science 영상 옆 `<img>.fits.refcat`(ZP 기준성). 별이 10개 미만이면(refcat·`sci_`가 없을 때 포함) `norm_resid`·`norm_resid_mad`·`norm_flag`는
  빈 칸이고(플래그를 세우지 않음) `norm_resid_n`은 그 별 수다. QA 열은 값과 `success`를 바꾸지 않고, 파일을 쓰거나 지우지 않는다. 기존 열의 이름·순서는 그대로다.
  `norm_resid`는 밝은 refcat 별(적색 필터에서 약 10–14 mag) 기준이라, 적색에서는 어두운 천체보다 0.5–1 % 낮게 나올 수 있다(계약 2절 dia).
  - **BRIDGE 영향**: `norm_flag`가 참인 차영상은 hotpants 플럭스 스케일이 3.5 % 넘게 어긋난 것이다. T08635 검증에서 플래그는 m650 f0,
    m675 f1·f2 세 장이었다(norm_resid 약 −4 %, +6 %, +5.5 %, 지난 QA와 0.004 안). **그 프레임의 `MAGSKY`는 보정하지 않는다.**
    T08635에서 m650 f0은 약 0.08 mag 어둡고 m675 f1·f2는 약 0.11 mag 밝았다(10″ 안 호스트/트랜지언트 1.6–1.8배). 사용처가 그 프레임을 빼거나 보정해야 한다.
- forced_photometry 요약 끝에 `noise_ratio`, `host_source`(타겟별, 차영상만, 그 밖은 빈 칸).
  - **BRIDGE 영향**: forced_photometry 요약(스택·`reference_stars` 포함)에 끝 열 둘이 늘어난다(차영상이 아니면 빈 칸). 열 집합을 엄격히 검사하면 맞춘다.
- dia·forced_photometry의 새 config 섹션 `forced_photometry_sub`(`defaults.FORCED_PHOTOMETRY_SUB`, 차영상에만 `forced_photometry` 위에 얹음, 같은 키는 이쪽이 이긴다)와
  `defaults.DIA_NORM_RESID_MAX`(0.035, config 섹션이 아닌 상수).
- 새 예외 `ezphot.recipes.NothingToDo(ValueError)`: 처리할 것이 없을 때(입력이 빔, 성공 행 없음, 스택할 묶음 없음, 카탈로그 없음). 메시지는 그대로다:
  process_images `no images to process`, stack `no successfully processed images in the summary`·`no group has more than one image`,
  dia `no successful images in the summary`, forced_photometry `no images given`, target_photometry `no catalogs given`(일관성을 위해 함께).
  `except ValueError`는 그대로 잡는다. 계약 1절에 메시지 표.
  - **BRIDGE 영향**: 메시지 앞부분 비교 대신 `except NothingToDo`로 "처리할 것 없음"을 가를 수 있다.
- `ImageMethod.correct_bdf(..., master_max_days=100)`, `process_image`·`process_images(..., master_max_days=100)`, CLI `process_images --master-max-days`:
  `do_preprocess`에서 master bias·dark·flat 세 가지를 찾는 기간(일). 기본 100 = 이전 고정값(결과 같음).
  - **BRIDGE 영향**: 1000일 등 긴 창이 필요하면 이 인자로 레시피 전처리를 쓸 수 있다.
### 변경
- dia: 차영상 forced가 `recipes.forced_photometry.forced_image`(`calibrate='header'`)를 부른다(같은 호출이라 위 수치 변경과 `### 파괴적`을 빼면 값과
  `sub_*.circ.cat`은 같다). 행의 `telname`·`filter`·`obsdate`·`exptime`은 그대로 science 영상 값이다. forced의 ZP 외 실패는 `step='forced_photometry'`.
- dia: 영상을 열거나 헤더 값을 읽지 못하면 실행 전체가 예외로 멈추던 것을, forced_photometry처럼 그 영상 행만 `step='load'` 실패로 남기고 계속한다
  (요약 CSV가 생기고, n_proc > 1에서 나머지 영상이 취소되지 않는다). 정상 입력의 결과는 같다.
  - **BRIDGE 영향**: 열 수 없는 영상은 예외가 아니라 `success=False, step='load'` 행으로 온다. CLI 종료 코드는 그대로 1이다. 예외로 이 실패를 잡던 Python 호출은
    `success`를 본다.
- dia: `ra`/`dec`는 타겟 하나다. 숫자 또는 원소 하나짜리 리스트·튜플·배열을 받고, 그 밖(원소 둘 이상, 숫자가 아님)은 처리 전에 `ValueError`다
  (0.7.12는 리스트를 받아 첫 타겟 값을 썼다). `dia_image`는 그대로 예외를 내지 않는다. 계약 밖 입력이라(0.7.12 계약·주석 타입은 float,
  CLI는 `type=float`) 파괴적으로 분류하지 않는다.
- forced_photometry: 차영상의 `bkg_source`가 고리를 쓰면 `annulus`(0.7.12: `none`).
### 수정
- `visualize --dia`: forced 위치를 `sub_*.circ.cat`의 첫 행이 아니라 dia 요약 `ra`/`dec`에서 1″ 안의 행에서 가져온다. 다른 좌표의 forced_photometry가
  그 파일을 덮어써서 맞는 행이 없거나 요약의 `ra`/`dec`가 비어 있으면 그 프레임의 DIA 그림·점을 그리지 않고 상태에 그 이유를 적는다.
  이유는 프레임 폴더 `dia.json`의 `nopos`(내부 형식)에도 남아 `--dia` 없이 갱신해도 같은 메모가 나온다(`nopos`가 없는 옛 `dia.json`은 이전 문구).
  `ra`/`dec` 열이 없는 옛 요약은 이전처럼 첫 행. 옛 요약과 새 요약은 따로 넘긴다(한 DataFrame으로 합치면 옛 행은 `ra`가 빈 칸이 되어 위치가 없다).
- `circular_photometry`·`photometry_forced_circular` docstring: `annulus_width_arcsec`는 고리 바깥 지름 = 안쪽 지름 + 이 값(반경 폭은 절반)이다.

## 0.7.12 (2026-11-15)
### 추가
- 새 레시피 `recipes.forced_photometry`: 단일·스택·차 영상에서 주어진 좌표(스칼라 또는 배열)에 forced 원형 측광을 하고 ZP를 붙인다.
  Python `forced_photometry(images, ra, dec, calibrate='header', config=None, n_proc=4, out=None, verbose=True)`(영상×타겟 한 행의 DataFrame,
  CSV 저장), 영상 하나 단위 `forced_image(target_img, ra, dec, calibrate='header', config=None, clear=True)`(타겟별 행 목록),
  CLI `python -m ezphot.recipes.forced_photometry <image.fits | summary.csv> ... --ra ... --dec ... [--calibrate header|reference_stars] [--n-proc] [--out]`.
  `ezphot.recipes`가 두 함수를 export한다. 이 레시피를 더하는 것만으로 기존 레시피의 동작과 값은 바뀌지 않는다
  (`photometric_calibration`의 변경은 아래 `### 수정`, target_photometry 검색은 `### 변경`).
  - 입력: FITS 경로와 process_images/stack 요약 CSV(`success` 행의 `path`)를 섞어서(경로는 resolve해 중복을 뺀다). 한 영상의 모든 타겟을 한 번의 forced 호출로 잰다.
  - `calibrate='header'`(기본): `photometry_forced_circular` → `apply_zp`(영상 헤더 ZP). dia가 차영상에서 하는 것과 같은 호출이고, 차영상(`sub_`)에서는
    배경도 dia처럼 넣지 않으므로 같은 차영상·좌표면 dia의 forced 값과 같다.
  - `calibrate='reference_stars'`: `<img>.fits.refcat`의 기준성 위치와 타겟을 한 번에 forced로 재고 그 카탈로그로 `photometric_calibration`
    (defaults `PHOTCAL`, 기준성 선택 등급 `MAG_APER_3`). 레시피가 고정하는 키(config로 바꿀 수 없음): `update_header=False`, `save_image=False`, `save=True`,
    `mag_lower`/`mag_upper`(`defaults.MAG_RANGE`), 영역 컷 없음(`ra_deg=dec_deg=None`, `inner_fraction=1.0` — refcat은 이미 process_images의 영역 컷을 거쳤다).
    forced 섹션은 `save=True` 고정. refcat이 없으면 그 영상은 `step='refcat'` 실패.
    forced 카탈로그에 없는 열로 하는 별 판별·FWHM·플래그·SATDIST 컷은 빠진다(`RECIPES_CONTRACT.md` 5절).
  - 배경: 차영상은 없음, 그 밖은 영상 옆 `.bkgmap`/`.bkgrms` 사이드카(헤더 ZP를 정한 측광의 배경). 없으면 영상에서 메모리로 계산(소스 마스크 없음)하고
    요약 `bkg_source`/`bkgrms_source`에 `sidecar`/`image`/`none`으로 적는다.
  - 산출물: 영상과 같은 폴더의 `<img>.fits.circ.cat`(+ `.info`, ASCII 표), `reference_stars`면 `<img>.fits.circ.refcat`(+ `.info`)도. 그림은 만들지 않는다.
    입력 FITS는 다시 쓰지 않는다. 같은 영상에 이미 있는 `.circ.cat`(+ `.info`, 다른 도구가 만든 것 포함)은 덮어쓴다. 영상 폴더에 남아 있던 `subbkg_<img>*` 파일은
    지운다(배경을 뺄 때의 임시 객체 정리, process_images 측광과 같은 동작). `reference_stars` 뒤에 `header`로 다시 돌리면 이전 `.circ.refcat`이 낡은 채 남는다
    (지우지 않는다). 카탈로그 자체에는 어느 방식의 ZP인지 기록이 없다(요약 `calibrate` 열). 입력이 심볼릭 링크면 따라간 실제 파일의 폴더에 쓰고
    그 폴더의 `subbkg_<img>*`를 지운다. 요약 `path`는 resolve된 절대 경로다.
  - 차영상(`sub_`)에 dia와 다른 좌표로 돌리면 dia가 쓴 `sub_*.fits.circ.cat`을 덮어써서, `visualize --dia`가 그리는 forced 위치(그 파일의 첫 행)가 바뀐다
    (값은 dia 요약에서 오므로 위치와 값이 어긋날 수 있다).
  - 요약 열: `path`, `target`, `ra`, `dec`, `telname`, `filter`, `obsdate`, `exptime`, `calibrate`, `success`, `step`, `error`, `n_ref`, `bkg_source`, `bkgrms_source`,
    `catalog`, `MAGSKY_APER_3`, `MAGERR_APER_3`, `ZP_APER_3`, `ZPERR_APER_3`, `UL5SKY_APER_3`. `out=` 기본 `~/ezphot/log/recipes/<objname>/forced_photometry_<stamp>.csv`,
    실행 중 `<out>.progress.json`. 성공 판정은 카탈로그의 `ZP_APER_3`가 있고 유한한가(`reference_stars`는 `n_ref > 0`도)다. 아니면 그 영상 행은
    `step='apply_zp'`(헤더에 `ZP_APER_3` 없음, dia는 이 경우 성공에 빈 값) 또는 `step='photometric_calibration'`(기준성 0개 등) 실패다.
    영상을 열 수 없으면(파일 없음, 망원경 판별, 헤더 값 해석) 비대화 실행에서는 멈추지 않고 그 영상 행을 `step='load'` 실패로 남긴다
    (터미널·Jupyter의 순차 실행이면 ezphot이 망원경 등록 입력을 먼저 묻는다). `n_ref`는 정수 열(실패 행은 빈 칸)이다.
  - `recipes.status`가 실행 중·중단된 forced_photometry 실행도 보여 준다(stack·dia와 같은 방식).
  - **BRIDGE 영향**: forced 카탈로그를 직접 만들던 경로를 이 레시피로 바꿀 수 있다. 카탈로그 읽기 계약(파일 이름·위치·형식, `X_WORLD`/`Y_WORLD`/
    `MAGSKY`/`MAGERR`/`ZPERR`/`UL5SKY_APER_3`, info `obsdate`·`filter`·`observatory`·`telname`, 행 순서가 아니라 좌표 매칭)은 `RECIPES_CONTRACT.md` 4절.
- `photometric_calibration`(`methods.PhotometricCalibration`, `ImageMethod` 래퍼)에 새 인자 `save_image=True`(맨 끝). 기본값은 이전과 같이 끝에서 영상(FITS와 `.info`)을
  savepath에 쓴다. `False`면 영상 파일을 쓰지 않는다(`update_header=True`여도 헤더는 메모리에서만 바뀐다). 이전에는 `update_header=False`여도 항상 썼다.
- 새 문서 `RECIPES_CONTRACT.md`(저장소 루트): process_images·stack·dia·forced_photometry·target_photometry·qa의 시그니처, 요약 열, `out=` 규칙, 실패 표현,
  구멍 번호의 뜻(`APER_3` = 10″, 인덱스 0은 접미사 없음, seeing 배수 구멍은 뒤에 붙고 영상마다 다름), forced 카탈로그 읽기 계약, 이 계약을 바꿀 때의 규칙.
  - **BRIDGE 영향**: 앞으로 이 문서의 항목(요약 열, 구멍 목록, forced 카탈로그 형식 등)을 바꾸면 이 CHANGELOG에 분류와 사용처 영향을 적는다.
### 변경
- `recipes.target_photometry`: DataBrowser 검색(`load_catalogs`, CLI에서 `--paths` 없이)이 파생 접두어에 더해 forced 카탈로그 `*.circ.cat`도 버린다.
  forced_photometry를 단일 영상에 돌리면 접두어 없는 `<img>.fits.circ.cat`이 생겨 기본 패턴 `*.cat`이 같은 에포크를 두 번 잡기 때문이다.
  접두어 없는 `.circ.cat`이 없는 폴더에서는 결과가 이전과 같다(지금까지 레시피가 만든 `.circ.cat`은 `coadd_`·`sub_` 접두어라 이미 걸러졌다).
  `--pattern`(`pattern=`)이 `.circ.cat`으로 끝나면 forced 카탈로그를 버리지 않는다. `--paths`나 `catalogs`로 직접 준 카탈로그는 그대로 쓴다.
### 수정
- `photometric_calibration`: 카탈로그에 `SKYSIG` 열이 **없을 때**(forced `.circ.cat` 등) `UL3SKY_APER[_k]`/`UL5SKY_APER[_k]`가 빠지던 것을 고침.
  `apply_zp`와 같은 순서로, 구멍마다 카탈로그의 `UL3_APER[_k]`/`UL5_APER[_k]` 열이 있으면 그 값 + ZP(행별), 없으면 영상 info `SKYSIG`로
  `ZP − 2.5 log10(n · SKYSIG · √mean(NPIX))`(n = 3, 5). 카탈로그(와 refcat)에만 쓰고, 헤더 갱신용 `update_kwargs`(반환 네 번째 값)에는 넣지 않는다 —
  헤더의 `UL3SKY`/`UL5SKY`·`SKYSIG`는 그 영상의 SExtractor 보정 값으로 남는다. `SKYSIG` 열이 있는 카탈로그(process_images·stack의 SExtractor `.cat`)는
  값·헤더 모두 이전과 같다. info에 `SKYSIG`가 없는 영상(헤더에 없음, CalibrationImage)이고 `UL*_APER` 열도 없으면 이전처럼 한계 등급 열이 없다.
  - **BRIDGE 영향**: 스택 forced 카탈로그(`photometric_calibration` 경로)에 이제 `UL5SKY_APER_3`가 생긴다(전에는 없었다). 새로 생기는 값이고
    기존 값은 바뀌지 않는다. 같은 카탈로그를 `apply_zp`로 보정했을 때와 같은 식(`UL5_APER_3` + ZP)이다.

## 0.7.11 (2026-11-14)
### 추가
- `recipes.visualize` 갤러리에 **DIA**(dia 레시피 결과): 새 인자 `visualize(..., dia=None)`(맨 끝, CSV 경로·DataFrame 또는 그 목록),
  CLI `--dia a.csv [b.csv ...]`(dia 레시피 summary CSV). 넣지 않고 프레임 폴더에 `dia.json`도 없으면 페이지 데이터(`const D`)·산출 파일·
  manifest·`.viz_done.json`은 이전과 같다(페이지 JS가 늘어 `index.html` 바이트만 다르다). 측광 값과 레시피 출력은 바뀌지 않는다.
  - 매칭: 행의 `path`가 갤러리 프레임의 path와 같으면 그 프레임, 아니면 파일명이 같은 유일한 프레임(처리 영상 사본에서 돌린 DIA).
    어느 프레임에도 맞지 않는 행(스택 DIA 등), 갤러리에 같은 파일명이 여럿인 행, 한 프레임에 맞는 행이 둘 이상인 경우는 쓰지 않고
    개수를 로그와 개요 부제(`DIA n프레임, … 건너뜀`)에 적는다. 한 프레임에 행이 여럿이면 그 프레임 상태 칸에도 적는다.
  - 새 탭 "차영상(DIA)": 프레임마다 `dia.png`(+ `thumb_dia.jpg`). science(`sci_`)·reference(`ref_`)·convolved(`conv_`)·차영상(`sub_`) 4칸,
    forced 위치(`sub_<name>.circ.cat`의 `X_WORLD`/`Y_WORLD`) 중심 한 변 약 60″, 10″ 지름 개구 원(빨강, 차영상 헤더 WCS).
    칸마다 ZScale, 차영상은 0 중심 대칭. convolved 칸 제목은 차영상 헤더 `CONVOL00`(TEMPLATE: convolved reference, IMAGE: convolved science).
    실제 PNG로 쓴다(링크가 아님). 영상은 읽기 전용 memmap의 `.section`으로 잘라낼 부분만 읽고 ezphot 영상 객체를 만들지 않는다.
    탭 위에 그 프레임의 DIA 값(`MAGSKY_APER_3` ± `MAGERR_APER_3`, `UL5SKY_APER_3`, `ZPERR_APER_3`, reference 파일명, convolve 방향, 고정 좌표, CSV 파일명).
  - 광도곡선·SED 탭: **DIA 계열**(빈 마름모 ◇, "DIA" 체크박스, 기본 켜짐). 값은 dia summary의 `MAGSKY_APER_3`·`MAGERR_APER_3` 그대로다
    — 차영상 flux의 등급(총 flux 등급이 아님)이고 국소 배경 보정 전이다. 시각은 summary `obsdate`의 MJD. 프레임마다 점 하나이고
    GP 적합·합친 점·Δmag 기준(필터별 평균)·SED bin 평균에 넣지 않으며, Δmag 모드에서는 그리지 않는다. MAGERR ≥ 99 또는 NaN인 행과
    forced 위치가 없는 행(`.circ.cat` 없음, dia를 `--ra/--dec` 없이 돌린 경우)은 점이 없다. 필터 칩·필터별 패널은 이름이 같은 필터에 적용된다.
    DIA 점만 있는 시간 bin은 SED bin 목록에 "DIA 점만"으로 나온다. 체크박스를 끄면 DIA가 없는 보기(y 범위 포함)와 같다.
    페이지의 좌표 입력과 무관한 고정 좌표 계열이다(좌표를 적용하기 전인 카탈로그 매칭 모드에서는 탭에 안내문만 나온다).
    광도곡선·SED 탭은 DIA 점만 있는 갤러리에도 생긴다.
  - 새 산출물: 프레임 폴더 `<stem>/dia.png`, `<stem>/thumb_dia.jpg`, `<stem>/dia.json`(그 프레임의 DIA 값·파일명, 경로 없음),
    `.viz_done.json`의 `dia` 레코드, `manifest.json` `images[<path>]`의 `'dia'` 키(그림이 없으면 빈 목록). 페이지 데이터에 `dia`, `images[].dia`,
    `labels.dia`가 생긴다(내부 형식).
  - 나중 갱신: 프레임 폴더의 `dia.json` 덕분에 `--dia` 없이 다시 돌려도(모든 모드) 마지막 DIA를 보여 준다. DIA 산출물과 CSV를 지운 뒤에도 그렇다.
    이미 만든 갤러리는 `visualize <summary> --skip-unchanged --dia <csv> ...`로 DIA만 추가된다. 다른 단계 그림은 입력이 같으면 다시 그리지 않는다.
    sources.json·fov.jpg·index.html, 그리고 `--lightcurve`가 있으면 GP 적합은 지금처럼 매번 다시 한다(`--no-gp`로 뺄 수 있다).
    실패한 행, 차영상 파일이 없는 행, 모호한 행은 그 프레임의 기존 DIA를 바꾸지 않고 상태 칸에 이유를 적는다.
    쓸 수 있는 행인데 `dia.png`를 그리다 실패하면(산출물 일부 없음, forced 위치가 차영상 밖 등) 그 프레임 갤러리 폴더의 옛 `dia.png`·`thumb_dia.jpg`를
    지운다(갤러리 출력만). 그래서 이후 실행에서 옛 그림이 새 값과 함께 나오지 않고 상태 칸에 "dia figure missing"이 나온다.
    `--pages-only`(`pages_only=True`)는 `--dia`를 받지 않는다(오류).
  - 읽는 것: dia 레시피 summary 열 `path`, `success`, `subtracted`, `obsdate`, `filter`(필수, 없으면 `ValueError`)와 `step`, `error`, `telname`,
    `reference`, `MAGSKY/MAGERR/ZPERR/UL5SKY_APER_3`, DIA 산출물 이름 `sci_/ref_/conv_/sub_<name>`, `sub_<name>.circ.cat`, 차영상 헤더 `CONVOL00`.
    이 열이나 이름이 바뀌면 이 기능도 바꿔야 한다.
- `recipes.target_photometry`: 같은 관측의 중복 카탈로그를 거르는 선택 옵션 **dedupe**(기본 꺼짐, 끄면 카탈로그 선택과 표·CSV는 이전과 같다. 그림은 아래 `### 수정`의 `LightCurve.plot` 항목을 따른다).
  Python `target_photometry(..., dedupe=False)`(새 인자, 맨 끝), CLI `--dedupe`.
  - 켜면 카탈로그 info의 (observatory, telname, filter, obsdate)가 모두 같은 묶음마다 UL5가 가장 큰(가장 깊은) 카탈로그 하나만 남긴다.
    UL5는 그 카탈로그 `UL5SKY_APER_3` 열의 유한값 중앙값(10″ 개구 5σ 한계, 출력 표의 같은 열로 확인할 수 있다)이고, 열이 없거나 전부 NaN이면
    카탈로그 info의 `depth`다(info의 `depth`가 비어 있는 카탈로그도 있다). 둘 다 없으면 가장 얕은 것으로 치고, 같으면 입력 순서가 앞인 것을 남긴다.
    거르기 전에 모든 카탈로그의 표를 읽는다(그 뒤 측광에서도 읽는 표다).
    네 값 가운데 하나라도 없는 카탈로그는 거르지 않는다. obsdate는 문자열이 완전히 같아야 같은 묶음이다.
  - LightCurve를 만들기 전에 카탈로그 단계에서 거르므로 표 행과 `--plot` 그림이 모두 남긴 카탈로그로 만들어진다.
    입력이 `CatalogSet`이면 그 `target_catalogs`(선택된 카탈로그)에서 거른다. `verbose`면 남긴 수/전체 수와 뺀 파일명(최대 10개)을 한 줄 출력한다.
  - 용도: 같은 노출 시각(`DATE-OBS`)의 coadd가 두 번 만들어진 경우(예: 파일명 끝 `_0005`/`_0006`). 서로 다른 노출이 같은 obsdate를
    가질 수 있는 데이터에서는 정보를 잃으므로 켜지 않는다.
  - CLI의 DataBrowser 검색(`--paths` 없이)은 지금처럼 `coadd_` 등 파생 접두 카탈로그를 버린다. coadd 카탈로그에는 `--paths`나 Python 호출로 넘길 때 적용된다.
### 변경
- `recipes.visualize` 광도곡선·SED 탭의 **GP 곡선**: jitter를 적합하고, GP에서 크게 벗어난 점을 반복 클리핑으로 뺀다. 갤러리 페이지만 바뀐다.
  측광 값, target_photometry 표, summary CSV, 다른 산출물은 그대로다.
  - 적합: `gp.fit(jitter=True, nstart=10)`(이전: `jitter=False`). gpimg 기본 시작점·경계(flux 척도의 0.01배에서 시작, 1e-6–1배 안)이고,
    각 측정 분산은 오차² + j²다.
  - 클리핑: 남은 점(처음에는 전부)으로 적합 → 모든 중대역 점(빠진 점 포함)의 시각·밴드 파장에서 잡음 없는 flux를 예측(smoother `rts`) →
    z = (flux − 평균) / √(오차² + j² + 예측 분산) → |z| ≤ 5인 점만 남겨 다시 적합. 남는 점이 바뀌지 않거나 적합이 6번 돌면 멈추고,
    곡선은 마지막 적합의 것이다. 어떤 단계에서 모든 점이 빠지게 되면 그 직전 적합을 쓴다. 기준은 모듈 상수 `GP_CLIP_SIGMA = 5`,
    `GP_CLIP_MAXITER = 6`이고 CLI 옵션은 없다. 점이 모두 빠진 필터도 GP 필터 목록에 남고, 그 파장의 곡선은 다른 밴드에서 예측된다
    (광도곡선 탭에는 그 필터의 선을 그리지 않는다). 적합이 최대 6번 돌므로 GP 시간이 그만큼 길어질 수 있다.
  - 표시: GP 체크박스가 켜져 있는 동안(**기본으로 켜져 있다**), 빠진 점은 같은 기호로 흐리게 그린다(불투명도 0.3, 개별 점과 합친 점을 함께 볼 때 0.15, 오차 막대 포함).
    또 합친 점(bin 평균), 필터별 가중 평균(Δmag 기준), SED bin 평균에서 뺀다. "개별 점"을 끄고 합친 점만 볼 때도 그 점들을 그린다.
    - 빠진 점만 있는 SED bin은 bin 목록에 "GP에서 뺀 점만 (합친 점 없음)"으로 남는다(bin 시각 = 그 점들의 평균 시각).
    - 한 필터의 점이 모두 빠지면 그 필터의 Δmag 기준은 전체 점 평균이다.
    - 탭 설명·GP 캡션에 빠진 점 수, |z| 기준, 적합 횟수, jitter 값, 점이 모두 빠진 필터를 적고(캡션의 "jitter 없음"은 없어진다),
      빠진 점의 툴팁에 "GP 적합에서 뺀 점"을 적는다.
  - GP 체크박스를 끄거나 GP가 없으면(`--no-gp`, gpimg 없음·실패, 좌표 입력 매칭) 모든 점을 0.7.10과 똑같이 그리고 합친다.
    체크박스가 기본으로 켜져 있으므로, 빠진 점이 있는 표는 **기본 보기**의 합친 점·Δmag 기준·SED bin이 0.7.10과 다르다.
    0.7.10과 같은 보기는 GP를 끈다. 체크박스를 켜고 끄면 합친 점·Δmag 기준·SED bin이 그에 따라 다시 계산된다.
  - 예: LDS749B(gpimg 0.2.0, 갤러리 페이지 점으로 측정). 중대역 점 393개 가운데 2개(2026-10-30 이중상 프레임 두 장)가 빠지고 적합이 수렴한다:
    A 3530 μJy, l_t 12.0 d, l_λ 0.094, jitter 49.6 μJy. 0.7.10 페이지의 적합(jitter 없음, 모든 점)은 수렴하지 못했고, 길이 척도 둘 다
    하한(l_t 0.5 d, l_λ 0.03)에 붙어 있었다. 같은 측정에서 빠진 점은 GD71 0개, WD2149+021 0개, FEIGE110 1개, T22956 5개(1,953개 중)였다.
  - 페이지 데이터 `lcdata.gp`에 `x`(빠진 점의 `pts` 인덱스), `nx`, `clip`(`sigma`, `fits`, `stable`), `fit.jit`(μJy, 유한하지 않으면 null) 키가 생기고,
    `n`은 마지막 적합의 점 수다(내부 형식).
  - 이미 만든 갤러리는 `visualize --pages-only --lightcurve <표>`로 다시 만들면 반영된다.
- `recipes.visualize` 광도곡선·SED 탭의 **시야 이미지**: 좌표를 적용하면 그 위치로 옮기고 확대한다. 갤러리 페이지만 바뀐다
  (페이지 데이터, sources.json, fov.jpg, CLI, 다른 탭은 그대로).
  - 언제: "좌표 적용"("카탈로그 매칭으로 보기") 버튼, 좌표 칸의 Enter, 대상 이름 버튼, 탭을 처음 열 때(`--ra/--dec`가 있을 때).
    `--lightcurve` 표 모드에서도(`--ra/--dec`가 있을 때) 대상 이름 버튼과 처음 열 때 대상 좌표로 옮긴다(광도곡선은 표 그대로).
    시야 이미지를 클릭해 검출을 고를 때는 지금처럼 보기를 움직이지 않는다.
  - 배율: 전체 시야(처음, "전체 시야" 버튼 뒤, 휠로 끝까지 축소한 상태)면 폭 4′로 확대하고(휠과 같은 한계: 이미지 폭의 1/40 – 전체 폭),
    이미 확대해 두었으면 그 폭 그대로 중심만 옮긴다. 보기는 끌기·휠처럼 이미지 안에 머물러서 가장자리 근처의 좌표는 가운데에 오지 않는다.
  - 위치: 좌표에 가장 가까운 대표 프레임 검출(SNR > 3) 10개에 최소제곱 affine 변환(좌표를 접점으로 한 gnomonic ξ, η → 시야 이미지 px)을
    맞춰 구한다. 4′의 px 크기도 이 변환의 배율에서 정한다.
  - 표시: 적용한 좌표 위치에 빨간 원(클릭으로 고른 검출과 같은 원)을 그린다(이전: 클릭으로 고른 검출에만). RA·Dec 칸을 고치면 지금처럼
    원이 사라지고, 보기는 그대로다.
  - 시야 밖: 변환한 위치가 이미지 밖이거나, 가장 가까운 검출이 10′보다 멀거나, 가까운 검출이 3개 미만이거나 거의 한 줄이어서
    변환을 맞출 수 없으면 보기를 그대로 두고 빨간 원을 숨기며, 시야 이미지 카드에
    "좌표가 이 프레임의 시야 밖입니다"를 쓴다. 대표 프레임 하나 기준이라 다른 유닛·필터의 프레임에는 그 좌표가 있을 수 있고,
    광도곡선 매칭은 지금처럼 모든 프레임에서 한다.
  - 이미 만든 갤러리는 `visualize --pages-only`(같은 `--ra/--dec`, `--lightcurve`)로 다시 만들면 반영된다.
### 수정
- `PhotometryHelper.run_swarp(fill_zero_tonan=True)`(기본값)가 **입력 FITS를 더 이상 고치지 않는다**(이전: 입력 파일을 열어 0을 NaN으로 바꿔 제자리에 덮어썼다).
  0 → NaN은 출력 폴더(`target_outpath`의 부모) 아래 임시 하위 디렉터리 `.swarp_input_*`에 같은 파일 이름으로 만든 사본에서 하고,
  SWarp는 그 사본을 읽으며, 사본은 SWarp가 끝나면(실패해도) 지운다. 입력 옆에 SWarp 외부 헤더(`<name><HEADER_SUFFIX>`, 기본 `.head`)가 있으면 함께 복사한다.
  시그니처·반환·출력 파일 이름과 위치는 그대로다. SWarp가 읽는 픽셀 값은 이전과 같다. **수치 변화 없음**: 수정 전 코드와 같은 입력 사본으로
  비교해, 합성 영상 `run_swarp` 6사례(결합, 재표본만, `fill_zero_tonan=False`, 외부 헤더 있음·없음, BSCALE/BZERO 정수형)의 출력 배열(헤더 차이는
  `DATE`뿐), `Reproject.reproject`(에러맵 포함) 출력, T08635 7DT01 m400 단일 프레임 DIA의 `sub_/sci_/ref_/conv_` 배열과
  forced `MAGSKY/MAGERR/ZPERR/UL5SKY_APER_3`, 같은 밤 3장 stack의 coadd·`.bkgrms`·`.bkgmap`·summary가 모두 같았다.
  실패 사례(BZERO 32768 uint16 입력의 `ValueError`, 없는 weight 파일로 SWarp가 실패한 `ExternalToolError`)는 옛·새 코드가 같은 예외를 냈다
  (uint16 입력 한계는 이 변경 전부터 있던 것).
  새 코드에서는 입력 파일이 바뀌지 않았고(이전 코드는 그 DIA science의 0 픽셀 9401개를 NaN으로 바꿨다) refdata에 쓴 파일이 없었다.
  - 이 함수를 거치는 경로 모두 해당한다: `Reproject.reproject`/`ImageMethod.reproject`(기본 `fill_zero_tonan=True`, 에러맵용 두 번째 SWarp 호출 포함),
    `Subtract.find_transients`/`ImageMethod.DIA`와 `recipes.dia`(science·reference 재투영), `ImageSet.prepare_stack`/`Stack.prepare_images`의 재투영과
    `Stack.stack_swarp`(SWarp 결합), `recipes.stack`.
  - 사용처가 확인할 동작 변경: 위 처리 뒤에도 입력 science·reference·에러맵 파일의 0 픽셀이 NaN으로 바뀌지 않는다. 처리 뒤 입력 파일이
    NaN으로 바뀌어 있다는 데 기대던 코드는 고쳐야 한다. 이전 버전이 이미 0 → NaN으로 바꾼 입력 파일은 되돌리지 않는다. 그래서 같은 입력을 다시
    처리한 결과(예: process_images 재실행)는 이전 버전에서 입력이 NaN으로 바뀐 뒤 돌린 결과와 다를 수 있다.
  - 실행 중에는 출력 폴더에 그 호출의 입력 크기만큼 사본이 생긴다. 프로세스가 강제 종료되면(`SIGKILL` 등) `.swarp_input_*`가
    남을 수 있다(점으로 시작해 `DataBrowser` 검색에는 잡히지 않는다).
  - 파일 이름이 같은 두 입력을 한 번에 넘기면 사본을 만들 때 `OSError`가 난다(이름이 같으면 SWarp 재표본 파일 이름도 겹친다).
    `fill_zero_tonan=False`이면 이전처럼 입력을 그대로 SWarp에 넘긴다. SWarp XML(`XML_NAME`)에 적히는 입력 경로는 임시 사본 경로가 된다.
- `Subtract.find_transients`(`ImageMethod.DIA`, `recipes.dia`): reference 임시 사본(`<uuid>.fits`와 그 `.info`)을 `reference_img.savedir`
  (헤더 필드가 다 있으면 헤더로 만든 `REFDATA_DIR` 레이아웃 폴더이고, `--reference`로 준 파일의 실제 폴더와 다를 수 있다) 대신 target 산출물 폴더(재투영된 reference `coadd_<uuid>.fits`가 원래 쓰이던 곳)에 쓰고, 지금처럼 재투영 뒤 지운다.
  DIA 산출물의 이름·위치·수치는 그대로다. 중간에 실패해 남는 임시 사본도 이제 target 폴더에 남는다.
- `LightCurve.plot`: 등급 키일 때(`flux_key`에 `MAG`가 들어갈 때) `fluxerr_key` 값이 99 이상(오차 센티널)인 행을 그리지 않는다(점·오차 막대·선·비검출 표시 모두).
  플럭스 키로 그릴 때는 이전과 같다.
  이전에는 그 행이 검출로 그려져(오차 99) y 범위·오차 막대가 크게 벌어질 수 있었다. 반환하는 표와 `LightCurve.data`는 그대로(그 행 포함)이고,
  오차가 마스크된 행은 이전처럼 비검출로 그린다. `recipes.visualize` 갤러리와 같은 규칙이며 `recipes.target_photometry --plot` 그림에도 적용된다.
  `PhotometricSpectrum.plot`은 바꾸지 않았다(같은 문제가 남아 있다).
### 내부
- `tests/make_isolated_home.py`: 격리 HOME의 `config/specific/<telkey>/*.config`에 있는 실제 `~/ezphot/data`·`~/ezphot/log` 경로
  (`SEX`/`SCAMP`/`SWARP`/`PSFEX`의 `*_LOGDIR`·`*_HISTORYDIR`)도 `$T/log` 아래로 바꾸고, 남은 실제 경로 검사(`RuntimeError`)를 specific까지 넓혔다
  (메시지의 파일 이름은 config 기준 상대 경로). 실제 config 파일을 가리키는 `*_CONFIG`·`*_DIR`은 그대로다. 라이브러리 동작은 바뀌지 않는다.
- `recipes/defaults.py` 머리말 docstring: 레시피 기본값은 ezphot을 단독으로 쓸 때의 값이고 다른 파이프라인 설정과 맞춰 두지 않는다는 뜻으로 고쳤다. 값은 그대로다.

## 0.7.10 (2026-11-07)
### 추가
- 같은 노출의 master dark가 없을 때 더 긴 노출의 dark를 쓰는 선택 옵션(기본 꺼짐, 끄면 선택 결과는 0.7.9와 같다).
  - `Preprocess.get_masterframe(..., dark_exptime_fallback=False)`: 새 인자(맨 끝). `True`이고 `imagetyp='DARK'`, `exptime`이 주어지면
    master group을 노출과 무관하게 고른다(관측소·telkey·telname이 맞는 DARK 행 가운데 시간상 가장 가까운 `group_id >= 0` 행의 group).
    그 group 안에서 프레임 노출 이상(`np.isclose` 포함)인 dark를 후보로, 시간상 가장 가까운 밤을 고른다
    (밤 = 시간차가 가장 작은 후보의 `obsdate`에서 0.5일 안에 있는 후보들). 그 밤 안에서 같은 노출 행이 있으면 그것을,
    없으면 프레임보다 긴 노출 가운데 가장 짧은 노출의 행을 쓴다. 그래서 group이 길어도 먼 밤의 같은 노출보다 가까운 밤의 긴 노출이 먼저다.
    **프레임보다 짧은 dark는 쓰지 않는다.** 그 group에 후보가 없으면 `None`이다(다른 group으로 가지 않는다).
    `group_id >= 0` 행이 없으면(시간 분기) `max_days` 안의 행에 같은 규칙을 적용한다. 반환 표는 고른 밤·노출의 행만 `time_difference` 순으로 담는다.
  - 다른 노출을 고르면 `verbose`일 때 `DARK <x> s used for <y> s frame (scaled)` 한 줄을 출력한다. 환산은 기존 `correct_dark`/`correct_bdf`의
    `ccdproc.subtract_dark(scale=True, exposure_time='EXPTIME')`가 한다. 헤더 키는 새로 없고, 쓰인 dark는 기존 `DARKPATH`로 확인한다.
  - 켜면 같은 노출 dark가 다른 group이나 같은 group의 먼 밤에 있어도 가까운 밤의 긴 노출 dark가 선택된다. 켰을 때 고른 group이
    꺼졌을 때와 같고 그 group에서 가장 가까운 후보 밤에 같은 노출이 있으면 선택되는 dark(`[0]`)는 대개 같다(반환 표는 그 밤의 행만 담는다;
    두 밤의 거의 중간인 프레임은 예외일 수 있다). group 경계 근처 프레임에서는 같은 노출 dark도
    꺼졌을 때와 다른(더 먼 날짜일 수 있는) group에서 고를 수 있다.
  - `ImageMethod.get_masterframe(imagetyp, max_days=10, dark_exptime_fallback=False)`, `ImageMethod.correct_bdf(..., dark_exptime_fallback=False)`:
    같은 인자(맨 끝). `correct_bdf`는 `dark_image`가 없을 때의 DARK 조회에만 넘긴다. `ImageMethod.correct_dark`에는 없다.
  - `recipes.process_images`: CLI `--dark-fallback`(`--preprocess`와 함께), Python `process_images(..., dark_exptime_fallback=False)`,
    `process_image(..., dark_exptime_fallback=False)`(둘 다 맨 끝). summary CSV 열은 그대로다.
  - 켜도 맞는 dark가 없으면 dark가 없을 때와 같이 실패한다(`correct_bdf`/레시피 `step=correct_bdf` 오류).

## 0.7.9 (2026-11-06)
### 추가
- `recipes.visualize` 광도곡선·SED 탭: **축 드래그로 x·y 범위 조절**. 축 바깥의 눈금 숫자 줄(x: 축 아래, y: 축 왼쪽)을 끈다.
  - 양 끝 1/3을 끌면 그쪽 한계만 움직이고(반대쪽 한계 고정), 가운데 1/3을 끌면 폭을 유지한 채 범위째 이동한다. 잡은 자리의 값이 포인터를 따라간다. y는 지금처럼 작은 등급이 위다. 한계가 뒤집히거나 폭이 0이 되지 않게 막고, 범위는 그 축의 자동 범위 ± 자동 범위 폭의 100배 안에 머문다(드래그를 반복해도 넓어지지 않음). 축 방향으로 5 px 넘게 움직이기 전에는 바뀌지 않는다(클릭·떨림 무시).
  - 대상: 등급·Δmag 광도곡선과 SED는 x·y, 필터별 패널은 x만(y는 패널마다 자동).
  - 광도곡선 x는 기간 컨트롤과 같은 상태라서 x를 끌면 기간 칸과 SED bin 범위도 바뀐다. SED x(파장)는 기간과 무관하다.
  - 축을 더블클릭하면 그 축만 자동 범위로 돌아간다(광도곡선 x는 "전체 기간"과 같음). 컨트롤 "축 자동"은 광도곡선 y(SED에서는 x·y)를 자동으로 돌린다.
  - 수동 y 범위는 필터 칩·bin 폭·필터/bin 오프셋·GP·필터별 패널 왕복에서 유지되고, 등급↔Δmag 전환·좌표 적용(데이터가 바뀜)에서 자동으로 돌아간다.
  - 수동 y 범위일 때는 범위 밖 점·오차 막대가 축에서 잘린다. 자동 범위 계산(점 ± 오차)과 수동 범위가 없을 때의 그림은 0.7.8과 같다.
  - 끄는 동안 그림을 바로 다시 그린다(화면 프레임당 한 번).
### 변경
- `recipes.visualize` 광도곡선 탭: x 눈금 숫자 줄 위에서 가로로 끌면 이제 기간 선택(드래그 확대)이 아니라 x축 조작이다. 그림 영역 안에서 끄는 드래그 확대는 그대로다. y 눈금 숫자 줄에서 시작한 드래그도 드래그 확대가 아니다(큰 그림: y축 조작, 필터별 패널: 동작 없음).
- 이미 만든 갤러리에 넣으려면 `visualize --pages-only`로 페이지를 다시 만든다. 페이지 데이터·산출 파일·측광 값은 바뀌지 않는다.

## 0.7.8 (2026-11-05)
### 추가
- `recipes.visualize` 광도곡선·SED 탭에 **GP 곡선**을 그린다(gpimg 2차원 GP, 평균 ±1σ).
  - `--lightcurve`(target_photometry 표)로 만든 탭에만 있다. 좌표 입력(검출 카탈로그 매칭)으로 그린 곡선에는 없다.
  - 적합 입력은 페이지 점과 같은 행 가운데 중대역 `m###` 필터(이름이 `m` + 숫자 셋, `w` 접미 없음)만이다. `m###w`·광대역은 넣지 않는다.
    파장은 페이지 점의 x(투과곡선 응답 가중 평균 파장) × 10 Å, flux = 10^(−0.4(`MAGSKY_APER_3` − 23.9)) μJy, 오차는 `MAGERR_APER_3`(바닥 1e-4 mag)를 flux로 옮긴 값이다. 계통 오차·jitter는 더하지 않는다.
  - 모형: gpimg 기본(시간 Matérn-3/2 × ln λ 제곱지수), jitter 없음, 시작점 10개 중 최대우도, smoother `rts`. 갤러리마다 visualize 실행 때 한 번 적합한다(`--n-proc`와 무관).
  - 격자: 시간은 적합한 점의 첫–마지막 시각(외삽 없음)을 0.25일 간격으로 나누고, 격자 값이 120,000개(약 1 MB)를 넘으면 간격을 늘린다. 파장은 밴드 파장과 그 사이 균등 60점(밴드 범위 안). 결과는 등급(평균, 평균 ± 1σ의 등급; 평균 − 1σ ≤ 0이면 null)으로 `index.html`에 인라인으로 들어가므로 페이지가 최대 약 1 MB 커진다.
  - 광도곡선 탭: 필터마다 평균 선과 ±1σ 띠를 그 필터 점의 첫–마지막 시각 안에만 그린다(등급·Δmag·필터별 패널, 필터 오프셋, 필터 칩, 확대·기간과 일관). 그래서 그 기간이 시간 격자 간격보다 짧은 필터(예: 한 밤만 관측된 필터, 또는 긴 데이터에서 격자 간격이 넓어졌을 때)는 선이 없을 수 있다. SED 탭: 각 bin 점들의 평균 시각에서 시간 선형 보간한 파장별 곡선(한 bin이면 ±1σ 띠, 여러 bin이면 점선만, bin 오프셋 적용). 컨트롤 "GP"(기본 켬)로 숨길 수 있다. 탭 설명에 적합 정보(l_t, l_λ, 수렴 여부, 넣지 않은 필터)가 붙는다.
  - **gpimg는 선택 의존성**이다(`requirements.txt`에 없음). import되지 않으면 GP 없이 페이지를 만들고 탭에 "GP 곡선 없음: gpimg is not importable …"을 적는다. gpimg가 데이터를 거부하거나 적합에 실패해도 점은 그대로 보이고 오류 문장(경로는 `<path>`)이 탭에 붙는다. 예: 밴드 수가 gpimg 빌드 한도 `GPIMG_MAXB`를 넘을 때. PyPI 빌드는 6밴드라 7DT 중대역 전체(20밴드)를 쓰려면 한도를 올린 빌드가 필요하다. ezphot은 밴드 수를 검사하지 않는다. 각 경우 로그에 `[visualize] GP curves ...` 한 줄이 나온다.
  - `--pages-only`·`--skip-unchanged`에서도 적합한다. 끄려면 `--no-gp` / `visualize(..., gp=False)`(새 인자, 맨 끝, 기본 True).
  - 페이지 데이터 `lcdata`에 `gp` 키가 생긴다(`t`, `wl`, `f`, `row`, `m`, `lo`, `hi`, `n`, `step`, `fit`, `version`, 또는 `error`, `skip`). 내부 형식이라 바뀔 수 있다. 기존 키는 그대로다.
- `recipes.visualize` 광도곡선·SED 탭 공통 **기간** 컨트롤: 시작·끝 날짜(UTC, 끝 날 포함), "전체 기간", 데이터 기간보다 짧을 때 "마지막 7/30/100일".
  - 날짜는 달력에서 고르면 바로, 키보드로 치면 Enter를 누르거나 칸을 벗어날 때 적용된다.
  - 광도곡선에서는 x 범위이고 드래그 확대와 같은 상태다(드래그하면 날짜 칸도 바뀐다).
  - SED에서는 bin 점들의 평균 시각이 기간 안인 bin만 목록·겹쳐 보기에 들어간다.
  - 표시만 바꾼다. GP 적합(전체 점)과 합친 점 계산은 그대로다. 탭을 오가도 유지되고, 좌표를 새로 적용하면(데이터가 바뀌면) 전체 기간으로 돌아간다.
- `recipes.visualize` SED 탭: "bin 오프셋"의 간격을 옆 숫자 칸(등급, 기본 `PhotometricSpectrum.OFFSET`)으로 바꿀 수 있다. 0·음수도 되고, 숫자가 아니면 이전 값을 유지한다.
### 변경
- `recipes.visualize` 광도곡선 탭의 "범위 리셋" 버튼이 기간 컨트롤의 "전체 기간"으로 바뀐다. 광도곡선에서 확대한 범위가 이제 SED 탭의 bin에도 적용된다(이전: SED는 확대와 무관하게 모든 bin).
- `recipes.visualize` SED 탭의 bin 선택 목록이 "파장이 있는 필터의 점이 있고 기간 안인 bin"으로 좁아진다(이전: 모든 bin, 파장 없는 필터의 점만 있는 bin 포함).
- 이미 만든 갤러리에 GP·기간 컨트롤을 넣으려면 `visualize --pages-only --lightcurve <표>`로 페이지를 다시 만든다(GP는 gpimg가 import되는 환경에서만).

## 0.7.7 (2026-11-05)
### 변경
- `recipes.process_images`·`recipes.stack`·`recipes.dia`: `out`을 주지 않으면 기본 경로 `~/ezphot/log/recipes/<objname>/<recipe>_<YYYYmmdd_HHMMSS>.csv`를 처리 **전**에 정한다. 그래서 파일명의 시각이 끝난 시각에서 **시작 시각**으로 바뀌고, 디렉터리도 처리 전에 만든다(빈 입력으로 `ValueError`가 나는 경우는 전처럼 만들지 않는다). 파일명 패턴은 그대로다. 파일 이름(시각)으로 최신 실행을 고르는 코드는 확인할 것: 오래 걸린 실행은, 그보다 늦게 시작해 먼저 끝난 실행보다 이름의 시각이 앞선다.
- `recipes.visualize` 갤러리의 필터 색을 `LightCurve.FILTER_COLOR`와 같게 한다(중대역은 중대역 전체 파장 범위로 정규화한 plasma, 광대역 u/g/r/i/z/U/B/V/R/I 등은 고정색). 대상은 페이지 광도곡선·SED 탭의 점·선·필터 칩과 정적 그림 `lightcurve.png`다. 정규화 범위가 고정이라 갤러리가 달라도 같은 필터는 같은 색이다(이전: 페이지는 그 페이지 필터들의 파장 범위로 정규화한 보라→빨강 hsl, `lightcurve.png`는 matplotlib 순환색 `C0`, `C1`, …).
  - `FILTER_COLOR`에 있는 필터는 다크·라이트 모드에서 같은 색이다. 없는 필터는 이전 색이다(페이지: 모드별 hsl 파장 보간, 파장이 없으면 회색; `lightcurve.png`: 순환색).
  - 마커 모양·필터별 등급 오프셋은 그대로다.
  - 밝은 바탕에서는 노란 계열(m800–m875, `i`), 어두운 바탕에서는 짙은 남색 계열(m375w–m400)이 잘 보이지 않을 수 있다.
  - 이미 만든 갤러리는 `visualize --pages-only`로 페이지만 다시 만들면 반영된다(`sources.json`도 이때 다시 쓰이고, `lightcurve.png`는 처음처럼 `--lightcurve`를 주면 다시 그려진다).
- `recipes.visualize` 광도곡선·SED 탭의 시야 이미지(`fov.jpg`, 클릭 입력) **대표 프레임 기준**을 바꾼다(이전: SNR > 3 검출이 가장 많은 프레임).
  - 후보는 성공 행 가운데 검출(`.cat`)이 있는 프레임이다. 점수는 0.5 × p(−`SEEING`) + 0.5 × p(`UL5SKY_APER_3`)이고, p는 후보 안 백분위 순위(0–1, 같은 값은 평균 순위)다. 값이 없으면 그 항은 0점이다. 점수가 가장 높은 프레임을 고르고, 동률이면 갤러리 순서 앞이다. 필터는 구분하지 않는다. 후보가 없으면(성공 행에 검출이 없으면) 시야 이미지가 없다.
  - `--ra`/`--dec`가 있으면 점수 순으로 헤더 WCS를 읽어, 대상이 칩 안(0-based 픽셀 −0.5 ≤ x < NAXIS1 − 0.5, y도 같음)인 첫 프레임을 고른다. 그런 프레임이 없으면 점수 1위다. 천구 WCS가 없거나 헤더를 읽지 못한 프레임은 건너뛰고 로그에 수와 첫 오류를 적는다. 하나도 판정하지 못하면 점수 1위이고 페이지에 "칩 판정 불가"로 표시한다. WCS 역변환이 수렴하지 않으면(`NoConvergence`) 칩 밖으로 본다. 이 때문에 후보 수만큼 헤더를 더 읽을 수 있다.
  - 갤러리마다 시야 이미지와 클릭 입력에 쓰이는 프레임이 바뀔 수 있다. 매칭·측광 값은 바뀌지 않는다.
  - 로그의 `click input` 줄에 고른 이유(SEEING, 깊이, 점수와 순위, 대상이 칩 안인지)가 붙는다. 페이지 데이터 `fov`에 `sel`(`target`·`outside`·`unknown`·`score`) 키가 생기고, 시야 이미지 툴팁 문구가 새 기준을 설명한다.
  - 이미 만든 갤러리는 `visualize --pages-only`로 다시 만들면 반영된다.
### 수정
- `MaskGenerator.mask_circle`(와 이를 부르는 `ScienceImage.calculate_circularmask`, 레시피 `process_images`의 circularmask 단계): 원형 개구의 bounding box가 이미지와 겹치지 않으면(대상이 칩 밖) `ValueError: Target outside image: (<x>, <y>) [<unit>] -> pixel (<px>, <py>) (0-based), radius <r> px, image shape <shape> (ny, nx)`를 낸다(`unit='coord'`면 `(<x>, <y>)`는 RA/Dec(deg)). 이전에는 같은 경우 `AttributeError: 'NoneType' object has no attribute 'copy'`(data가 있는 외부 mask를 넘기면 `... 'astype'`)였다.
  - 가장자리·모서리 바로 밖이라 bbox만 걸치면 이전처럼 빈 원형 마스크로 진행한다(예외 없음).
  - 실패 여부는 그대로다(실패 → 실패). 예외 타입만 `AttributeError` → `ValueError`로 바뀌므로, 이 경우를 `AttributeError`로 잡던 호출처는 `ValueError`로 바꿔야 한다.
  - `process_images` summary CSV의 `error` 열 문구가 위 메시지로 바뀐다(`step`은 그대로 `circularmask`). 일부만 겹치거나 칩 안이면 마스크와 수치는 이전과 같다.
### 추가
- `recipes.process_images`·`recipes.stack`·`recipes.dia`: 실행 중에 summary CSV 옆에 진행 파일 `<out>.progress.json`이 생긴다(예: `process_images_<tag>.csv.progress.json`). Python API에서 `out`을 준 경우에도 그 옆에 생긴다.
  - 부모 프로세스가 시작할 때와 작업 하나(stack은 스택 하나)가 끝날 때마다 원자적으로 다시 쓴다(tmp + `os.replace`). 실행이 끝나도 지우지 않는다.
  - 내용은 `recipes.status`가 읽는 내부 형식이라 바뀔 수 있다. 스키마는 약속하지 않는다.
  - summary CSV의 열·값·행 순서(입력 순서), 반환, 종료 코드는 그대로다. 워커 프로세스가 죽을 때의 예외(`BrokenProcessPool`) 전파도 그대로다.
  - 진행 파일을 쓰지 못하면(`OSError`) 실행마다 처음 한 번 `[progress] cannot write ...`를 출력하고 처리를 계속한다.
- `recipes.status`(처리 목록 페이지): 실행 중인 실행의 진행률을 보여 준다.
  - `~/ezphot/log/recipes/<objname>/`의 진행 파일로도 실행을 찾는다. 그래서 `--out`만 이 디렉터리로 주고 로그는 다른 곳에 쓰는 실행, `--out` 없이 기본 경로로 쓰는 실행(Python API 포함)도 실행 중에 보인다. `--out`이 이 디렉터리 밖인 실행은 지금처럼 목록에 없다.
  - 실행 중 행: 상태 칸 "실행 중 N/M"(실패가 있으면 "(실패 k)"), 이미지 칸 M, 소요 칸 "1h05m 경과 · 약 20m 남음" 형식이다(끝난 실행은 지금처럼 초). 남은 시간은 경과/N × (M−N)이고, N = 0이면 경과만 나온다.
  - "실행 중"으로 보는 조건은 셋이다. (1) 진행 파일의 pid가 이 호스트에서 살아 있다. 실행 시작 전에 시작된 프로세스여야 하므로 재사용된 pid는 걸러진다. (2) 레시피의 처리 루프가 아직 끝나지 않았다(반환도 예외도 아님). (3) csv가 실행 시작 뒤에 쓰이지 않았다. 지금처럼 `--out`이 맞는 레시피 프로세스가 있어도 실행 중이다.
  - csv가 없고 프로세스가 없거나 처리 루프가 예외로 끝났으면 "중단 N/M"이다. 예를 들어 Python API에서 예외가 난 뒤에도 프로세스가 살아 있는 경우가 그렇다. 정상으로 끝난 Python API 실행은 루프가 끝난 뒤 csv를 쓰기까지의 짧은 동안 "중단"으로 보일 수 있다.
  - stack·dia 실행은 실행 중·중단일 때만 행으로 나온다(실행 열 `stack_<tag>`/`dia_<tag>`). 끝나서 csv가 생기면 지금처럼 목록에서 빠진다. 끝난 실행의 표시·qa·"오래됨"은 그대로 process_images csv 기준이다.
  - `collect()`가 돌려주는 실행 dict에 `recipe`, `done`, `failed`, `elapsed`, `remaining` 키가 생긴다(진행 파일이 없으면 `None`). 기존 키는 그대로다.
  - 이미 떠 있는 실행(0.7.6 이하)은 진행 파일을 쓰지 않으므로 전처럼 보인다. 이미 떠 있는 `status --watch`는 다시 시작해야 반영된다.
- `recipes.visualize`: 페이지 데이터(`lcdata`)와 `sources.json`(카탈로그 매칭 모드)의 `filters` 항목에 `c` 키(hex 색, `FILTER_COLOR`에 없으면 `null`)와 `o` 키(`LightCurve.FILTER_OFFSET` 등급, 없으면 0)가 생긴다. 페이지 데이터 맨 위에 `sed_offset`(`PhotometricSpectrum.OFFSET`)이 생긴다. 기존 키는 그대로다.
- `recipes.visualize` 페이지 광도곡선 탭: **"필터 오프셋"** 켜기/끄기(기본 끔 = 이전과 같음). "등급" 모드에서만 보이고 적용된다.
  - 켜면 필터마다 `LightCurve.FILTER_OFFSET`(없는 필터 0)을 그림의 등급에 더한다. 필터 칩 이름에 `LightCurve.plot` 범례처럼 `m625+2.0`으로 붙고, 툴팁에 오프셋 줄이 생기며, y축 이름에 `(+ offset)`이 붙는다. 툴팁의 등급 값은 오프셋 전 값이다.
  - Δmag 모드(필터별 평균 기준 차이)와 필터별 패널에는 적용하지 않는다(필터마다 따로 보거나 평균을 빼므로 의미가 없다).
- `recipes.visualize` 페이지 SED 탭: 여러 시간 bin을 겹쳐 볼 때 **"bin 오프셋"** 켜기/끄기(기본 끔). 켜면 k번째 bin(0부터)에 k × `PhotometricSpectrum.OFFSET`(2 등급)을 더해 세로로 벌린다. 그림 아래에 bin별 오프셋 범례(`PhotometricSpectrum.plot`처럼 `(+2.0)`), 툴팁에 오프셋 줄, y축 이름에 `(+ offset)`이 붙는다. bin 하나만 볼 때는 적용되지 않는다.
  - 정적 `lightcurve.png`는 바뀌지 않는다. 이미 만든 갤러리는 `visualize --pages-only`로 다시 만들면 생긴다.

## 0.7.6 (2026-11-04)
### 수치 변경
- `recipes.qa`: 기본 `qa_pass`에 색지수 검사 `|K_COLOR_APER_3_g-r| <= 0.2`가 들어간다(`color_max=0.2` 기본 켜짐). `K_COLOR_APER_3_g-r`는 photcal이 헤더에 남기는 10″ ZP 잔차의 g−r 기울기(mag/mag)이며, 모든 필터에 같은 기준을 쓴다.
  - 값이 없는 이미지(색 적합 실패, (g, r) 없음, 헤더 키·파일 없음)는 색지수 검사를 **통과**로 본다. 다른 검사(NaN이면 실패)와 반대다. 실패 행(`success` False)은 읽지 않는다.
  - 같은 summary에서 qa 결과와 CLI 종료 코드가 바뀔 수 있다. 실측(0.7.5 qa와 행별 비교):
    - T22956 pilot·p625, FEIGE110, baseline T05785·T10796에서는 통과→실패가 0이다. 색지수에 걸린 행(FEIGE110 m375w 12장, K +0.224…+0.351; T05785 m450 3장, K 1.46…1.49)이 0.7.5에서도 이미 실패였기 때문이다.
    - 실제 log 트리 전체(summary 50개, 4,413행)의 qa 통과 수는 4036 → 4019다. 바뀐 실행은 T22956 `c1_20261104_132033` 507 → 506, WD0227+050 `20261031_n1002` 104 → 102, WD0308-565 `20261031_n1002` 439 → 431, WD2039-682 `20261031_n1028` 255 → 254, WD2149+021 `20261031_n1028` 222 → 217뿐이다.
  - 처리 목록 페이지(`recipes.status`)의 "qa 통과" 열도 이 기준을 따른다. 페이지 위 기준 문구에 색지수 기준을 넣었다. 이미 떠 있는 `status --watch`는 다시 시작해야 반영된다.
    - 0.7.5 이하 summary는 헤더를 읽으므로, 프로세스의 첫 갱신이 한 번 느리다. 실제 log 트리에서 첫 갱신은 114 s였고, 그 뒤 갱신은 캐시로 0.06–0.3 s였다(0.7.5: 0.96 s).
  - 이전 판정으로 되돌리려면 `qa(..., color_max=None)` / `--color-max none`. 이때 `K_COLOR_APER_3_g-r`·`chk_color` 열을 만들지 않으며 0.7.5와 같다.
### 추가
- `recipes.process_images`(와 같은 체인을 쓰는 `recipes.stack`) summary CSV에 `K_COLOR_APER_3_g-r` 열이 생긴다(`defaults.SUMMARY_HEADER_KEYS` 끝). 헤더에 키가 없으면 빈 값이다. 기존 열·순서는 그대로다.
- `recipes.qa`: `qa(..., color_max=0.2)`(인자는 `depth_min` 뒤), CLI `--color-max <float|none>`(기본 0.2).
  - 반환 frame에 `K_COLOR_APER_3_g-r`(값)과 `chk_color` 열이 생긴다. 값은 summary 열에서 읽고, 열이 없거나 값이 비면(0.7.5 이하 summary) 성공 행에 한해 이미지 헤더(`fits.getheader(path)`)에서 읽는다.
  - CLI 표에 `K_COLOR_APER_3_g-r` 열(`qa_pass` 앞), 요약 줄에 기준과 값 없는 성공 행 수가 둘로 나뉘어 붙고(`; M without key, U unreadable, counted as pass` — M = summary 칸이 비고 헤더에 키가 없는 행, U = FITS를 읽지 못한 행(`OSError`: 파일 없음·FITS 아님); 둘 다 통과로 센다), FAIL 줄에 `color`가 나온다.
- `recipes.status`: done 실행 csv의 qa 결과를 프로세스 안에 (csv 경로, mtime_ns, 크기) 기준으로 남겨, csv가 바뀌지 않으면 `--watch` 갱신마다 qa(헤더 읽기)를 다시 하지 않는다.

## 0.7.5 (2026-11-04)
### 추가
- `recipes.visualize` 페이지, 광도곡선·SED 탭: 좌표 칸의 "표로 돌아가기" 버튼을 없애고 **대상 이름 버튼**(갤러리 이름, 예: `GD71`)을 둔다.
  - 버튼은 시야 이미지 카드의 "전체 시야" 옆에 있다(좌표 칸 줄 수를 늘리지 않기 위해). 시야 이미지가 없거나 만들지 못한 갤러리에서는 좌표 칸의 적용 버튼 옆에 있다.
  - 대상 좌표(`--ra`/`--dec`)가 있으면 늘 보인다. 누르면 RA·Dec·반경 칸을 대상 좌표와 기본 반경(5″)으로 되돌리고, 표(`--lightcurve`)가 있으면 target_photometry 표 보기로, 없으면 그 좌표·반경으로 카탈로그 매칭을 한다.
  - 표는 있고 `--ra`/`--dec`가 없으면 표 보기로 돌아가는 버튼으로만 보인다(칸은 그대로).
  - 대상을 보고 있으면(표 보기, 또는 대상 좌표 0.1″ 이내·기본 반경의 카탈로그 매칭) 선택됨으로 강조한다. 긴 이름은 버튼 안에서 "…"로 줄이고 전체 이름은 툴팁에 있다.
  - 이미 만든 갤러리는 `visualize --pages-only`로 페이지만 다시 만들면 생긴다(그림은 그대로).
  - `--pages-only`로 다시 만든 갤러리는 처리 목록 페이지의 0.7.3 "오래됨" 배지가 사라진다(시각으로 비교하기 때문).

## 0.7.4 (2026-11-04)
### 추가
- `recipes.process_images` CLI `--no-figures`: process_images가 직접 저장하는 진단 그림 PNG(sourcemask, bkgmap, bkgrms, photometry의 `.subbkg.png`, photcal의 `.refcat`·`.zp_mag`·`.zp_color`·`.zp_2d.png`)를 저장하지 않는다. 옵션을 주지 않으면 0.7.3과 같다(그림 저장).
  - 비용: 격리 HOME에서 FEIGE110 24장(30 s 노출, `--preprocess`, n_proc 8)을 그림 켜고 끄며 잰 결과, 그림 저장은 장당 약 45 s로 process_images 시간의 17%였다. ZP_APER_3·ZPERR_APER_3·SEEING·UL5SKY_APER_3·n_ref·SKYVAL은 켠 실행과 끈 실행에서 같았다.
  - Python에서 부르는 쪽은 이미 `process_images(..., config={s: {'save_fig': False} for s in ('sourcemask', 'bkgmap', 'bkgrms', 'photometry', 'photcal')})`로 같은 일을 할 수 있다(시그니처 불변).
  - 그림을 끄면 visualize 갤러리의 배경·ZP Calibration 칸이 빈다(다른 단계는 visualize가 직접 그린다). 단, 이전 실행의 PNG가 남아 있으면(이 옵션은 지우지 않는다) 그 옛 그림이 보이며, 지금의 ZP와 맞지 않을 수 있다.
  - 예전에 이 그림이 있던 갤러리 폴더에 `visualize --pages-only`를 돌리면 그 단계에 'figure missing'이 뜰 수 있다.

## 0.7.3 (2026-11-03)
### 추가
- `recipes.status`(처리 목록 페이지 `<root>/ezphot/index.html`): 대상의 갤러리 칸 "갤러리" 링크 옆에 **"오래됨"** 배지를 붙인다. 붙는 조건은, 그 대상의 완료(done) 실행 summary csv 가운데 가장 새 것의 mtime이 갤러리 `index.html`의 mtime보다 뒤일 때다(같으면 붙이지 않는다).
  - 툴팁에 두 시각(초까지)과 "갤러리 페이지 생성 시각 기준이며 target_photometry 변경은 반영 안 함"을 적는다.
  - 실행 중·csv 없는 중단·읽기 실패 실행은 판정에 쓰지 않는다. 갤러리가 없으면 이전처럼 "없음"이다.
  - 시각 기준이라 `visualize --pages-only`·`--skip-unchanged`로 페이지만 다시 만들어도 배지가 사라진다(그림이 새 summary로 그려졌는지는 보지 않는다).
- `recipes.status.collect()`가 돌려주는 대상 dict에 키 `gallery_mtime`, `summary_mtime`, `stale`이, 실행 dict에 `csv_mtime`(csv가 없거나 읽기 실패면 None)이 추가된다. 기존 키와 값(`gallery`는 index.html이 있는지)은 그대로다.
- 이미 떠 있는 `status --watch` 프로세스는 옛 코드를 import한 상태라 다시 시작해야 반영된다.

## 0.7.2 (2026-11-03)
### 추가
- `recipes.visualize`: `visualize(..., skip_unchanged=False, pages_only=False)`, CLI `--skip-unchanged`, `--pages-only`. 둘은 함께 쓸 수 없다(`ValueError`, CLI는 argparse 오류).
  기본(둘 다 끔)은 0.7.1처럼 모든 단계 그림을 다시 그린다.
  - `--skip-unchanged`: 프레임 단계마다 입력 파일이 이전 실행 때와 같으면 그 단계 그림을 다시 그리지 않고 있는 그림으로 페이지를 만든다.
    "같다"는 파일 mtime(ns)과 크기가 같다는 뜻이다. 입력 파일: 전처리 = 이미지·`.info`·master 3장, WCS = 이미지·`.cat`·`.info`, 마스크 = 이미지·`.srcmask`·`.invalidmask`, 배경·ZP = 링크하는 ezphot 그림.
    다시 그리는 경우는 넷이다: 입력 파일의 mtime이나 크기가 기록과 다를 때, 그 단계를 그린 기록이 없을 때, 그림 파일이 하나라도 없을 때, 기록의 그림 버전(`FIG_REV`)이 다를 때.
    다시 그리지 않은 단계는 썸네일도 있으면 그대로 쓴다(읽을 수 없으면 다시 만든다).
    **sky catalog 아카이브가 바뀐 것은 보지 않는다**(WCS 그림의 기준성이 바뀌었으면 기본 실행으로 다시 그린다).
  - `--pages-only`: 단계 그림을 하나도 그리지 않고 프레임 폴더에 있는 그림으로 페이지를 다시 만든다. 레이아웃·캡션만 바뀐 버전으로 갤러리를 다시 만들 때 쓴다.
    그 단계의 그림이 하나라도 없으면 그 단계를 비우고 상태에 `| <단계> figure missing`을 붙인다(개요 표에서 실패로 보인다; 그림이 원래 없던 단계는 missing으로 보일 수 있다).
    썸네일은 그 단계의 기록 입력이 지금과 같을 때만 그대로 쓰고, 아니면 있는 그림에서 다시 만든다.
    기록이 없는 0.7.1 이전 폴더는 입력 파일로 예상 그림을 정한다.
  - 두 옵션 모두 프레임 목록·`sources.json`·`fov.jpg`·실행 추이 그림·`manifest.json`·`index.html`은 매번 다시 만든다.
- 산출물: 프레임 폴더(`<stem>/`)마다 `.viz_done.json`이 생긴다. 내용은 `rev`(=`FIG_REV`)와 `stages: {단계: {t0, inputs, names}}`이다.
  `inputs`는 역할별 [mtime_ns, 크기]이고 경로는 넣지 않는다. 갤러리와 함께 서빙되기 때문이다.
  - 그리는 실행(기본, `--skip-unchanged`)이 매번 원자적으로(`os.replace`) 다시 쓴다. 그래야 다음 `--skip-unchanged`가 쓸 수 있다. `--pages-only`는 쓰지 않는다.
  - `manifest.json`에는 넣지 않았다(manifest 형식 불변).
### 내부 (속도; 그림·페이지·수치 불변)
- 같은 입력에서 그림 PNG·썸네일·`manifest.json`·`sources.json`·`index.html`(token 제외)은 0.7.1과 바이트가 같아야 한다(검증 항목).
- sky catalog 타일(`SkyCatalogUtility._load_catalog_worker`)을 프로세스 안에서 objname·종류·버전·시야 크기로 캐시한다. `SkyCatalogUtility`는 프로세스당 하나다. `visualize()`를 부를 때마다 비운다.
  병렬 실행의 워커는 fork로 첫 프레임이 채운 캐시를 이어받는다. `ezphot.skycatalog`는 바꾸지 않았다. `visualize()`가 끝나면(오류로 끝나도) 부른 프로세스의 캐시도 비운다.
- 8×8 블록 축소: NaN이 없으면 `np.mean`을 쓰고, 결과에 NaN이 있으면 이전처럼 `np.nanmean`으로 다시 계산한다. 전처리 'corrected' 칸과 마스크 첫 칸이 같은 축소(행 띠 단위)를 한 번만 계산한다.
- master bias·dark·flat(및 flat / mean(flat), dark EXPTIME)을 (경로, mtime_ns) 키로 워커 안에 한 세트만 남겨 다음 프레임에 쓴다. 실행 중에는 워커당 상주 메모리가 master 3장(약 0.7 GB, 7DT 9576×6388 float32)만큼 는다.
  워커는 실행이 끝나면 사라지고, `visualize()`를 부른 프로세스의 세트는 반환할 때 비운다(라이브러리로 부르는 쪽에 남지 않는다).
- 썸네일: 축소 방식(1400 px, JPEG q85, 흰 배경)은 그대로 두고, 메모리에서 인코딩해 임시 파일에 쓴 뒤 `os.replace`로 바꿔 넣는다. 기본 실행은 0.7.1처럼 썸네일을 매번 다시 만든다(재사용은 위 두 옵션에서만).
- 파일 시스템 접근 줄이기:
  - ezphot 그림 링크가 이미 같은 대상을 가리키면 다시 만들지 않는다.
  - 마스크 파일 존재는 한 번만 확인한다.
  - `.cat`은 프레임당 한 번만 읽는다(WCS 그림과 좌표 입력이 공유).
  - `.info`는 objname을 정할 때 한 번 읽은 것을 그림에도 쓴다.
- 개발자 안내: visualize가 그리는 그림이나 썸네일의 내용을 바꾸는 변경은 `visualize.FIG_REV`를 1 올린다. 그래야 이전 기록이 `--skip-unchanged`·`--pages-only`에서 재사용되지 않는다.

## 0.7.1 (2026-11-03)
### 변경
- `recipes.visualize` 페이지 표시, ZP Calibration 탭: 0.7.0의 단계별 서술 중 ZP 부분("그림 4장이면 2×2, 한 화면 안에서 가장 크게. 높이 제한 때문에 남는 폭이 있으면 두 열의 그림이 가운데로 모인다")을 대체한다.
  - 그림 4장은 2×2 두 줄이다. 그리드 폭은 최대 1000 px이고 가운데에 놓인다. 칸은 모두 같은 4:3 상자이고, 상자는 칸 폭을 채운다.
  - 그림은 상자 한가운데에 비율을 지켜 놓인다. 행·열마다 가장자리와 캡션 위치가 맞는다. 캡션은 가운데 정렬이다.
  - 그림 비율이 서로 달라(refcat 1.33, zp_mag·zp_color 1.13, zp_2d 1.29) 4:3보다 세로가 긴 그림은 상자 높이에 맞춰져 좌우가 조금 빈다.
  - **ZP 탭은 한 화면 높이 맞춤을 하지 않는다**: 그림을 크게 보이는 대신 창이 낮으면 세로로 스크롤한다. 다른 단계 탭(전처리·WCS·마스크·배경)의 한 화면 맞춤은 그대로다.
  - 폭 760 px 이하 한 열에서는 상자 비율을 고정하지 않고 그림을 폭 가득 보인다.
  - WCS 2열(`wcs_offsets` · `wcs_cutouts`)은 0.7.0처럼 가운데 경계로 모인다.
- `recipes.visualize` 페이지 표시, 광도곡선·SED 탭의 전체 시야 이미지: 검출 원(초록)을 더 얇고 옅게 했다. 선 굵기 화면 0.75 px(이전 1 px), 불투명도 0.5(이전 0.8), 반지름 화면 4 px(이전 5 px)다.
  확대해도 선 굵기와 반지름은 화면 기준으로 같다. 고른 검출의 빨간 원(굵기 2 px, 반지름 9 px), 원 끄고 켜기, 클릭 반경(화면 20 px)은 그대로다.
- 그림 파일, `manifest.json`, `sources.json`, `fov.jpg`, `index.html`의 페이지 데이터, `visualize()` 시그니처·CLI, 측광 수치는 바뀌지 않는다. 바뀌는 것은 `index.html`의 페이지 템플릿(CSS, 그리드 클래스, 검출 원 반지름)뿐이다.
  **이미 만든 갤러리는 다시 그려야 반영된다**(`index.html`에 템플릿이 들어 있다).

## 0.7.0 (2026-11-02)
### 파괴적
- `recipes.visualize`: **`target_cutout.png`(타깃 주변 60″ 컷아웃, 10″ 개구)를 더 만들지 않는다.** `--ra`/`--dec`(`visualize(ra=, dec=)`)를 주어도 같다.
  그래서 `manifest.json`의 프레임별 `photometry` 목록에서 `"<stem>/target_cutout.png"`가 빠지고 ezphot ZP 그림(`.refcat.png`·`.zp_mag.png`·`.zp_color.png`·`.zp_2d.png` 링크)만 남는다.
  `index.html`의 그림 목록도 같다. `manifest.json`의 키는 그대로다. 목록 안의 `target_cutout.png`를 읽던 코드는 고쳐야 한다. 사용자가 빼기를 요청한 그림이라 deprecation 기간은 두지 않았다.
  같은 갤러리를 다시 그리면 이전 실행의 `target_cutout.png`·`thumb_target_cutout.jpg`가 프레임 폴더에 남지만 페이지·manifest는 가리키지 않는다.
- `--ra`/`--dec`의 의미가 줄어든다: 이제 광도곡선·SED 탭의 기본 좌표(`--lightcurve`가 없으면 탭을 처음 열 때 그 좌표로 카탈로그 매칭)로만 쓰인다(`.cat`이 없어 좌표 입력이 없는 갤러리에서는 효과 없음). 인자 이름·시그니처·CLI는 그대로다.
### 변경
- `recipes.visualize`: `wcs_offsets.png`(파일 이름 그대로)의 배치를 0.6.0에서 다시 바꿨다. 0.6.0은 세 패널을 세로로 쌓은 5×10 in 그림이었다.
  이제는 9.5×5 in 2열 그림이다: 왼쪽 열에 시야 분포(오프셋 화살표), 오른쪽 열 위에 중심 거리 의존성, 아래에 히스토그램. 가로/세로가 1.8 미만이라 페이지 데이터의 `wide`는 `false` 그대로다.
  시야 분포의 색 막대는 그림 아래 가로로 옮겼고, 0.5″ 화살표 기준은 눈금 글자와 색 막대 사이에 둔다. 제목은 `detected -> reference (x2000), N=…`로 줄였다. 계산은 같다.
- 탭 이름: `photometry` 단계의 탭 라벨(`STAGE_LABELS`, 페이지 데이터 `labels.photometry`)이 "측광"에서 "ZP Calibration"이 된다. 단계 키 `photometry`, URL 해시(`#photometry/<n>`), manifest 키는 그대로다.
- 페이지 표시(0.6.0 「변경」의 단계별 열 서술을 대체한다; 그림 파일은 그대로):
  - WCS: 왼쪽 `wcs_offsets` · 오른쪽 `wcs_cutouts` 2열. 열 비율을 새 그림 비율에 맞춰 약 1.6 : 1로 둔다.
  - 배경: `bkgmap` 위, `bkgrms` 아래 1열 2행(0.6.0: 2열).
  - ZP Calibration: 그림 4장이면 2×2, 한 화면 안에서 가장 크게. 높이 제한 때문에 남는 폭이 있으면 두 열의 그림이 가운데로 모인다(2열인 WCS도 같다). 3장이면 2열 2행, 2장 이하면 한 행.
  - 전처리·마스크 1열, 폭 760 px 이하에서 한 열로 접는 것, 한 화면 맞춤은 0.6.0과 같다.
  - 광도곡선·SED 탭: 좌우 2열. 왼쪽 열(폭 최소 320 px, 약 38%)에 좌표 입력과 전체 시야 이미지, 오른쪽 열에 광도곡선/SED 그림. 폭 760 px 이하에서는 한 열(위: 좌표·이미지, 아래: 그림)이다.
    왼쪽 열 전체(좌표 입력, 이미지, 설명)가 스크롤 없이 한 화면에 들어오도록 이미지 크기를 창 높이에 맞춘다(0.6.0의 "창 높이의 60% 이하"를 대체한다). 이미지 상자는 늘 이미지 비율 그대로라 클릭 위치 계산은 같다.
    이를 위해 왼쪽 열의 좌표 안내문, 시야 이미지 설명(`대표 프레임 N. 필터|유닛|시각 · 검출 n개 · 휠 확대 · 끌기 이동 · 클릭 선택`), 좌표 오류 문구를 한 줄로 줄이고(넘치면 말줄임), 전체 문구는 마우스를 올리면 보이게 했다. RA·Dec 칸 폭도 줄여 한 줄에 놓았다.
    이미지는 최소 160 px 높이를 지키며, 그보다 작아져야 하는 낮은 창(창 안쪽 높이 약 560 px 미만, 표 모드는 약 600 px 미만)에서만 왼쪽 열이 넘친다.
    오른쪽 그림은 폭이 좁아진 만큼 글자도 작게 보인다.
  - 전체 시야 이미지의 휠 한 칸 배율: ×1.25 / ×0.8에서 ×1.1 / ×(1/1.1)로 바꿨다(더 천천히). 최대 40배는 같다.
- `visualize()` 시그니처·반환, CLI, `sources.json`, `fov.jpg`, 측광 수치는 바뀌지 않는다.

## 0.6.0 (2026-11-02)
### 파괴적
- `recipes.visualize`: 마스크 단계의 갤러리 그림 파일이 바뀐다. 프레임 폴더(`<stem>/`)에 `invalidmask.png`를 더 쓰지 않고 ezphot의 `.srcmask.png`(Previous Mask 패널 포함) 링크도 만들지 않는다.
  대신 visualize가 그리는 `mask.png` 한 장(3패널: ① 원본 이미지 8×8 평균 ② background source mask = `.srcmask` ③ invalid object mask = `.invalidmask`)을 쓴다.
  그래서 **`manifest.json`의 프레임별 `mask` 목록 값**이 `["<stem>/invalidmask.png", "<stem>/<file>.srcmask.png"]` 형태에서 `["<stem>/mask.png"]`로 바뀐다. `manifest.json`의 키(`run`·`lightcurve`·`images`, 이미지 경로, 단계 이름)는 그대로라
  0.5.5의 "`manifest.json` 키 불변"은 유지되지만, 목록 안의 파일 이름을 고정해 읽는 코드는 `mask.png`로 바꿔야 한다. 사용자가 갤러리에서 빼기를 요청한 그림이라 옛 파일을 함께 쓰는 deprecation 기간은 두지 않았다.
  같은 갤러리를 다시 그리면 이전 실행의 `invalidmask.png`·`.srcmask.png` 링크가 프레임 폴더에 남지만 페이지·manifest는 가리키지 않는다.
  - 마스크 파일 하나가 없으면 그 패널에 "none (no .srcmask file)" 등을 표시한다. 둘 다 없으면 이전처럼 마스크 그림이 없다. 마스크는 읽기 전용으로 열고, 블록은 픽셀 하나라도 마스크되면 칠한다. 마스크 비율은 8의 배수로 자른 영역 기준이다.
  - 원본 이미지 패널 때문에 마스크 단계가 과학 이미지 전체를 8행 띠로 한 번 읽는다(이전에는 컷아웃만). 프레임당 읽는 양이 이미지 크기만큼 늘어난다.
### 변경
- `recipes.visualize`: `wcs_offsets.png`(파일 이름 그대로)의 세 패널(시야 분포, 중심 거리 의존성, 히스토그램)을 가로 한 줄(16×4.6 in)에서 세로로 쌓은 작은 그림(5×10 in)으로 바꿨다. 제목이 두 줄이 된다. 내용·계산은 같다.
- 페이지 배치: 탭 순서가 개요 → 전처리 → WCS → 마스크 → 배경 → 측광 → 광도곡선 → SED가 된다(이전: 광도곡선·SED가 개요 바로 뒤).
  단계 탭의 그림은 창 높이에 맞춰 줄여 스크롤 없이 한 화면에 들어간다(이미지 이름 줄 아래 남는 높이 기준, 최소 240 px; 그림 설명은 한 줄로 자르고 전체 문구는 마우스를 올리면 보인다). 전처리·마스크 1열, WCS는 왼쪽 `wcs_offsets` · 오른쪽 `wcs_cutouts`, 배경 2열,
  측광은 그림 3장 이상이면 2행(5장: 3열 target_cutout, refcat, zp_mag / zp_color, zp_2d; target_cutout 없는 4장: 2열), 2장 이하면 한 행. 폭 760 px 이하에서는 한 열로 접고 높이 제한을 푼다. 그림을 누르면 원본 PNG가 크게 열리는 것은 같다.
  그림 파일(전처리·배경·측광)과 썸네일은 그대로이고 페이지에서 표시 크기만 바뀐다.
### 추가
- `recipes.visualize`: 광도곡선·SED 탭의 좌표 입력 아래에 **대표 프레임 한 장의 전체 시야 이미지**를 넣었다. 이미지를 클릭하면 그 프레임에서 가장 가까운 검출의 RA·Dec(`X_WORLD`·`Y_WORLD`)가 좌표 칸에 채워지고
  0.5.5의 카탈로그 매칭(프레임마다 반경 안 최근접)이 바로 적용된다. 표 모드(`--lightcurve`)에서 클릭해도 "카탈로그 매칭으로 보기"처럼 매칭 모드로 바뀐다. `--ra`/`--dec` 없이 만든 갤러리에서도 동작한다.
  - 대표 프레임 = 0.5.5 `sources.json`에 들어가는 SNR > 3 검출이 가장 많은 프레임(동률이면 갤러리 순서에서 앞의 것). 페이지에 그 프레임 이름(번호와 개요 표의 이름)과 검출 수를 적는다.
    한 장이라 다른 유닛·필터 프레임의 시야와 다를 수 있다.
  - 이미지: summary `path`(처리된 이미지, 읽기 전용 memory map)를 f × f 블록 nanmean으로 줄인 JPEG `fov.jpg`(갤러리 폴더, f = ceil(NAXIS1 / 1200), 폭 NAXIS1 // f, 약 1200 px)를
    ZScale(선형, NaN은 검정)로 쓴다. Y가 큰 쪽이 위(다른 그림의 `origin='lower'`와 같음). raw 파일은 열지 않는다.
  - 그 프레임의 SNR > 3 검출을 초록 원으로 겹쳐 그리고(체크박스로 끄고 켬), 휠로 확대·축소(최대 40배, 업스케일; 세로 휠 값이 0인 가로 스크롤은 무시), 끌기로 이동, "전체 시야"로 되돌린다.
    이미지 높이는 창 높이의 60% 이하로 줄여 표시한다(가로세로 비율 유지).
    5 px 넘게 움직이면 끌기, 아니면 클릭이다. 클릭 위치에서 화면 20 px 안에 검출이 없으면 좌표를 바꾸지 않고 "근처에 검출 없음"을 띄운다. 고른 검출은 빨간 원으로 표시하고, 좌표 칸에 직접 입력하면 지운다.
  - 픽셀 대응은 WCS를 쓰지 않고 그 프레임 `.cat`의 `X_IMAGE`·`Y_IMAGE`(1-based)로 한다: 이미지 가로 위치 = (X_IMAGE − 0.5) / f. 채우는 RA·Dec는 매칭에 쓰는 값과 같아서 대표 프레임은 매칭 거리 0″로 잡힌다.
    `X_IMAGE`·`Y_IMAGE` 중 하나라도 이미지 범위(0.5 – NAXIS + 0.5) 밖이거나 이미지를 만들다 실패하면 이미지 대신 이유를 탭에 띄우고, 좌표 입력은 그대로 쓸 수 있다.
  - `file://`로 연 페이지에서도 이미지·클릭·좌표 채우기는 되지만, 매칭은 0.5.5와 같이 http 서버가 필요하다.
- 산출물: 갤러리 폴더에 `fov.jpg`(수백 KB)가 추가되고, `index.html`의 페이지 데이터에 `fov` 키(이미지 크기, 대표 프레임 번호, 그 프레임 검출의 이미지 위치·RA·Dec; 경로 없음)가 추가된다.
  이 기능으로는 `manifest.json`·`sources.json`의 형식과 내용, `visualize()` 시그니처·반환, CLI, 측광 수치가 바뀌지 않는다(`manifest.json`의 마스크 목록은 위 「파괴적」).
  같은 objname을 다시 그렸는데 이번에는 `fov.jpg`를 만들지 않으면(`.cat` 없음, 실패) 이전 `fov.jpg`가 폴더에 남지만 페이지는 읽지 않는다.
- 시간·메모리: 모든 프레임을 그린 뒤 대표 프레임 한 장을 메인 프로세스에서 한 번 더 읽는다(행 띠 단위라 추가 메모리는 축소 이미지 정도. 압축·BZERO/BSCALE 이미지는 전체를 디코드).

## 0.5.5 (2026-11-01)
### 추가
- `recipes.visualize`: 광도곡선·SED 탭에 좌표 입력(RA, Dec, 매칭 반경 기본 5″ = `target_photometry --radius` 기본값)을 넣었다.
  visualize가 각 프레임의 `.cat`(summary `path`의 `.cat`, `MAGSKY_APER_3` 열이 있는 것. stack summary는 `coadd_` 카탈로그, dia summary는 `path`(차감 대상 이미지)의 카탈로그를 쓴다. 차영상(`subtracted`, `sub_`) 카탈로그는 쓰지 않는다)에서
  **SNR > 3**(`MAGERR_APER_3 < 1.0857/3`) 이고 좌표·등급이 유한한 검출의 `X_WORLD`·`Y_WORLD`·`MAGSKY_APER_3`·`MAGERR_APER_3`·`SATDIST`(열이 없으면 null)를 모아
  갤러리 폴더에 `sources.json` 하나(열 지향 JSON, 경로 없음, 프레임은 페이지 이미지 목록 순서 번호로 연결, 프레임 시각 = summary `obsdate`의 MJD)로 쓴다.
  페이지는 탭을 처음 열 때(`--ra`/`--dec`가 있고 `--lightcurve`가 없을 때) 또는 좌표를 적용할 때 이 파일을 받아, **프레임마다 반경 안 가장 가까운 검출 하나**로 점을 만들고
  기존 시간 bin·합치기·SED·툴팁을 그대로 쓴다(툴팁에 매칭 거리·SATDIST 추가). 반경 안 검출이 2개 이상인 프레임 수를 페이지에 적는다.
  좌표는 도(십진수, 지수 표기 포함) 또는 `hh:mm:ss` / `±dd:mm:ss`. RA 칸 값이 RA 하나로 읽히지 않고 2개 또는 6개 값으로 나뉘면 "RA Dec"로 보고 두 칸을 그 값으로 바꾼다(Dec 칸이 차 있어도).
- 기본 상태: `--lightcurve`가 있으면 이전처럼 표 기반 광도곡선·SED로 시작하고(좌표 칸에는 `--ra`/`--dec`), "카탈로그 매칭으로 보기"·"표로 돌아가기"로 전환한다.
  `--lightcurve` 없이 `--ra`/`--dec`가 있으면 그 좌표의 카탈로그 매칭으로, 둘 다 없으면 좌표 입력을 기다린다.
- 이 모드의 값은 `target_photometry` 표와 다를 수 있다: `target_photometry`는 여러 카탈로그의 반경 안 검출을 군집으로 묶어 고르고, 여기서는 프레임마다 따로 최근접을 고른다(혼잡한 곳에서 다른 광원이 잡힐 수 있음).
  SNR ≤ 3인 프레임의 측정은 들어 있지 않아 어두운 대상은 일부 프레임(또는 전부)이 빠진다. `ZPERR`는 오차에 합성하지 않는다(표 모드와 같음).
  `sources.json`은 `file://`로 연 페이지에서는 읽을 수 없어(브라우저가 막음) 안내 문구가 나온다 — http 서버로 연다.
  페이지는 `sources.json`을 캐시 검증(`no-cache`)으로 받고, `index.html`과 같은 실행에서 쓴 파일인지 토큰으로 확인한다. 다르면(갤러리를 다시 만든 뒤 새로고침하지 않은 경우 등) 다시 만들고 새로고침하라는 문구를 띄운다.
- 0.5.1 항목의 "`lightcurve`를 주지 않으면 페이지 표시는 이전과 같다"는 이제 맞지 않는다: `MAGSKY_APER_3`가 있는 `.cat`이 하나라도 있으면 `lightcurve` 없이도 광도곡선·SED 탭이 생긴다.
  `.cat`이 없는 갤러리는 이전과 같다. `index.html`의 페이지 데이터에 `srcs` 키가 추가되고, `lcdata`(표 모드)는 바뀌지 않는다.
- 크기·시간: `sources.json`은 프레임당 SNR > 3 검출 수에 비례한다(예: FEIGE110 576장, 303,045행에서 12.7 MB, 압축 안 함). 각 프레임의 `.cat`을 그 장을 그리는 프로세스에서 한 번 더 읽는다.
  `.cat`을 읽다 실패하면 그 프레임 상태에 `detections for coordinate input failed: …`가 붙고 개요 표에서 그 프레임이 실패(빨강)로 표시된다. 갤러리는 계속된다.
- `visualize()` 시그니처·반환, CLI, `manifest.json` 키, 기존 그림 파일, 측광 수치는 바뀌지 않는다. 같은 objname을 다시 그렸는데 이번에는 `.cat`이 없으면 이전 `sources.json`이 폴더에 남지만 페이지는 읽지 않는다.

## 0.5.4 (2026-10-31)
### 수정
- `Preprocess.correct_bdf`·`correct_bd`·`correct_bias`·`correct_dark`·`correct_flat`(그리고 이를 부르는 `ImageMethod.correct_bdf` 등, `recipes.process_images --preprocess`):
  보정본 헤더(그리고 `.info`)의 `BIASPATH`·`DARKPATH`·`FLATPATH`가 실제로 읽은 master 파일의 경로(master 이미지 객체의 `path`, resolve된 경로)가 된다.
  이전에는 `savepath.savepath`(ezphot이 그 master를 저장한다면 쓸 `CALIBDATA_MASTERDIR`/`CALIBDATA_DIR` 레이아웃 위치)를 적어서,
  master를 레이아웃 밖(다른 디렉터리·심볼릭 링크 너머)에서 읽으면 존재하지 않는 경로가 기록됐다(틀린 값이라 deprecation 없이 바로 바꿨다).
  그래서 `recipes.visualize`의 전처리(preprocess) 그림이 master를 찾지 못해 빠지던 보정본도 새로 처리하면 그림이 나온다.
  ezphot이 만들어 `write()`로 저장한 master는 이전과 같은 값이다. 저장하지 않은 master의 경로는 객체가 만들어질 때 받은 경로다(stack 결과는 아직 없는 `.com.fits`, `correct_*` 결과는 입력 파일).
  보정에 쓰는 master는 저장했거나 파일에서 읽은 것을 넘긴다.
  `ErrormapGenerator`가 오차 맵 헤더에 쓰는 같은 키는 이미 `path`를 써서, 이제 두 값이 같은 기준이다.
- 수치 변경 없음(보정 계산은 그대로이고 헤더·`.info`의 경로 문자열만 바뀐다). **이미 처리된 파일의 헤더·`.info`는 바뀌지 않는다** — 그 파일들의 전처리 그림이 필요하면 다시 처리한다.
  이 값을 읽어 master를 다시 찾는 코드가 있으면(ezphot 안에는 `recipes.visualize`뿐) 새 값 기준으로 동작한다.
- `recipes.visualize`: summary에 `filter`·`telname`이 비어 있는 행이 있으면 상단 부제를 만들다 `TypeError`로 갤러리 전체가 멈추던 것(pandas 3에서 `astype(str)`가 결측을 문자열로 바꾸지 않음)을 고쳤다. 결측은 부제 나열에서 뺀다.
### 변경
- `recipes.visualize`: 갤러리의 프레임 표시 이름이 `필터|유닛|관측시각: raw 파일 이름`이 된다(예: `m400|7DT01|2026-10-27 01:23:45: <raw 파일명>.fits`).
  raw 파일 이름은 summary의 `raw_path`(0.5.3) basename이고, 그 열이 없거나 비어 있으면 `path`의 basename이다. 관측시각은 summary `obsdate`(초 단위, `T` 대신 공백).
  이전 이름은 `<대상>_<번호>`였다. 이 이름은 개요 표 첫 열과 프레임 탭 드롭다운에 쓰이고, 드롭다운 뒤에 붙던 `· 필터 · obsdate`는 이름에 들어가므로 뺐다.
- `recipes.visualize`: 갤러리 안의 프레임 순서가 summary 행 순서에서 **중대역 필터(`m###`·`m###w`) 먼저, 그다음 광대역(그 밖의 필터)**, 각 그룹 안에서 필터 파장순,
  같은 필터 안에서 `telname`, 그다음 `obsdate` 순이 된다(같은 키는 summary 순서 유지, `obsdate`가 없거나 읽을 수 없는 행은 같은 필터·유닛 끝). 필터 파장은 `SYNPHOT_FILTERDIR`의 `<filter>.csv` 응답 가중 평균, 없으면 `m###` 이름 숫자이고,
  파장을 모르는 필터는 그룹 끝에 이름순이다. 0.5.2 항목의 "그림·`index.html`·`manifest.json`의 내용과 순서, `[visualize]` 진행 출력의 순서는 입력 순서 그대로"는
  이제 "정렬된 순서 그대로"로 바뀐다: `index.html`의 이미지 목록, `manifest.json`의 `images` 키 순서, 진행 출력 순서, 병렬일 때 혼자 먼저 그리는 첫 장이 정렬 순서를 따른다.
  `max_images`(`--max-images N`)는 이전처럼 정렬 전 summary의 처음 N행이다. 이미지별 출력 폴더(`<stem>/`)·그림 파일·`manifest.json` 키 집합, 상단 부제의 필터·유닛 나열은 그대로다.
  페이지 주소의 프레임 번호(`#<단계>/<N>`)는 정렬 순서 기준이라 이전에 저장한 주소는 다른 프레임을 가리킬 수 있다.
- `recipes.visualize`: 프레임 탭의 이미지 넘기기 막대(← 드롭다운 →)가 스크롤해도 상단 헤더 바로 아래에 고정된다(광도곡선·SED 탭의 컨트롤은 그대로). 드롭다운 최대 폭 640 → 960px.
- `visualize()` 시그니처·반환, CLI, 출력 파일명·위치, 수치는 바뀌지 않는다.

## 0.5.3 (2026-10-30)
### 수정
- `recipes.process_images`: summary CSV의 `path`가 체인이 마지막에 쥔 이미지(`correct_bdf`·`platesolve`·`photometric_calibration`이 돌려준 이미지)의 경로가 된다.
  이전에는 항상 입력 경로였고, `--preprocess`(`do_preprocess=True`)이면 보정본과 그 sidecar(`.cat`·`.refcat`·`.info` 등)는 `SCIDATA_DIR`에 따로 쓰이는데
  `path`는 raw 입력을 가리켜서 하위 레시피가 산출물을 찾지 못했다(틀린 값이라 deprecation 없이 바로 바꿨다).
  단계가 실패하면 `path`는 그때까지의 마지막 경로다(`correct_bdf`가 실패하면 입력 경로).
- 그래서 `--preprocess` 요약을 받는 `stack`·`dia`는 raw 대신 보정본을, `target_photometry`·`visualize`는 보정본과 그 sidecar를 쓰고, `qa`는 보정본 기준 행을 판정한다.
- `--preprocess` 없이도 입력이 아카이브 레이아웃(`savepath`) 밖에 있으면 `platesolve`나 `photometric_calibration`의 `write()`가 이미지를 `savepath`에 쓰므로
  `path`가 입력과 달라질 수 있다(이전에는 입력 경로로 남았다).
- `path`는 savepath 형태(config `SCIDATA_DIR` 기준, resolve하지 않음)다. `photometric_calibration`이 끝에서 이미지를 다시 쓰므로 photcal까지 간 모든 행이 그렇다.
  `SCIDATA_DIR`이 심볼릭 링크를 지나면 같은 파일이라도 `path` 문자열이 이전 값·`raw_path`(resolve된 경로)와 다를 수 있다(예: `/home/...` 대 `/lyman/...`).
  경로를 비교할 때는 `Path(p).resolve()`로 맞춘다.
- 이전 summary와 새 summary를 섞어 `stack`·`dia`에 넘기지 않는다. `path`를 문자열로 중복 제거하므로 같은 프레임이 두 번 처리될 수 있다.
- 수치 변경 없음(처리 자체는 그대로이고 summary의 경로 값만 바뀐다). 이전에 만든 summary CSV는 그대로이므로, `--preprocess`로 만든 이전 요약을 하위 레시피에 쓰려면 다시 처리한다.
### 추가
- `recipes.process_images`: summary CSV에 `raw_path` 열(`path` 바로 뒤). 항상 `process_image`가 받은 입력 이미지의 경로(이미지 객체가 resolve한 경로)다.
  `stack` summary 행은 스택을 `process_image`에 넘기므로 `raw_path`가 스택 경로이고, 스택 자체가 실패한 행은 비어 있다.

## 0.5.2 (2026-10-30)
### 추가
- `recipes.visualize`: 키워드 인자 `n_proc: int = 8`(시그니처 맨 끝)과 CLI `--n-proc`(기본 8). 갤러리의 이미지를 장 단위로 `n_proc`개 프로세스에서 그린다
  (`ProcessPoolExecutor`, 다른 레시피와 같은 방식). **기본이 병렬이다**: 이전처럼 한 프로세스로 돌리려면 `n_proc=1`(`--n-proc 1`).
  병렬일 때 CPU를 최대 8코어 쓰고, 전처리(`preprocess`) 그림을 그리는 장은 워커마다 과학 영상·master 전체를 메모리에 올리므로(장당 메모리는 이전과 같고, 9576×6388 영상에서 약 2 GB로 추정 — 측정 전) 동시에 그리는 장 수만큼 메모리 사용이 늘어난다.
  갤러리마다 첫 장은 혼자 먼저 그리고(그 장의 platesolve 그림이 sky catalog 캐시 `CATALOG_DIR`를 채우도록) 나머지를 병렬로 그린다.
  기본 카탈로그(`GAIAXP_CORR_LAMOST`)는 캐시에 없으면 조회·쓰기 없이 그 그림만 실패하므로 워커들은 캐시를 읽기만 한다. 원격 조회하는 카탈로그 종류로 바꾼 경우에는, 시야가 다른 장이 섞여 그 영역이 캐시에 없을 때 여러 워커가 동시에 원격 조회해 캐시(`summary.ascii_fixed_width`)에 쓸 수 있다(이 캐시 쓰기에는 잠금이 없다).
  파일 stem이 같은 장이 있으면(출력 디렉터리가 겹침) 그 갤러리는 순차로 그린다.
  그림·`index.html`·`manifest.json`의 내용과 순서, `[visualize]` 진행 출력의 순서는 입력 순서 그대로이며 바뀌지 않는다(ezphot 내부 함수가 워커에서 찍는 출력은 섞일 수 있다).
  장을 그리다 단계 밖에서 난 예외(FITS 읽기 실패 등)는 이전처럼 갤러리 전체를 멈추지만, 병렬일 때는 이미 시작한 다른 장의 그림 파일이 남는다.
  데몬 프로세스(`multiprocessing.Pool` 워커 등) 안에서 2장 이상으로 `visualize()`를 부르면 하위 프로세스를 만들 수 없어 `AssertionError`가 난다(0.5.1에서는 동작하던 호출) — 그런 곳에서는 `n_proc=1`로 부른다.
- `recipes.visualize`: 과학 영상 전체를 float32로 변환하는 것은 전처리 그림을 실제로 그리는 장(master bias·dark·flat 파일이 있을 때)에서만 한다. 다른 단계(WCS·마스크·배경·측광)는 영상 크기와 컷아웃만 쓰므로
  memory-map된 `fits.getdata` 배열에서 컷아웃이 걸친 행 범위만(mmap 페이지 단위) 읽어 변환한다(압축·BZERO/BSCALE/BLANK 영상은 이전처럼 `fits.getdata`가 전체를 읽는다). 그림은 바뀌지 않는다.

## 0.5.1 (2026-10-30)
### 추가
- `recipes.visualize`: `lightcurve`(`--lightcurve`)를 주면 갤러리 `index.html`에 인터랙티브 '광도곡선'·'SED' 탭이 생긴다(인라인 JS·SVG, 외부 의존 없음).
  `MAGSKY_APER_3`(10″)·`MAGERR_APER_3`를 쓰고, 같은 시간 bin(`floor((mjd − 최초 mjd) / 폭)`, 기본 1일, 페이지에서 폭 변경)·같은 필터(유닛 무관) 점을
  등급 공간 역분산 가중 평균으로 합쳐 보여 준다(오차 max(√(1/Σw), std/√n); 표에 관측소가 여럿이면 이름이 같은 필터도 관측소별로 따로 둔다). 합치기는 페이지 표시용이며 측광표·카탈로그·수치는 바뀌지 않는다.
  필터 파장은 `SYNPHOT_FILTERDIR`의 `<observatory>_<filter>.csv`, 없으면 `<filter>.csv` 투과곡선의 응답 가중 평균(nm), 곡선이 없으면 `m###` 이름 숫자(페이지에 '추정' 표시).
  `MAGERR ≥ 99`·NaN 행은 빼고 그 수를 페이지에 적는다. 페이지 데이터에는 프레임 이름(stem)만 들어가고 경로는 들어가지 않는다.
  `lightcurve`를 주지 않으면 페이지 표시는 이전과 같다. `visualize()` 시그니처·반환, CLI, `lightcurve.png`·`thumb_lightcurve.jpg`·`run_trends.png`, `manifest.json` 키는 그대로다.

## 0.5.0 (2026-10-30)
### 수치 변경
- SCAMP 기준 카탈로그 기본값 변경(기본 동작 변경): `ImageMethod.platesolve`·`Platesolve.solve_scamp`·`PhotometryHelper.run_scamp`가
  기본으로 로컬 `GAIAXP_CORR_LAMOST` 타일 캐시(`CATALOG_DIR`)에서 만든 기준 카탈로그(`-ASTREF_CATALOG FILE`, FITS_LDAC, SCAMP 임시 디렉터리)를 쓴다.
  Gaia DR3 위치(J2016.0)를 이미지 관측 시각(`DATE-OBS`, 없으면 `MJD-OBS`; 여러 장이면 평균)으로 pmra/pmdec 전파하고(고유운동 없는 별은 그대로),
  고유운동 컷 없이 캐시의 G≲17.6 별을 모두 쓴다. 기준 별 위치 오차는 Gaia 오차(2 mas)와 캐시 좌표의 float32 양자화(간격/√12, RA는 ×cos δ)를 제곱합한 별별 값이다.
  카탈로그에는 PM = 0, OBSDATE = 전파한 epoch 열도 들어 있어 SCAMP가 다시 전파해도 위치가 바뀌지 않는다.
  모든 이미지 footprint의 50% 이상을 타일이 덮을 때만 로컬을 쓰고, 아니면(캐시·관측 시각 없음 포함) 이전처럼 `catalog_type`(기본 `GAIA-DR2`)을 SCAMP가 원격 조회한다(혼합하지 않음).
  원격 조회가 실패하면 이전처럼 `ExternalToolError`가 나고, 메시지 앞에 어떤 기준 카탈로그를 왜 썼는지가 붙는다.
  같은 입력에서 SCAMP WCS(PV)가 바뀌므로 좌표·매칭·`n_ref`·ZP가 달라질 수 있다. 영향 크기(T05785 baseline 6장, 7DT07 m675·7DT09 m775, 원격 GAIA-DR2 SCAMP 해 대비): WCS 위치 차 중앙값 0.04–0.05″, 95% 0.09–0.12″, 최대 0.22″(모서리); ZP_APER_3 |Δ| ≤ 0.07 mmag, n_ref ±1. SCAMP 외부 잔차(GD71 1장) 0.04″.
  이전 동작은 `local_reference=False`.
- 이 기본값을 이어받는 `recipes.process_images`(platesolve 단계)와 `Reproject.align(platesolve=True)`의 결과도 바뀐다.
  기본 경로는 장마다 `CATALOG_DIR`의 `summary.ascii_fixed_width`와 겹치는 타일 CSV를 읽는다(원격 조회·캐시 쓰기는 없음, 장당 읽기 시간이 늘어난다).
### 파괴적
- `catalog_type`을 명시해도 로컬 타일이 이미지를 덮으면 로컬 카탈로그가 우선한다. `catalog_type`은 이제 로컬을 쓰지 못할 때의 원격 카탈로그를 뜻한다
  (`None`이면 SCAMP 설정 파일의 `ASTREF_CATALOG`). 원격을 강제하려면 `local_reference=False`, `scamp_params`의 `ASTREF_CATALOG`는 여전히 모든 것에 우선한다.
  deprecation 기간 없이 바로 바꿨다: 기본값 변경은 사용자 결정이고, 기존 기본 경로(SCAMP의 원격 VizieR 조회)가 이 환경에서 막혀 platesolve가 실패하기 때문이다.
### 추가
- `ImageMethod.platesolve`, `Platesolve.solve_scamp`, `PhotometryHelper.run_scamp`에 키워드 인자 `local_reference: bool = True`(각 시그니처의 맨 끝, 기존 위치 인자 순서 유지).

## 0.4.17 (2026-10-29)
### 수정
- 보안: `ezphot.helper.queryhelper.Queryhelper.query_atlas_lightcurve`의 `token` 기본값을 소스에 박힌 토큰에서 `None`으로 바꿨다(동작 변경).
  `token`을 넘기지 않으면 환경 변수 `ATLAS_TOKEN`, 그다음 `~/ezphot/config/atlas.config`(JSON, 키 `ATLAS_TOKEN`)에서 읽고,
  어디에도 없으면 네트워크 요청 전에 `ValueError`(설정 파일 경로와 키 이름 안내)를 낸다.
  이전에 `token` 없이 호출하던 코드는 위 둘 중 하나를 설정해야 한다. 수치 변경 없음.
- 보안: 비공개 메서드 `Queryhelper._request_atlas_token`을 삭제했다. 받아 온 토큰을 반환하지 않아 쓸모가 없었고(호출처 없음),
  소스에 계정 기본값을 담고 있었다. ATLAS 토큰은 서비스에서 직접 발급받아 위 설정으로 넘긴다.
- 보안: 0.4.16 이하의 `helper/queryhelper.py`에 하드코딩되어 있던 ATLAS 사용자 이름·비밀번호·토큰은 공개 git 이력에 남아 있다.
  노출된 것으로 보고 서비스 쪽에서 교체해야 하며, 이전 기본값에 기대던 사용처는 교체된 토큰을 위 설정으로 넘겨야 한다.
