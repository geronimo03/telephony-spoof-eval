# 한국어 음성 딥페이크 탐지기의 음량 민감도

[브랜치 루트](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/korean-antispoof)에서 실행한다. [기존 환경과 데이터 준비](korean/REPRODUCE.md) 절차를 따르고 pandas와 matplotlib를 설치한다. SF_DIR은 manifest.csv가 들어 있는 SpeechFake 폴더다.

## 추론 없이 확인

```bash
python -m unittest -v test_gain_sweep
for profile in primary secondary; do
    python gain_sweep.py audit --profile "$profile" || exit 1
    python gain_sweep.py audit --profile "$profile" --sf "$SF_DIR" || exit 1
done
python gain_sweep.py audit-summary
```

기본 프로필 primary는 −42, −36, −30, −24 dBFS를 사용한다. secondary는 −20 dBFS를 추가한다. 프로필마다 모든 음량·채널을 통과해야 해당 녹음을 유지한다. 포함한 녹음은 각각 28행과 34행, 제외한 녹음은 첫 실패 사유 한 행으로 기록한다. 단위 테스트에는 합성 신호와 모의 점수만 사용한다.

기본 출력은 runs/gain 아래에 저장하며 --out으로 루트 경로를 바꿀 수 있다. 모든 단계에 같은 루트를 지정한다. 이전 버전에서 루트에 직접 저장한 CSV는 읽지 않는다. audit-summary는 두 말뭉치의 네 audit 파일을 읽어 클래스별 분모와 녹음 ID, 레이블, 공통 입력 해시를 대조한다. common/gain_audit.csv는 [공개 집계표](korean/gain_audit.csv)와 비교할 수 있다. pairs와 quiet_rank_pct는 프로필별 MiniIMin 전체의 쌍 통계로 두 클래스 행에 반복되므로 더하지 않는다. common/members.csv와 녹음별 파일은 로컬에만 둔다.

## 추후 추론과 비교

아래 반복문은 추론을 실행한다. 체크포인트와 인접 AntiDeepfake 저장소를 먼저 준비한다. 같은 경로의 결과는 재실행 시 교체된다.

```bash
for profile in primary secondary; do
    for model in aasist mms; do
        python gain_sweep.py "$model" --profile "$profile" || exit 1
        python gain_sweep.py "$model" --profile "$profile" --sf "$SF_DIR" || exit 1
    done
done
MPLBACKEND=Agg python gain_sweep.py compare
```

compare 자체는 추론을 실행하지 않는다. 네 audit 파일과 여덟 점수 파일을 읽어 양쪽 프로필의 전체 분석과 공통 표본 분석을 수행한다. 한 프로필만 분석할 때는 python gain_sweep.py analyze --profile primary처럼 실행한다.

- primary/와 secondary/에는 각 프로필 전체의 결과가 저장된다. common/primary/와 common/secondary/에는 동일한 녹음 3,169개만 사용한 결과가 저장된다.
- common/repeat_check.csv는 동일한 입력을 두 번 채점했을 때 점수 차이의 최댓값과 판정 불일치 건수를 보여준다. 차이가 있으면 입력 배치 등 수치 재현성을 점검한다.
- common/paired_endpoints.csv는 보조 실험 내에서 같은 녹음의 −20 점수에서 −24 점수를 뺀다. flip_rate는 두 끝점 사이의 판정 반전율이다. new_errors와 resolved는 새로 생긴 오류와 해소된 오류의 건수다. any_flip_24와 any_flip_20은 각각 네 수준과 다섯 수준에서 −30 기준으로 한 번이라도 뒤집힌 비율이다. additional_flips는 −20을 추가해야 처음 반전되는 녹음 수다. 모든 지표는 말뭉치·모델·채널·클래스별로 구분한다.
- 주 실험 전체와 공통 표본의 같은 음량 결과를 비교하면 표본 선택의 영향을 볼 수 있다. 서로 다른 표본에서 계산한 두 상한의 오류율 차이는 음량 변화만으로 설명할 수 없다.

## 무엇을 고정했나

- 기존과 동일한 16 kHz 중앙 32,000 샘플을 사용한다. 짧은 입력은 반복한다. 무음 구간까지 포함한 RMS이며 지각 음량과 다르다. 각 프로필 안에서는 녹음의 클래스와 관계없이 같은 목표 음량을 적용한다. 원음은 별도 보존한다.
- wide16, pcm8, mulaw, alaw는 채널 전에 조절한다. 8 kHz 경로는 기존 인과 FIR과 PCM 변환을 사용하고 16 kHz로 복원한다. received_db로 실제 입력을 확인한다. post_mulaw와 post_alaw는 각각 −30 dBFS 송신본을 한 번 복호화한 뒤 같은 파형의 크기만 바꾼다. 두 실험의 가로축은 각각 송신 및 수신 목표다. 직접 뺄셈으로 코덱 효과를 추정하지 않는다.
- 원본 창이 PCM 레일에 닿거나 조절 후 피크가 0.98을 넘거나 채널 PCM 포화, 출력 피크 1 이상이 발생하면 녹음 전체를 제외한다. 리미터를 쓰지 않는다. 이미 녹음 단계에서 생긴 왜곡을 모두 검출할 수는 없다.
- 기존 setup_model과 THRESHOLDS를 사용한다. 점수가 임계값 이상이면 정상이다. 모델 간 입력 해시와 그리드를 검사한다. 원시 점수의 척도는 모델마다 다르다.

## 해석 순서

1. coverage.csv에서 제외 사유와 분모를 확인한다. rank.csv의 level 0은 원음이다. MiniIMin은 같은 prompt 안에서 정상과 합성을 모두 조합하고 동점은 0.5로 센다. source_quiet_rank는 유지된 표본의 원음 기준으로 모든 행에서 같다. 전체 2,742쌍의 91.47%와 달라질 수 있다. 같은 합성본이 여러 쌍에 들어가므로 쌍들을 독립 표본으로 간주하지 않는다.
2. curves.csv와 PNG에서 같은 녹음·채널의 −30 dBFS 대비 변화를 본다. mean_delta가 작아도 mean_abs_delta가 크면 반대 방향의 변화가 상쇄됐다. flip_rate는 기준과 판정이 다른 녹음 비율이다. to_fake와 to_real도 전체 해당 클래스가 분모다. any_flip.csv는 한 번이라도 뒤집힌 녹음 비율이다. error_rate는 real=1에서 오탐률, 0에서 미탐률이다. 비율은 0~1이다. original.csv는 원음과 기준의 비교다.
3. wide16 또는 post 경로에서 반복적으로 반전되면 해당 처리 파이프라인의 진폭 민감도를 지지한다. 송신 경로에만 나타나면 양자화와 대역 제한 등도 조사한다. 반전이 없어도 연속 점수는 움직일 수 있다. 동일 RMS에서 순위가 유지되면 다른 구분 단서가 남아 있다. 화자, 녹음 장비와 생성기가 서로 얽혀 있어 남은 단서를 합성 흔적으로 특정하거나 음량이 합성 특징보다 중요하다고 단정할 수 없다.
