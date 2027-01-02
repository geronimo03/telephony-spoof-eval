# 한국어 음성 딥페이크 탐지기의 음량 민감도

[experiment/korean-antispoof](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/korean-antispoof) 루트에 두 Python 파일을 둔다. 기존 korean/REPRODUCE.md의 의존성, 데이터 준비, 체크포인트와 인접 AntiDeepfake 저장소 구성을 유지한다. 추가 분석 패키지는 pandas와 matplotlib이다. 기존 파일은 수정하지 않는다.

## 추론 없이 확인

    python -m unittest -v test_gain_sweep
    python gain_sweep.py audit
    python gain_sweep.py audit --sf "$SF_DIR"

단위 테스트에는 음성과 가중치가 필요 없다. audit은 실제 데이터가 필요하고 MiniIMin 캐시가 없으면 기존 로더가 다운로드할 수 있다. audit CSV에서 excluded가 비어 있지 않은 행을 먼저 확인한다. 성공한 녹음은 34행, 제외된 녹음은 한 행이다. 분석 전에 클래스별 유지율과 화자별 손실을 확인한다. 손실이 크면 점수를 보기 전에 LEVELS 상한을 낮추고 별도 --out 경로에서 전체 절차를 반복한다. REF는 그리드에 유지한다.

## 추후 실제 실행

아래 명령은 모델을 실행한다. 두 모델은 별도 프로세스로 실행한다. 같은 경로에 재실행하면 결과가 교체된다.

    for model in aasist mms; do
        python gain_sweep.py "$model" || exit 1
        python gain_sweep.py "$model" --sf "$SF_DIR" || exit 1
    done
    MPLBACKEND=Agg python gain_sweep.py analyze

기본 출력은 runs/gain이다. 원시 점수는 로컬에 보관한다. analyze는 해당 폴더의 *_aasist.csv 및 *_mms.csv를 읽는다. 한 모델만 있어도 분석하므로 두 모델 비교 전 파일 수를 확인한다.

## 무엇을 고정했나

- 기존과 동일한 16 kHz 중앙 32,000 샘플을 사용한다. 짧은 입력은 반복한다. 무음 구간까지 포함한 RMS이며 지각 음량과 다르다. 모든 녹음에 동일하게 −42, −36, −30, −24, −20 dBFS를 적용한다. 원음은 별도 보존한다.
- wide16, pcm8, mulaw, alaw는 채널 전에 조절한다. 8 kHz 경로는 기존 인과 FIR과 PCM 변환을 사용하고 16 kHz로 복원한다. received_db로 실제 입력을 확인한다. post_mulaw와 post_alaw는 각각 −30 dBFS 송신본을 한 번 복호화한 뒤 같은 파형의 크기만 바꾼다. 두 실험의 가로축은 각각 송신 및 수신 목표다. 직접 뺄셈으로 코덱 효과를 추정하지 않는다.
- 원본 창이 PCM 레일에 닿거나 조절 후 피크가 0.98을 넘거나 채널 PCM 포화, 출력 피크 1 이상이 발생하면 녹음 전체를 제외한다. 리미터를 쓰지 않는다. 이미 녹음 단계에서 생긴 왜곡을 모두 검출할 수는 없다.
- 기존 setup_model과 THRESHOLDS를 사용한다. 점수가 임계값 이상이면 정상이다. 모델 간 입력 해시와 그리드를 검사한다. 원시 점수의 척도는 모델마다 다르다.

## 해석 순서

1. coverage.csv에서 제외 사유와 분모를 확인한다. rank.csv의 level 0은 원음이다. MiniIMin은 같은 prompt 안에서 정상과 합성을 모두 조합하고 동점은 0.5로 센다. source_quiet_rank는 유지된 표본의 원음 기준으로 모든 행에서 같다. 전체 2,742쌍의 91.47%와 달라질 수 있다. 같은 합성본이 여러 쌍에 들어가므로 쌍들을 독립 표본으로 간주하지 않는다.
2. curves.csv와 PNG에서 같은 녹음·채널의 −30 dBFS 대비 변화를 본다. mean_delta가 작아도 mean_abs_delta가 크면 반대 방향의 변화가 상쇄됐다. flip_rate는 기준과 판정이 다른 녹음 비율이다. to_fake와 to_real도 전체 해당 클래스가 분모다. any_flip.csv는 한 번이라도 뒤집힌 녹음 비율이다. error_rate는 real=1에서 오탐률, 0에서 미탐률이다. 비율은 0~1이다. original.csv는 원음과 기준의 비교다.
3. wide16 또는 post 경로에서 반복적으로 반전되면 해당 처리 파이프라인의 진폭 민감도를 지지한다. 송신 경로에만 나타나면 양자화와 대역 제한 등도 조사한다. 반전이 없어도 연속 점수는 움직일 수 있다. 동일 RMS에서 순위가 유지되면 다른 구분 단서가 남아 있다. 화자, 녹음 장비와 생성기가 서로 얽혀 있어 남은 단서를 합성 흔적으로 특정하거나 음량이 합성 특징보다 중요하다고 단정할 수 없다.
