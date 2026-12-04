# Phase 0 사전 등록 보고서 (`preregistration_v1.9.3.md`)

- **REQ-P0-10 / AC-P0-10-03** (`R3.md:110`) — `H1~H6`·`H12-V`·`H13-V`·`H15-V`의 주 지표·MDE·검정력 기반 표본 수·비용 상한을 사전 등록한다.
- **출처:** `docs/phase0/D5.md` 4절(연구 실험 사전 확정 기준)과 `v1.9.3:612-624`를 그대로 구체화한 문서다. 이 문서는 실행 전에 잠기며, 기준 변경은 공통 변경 통제 절차(1절)에 따른 승인이 필요하다.
- **상태:** 2026-12-05 작성 (`REQ-P0-10` G3, `step3` 워킹트리). 공식 평가 실행 전 확정본.

## 1. 데이터·분할

- `R3.md`의 `P0~P3` 조건과 10종 split을 사용한다. 합성 `structure_id` 기준 train/dev/test(70/15/15%)·스타일 변형 동일 split 규칙을 적용한다.
- `P1` 엄격 1-shot을 **주 판정**으로, `P0`/`P2`는 **보조 기준**으로, `P3`는 **동일 도메인 상한 참고군**으로만 사용하며 `H1~H6` 입증 근거에서 **제외**한다.
- support/query·OOD/transfer·공식/예비 봉인 분할의 격리 원칙은 `D4.md`와 `D5.md` 2절을 따른다.

## 2. seed·에피소드·표본 수

- split·episode·generator·model·stream_order **5종 seed**를 실행 전에 설정하고 `manifest.json`에 기록한다.
- 사전학습은 **3개 이상 seed**, 예비 smoke는 **최소 30 에피소드**로 실행한다.
- 공식 표본 수: `N = max(30, min{n : Holm 보정 simulated power ≥ 0.80 for all hypotheses})`
- 가설별 paired-bootstrap 시뮬레이션 파라미터: `alpha=0.05`, **10,000회**, `seed=20261130`
- 분산은 비숫자 dev에서 추정한다. 각 가설의 MDE 크기 효과를 가진 시뮬레이션에서 `SUPPORTED` 판정 비율을 power로 정의한다.

## 3. 비교 조건

- 동일 입력·전처리·FP32 정밀도·에피소드·파라미터/관측 예산에서 비교한다.
- `quick_smoke`·`phase0_full_smoke`는 **무튜닝**으로 실행하고, P3와 엄격 1-shot을 혼합하지 않는다.

## 4. 주 지표·MDE (확정)

| 가설 | 주 지표 | MDE / 제약 |
| :--- | :--- | :--- |
| `H1` | 동일 스텝에서 `Active − Fixed/Random` paired accuracy | `+3.0%p`, 동일 센서·비용 |
| `H2` | 스타일 변형 집합의 `A4 − 제안` accuracy 하락폭 감소 | `+3.0%p` 방어, 동일 파라미터 예산 |
| `H3` | `DAS − B4` 1-shot paired accuracy | `+3.0%p`, 동일 사전학습·support |
| `H4` | 동일 풀·예산에서 `R4_pool − R1_matched` paired accuracy | `+2.0%p`, 동일 풀·예산·Frozen |
| `H5` | 동일 예산의 AURC 상대 감소율 | `≥10%` 상대 감소, 셔플·누출 차단 |
| `H6` | 동일 목표 정확도의 관측 수·FLOPs 기반 비용 절감률 | `≥20%` 절감, 정확도 열등성 없음 |
| `H12-V` | `S5 − S1` 최종/평균 paired accuracy | `+3.0%p`, `S1 vs S2` 학습 확인 |
| `H13-V` | 기존 스타일·클래스 평균 망각 `F_t` | Dev 사전등록에서 `F_max = 0.05`(5%p)로 고정, `F_t ≤ F_max` 판정 |
| `H15-V` | `S5 − S3/S4` macro recall 개선·혼동률 감소 | `+2.5%p`, `H13-V` 상한 충족 |

## 5. 망각 계산식

`F_t = (1 / |C_old|) × Σ_{c∈C_old} max_{s≤t}(A_{c,s} − A_{c,t})`

- `A_{c,s}`: 기존 클래스 `c`의 시점 `s` 정확도
- `C_old`: 지속 학습 시작 시점의 기존 클래스 집합

## 6. 가설 판정 규칙 (확정)

- **일반 가설:**
  - `SUPPORTED`: Holm 보정 95% CI 하한 `>0` **그리고** 점추정치 `≥MDE` **그리고** 동반 제약 충족 — 세 조건 모두 충족
  - `NOT SUPPORTED`: 점추정치 `≤0` **또는** CI 상한 `<MDE` **또는** 동반 제약 위반 — 하나라도 해당
  - 그 외: `INCONCLUSIVE` (판정 보류)
- **`H13-V` 상한 판정 (일반 규칙 미적용):**
  - `SUPPORTED`: Holm 보정 95% CI 상한 `≤F_max` **그리고** 점추정치 `≤F_max`
  - `NOT SUPPORTED`: 점추정치 `>F_max` **또는** CI 하한 `>F_max`
  - 그 외: `INCONCLUSIVE`, 기술 검증 실패는 `TECHNICAL_FAIL → DEFERRED`로 기록
- **기술 검증·가설 판정 분리:** 재현성·격리·라벨 접근·NaN 0건·산출물 완전성·자원 상한 등 기술 수용 기준은 별도 `PASS/FAIL`로 판정하고, 가설 지지 여부와 혼합하지 않는다.

## 7. 비용 상한

- 경험당 wall-clock·update 횟수·FLOPs 상한은 `REQ-P0-09`(`evaluation/cost.py` `ResourceProfiler`)의 경험당 비용 계측 결과로 기록하며, `H6`(`≥20%` 절감)·`H5`(`≥10%` 상대 감소)의 비교 근거로 사용한다.
- Peak VRAM/RAM·자원 4종 저장량은 `manifest.json` 자원 필드로 기록한다(`D4.md` §3).

## 8. 연구 판정 구분

- 위 가설 판정(`SUPPORTED`/`NOT SUPPORTED`/`INCONCLUSIVE`)은 **가설 지지 여부**(연구 산출물)이며, 기술 수용 기준의 `PASS/FAIL`과 별개로 기록한다. 유효한 실험의 `NOT SUPPORTED`·`INCONCLUSIVE`도 연구 산출물로 인정하며, 증거 부족·무효 실험은 `판정 보류`로 기록하고 사후에 기준을 바꾸지 않는다.
