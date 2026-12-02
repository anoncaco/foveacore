# STATE.md
- Phase: 0 / `REQ-P0-08` G3 재개 전 (HOG 계약 G2 재수행 완료)
- Gate: `REQ-P0-06` G3 PASS; `REQ-P0-07` G3 PASS (증거 `verify@5e97ddc` 전체 회귀 530 passed, 578.09s); `REQ-P0-08` **G2 재수행 PASS** (A안: `pixels_per_cell=(4,4)`, HOG 1296 유지)
- 브랜치: `g2_req_p0_08_hog` → `step3` 머지; `step3` = REQ-08 G3 작업 브랜치, 푸시 안 함
- 완료: HOG 계약 불일치(`pixels_per_cell=(8,8)`→144 vs 명세 1296) 사용자 승인 A안으로 해소; B0 구현·검증 완료(체크포인트 `373689c`), 잠금 파일에 scikit-image 0.26.0 기록
- 미해결: `REQ-P0-08` G3 잔여(B1 검증·`TC-U-13`·smoke-baseline·quick/full smoke·전체 회귀), `REQ-P0-09~10` 미구현 → `T2`/`T7` PENDING
- 다음: G3 재개 — ③B1(4,4)·1296 검증 → ④`TC-U-13` `test_baselines.py` → smoke-baseline 본문 → 진입 게이트 6(quick+30ep full smoke) → 전체 회귀 → ⑤`I2`/`T1`/`T2`/`R3`/`STATE` 갱신; Gate 판정·커밋은 사용자 지시 시
- 주의: Git 조작은 매 단계 명시 승인 필요
- 외부 검증: `phase0`·`verify` 푸시 후 결과 대기 중
