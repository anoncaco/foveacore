# STATE.md
- Phase: 0 / `REQ-P0-08` XP 파일럿 대기(`xp_req_p0_08`)
- Gate: `REQ-P0-06` G3 PASS; `REQ-P0-07` **G3 PASS** (독립 감사 FAIL 3건은 `verify@5e97ddc` 회귀 재실행·기록으로 해소)
- 브랜치: `verify`(증거 `ef9768d` + REQ-08 계약 복원) → `step3`·`phase0` 머지 완료; `xp_req_p0_08` = `phase0` tip
- 완료: REQ-08 충돌 2건 확정 — G2 커밋 `16a824a`에서 D1/D11이 AC와 불일치하게 재작성됐음을 이력으로 확인, AC 기준(동점=클래스 오름차순, 영벡터 쌍 `0.0`/영벡터-비영벡터 간 규약 `2.0`, `NaN` 거부)으로 D1·D11 복원
- 미해결: `REQ-P0-08~10` 미구현 → `T2`/`T7` PENDING; REQ-08 Slice 백로그 미작성
- 다음: `xp_req_p0_08`에서 Slice 백로그 작성 → S8-01 Red(D1/D11 복원 반영 + AC-08-02 실패 테스트) 시작
- 검증: 확정 증거 `verify@5e97ddc` `.venv/bin/python -m pytest -q` → `530 passed, 0 skipped, 0 xfailed (578.09s, CUDA 1장)`
- 주의: Git 조작은 매 단계 명시 승인 필요; XP-Gate 커밋은 Slice 단위 승인
- 외부 검증: `phase0`·`verify` 푸시 후 결과 대기 중
