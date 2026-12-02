# STATE.md
- Phase: 0 / `REQ-P0-08` G3 착수 전 (워터펄 — XP 파일럿 취소)
- Gate: `REQ-P0-06` G3 PASS; `REQ-P0-07` **G3 PASS** (확정 증거 `verify@5e97ddc` 전체 회귀 530 passed, 578.09s)
- 브랜치: `step3` (`4e634f3`) = REQ-08 G3 작업 브랜치; `phase0`(`4c695ac`)·`verify`(`ce3cc4b`)는 동일 내용(머지 커밋 차이만), 푸시 안 함
- 완료: REQ-08 충돌 2건 해소 — G2 커밋 `16a824a`에서 어긋난 D1/D11을 AC-08-02 기준으로 복원(커밋 `ce3cc4b`: 동점=클래스 오름차순, 영벡터 쌍 `0.0`/영벡터-비영벡터 간 규약 `2.0`); XP 파일럿(`working_rules_xp.md`)은 스토리 계층 부적합으로 취소, `xp_req_p0_08` 브랜치 폐기 완료
- 미해결: `REQ-P0-08~10` 미구현 → `T2`/`T7` PENDING
- 다음: `working_rules_waterfall.md` 5절 G3 순서 1부터 — ①범위·의존성 분류(`baselines/`·`__main__.py`, 선행 계약 `BlindSample`·분할·INFER 가드 구현됨) ②명세 사전 점검(TC-U-13·`D10` TC-I-03·진입 게이트 6) ③구현(거리·경계 규약 → `B0` → `B1` HOG → smoke → validate) ④시험(TC-U-13)+전체 회귀 ⑤`I2`/`T1`/`T2`/`R3`/`STATE` 갱신; Gate 판정·커밋은 사용자 지시 시
- 주의: Git 조작은 매 단계 명시 승인 필요
- 외부 검증: `phase0`·`verify` 푸시 후 결과 대기 중
