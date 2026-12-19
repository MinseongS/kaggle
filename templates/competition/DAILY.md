# __SLUG__ 자동 실행 절차 (Antigravity 4단계, Orca)

## 실행 명령
```bash
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py run --comp __SLUG__ --commit
```
- 상태 확인: `python3 ../../scripts/agy_pipeline.py status --comp __SLUG__`
- 프롬프트 드라이런: `python3 ../../scripts/agy_pipeline.py dry-run --comp __SLUG__`
- 리포트: `outputs/daily/report-<TS>.md`
