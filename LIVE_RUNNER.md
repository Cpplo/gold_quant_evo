# v001 Paper Execution Runbook

`live_runner.py` loads only frozen `strategies/v001.py`. It fetches the six core PAXG USD-M columns (including funding) from Binance mainnet, discards the forming hourly candle, and routes orders through a separate execution client. The default mode is `paper`; paper orders use Binance USD-M Demo Trading.

## Preflight

1. Keep the research Parquet and sealed OOS directory out of the live process. The runner only requests the latest 160 closed hourly candles.
2. Review `strategies/v001.py` and confirm its SHA-256 matches `EXPECTED_V001_SHA256` in `live_runner.py` before deployment.
3. The one-shot sealed OOS audit is already spent. The runner checks the recorded v001 hash and v001 metrics in `archive/oos_audit_v002.json`; it requires positive 1x Sharpe, positive 2x-cost Sharpe, and drawdown above -15% at both costs. It does not use v002's overall failed decision to reject the independently audited v001 baseline.
4. Put separate Binance USD-M Demo API credentials in `.env` as `BINANCE_DEMO_API_KEY` and `BINANCE_DEMO_API_SECRET`. Do not give the demo key withdrawal or transfer permissions. Keep live credentials separate and unset during paper operation. Telegram settings are optional.

## One-cycle paper check

After the final audit has passed and demo credentials are configured, run:

```powershell
.\.venv\Scripts\python.exe live_runner.py --mode paper
```

The default command performs one cycle. It loads exchange market filters, configures isolated margin and a maximum 2x exchange leverage, reconciles the live demo position against the paper SQLite ledger, and then processes the latest closed bar. Review `archive/execution_paper.sqlite3` and Telegram delivery before scheduling it.

## Hourly paper operation

For a continuous process, run:

```powershell
.\.venv\Scripts\python.exe live_runner.py --mode paper --loop
```

The loop waits until five seconds after the next UTC hour before each following cycle. For Windows Task Scheduler, use the project virtual-environment Python and start the script with `--mode paper`; schedule it hourly after the candle close. Do not run multiple copies against the same paper account and database.

This workspace also includes `run_paper_hourly.ps1` for daily UTC-stamped logs and `register_paper_task.ps1` to register `GoldQuantEvo_PaperHourly` with a UTC `:00:05` start boundary. The task is registered **disabled**. Check it with `Get-ScheduledTask -TaskName "GoldQuantEvo_PaperHourly"` and `Get-ScheduledTaskInfo -TaskName "GoldQuantEvo_PaperHourly"`. After the OOS audit passes and Demo credentials are ready, enable it with `Enable-ScheduledTask -TaskName "GoldQuantEvo_PaperHourly"`. Use `Start-ScheduledTask` only for an intentional immediate run after that gate. The task uses the current user's interactive logon, so the user must be logged in for scheduled runs.

Run the paper task for the planned 72-hour soak. Compare runner signals and position changes with an offline replay on the same mainnet candles, confirm restart reconciliation and Telegram alerts, and review realized fees/slippage over completed round trips before considering any live canary.

Run the read-only soak report whenever you want a status snapshot:

```powershell
.\.venv\Scripts\python.exe verify_paper_soak.py
```

It checks hourly ledger continuity, repeated bar processing, wrapper failures, halted state, and locked quantities. When an entry has occurred, add `--verify-entry-sizing` to replay its 160-bar signal window from public candles and compare the expected lot-rounded quantity with the ledger. That optional replay uses no API keys and submits no orders.

## Live mode

Live execution is disabled by default. The runner requires all of the following: a passing one-shot OOS audit report, separate `BINANCE_LIVE_API_KEY` / `BINANCE_LIVE_API_SECRET`, `ENABLE_LIVE_TRADING=I_ACCEPT_LIVE_ORDER_RISK`, and the explicit `--mode live --confirm-live` flags. Keep live credentials absent until the paper exit criteria are met. Live mode sends market orders and can lose money; test any eventual canary at the smallest practical size.

The SQLite execution ledger is separate by mode (`archive/execution_paper.sqlite3` and `archive/execution_live.sqlite3`). A 15% peak-equity drawdown, position mismatch, or cycle failure halts new entries; the drawdown kill switch attempts to flatten an open position with `reduceOnly`.
