# sep_core_bench — Pixhawk 6X 위에서 SEP 판정 코어 확인·시간 측정

Build, flash and measurement notes for `sep_core_bench`, the PX4 module that runs the SEP alert core on the Pixhawk 6X flight computer.

**QEMU 에서 모든 tick 이 파이썬과 같음을 확인한 코어 `code/mcu/core`(sep_core + sep_tcn) 그대로**를 PX4 모듈로 돌린다.
`code/mcu/core`, `code/mcu/light` 는 바꾸지 않는다. 설치할 때 PX4 트리로 복사만 한다(`install_px4.sh`).
이 문서의 명령은 이 폴더(`sem2/code/mcu/px4_sep_core_bench/`)에서 실행하는 것으로 적었다. `results/…` 는 `sem2/results/…` 이다.

## 지금 쓰는 측정 절차 (코어 v4)

펌웨어 `sem2/results/px4_firmware_core4/px4_fmu-v6x_mc-sep.px4`(SHA-256 `px4_sha256.txt`, 코어 파일 해시 `CORE_SHA256.txt`).
PC 쪽(하드웨어 없이)은 `code/mcu/remeasure_host.sh` 한 입구: C 대조·벡터·보드 준비(prep)·QEMU·PX4 빌드(WSL)·SITL 시나리오·
**굽기 전 검사 `sitl/run_sitl_session.sh`**(SITL 에 `board_session.py` 보드 단계 전부, 판정 비교는 전체 규모 → `results/px4_sitl_core4/session/`).
SITL 은 보드 시험 전에 펌웨어를 디버그하는 데 썼다.

## 보드 세션: `board_session.py`

QGC 를 닫고 `python board_session.py all --port COMx` 하나가 다 한다(미리 `python board_session.py prep` 으로 `work/` 를 만들고
`work/sd/sep/` 를 SD 카드에 복사). 단계와 순서는 `board_session.py` 머리말과 `STEPS_ALL`:
check(보드·펌웨어·RAM) → e2(보드 단독 `auto arm`, 고속 로그) → a(9 사례, 경보 → 시동) → e3(검출기 자리 PC 입력으로 경보 → 시동 10회)
→ c(9 사례 × 반복, CPU·전력·RAM·tick 당 시간) → e6(평가 기간 전체 2초 표본을 SD 카드 파일에서, 세 운용점) → e1b(2초 표본 두 구간을 MAVLink 로)
→ e5(가중치·표를 명령으로 올리기) → e4(묶음 빠짐·겹침·순서 바뀜 + 재부팅 뒤 이어가기) → e1(평가 기간 271,680 tick × 세 운용점,
tick 마다 파이썬 코어 출력과 비교·사이클). 끝나면 SD 카드의 `sep/`·`log/` 를 복사해 `analyze_board.py`·`flight_ulog.py`.

| 파일 | 하는 일 |
|---|---|
| `sep_core_bench.cpp` namespace `svc` | 서비스 검출기: MAVLink(DEBUG_FLOAT_ARRAY → uORB debug_array)로 명령·입력을 받고 debug_vect `sv_ack` 로 답함. tick 마다 SD 기록, 상태 저장·이어가기, 표 올리기 |
| `bench_logic.c` `sepb_svc_*` | 서비스 검출기의 판정(코어 그대로). 사건 #58 배열은 쓰지 않고 보드 자체 확인·시간·비행 절차는 시연 구간(사건 #11) 192 tick |
| `board_session.py` | PC 쪽 실행기(단계별 PASS/FAIL, `results/px4_board_<날짜>/session_*/steps.json`). `prep` 은 호스트에서 창 시작 상태·표를 만듦 |
| `svc_host.c` | 호스트 준비 도구(보드와 같은 `SEP_MAX_BG_DAYS=1`): 표본을 창 시작까지 넣은 상태, 표 바이트, 기준 출력 |
| `analyze_board.py` | SD 의 tick 기록을 QEMU 대조 코드(`check_core.compare`)로 파이썬 출력과 비교, 운용점별 시간 분포 |
| `c_resources.py` | c 단계 ulog 에서 운용점별 CPU·전력 증가분 |
| `elf_sizes.py` | 굽는 펌웨어 ELF 의 flash·정적 RAM·모듈 기호 크기 → `results/px4_firmware_core4/sizes_elf_detail.json` |
| `jetson_px4_ulog.py` | Jetson → ROS 2 → uXRCE-DDS → Pixhawk 실험의 PX4 비행 로그 분석 |

flash(서비스 검출기를 넣은 빌드 기준): 1,946,632 B = 99.01 % (PX4 표준 default 펌웨어 1,945,120 B = 98.93 %, 모듈을 넣는 기준인 multicopter 변형 1,883,004 B = 95.77 %).
flash 사용량은 빌드 때 정해지는 펌웨어 크기라 운용 중에는 변하지 않는다. 파라미터와 로그는 이 영역 밖(파라미터 저장소, SD 카드)에 쓴다.

**다른 검출기 자료와 최소 여유 D**: 임계가 10^(m + k·s) 뿐이면, 배경 변동 s 가 아주 작은
검출기(LRO CRaTER s ≈ 0.009 dex, SOHO EPHIN 0.004, BioSentinel 0.044)에서는 임계가 중앙값에 붙어 경보가 풀리지 않는다(배포 Rule 표로 경보 시간
90 % 이상, k 를 1·3 으로 올려도 마찬가지). 다른 궤도 레시피(`other_detectors/code/1_eval/02_recipe.py`)가 최소 여유 D(0.1·0.6 dex)를 두는 이유이다.
e5 단계는 이 칸(`offset_min`)을 포함한 운용점 표와 파인튜닝 가중치 표를 명령으로 올려 CRaTER 자료를 보드에서 판정한다(`board_session.py prep_e5`, `svc_host cfgx`).

## 한 번에 재기: `sep_core_bench auto arm`

명령 하나가 판정 확인·시간 측정 → 기준선 → 재생(경보 때 시동) → 부하 → 기준선을 차례로 하고, 결과를 SD 카드에 남긴다. 비행은 하지 않는다.

1. QGC 에서 파라미터를 파일로 저장(백업)하고 빌드한 `px4_fmu-v6x_mc-sep.px4` 를 굽는다(아래 '굽기').
2. **프로펠러를 뗀다.** SD 카드가 꽂혀 있는지 본다. 배터리나 USB 전원, 기체는 책상 위에 그대로.
3. MAVLink 콘솔에서 `sep_core_bench auto arm`.
   - 처음에는 로그 파라미터(`SDLOG_MODE` → 2, `SDLOG_PROFILE` 에 +16·+32)를 맞추고 "reboot the board now" 라고 한다. 재부팅하고 같은 명령을 한 번 더.
   - 두 번째에는 시간 측정(약 1 분)을 하고 절차를 시작한다. 그 뒤로는 아무것도 입력하지 않는다.
4. 약 35 분 기다린다: 기준선 10 분 → 재생 3.2 분(1 분 46 초쯤 경보 → **시동이 걸린다**, 10 초쯤 뒤 PX4 가 스스로 끈다) → 부하 10 분 → 기준선 10 분.
   끝나면 QGC 에 "SEP bench finished" 가 뜬다. 중간 상태는 `sep_core_bench flight status`.
5. 전원을 끄고 SD 카드에서 `sep/runNNN/`(`bench.txt`, `plan.txt`)와 그 시각의 `log/<날짜>/*.ulg` 를 꺼내 `results/px4_board_<날짜>/` 에 둔다.
6. 되돌리기: `sep_core_bench auto restore`(로그 파라미터), 같은 화면에서 PX4 기본 펌웨어.

| 남는 것 | 내용 |
|---|---|
| `bench.txt` | 시험 구간(시연 구간 192 tick) 판정 대조(`differ 0` 이어야 함), tick·TCN·표본 처리 시간(평균·최소·최대), 명령 스택 사용량 |
| `plan.txt` | 단계별 tick 수·`differ`·`late`·tick 처리 시간, 경보 → 무장까지 걸린 시간(`code 6 (armed), state change … ms`), 작업 스택 사용량 |
| ulog | 단계 표시와 판정(debug 주제), 제어 주기 주제, CPU 부하, 명령·수락·무장 시각. `python flight_ulog.py <파일> --fig` 로 단계별 지터 표와 경보 → 명령 → 수락 → 무장 시각 차 |

시동은 PX4 의 보통 ARM 명령이라 무장 전 점검이 그대로 적용된다. 거부되면 `plan.txt` 에 `code -5` 로 남으니 QGC 가 보여 주는 까닭(안전 스위치, 조종기 없음 등)을
풀고 다시 하거나, 시동 없이 `sep_core_bench auto`(경보는 알림만)로 잰다. 기준선 길이는 `-t 초`(예: 시험 삼아 `sep_core_bench auto arm -t 30`).
무장하지 않아도 각속도 처리·각속도 제어 출력·제어 할당 주제는 기록된다(모의 비행에서 확인).
모의 비행 시나리오 `ground_arm`(경보에 무장, 해제에 시동 끄기), `auto_arm`(파라미터 맞춤·기록·복구)이 같은 경로를 확인한다(한 ulog 에 네 단계가 다 남음).

보드 실측 기록 `results/px4_board_1117/`(run000 시험 30 s, run001 본 측정 600 s): 판정 0 불일치, B·C 늦은 tick 0, 경보 → 무장 5.89 ms(시험 0.86 ms).
주의: 고속 로그 비트는 `SDLOG_PROFILE` 의 +16 이다. +4 는 PX4 v1.16 에서 열 보정
비트라, +4 로 넣으면 제어 주제가 약 47 Hz 로만 기록되어 제어 주기를 잴 수 없다(위 기록이 그런 경우다). 지금 모듈은 +16 을 넣으므로
같은 명령(`sep_core_bench auto arm`)이 제어 주제를 매 주기 남긴다.

## 바깥 입력: 검출기 대신 다른 컴퓨터가 계수율을 보낸다

`auto` 는 보드에 저장된 기록을 재생한다. `feed` 는 같은 시연 구간(작은 사건 #11, 192 tick)의 15분 평균 계수율을 **USB(MAVLink)로 받아서** 판정한다.
실제 위성에서 검출기가 직렬선으로 OBC 에 계수를 보내는 자리를 PC(또는 Jetson)가 대신한다. PX4 의 MAVLink 수신부가 `DEBUG_FLOAT_ARRAY` 를
uORB `debug_array` 로 내므로 PX4 쪽은 고칠 것이 없다(DDS 로 하려면 `dds_topics.yaml` 에 주제를 더하고 PC 에 Micro XRCE-DDS Agent 가 필요).

1. mc-sep 펌웨어를 굽는다. **프로펠러를 뗀다.** QGC 를 **닫는다**(COM 포트를 같이 못 씀).
2. PC: `pip install pymavlink pyserial` 후 `python feed_counts.py --port COM5 --arm` (포트 번호는 장치 관리자). 이 스크립트가 MAVLink 셸로
   `sep_core_bench feed arm` 을 넣고, 보드가 "SEP feed: ready" 를 내면 1 초에 tick 하나씩 보낸다. 처음 한 번은 로그 파라미터 때문에 재부팅을 요구할 수 있다.
3. 약 4 분: 기준선 30 s → 192 tick(1 분 46 초쯤 경보 → 시동) → 기준선 30 s. 결과는 SD 카드 `sep/runNNN/feed.txt` 와 PC 의 `feed_pc_log.txt`.
   셸 명령이 안 들어가면 QGC 콘솔에서 `sep_core_bench feed arm` 을 넣고 QGC 를 닫은 뒤 `--no-shell` 로.

`feed.txt` 의 `input ticks 192 same 192 ignored 0 lost 0` 과 `input rx->decision mean … us` 두 줄이 핵심이다:
받은 값이 보낸 값과 비트까지 같고, 판정이 저장 재생 때와 같고(`differ 0`), 수신 → 판정 시간이 얼마인지. tick 이 빠지면(`lost`) 처음부터 다시 받는다.
모의 비행 시나리오 `feed_arm` 이 같은 경로를 확인한다(192 tick 일치, 경보에 무장, 해제에 시동 끔). 알려진 문제: 모의 비행에서 보드 쪽 글이 "ready" 뒤로 끊겨
실패한 적이 한 번 있고 원인은 찾지 못했다(같은 조건으로 다시 돌리면 통과). 모의 비행은 시간이 시뮬레이터 걸음으로 가서 처리 시간이 0 µs 로 나온다(보드에서만 의미 있음).

아래 절들은 같은 일을 손으로 나눠 하는 절차와 세부 설명이다.

## 하는 일

1. **보드 판정 확인.** 호스트에서 Metop-C 평가 기간 처음부터 시험 구간 직전까지 돌린 검출기 상태(`sep_save`)를
   보드가 `sep_restore` 로 이어받아 시연 구간 192 tick(작은 사건 #11, 2022-07-09 00:15 ~ 07-11 00:00 UTC, Rule-Gated TCN)을 재생하고,
   tick 마다 상태와 TCN 점수를 기대값과 비교한다. 기대값은 파이썬 평가 결과와 tick 단위로 같음을 `gen_vectors.py` 가 확인한다
   (상태 같음, 점수 차 ≤ 10⁻⁶). 하나라도 다르면 시간은 재지 않는다.
2. **처리 시간.** DWT 사이클 카운터(480 MHz). PX4 비행 스택이 도는 그대로 잰다.

| 항목 | 내용 |
|---|---|
| `tick_all` / `tick_tcn` / `tick_no_tcn` | `sep_step_tick` 한 번 = 15분 tick 하나의 판정(배경·Rule·입력 버퍼·상태기계, 게이트가 열린 tick 은 TCN 포함) |
| `tick_bg_update` | 하루 한 번 배경을 갱신하는 tick |
| `tcn_call` | `sep_tcn_prob` 한 번(40 tick 창) |
| `sample_push` / `sample_tick` | `sep_push_sample` 한 번(2초 표본 집계). tick 을 끝내는 표본은 따로 |

min 은 순수 계산에 가깝고, max 에는 다른 PX4 작업의 선점이 들어간다. 사이클 값(counts)도 같이 출력하니 환산을 다시 할 수 있다.

## 파일

| 파일 | 내용 |
|---|---|
| `bench_logic.c/.h` | 판정 확인·시간 측정 로직(PX4·호스트·QEMU 에서 같은 코드) |
| `sep_core_bench.cpp` | PX4 모듈(NSH 명령), DWT 켜기, 출력 |
| `px4_vectors.h` | 사건 #58 구간 시험 벡터(생성 파일). 보드 코드는 이 중 TCN 입력 창 하나(`SV_ZWIN`, `SV_ZWIN_P`)와 `SV_MODE` 만 쓴다 |
| `px4_vectors_demo.h` | 시연 구간(작은 사건 #11, 192 tick) 시험 벡터(생성 파일). 판정 확인·시간 측정·섀도·비행 절차가 쓴다 |
| `gen_vectors.py`, `gen_host.c` | 벡터 생성(호스트 gcc) + 파이썬 기준 대조 + `host_test.c` 로 호스트 통과 확인 |
| `run_qemu.py`, `qemu_main.c` | 같은 로직을 Cortex-M7(QEMU)로 빌드해 통과 확인(호스트에서 저장한 상태를 ARM 에서 복구할 수 있는지 포함) |
| `install_px4.sh` | PX4 트리에 모듈 설치, fmu-v6x 보드 변형 `mc-sep`(multicopter + 모듈) 만듦 |
| `px4_build_wsl.sh` | WSL 에서 v1.16.1 복제·NuttX 태그·빌드(타임스탬프 문제 재시도 포함) |
| `jitter_ulog.py` | 섀도 모드 조건별 ulog 의 제어 지터·지연 표 |
| `flight_ulog.py` | 비행 절차 ulog 를 단계로 나눠 제어 지터·추종 오차·CPU·동작 지연 표와 그림 |
| `feed_counts.py` | 검출기 자리에서 시연 구간 계수율을 MAVLink 로 보내는 PC 쪽 스크립트 |
| `sitl/run_sitl.sh`, `sitl/sitl_scenario.py` | 비행 절차를 PX4 SITL(모의 비행)에서 시나리오별로 시험 |
| `sitl/run_sitl_session.sh`, `sitl/copy_sitl_logs.sh` | 굽기 전 검사(SITL 에 보드 세션 전부), 시나리오 기록 복사 |

## 빌드 (WSL)

드론 펌웨어는 QGC tlog 의 AUTOPILOT_VERSION 으로 확인: **PX4 v1.16.1**(git 94cb2012), 보드 53(fmu-v6x).
v1.16.1 `default` 는 flash 98.93 % 라 모듈이 들어가지 않는다. `default.px4board` 는 건드리지 않고, 공식 `multicopter` 변형
(고정익·VTOL·대기속도 모듈을 뺀 멀티콥터용)에 모듈 한 줄을 더한 `mc-sep` 변형을 만든다(`install_px4.sh`).

```bash
bash px4_build_wsl.sh clone              # v1.16.1 얕은 복제(약 1.7 GB)
bash px4_build_wsl.sh tag                # 얕은 복제에 없는 NuttX 태그 하나(버전 문자열용)
bash px4_build_wsl.sh build multicopter  # 비교 기준(공식 멀티콥터 변형)
bash px4_build_wsl.sh build mc-sep       # 모듈 설치 + 빌드 → ~/px4_out/mc-sep/px4_fmu-v6x_mc-sep.px4
```
처음 한 번 빌드 도구: `Tools/setup/ubuntu.sh` 의 apt 목록(일반 + NuttX)을 root 로, Python 은 `pip install --user -r Tools/setup/requirements.txt`.

| 빌드 | FLASH (1920 KB 중) | AXI_SRAM (512 KB 중) |
|---|---|---|
| default (드론에 올라간 것과 같은 구성) | 1,945,120 B (98.93 %) | 100,796 B |
| multicopter (비교 기준) | 1,883,004 B (95.77 %) | 101,440 B |
| mc-sep (multicopter + 모듈: 판정 확인·시간 측정·섀도) | 1,937,896 B (98.57 %) | 125,184 B |
| mc-sep (+ 비행 절차·시연 구간) | 1,952,976 B (99.33 %) | 125,696 B |
| mc-sep (+ 시동 동작·auto 기록) | 1,956,616 B (99.52 %) | 125,760 B |

지금 굽는 펌웨어(서비스 검출기 포함)의 크기는 `elf_sizes.py` 가 `results/px4_firmware_core4/sizes_elf_detail.json` 에 기록한다.
표의 첫 mc-sep 행 기준으로 모듈 = flash +54,892 B, 정적 RAM +23,744 B(+ 섀도 작업 스택 4 kB). 나눔: TCN 가중치 22,480 B, 시험 벡터 19,604 B(측정용),
코드 약 13 kB; RAM 은 검출기 상태 6,768 B × 2(확인용·섀도용), TCN 버퍼 7,680 B, 코어 정적 2,304 B.
실제 탑재(벡터·두 번째 상태 없음)는 flash 약 35 kB, RAM 약 17 kB.
비행 절차(코드 약 5.6 kB)와 시연 구간 벡터(9.5 kB)를 더하면 flash +15,080 B, 정적 RAM +512 B(비행 절차 작업 스택은 도는 동안만).

### 굽기

QGC → Vehicle Setup → Firmware → (보드 USB 재연결) → **Advanced settings → Custom firmware file** → `px4_fmu-v6x_mc-sep.px4`.
굽기 전에 파라미터를 파일로 저장(Parameters → Tools → Save to file). 원래대로 되돌릴 때는 같은 화면에서 PX4 기본 펌웨어(v1.16.1 안정판).

NSH(QGroundControl → Analyze Tools → MAVLink Console):

```
sep_core_bench          # 3회
sep_core_bench 10
top once                # 측정 전후 CPU 부하
```

**프로펠러는 떼고**, 무장(ARM)하지 않은 상태와 비행 스택이 도는 보통 상태에서 잰다. 출력 전체를 그대로 복사해
`results/px4_bench_<날짜>.txt` 로 둔다.

## 빌드가 안 될 때

- **flash 초과**: v1.16.1 `default` 는 이미 98.93 % → `mc-sep`(multicopter 변형) 으로 빌드한다(위 표).
- **NuttX 태그 IndexError**(`px_update_git_header.py`): 얕은 복제 → `px4_build_wsl.sh tag`.
- **ninja: manifest 'build.ninja' still dirty after 100 tries**(WSL): Micro-XRCE-DDS 하위 프로젝트 `build.ninja` 를 touch 하고 다시 빌드(`px4_build_wsl.sh` 가 자동으로 함).
- **경고가 오류로**: CMakeLists 에 `-Wno-error` 와 C 코어용 경고 끄기를 넣어 두었다. 새로 나오는 경고는 같은 방식으로 추가.
- **DWT 가 안 셈**: 출력이 `timer: hrt (us)` 로 바뀌고 µs 단위로만 잰다(해상도 1 µs).

## 섀도 모드: 비행 스택과 같이 돌 때 제어 지터

같은 모듈의 `shadow` 명령. 낮은 우선순위 작업(기본 `SCHED_PRIORITY_DEFAULT − 30`, 스택 4 kB)이 시험 구간(시연 구간 192 tick)을
정해진 주기로 끝없이 재생해 판정하고, 결과를 uORB `debug_key_value`(key `sep_state`, 값 0/1/2)로 내보낸다.
**액추에이터·비행 모드에는 아무것도 하지 않는다.** tick 마다 기대값과 비교해 `differ` 로 센다(0 이어야 함).
확인·시간 측정(`sep_core_bench N`)과 TCN 버퍼를 같이 쓰므로, 섀도가 도는 동안 그 명령은 거부된다.

```
sep_core_bench shadow start -p 1000        # B: 1 s 에 tick 하나(실제 15 분보다 900 배 빠름), 게이트 TCN
sep_core_bench shadow start -p 20 -a       # C: 20 ms 에 tick 하나 + 매 tick TCN(상시 TCN 부하, 실제보다 훨씬 무거움)
sep_core_bench shadow status               # ticks · passes · differ · late(주기 밀림) · 처리 시간(perf)
sep_core_bench shadow stop
```

### 조건과 순서(프로펠러 떼고, 보드 USB 전원 또는 배터리, 무장 안 함)

먼저 파라미터: `SDLOG_PROFILE` 에 고속 비트(+16 HIGH_RATE, 제어 주제를 매 주기 기록. +4 는 열 보정 비트이므로 쓰지 않는다)와 디버그 비트(+32, `sep_state` 기록) 더하기, 재부팅.
각 조건 10 분(섀도 B 는 한 바퀴 192 s). 로그는 NSH 에서 `logger on` / `logger off` 로 조건마다 끊는다.

| 순서 | 조건 | 명령 |
|---|---|---|
| A1 | 기준선 | (섀도 없음) `logger on` → 10 분 → `top once`, `perf`, `work_queue status` → `logger off` |
| B | 섀도 1 s | `shadow start -p 1000` → `logger on` → 10 분 → `top once`, `perf`, `shadow status` → `logger off` → `shadow stop` |
| C | 섀도 부하 | `shadow start -p 20 -a` → 같은 순서 → `shadow stop` |
| A2 | 기준선 다시 | A1 과 같음(보드 상태가 변하지 않았는지) |

NSH 출력은 전부 복사해 `results/px4_shadow_<날짜>.txt` 로, ulog 4 개(SD 카드 `log/<날짜>/`)는 `results/px4_shadow_<날짜>/` 로.
빌드할 때 끝에 나오는 `Memory region / Used Size`(FLASH, SRAM)도 같이 저장(모듈 끄고 한 번 빌드해 두면 차이로 모듈 크기).

### 분석

```bash
pip install pyulog
python jitter_ulog.py A1=a1.ulg B=b.ulg C=c.ulg A2=a2.ulg -o <결과 폴더>/jitter
```
주제별 간격(dt) 중앙값·표준편차·p99·최대·놓친 주기 비율, 센서 표본 → 발행 지연(평균·p99·최대), 로그 손실, `sep_state` 메시지 수.
주제: `vehicle_angular_velocity`(자이로 처리), `vehicle_torque_setpoint`(각속도 제어 출력), `actuator_motors`(제어 할당 출력).
무장하지 않으면 `actuator_motors` 가 기록되지 않을 수 있다(그때는 나머지 두 주제로 본다).

## 비행 절차: 이륙 뒤 스스로 진행, 경보 때 동작

같은 모듈의 `flight` 명령. 이륙 전에 한 번 입력해 두면 이륙을 기다렸다가 정해진 순서로 스스로 진행한다(비행 중에는 아무것도 입력하지 않는다).

```
WAIT(무장 + 이륙 + 기다림 -d) → A1 기준선 → B 시연 구간 재생 → [C 부하] → A2 기준선 → DONE
```

| 단계 | 내용 |
|---|---|
| A1, A2 | 검출기는 쉰다(1 Hz 로 단계 표시만 발행). 같은 비행 안의 기준선. 길이 `-t` 초(기본 90) |
| B | 시연 구간(작은 사건 #11, 본문 Fig. 3, 2022-07-09 00:15 ~ 07-11 00:00 UTC, 192 tick)을 `-p` ms 에 tick 하나로 `-n` 번 재생. Rule-Gated TCN. tick 106 에 경보, tick 151 에 해제(게이트 TCN 51 tick). 기본 1 s 주기면 192 s 이고 경보는 106 s 뒤, 해제는 151 s 뒤 |
| C | `-c` 를 줄 때만. 같은 시연 구간을 20 ms 주기로, 매 tick TCN(실제보다 수만 배 무거운 부하). 길이 `-t` 초 |

`-t 0` 이면 B 만 한다. 착륙하거나 무장이 풀리면 남은 단계는 하지 않는다(`ended early`).
시연 구간의 기대값도 파이썬 평가 결과와 tick 단위로 같음을 `gen_vectors.py` 가 확인한다(상태 같음, 점수 차 ≤ 2.7×10⁻⁷). tick 마다 기대값과 비교해 `differ` 로 센다.

### 경보 때 동작 (`-x`, B 단계에서만)

| `-x` | 경보에 들어갈 때 | 경보가 풀릴 때 |
|---|---|---|
| `none` (기본) | 아무것도 하지 않음 | – |
| `notify` | 지상국에 "SEP alert" 메시지 | "SEP all clear" 메시지 |
| `hold` | 메시지 + Hold 모드로 바꿈 | 메시지만(이후는 조종사가) |
| `hold-resume` | 메시지 + Hold 모드로 바꿈 | 임무(Mission)에서 Hold 로 바꾼 경우에만 임무로 되돌림 |
| `land` | 메시지 + 그 자리에 Land | 메시지만 |
| `arm` (지상 시험 `-g` 전용, 프로펠러 없음) | 시동(ARM) 명령 + 메시지 | 우리가 건 시동을 끔(DISARM) + 메시지 |

동작은 commander 에 모드 변경 명령(`vehicle_command`: `SET_NAV_STATE` 또는 `NAV_LAND`)을 보내는 것이 전부다. 조종사가 모드 스위치를 움직이는 것과
같은 경로이고, 액추에이터·제어기에는 손대지 않는다. 다음일 때는 명령을 보내지 않고 까닭만 기록한다.

- 무장하지 않았거나 땅에 있음(`-g` 지상 시험은 예외).
- PX4 failsafe 가 이미 동작 중.
- 지금 모드가 Mission·Position·Hold 가 아님(수동 조종 중인 기체를 빼앗지 않는다. 이륙·Return·Land 중에도 끼어들지 않는다).
- 임무 재개: Hold 로 바꾼 뒤 조종사나 지상국이 모드를 바꿨으면 되돌리지 않는다.

조종기의 모드 스위치, 스틱(기본 `COM_RC_OVERRIDE`), Kill 스위치, PX4 failsafe 는 모듈과 상관없이 그대로 동작한다.

### 로그에 남는 것 (`SDLOG_PROFILE` 디버그 비트 +32)

| 주제 | 내용 |
|---|---|
| `debug_value` | `ind` = 단계(0 WAIT, 1 A1, 2 B, 3 C, 4 A2, 5 DONE), `value` = 동작 기록(1 Hold, 2 Land, 3 임무 재개, 4 알림, 5 해제 알림, 6 시동, 7 시동 끔, 음수 = 하지 않은 까닭) |
| `debug_key_value` | key `sep_state`, 판정 상태 0/1/2. 이 timestamp 가 판정 시각 |
| `debug_vect` | name `sep_tick`, x = 재생한 계수율, y = 상태, z = TCN 점수(돌지 않은 tick 은 −1) |

기본 로그의 `vehicle_command`·`vehicle_command_ack`·`vehicle_status` 와 함께 판정 → 명령 → 수락 → 모드 바뀜 시간을 낸다.

### 모의 비행(SITL)으로 확인한 것 (보드·기체 없음)

보드 시험 전에 펌웨어를 디버그하는 데 썼다. PX4 v1.16.1 SITL(SIH 쿼드)에 같은 모듈을 넣어(`px4_sitl_sep`) 시나리오를 돌린다. 스크립트 `sitl/run_sitl.sh`, `sitl/sitl_scenario.py`.
`all` 은 아래 비행 절차 시나리오 일곱 개에 `ground_arm`·`auto_arm`·`feed_arm` 을 더한 열 개다(`auto_arm`·`feed_arm` 은 `SDLOG_MODE=2 bash sitl/run_sitl.sh auto_arm feed_arm`).

| 시나리오 | 조건 | 결과 |
|---|---|---|
| `disarmed` | 지상, 무장 안 함, `-g -x hold` | 경보에 명령을 보내지 않음(기록: 비행 중 아님) |
| `notify` | 임무 비행, `-x notify` | 지상국에 "SEP alert"·"SEP all clear" 한 번씩, 모드는 그대로 |
| `mission_hold` | 임무 비행, `-x hold` | tick 106 에 Mission → Hold, 해제 때는 알림만 |
| `mission_hold_resume` | 임무 비행, `-x hold-resume` | tick 106 에 Hold, tick 151 에 Mission 재개 |
| `mission_land` | 임무 비행, `-x land` | tick 106 에 Land |
| `pilot_override` | Hold 가 된 뒤 지상국이 Return 으로 바꿈 | 해제 때 재개하지 않음(기록: 조종사가 모드 바꿈) |
| `jitter` | 이륙 뒤 Hold 로 떠 있기, `-t 20 -c` | A1 → B → C → A2 를 끝까지 진행, 동작 없음 |

일곱 시나리오 모두 통과했고, B 단계 192 tick 은 매번 기대값과 같았다(`differ 0`). 명령을 보낸 뒤 모드가 바뀌기까지는 12–24 ms 였다
(모의 비행의 시계는 4 ms 단위다. 보드 값은 위 보드 실측 기록). 같은 구간은 Cortex-M7 QEMU 에서도 192 tick 모두 같다(`run_qemu.py`).

```bash
bash px4_build_wsl.sh sitl                 # 모듈 설치 + px4_sitl_sep 빌드
bash sitl/run_sitl.sh all                  # 시나리오 전부, 끝에 PASS/FAIL 요약 (~/px4_out/sitl/<시나리오>/)
```
모의 비행으로 명령 경로와 논리를 확인하고, 처리 시간·제어 지터·스택 사용량은 실제 보드에서 잰다.

### 실제 기체 순서

먼저 파라미터 백업, `SDLOG_PROFILE` 에 +16(고속)과 +32(디버그) 더하고 재부팅. 조종기 모드 스위치에 Position 이 있어야 한다.

1. **실내, 프로펠러 없음, 무장 안 함.** `sep_core_bench flight start -g -t 30 -c` → 약 2.5 분 뒤 `flight status`.
   `differ 0`, `errors 0`, `late` 수, tick 처리 시간, `top` 에서 `sep_flight` 의 스택 여유(7,000 B 중)와 CPU 를 적는다. `flight stop`.
2. **야외(GPS 잡힘), 프로펠러 없음, 기체 고정, 무장.** Position 모드로 무장하고 `sep_core_bench flight start -g -t 0 -p 250 -x hold`.
   약 27 초 뒤 QGC 에 "SEP alert" 와 Hold 모드가 보이는지, 모드 스위치를 움직이면 바로 조종사에게 돌아오는지 확인한다. 약 38 초 뒤 "SEP all clear".
3. **첫 비행: 알림만.** 명령은 이륙 전에 넣는다. `sep_core_bench flight start -t 60 -p 500 -x notify` → 이륙해 Position 으로 떠 있기(약 4 분).
   A1 60 s → B 96 s → A2 60 s. 착륙 뒤 `flight status` 를 복사하고 ulog 를 꺼낸다. 이 비행이 제어 지터 비교의 기본 자료다.
4. **Hold 비행.** `-x hold` 로 같은 비행. Hold 가 된 뒤 조종사가 Position 으로 되돌린다.
5. **임무 비행.** 4 분 넘게 걸리는 임무를 올리고 `sep_core_bench flight start -t 60 -p 500 -x hold-resume` → 임무 시작.
   B 단계 53 초쯤 경보 → Hold, 75 초쯤 해제 → 임무 재개.
6. (고를 수 있음) 부하 단계: 3 번 비행에 `-c`. 1 번에서 C 단계의 `late` 와 로그 손실이 없었을 때만.

전원을 켤 때마다 명령을 넣기 번거로우면 SD 카드 `etc/extras.txt` 에 명령 한 줄을 써 두면 부팅 때 실행된다(끝나면 지울 것).

### 분석

```bash
python flight_ulog.py flight.ulg --fig     # 단계별 표(.md, .json) + 시간축 그림(.png, .pdf)
```
단계마다 제어 주기 간격·지연(`jitter_ulog.py` 와 같은 정의), 각속도·위치 추종 오차 RMS, CPU 부하, 로그 손실, 그리고 동작마다
판정 → 명령 → 수락 → 모드 바뀜 시간. A1·A2 가 같은 비행 안의 기준선이라 배터리·바람 차이가 조건 차이에 덜 섞인다.

## 아직 아닌 것

- 실제 검출기 표본을 받는 모듈이 아니다. 섀도·비행 절차는 flash 의 시험 구간을 재생하고, `feed`·`svc` 는 PC 가 MAVLink 로 보낸 기록이나 SD 카드 파일을 입력으로 쓴다.
- 비행 절차를 실제 비행 중에 잰 처리 시간·제어 지터·스택 사용량은 여기 없다(보드 지상 측정과 SITL 로 명령 경로와 논리를 확인).
- 최적화 없음(CMSIS-DSP·int8 아님, float32 TCN, double 배경).
