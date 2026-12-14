/****************************************************************************
 * sep_core_bench -- Pixhawk 6X FMU(STM32H753, Cortex-M7 480 MHz)에서 SEP 판정 코어(mcu/core)의 판정 일치와 처리 시간(2026-10-30).
 *
 * 1) 판정 확인: 호스트에서 평가 기간 처음부터 사건 #58 직전까지 돌린 검출기 상태를 복구(sep_restore)하고
 *    사건 #58 구간 576 tick 을 재생해 tick 마다 상태·TCN 점수를 기대값(파이썬 평가와 같음)과 비교한다. 틀리면 시간은 재지 않는다.
 * 2) 처리 시간: DWT 사이클 카운터. 비행 스택(PX4)이 도는 그대로 잰다(다른 작업의 선점이 max 에 들어감, min 이 순수 계산에 가깝다).
 *    tick_all / tick_tcn / tick_no_tcn / tick_bg_update : sep_step_tick 한 번(15분 tick 하나)
 *    tcn_call    : sep_tcn_prob 한 번(40 tick 창)
 *    sample_push : sep_push_sample 한 번(2초 표본, tick 이 안 끝나는 표본) / sample_tick : tick 을 끝내는 표본
 *
 * 3) 섀도 모드(2026-11-11): 비행 스택 옆에서 낮은 우선순위 작업으로 시험 구간을 끝없이 재생해 판정하고 결과를 uORB
 *    (debug_key_value, key "sep_state")로 내보낸다. 액추에이터·모드에는 아무것도 하지 않는다. tick 마다 기대값과 비교한다.
 *    비행 제어 지터는 ulog 로 따로 본다(README_px4.md '섀도 모드', jitter_ulog.py).
 *
 * 4) 비행 절차(2026-11-12, namespace flight): 이륙을 기다렸다가 정해진 순서로 스스로 진행한다(비행 중 명령 입력 없음).
 *    기준선 A1 → B: 시연 구간(작은 사건 #11, 192 tick, 경보가 걸렸다가 풀림) 재생 → (C: 20 ms 주기 + 매 tick TCN 부하) → 기준선 A2.
 *    B 에서 경보에 들어가거나 풀릴 때 고른 동작을 한다: 알림만 / Hold / Hold 후 해제 때 임무 재개 / Land. 기본은 아무것도 하지 않음.
 *    동작은 commander 에 모드 변경 명령(vehicle_command)을 보내는 것뿐이다. 액추에이터·제어기에는 손대지 않고, 조종사의 모드 스위치와
 *    PX4 failsafe 가 항상 우선한다(failsafe 중이거나 조종사가 모드를 바꿨으면 아무것도 하지 않음). README_px4.md '비행 절차'.
 *
 * 사용(NSH):  sep_core_bench          기본 3회 반복
 *             sep_core_bench 10
 *             sep_core_bench shadow start [-p 주기ms(기본 1000)] [-a 상시 TCN 부하] [-r 우선순위]
 *             sep_core_bench shadow status | stop
 *             sep_core_bench flight start [-x none|notify|hold|hold-resume|land] [-t 기준선 s(기본 90, 0 = B 만)] [-p B 주기 ms(기본 1000)]
 *                                         [-n B 재생 횟수(기본 1)] [-d 이륙 뒤 기다림 s(기본 10)] [-c 부하 단계 C 넣기] [-g 지상 시험] [-r 우선순위]
 *             sep_core_bench flight status | stop
 *
 * 5) 한 번에 다 재고 SD 카드에 남기기(2026-11-14): 'sep_core_bench auto [arm] [-t 기준선 s(기본 600)]'.
 *    지상(무장 안 함)에서 판정 확인·시간 측정(10회) → 비행 절차 A1 → B → C → A2 를 차례로 하고, 콘솔에 나오는 줄을
 *    SD 카드 sep/runNNN/{bench.txt, plan.txt} 에도 쓴다. 제어 주기 지터는 같은 시간의 ulog 에 남는다(로그가 부팅부터 돌도록
 *    SDLOG_MODE·SDLOG_PROFILE 을 맞추고, 바꾼 경우 재부팅을 요구한다. 'auto restore' 로 되돌림).
 *    'arm' 을 붙이면 B 에서 경보에 들어갈 때 시동(ARM) 명령을, 풀릴 때 시동 끄기(DISARM) 명령을 보낸다. 판정 → 명령 → 무장 시간을 잰다.
 *    ** 프로펠러를 반드시 떼고 ** 쓴다. 땅에 있고 무장하지 않은 때에만 보내며, PX4 의 무장 전 점검은 그대로 적용된다.
 * 6) 바깥에서 받은 입력으로 판정(2026-11-15): 'sep_core_bench feed [arm] [-t 기준선 s(기본 30)]'.
 *    B 의 입력(15분 평균 계수율)을 보드에 저장된 값이 아니라 MAVLink 로 받는다: 바깥 컴퓨터(검출기 자리)가 DEBUG_FLOAT_ARRAY
 *    (name "sep_in", array_id = 구간 tick 번호, data[0..2] = double 64비트를 22·21·21 비트로 나눈 정수)를 보내면 PX4 의 MAVLink
 *    수신부가 uORB debug_array 로 내고, 이 작업이 그것을 기다렸다가 한 tick 을 판정한다. 받은 값이 저장값과 비트까지 같은지,
 *    판정이 기대값과 같은지, 수신 → 판정 시간을 sep/runNNN/feed.txt 에 쓴다. 보내는 쪽: feed_counts.py. README_px4.md '바깥 입력'.
 * 7) 서비스 검출기(2026-11-18): 'sep_core_bench svc start'. PC(board_session.py)가 평가 기간 전체의 tick 또는 2초 표본을 MAVLink 로
 *    보내면 판정하고 파이썬 코어 출력(같이 보냄)과 tick 마다 비교, 사이클을 재고, SD 카드에 tick 마다 기록한다. 상태를 주기적으로 저장해
 *    재부팅 뒤 이어서 돌 수 있고, 표(sep_config_t)를 명령으로 올려 다른 검출기 자료를 돌릴 수 있다. 아래 namespace svc 머리말.
 *    11-18 부터 사건 #58 구간 배열은 넣지 않는다(flash): 보드 자체 확인·시간 측정·비행 절차는 시연 구간(작은 사건 #11) 192 tick 을 쓴다.
 * 설치·빌드: README_px4.md, install_px4.sh. 코어 소스는 mcu/core 에서 설치 때 복사한다(이 폴더에 사본 없음).
 ****************************************************************************/

#include <px4_platform_common/px4_config.h>
#include <px4_platform_common/log.h>
#include <px4_platform_common/tasks.h>
#include <px4_platform_common/time.h>
#include <px4_platform_common/atomic.h>
#include <drivers/drv_hrt.h>
#include <perf/perf_counter.h>
#include <systemlib/mavlink_log.h>
#include <px4_platform_common/defines.h>
#include <parameters/param.h>
#include <uORB/Publication.hpp>
#include <uORB/Subscription.hpp>
#include <uORB/SubscriptionBlocking.hpp>
#include <uORB/topics/debug_array.h>
#include <uORB/topics/debug_key_value.h>
#include <uORB/topics/debug_value.h>
#include <uORB/topics/debug_vect.h>
#include <uORB/topics/vehicle_command.h>
#include <uORB/topics/vehicle_command_ack.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_status.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <stddef.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__PX4_NUTTX)
#include <nuttx/arch.h>
#endif

extern "C" {
#include "bench_logic.h"
#include "sep_core.h"                       // sep_det_t 크기(서비스 검출기의 저장·올림 버퍼)
#include "sep_tcn.h"                        // 가중치 표 올리기(12-05)
}

static constexpr double CPU_MHZ = 480.0;     // STM32H753 (fmu-v6x) 코어 클럭

extern "C" __EXPORT int sep_core_bench_main(int argc, char *argv[]);

/* 출력 한 줄: 콘솔(PX4_INFO)과, 열려 있으면 SD 카드 파일(auto)에도 */
static FILE *g_out = nullptr;
static char g_dir[64];                        // PX4_STORAGEDIR/sep/runNNN (auto 가 만든 폴더)

static void out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void out(const char *fmt, ...)
{
	char b[240];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(b, sizeof(b), fmt, ap);
	va_end(ap);
	PX4_INFO("%s", b);

	if (g_out) { fprintf(g_out, "%s\n", b); }
}

static unsigned stack_used()                  // 지금 작업이 써 본 스택 최대(B). 잴 수 없으면 0
{
#if defined(__PX4_NUTTX) && defined(CONFIG_STACK_COLORATION)
	return (unsigned)up_check_stack();
#else
	return 0;
#endif
}

static uint32_t cyc_hrt() { return (uint32_t)hrt_absolute_time(); }
static void log_line(const char *s) { out("%s", s); }

#if defined(__PX4_NUTTX)
#define DEMCR      (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL   (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)
#define DWT_LAR    (*(volatile uint32_t *)0xE0001FB0u)

static uint32_t cyc_dwt() { return DWT_CYCCNT; }

static bool dwt_start()
{
	DEMCR |= (1u << 24);                      // TRCENA
	DWT_LAR = 0xC5ACCE55u;                    // Cortex-M7: DWT 잠금 해제
	DWT_CYCCNT = 0;
	DWT_CTRL |= 1u;                           // CYCCNTENA
	uint32_t a = DWT_CYCCNT;
	for (volatile int i = 0; i < 1000; i++) {}
	return DWT_CYCCNT != a;
}
#else                                         // SITL(posix): 사이클 카운터 없음 → hrt(us)
static uint32_t cyc_dwt() { return cyc_hrt(); }
static bool dwt_start() { return false; }
#endif

static void pr(const char *name, const sepb_stat_t &s, double per_us)
{
	const double mean = s.n ? (double)s.sum / s.n : 0.0;
	out("%-14s n=%-6u mean %10.2f us  min %10.2f us  max %10.2f us   (mean %.0f counts)", name, (unsigned)s.n,
	    mean / per_us, s.mn / per_us, s.mx / per_us, mean);
}

/* uORB 발행기는 모두 여기 하나씩 두고 없애지 않는다(11-18). 작업 안의 지역 발행기는 작업이 끝날 때 주제를 광고 해제하는데, 그 뒤에는
   같은 주제의 다른 발행기(예: MAVLink 수신부)가 다시 광고하지 않아 새 구독과 MAVLink 스트림이 그 주제를 못 본다(SITL 에서 겪음) */
static uORB::Publication<debug_key_value_s> g_pub_kv{ORB_ID(debug_key_value)};
static uORB::Publication<debug_vect_s> g_pub_vect{ORB_ID(debug_vect)};
static uORB::Publication<debug_value_s> g_pub_val{ORB_ID(debug_value)};
static uORB::Publication<vehicle_command_s> g_pub_cmd{ORB_ID(vehicle_command)};
static uORB::Publication<debug_array_s> g_pub_wake{ORB_ID(debug_array)};

static bool flight_running();                 // 섀도·비행 절차·시간 측정은 TCN 버퍼와 재생 상태를 같이 쓰므로 한 번에 하나만
static bool svc_running();                    // 서비스 검출기(11-18)도 TCN 버퍼를 같이 쓴다

/* ---------------- 섀도 모드 ---------------- */
namespace shadow
{
static px4::atomic<int> g_run{0};             // 0 멈춤, 1 도는 중, 2 멈추라는 요청
static int g_period_ms = 1000;
static bool g_extra = false;
static int g_prio = 0;
static volatile uint32_t g_ticks, g_bad, g_err, g_alert, g_ran, g_extra_n, g_pass, g_late;
static volatile int g_last_state = -1;
static volatile float g_last_p = NAN;
static hrt_abstime g_t_start;
static perf_counter_t g_perf_tick = nullptr;   // tick 한 번 처리 시간
static perf_counter_t g_perf_int = nullptr;    // tick 사이 간격(주기 지킴)

static int task(int argc, char *argv[])
{
	auto &pub = g_pub_kv;

	if (sepb_shadow_reset() != 0) {
		PX4_ERR("shadow: restore failed");
		g_run.store(0);
		return 1;
	}

	const hrt_abstime period = (hrt_abstime)g_period_ms * 1000ULL;
	g_t_start = hrt_absolute_time();
	hrt_abstime next = g_t_start + period;

	while (g_run.load() == 1) {
		const hrt_abstime now = hrt_absolute_time();

		if (next > now) {
			px4_usleep((useconds_t)(next - now));
		}

		perf_count(g_perf_int);
		perf_begin(g_perf_tick);
		sepb_shadow_out_t o;
		const int r = sepb_shadow_step(g_extra ? 1 : 0, &o);
		perf_end(g_perf_tick);

		g_ticks++;
		if (r < 0) { g_err++; } else if (r > 0) { g_bad++; }
		if (r >= 0) {
			g_alert += (o.state == 2);
			g_ran += o.ran;
			g_extra_n += o.extra_ran;
			g_pass = o.pass;
			g_last_state = o.state;
			g_last_p = o.p;

			debug_key_value_s m{};
			m.timestamp = hrt_absolute_time();
			strncpy(m.key, "sep_state", sizeof(m.key) - 1);
			m.value = (float)o.state;
			pub.publish(m);
		}

		next += period;
		const hrt_abstime done = hrt_absolute_time();
		if (done > next) {                     // 한 주기 넘게 밀림 → 기록하고 지금부터 다시 맞춤
			g_late++;
			next = done + period;
		}
	}

	g_run.store(0);
	return 0;
}

static int start(int argc, char *argv[])
{
	if (g_run.load() != 0) { PX4_WARN("shadow already running"); return 1; }
	if (flight_running() || svc_running()) { PX4_ERR("flight plan or svc is running: stop it first"); return 1; }
	sepb_shadow_select(SEPB_SEG_BENCH);
	g_period_ms = 1000;
	g_extra = false;
	g_prio = SCHED_PRIORITY_DEFAULT - 30;     // 로그 기록 작업·작업 큐보다 낮게
	for (int i = 3; i < argc; i++) {
		if (!strcmp(argv[i], "-p") && i + 1 < argc) { g_period_ms = atoi(argv[++i]); }
		else if (!strcmp(argv[i], "-a")) { g_extra = true; }
		else if (!strcmp(argv[i], "-r") && i + 1 < argc) { g_prio = atoi(argv[++i]); }
		else { PX4_WARN("unknown option %s", argv[i]); return 1; }
	}
	if (g_period_ms < 5) { g_period_ms = 5; }
	if (!g_perf_tick) {
		g_perf_tick = perf_alloc(PC_ELAPSED, "sep_shadow: tick");
		g_perf_int = perf_alloc(PC_INTERVAL, "sep_shadow: interval");
	}
	perf_reset(g_perf_tick);
	perf_reset(g_perf_int);
	g_ticks = g_bad = g_err = g_alert = g_ran = g_extra_n = g_pass = g_late = 0;
	g_last_state = -1;
	g_last_p = NAN;
	g_run.store(1);
	px4_task_t t = px4_task_spawn_cmd("sep_shadow", SCHED_DEFAULT, g_prio, 4096, task, nullptr);
	if (t < 0) { g_run.store(0); PX4_ERR("shadow: task spawn failed"); return 1; }
	PX4_INFO("shadow started: period %d ms, %s, priority %d, segment %u ticks (pass = %.1f s)", g_period_ms,
		 g_extra ? "gated + always-on TCN load" : "gated", g_prio, (unsigned)sepb_segment_ticks(),
		 g_period_ms * (double)sepb_segment_ticks() / 1000.0);
	return 0;
}

static void status()
{
	const int s = g_run.load();
	const double el = s ? (hrt_absolute_time() - g_t_start) / 1e6 : 0.0;
	PX4_INFO("shadow %s  period %d ms  %s  priority %d  elapsed %.0f s", s == 1 ? "running" : s == 2 ? "stopping" : "stopped",
		 g_period_ms, g_extra ? "gated+always-on" : "gated", g_prio, el);
	PX4_INFO("ticks %u  passes %u  differ %u  errors %u  late %u  alert ticks %u  gated TCN %u  extra TCN %u  last state %d p %.4f",
		 (unsigned)g_ticks, (unsigned)(g_ticks ? g_pass + 1 : 0), (unsigned)g_bad, (unsigned)g_err, (unsigned)g_late,
		 (unsigned)g_alert, (unsigned)g_ran, (unsigned)g_extra_n, g_last_state, (double)g_last_p);
	if (g_perf_tick) { perf_print_counter(g_perf_tick); perf_print_counter(g_perf_int); }
}

static int main(int argc, char *argv[])
{
	if (argc < 3) { PX4_INFO("usage: sep_core_bench shadow start [-p ms] [-a] [-r prio] | status | stop"); return 1; }
	if (!strcmp(argv[2], "start")) { return start(argc, argv); }
	if (!strcmp(argv[2], "status")) { status(); return 0; }
	if (!strcmp(argv[2], "stop")) {
		if (g_run.load() == 1) {
			g_run.store(2);
			for (int i = 0; i < 100 && g_run.load() != 0; i++) { px4_usleep(50000); }   // 최대 5 s
		}
		status();
		return 0;
	}
	PX4_WARN("unknown shadow command %s", argv[2]);
	return 1;
}
} // namespace shadow


/* ---------------- 비행 절차 ---------------- */
namespace flight
{
enum Phase : int8_t { PH_WAIT = 0, PH_A1 = 1, PH_B = 2, PH_C = 3, PH_A2 = 4, PH_DONE = 5, PH_N = 6 };
static const char *const PH_NAME[PH_N] = {"WAIT", "A1", "B", "C", "A2", "DONE"};
enum Action : int { ACT_NONE = 0, ACT_NOTIFY, ACT_HOLD, ACT_HOLD_RESUME, ACT_LAND, ACT_ARM };
static const char *const ACT_NAME[] = {"none", "notify", "hold", "hold-resume", "land", "arm"};
/* 동작 기록(uORB debug_value 의 value, 그 tick 에만 0 이 아님). 양수 = 한 일, 음수 = 하지 않은 까닭 */
enum Ev : int {
	EV_NONE = 0, EV_HOLD = 1, EV_LAND = 2, EV_RESUME = 3, EV_NOTIFY = 4, EV_CLEAR = 5,
	EV_ARM = 6,                // 시동(ARM) 명령이 받아들여짐(지상 시험, 프로펠러 없음)
	EV_DISARM = 7,             // 우리가 건 시동을 끔
	EV_SKIP_NOT_FLYING = -1,   // 무장·비행 중이 아님
	EV_SKIP_FAILSAFE = -2,     // PX4 failsafe 가 이미 동작 중
	EV_SKIP_MODE = -3,         // 지금 모드에서는 하지 않음(임무·Position·Hold 에서만)
	EV_SKIP_PILOT = -4,        // Hold 뒤에 조종사·지상국이 모드를 바꿈 → 재개하지 않음
	EV_CMD_NOT_TAKEN = -5,     // 명령을 보냈지만 1 s 안에 모드·무장 상태가 바뀌지 않음(무장 전 점검에서 거부된 경우 포함)
	EV_SKIP_NOT_GROUND = -6    // 시동 명령은 땅에 있고 무장하지 않은 때에만
};

struct Stat { uint32_t ticks, differ, err, late, alert, ran, extra, us_max; uint64_t us_sum; hrt_abstime t_in, t_out; };
/* 동작 하나의 시각(11-18 단계 분리): t_rx = 입력이 MAVLink 수신부에서 uORB 로 나온 때(바깥 입력일 때), t_dec = 판정이 끝난 때,
   d_cmd·d_ack·d_vs = 판정 뒤 명령 발행·commander 수락(vehicle_command_ack)·무장 상태가 실린 vehicle_status 의 timestamp 까지 [us],
   lat_us = 판정 뒤 이 작업이 무장 상태를 본 때까지 */
struct Event { int8_t phase, code; uint16_t idx; uint32_t pass, lat_us; uint64_t t_rx, t_dec; int32_t d_cmd, d_ack, d_vs; };
static hrt_abstime g_t_cmd, g_t_ack, g_t_vs;   // 마지막 동작의 명령 발행·수락·상태 시각(0 = 없음)

static px4::atomic<int> g_run{0};             // 0 멈춤, 1 도는 중, 2 멈추라는 요청
static int g_action = ACT_NONE;
static int g_base_s = 90, g_period_ms = 1000, g_passes = 1, g_delay_s = 10, g_prio = 0;
static bool g_stress = false, g_ground = false;
static bool g_auto = false;                   // auto: 끝나면 결과를 SD 카드에 쓰고 스스로 멈춘다
static const char *g_result = "plan.txt";     // auto 가 쓰는 결과 파일 이름(feed 는 feed.txt)
/* 바깥 입력(-f): B 의 입력을 uORB debug_array(name "sep_in", MAVLink DEBUG_FLOAT_ARRAY)로 받는다 */
static bool g_feed = false;
static constexpr hrt_abstime FEED_WAIT_US = 300000000ULL;   // 입력이 이만큼 끊기면 B 를 끝낸다(5 분)
struct Feed { uint32_t got, same, ignored, lost, lat_max; uint64_t lat_sum; bool timeout; };
static Feed g_fd;
static volatile unsigned g_stack_used = 0;    // 작업이 끝날 때 잰 스택 사용량
static volatile int g_phase = PH_WAIT;
static volatile bool g_ended_early = false;
static Stat g_st[PH_N];
static Event g_ev[8];
static volatile uint32_t g_nev;
static volatile int g_last_state = -1;
static hrt_abstime g_t_start;

static const char *ev_name(int code)
{
	switch (code) {
	case EV_HOLD: return "hold";
	case EV_LAND: return "land";
	case EV_RESUME: return "resume mission";
	case EV_NOTIFY: return "notify";
	case EV_CLEAR: return "all clear";
	case EV_ARM: return "armed";
	case EV_DISARM: return "disarmed";
	case EV_SKIP_NOT_FLYING: return "skipped: not armed/flying";
	case EV_SKIP_FAILSAFE: return "skipped: failsafe active";
	case EV_SKIP_MODE: return "skipped: mode not eligible";
	case EV_SKIP_PILOT: return "skipped: mode changed by pilot";
	case EV_CMD_NOT_TAKEN: return "command sent, state did not change";
	case EV_SKIP_NOT_GROUND: return "skipped: arm only on the ground while disarmed";
	default: return "?";
	}
}

static int32_t rel(hrt_abstime t, hrt_abstime t0) { return t ? (int32_t)((int64_t)t - (int64_t)t0) : -1; }

static void add_event(int phase, int code, uint32_t idx, uint32_t pass, uint32_t lat_us, hrt_abstime t_rx, hrt_abstime t_dec)
{
	if (g_nev < sizeof(g_ev) / sizeof(g_ev[0])) {
		g_ev[g_nev] = Event{(int8_t)phase, (int8_t)code, (uint16_t)idx, pass, lat_us, t_rx, t_dec,
				    rel(g_t_cmd, t_dec), rel(g_t_ack, t_dec), rel(g_t_vs, t_dec)};
	}

	g_t_cmd = g_t_ack = g_t_vs = 0;                   // 명령이 없는 동작(예: 이미 꺼진 시동)에 앞 값이 남지 않게

	g_nev = g_nev + 1;
}

static hrt_abstime send(uORB::Publication<vehicle_command_s> &pub, const vehicle_status_s &vs, uint32_t command, float p1)
{
	vehicle_command_s c{};
	c.command = command;
	c.param1 = p1;
	c.param2 = c.param3 = c.param4 = c.param7 = NAN;
	c.param5 = c.param6 = (double)NAN;
	c.target_system = vs.system_id;
	c.target_component = vs.component_id;
	c.source_system = vs.system_id;
	c.source_component = vs.component_id;
	c.from_external = false;
	c.timestamp = hrt_absolute_time();
	pub.publish(c);
	return c.timestamp;
}

/* 모드가 want(또는 alt)로 바뀔 때까지 최대 1 s. 걸린 시간(us)을 돌려준다 */
static bool wait_nav(uORB::Subscription &sub, uint8_t want, uint8_t alt, uint32_t &lat_us)
{
	const hrt_abstime t0 = hrt_absolute_time();

	while (hrt_elapsed_time(&t0) < 1000000ULL) {
		vehicle_status_s s{};

		if (sub.copy(&s) && (s.nav_state == want || s.nav_state == alt)) {
			lat_us = (uint32_t)hrt_elapsed_time(&t0);
			return true;
		}

		px4_usleep(5000);
	}

	lat_us = 1000000;
	return false;
}

/* 무장 상태가 want 가 될 때까지 최대 1 s. vehicle_status 가 새로 나올 때마다 깨어나므로(폴링 없음) 걸린 시간(us)이 그대로 나온다.
   t0 = 명령을 보내기 직전(판정이 끝난 때) */
static bool wait_arming(uint8_t want, hrt_abstime t0, uint32_t &lat_us, uORB::Subscription *ack = nullptr, uint32_t command = 0)
{
	uORB::SubscriptionBlocking<vehicle_status_s> sub{ORB_ID(vehicle_status)};
	vehicle_status_s s{};
	auto take_ack = [&]() {                       // commander 의 수락(결과 ACCEPTED 인 같은 명령)
		vehicle_command_ack_s a{};

		while (ack && ack->update(&a)) {
			if (a.command == command && a.result == vehicle_command_ack_s::VEHICLE_CMD_RESULT_ACCEPTED && !g_t_ack) { g_t_ack = a.timestamp; }
		}
	};

	if (sub.copy(&s) && s.arming_state == want) {
		lat_us = (uint32_t)hrt_elapsed_time(&t0);
		g_t_vs = s.timestamp;
		take_ack();
		return true;
	}

	while (hrt_elapsed_time(&t0) < 1000000ULL) {
		const bool upd = sub.updateBlocking(s, 50000);
		take_ack();

		if (upd && s.arming_state == want) {
			lat_us = (uint32_t)hrt_elapsed_time(&t0);
			g_t_vs = s.timestamp;
			px4_usleep(20000);                         // 수락이 상태보다 늦게 나올 수 있어 잠깐 더 본다(시간에는 들어가지 않음)
			take_ack();
			return true;
		}
	}

	lat_us = 1000000;
	return false;
}

struct Ctx {
	uORB::Publication<vehicle_command_s> &cmd = g_pub_cmd;
	uORB::Subscription status{ORB_ID(vehicle_status)};
	uORB::Subscription land{ORB_ID(vehicle_land_detected)};
	uORB::Subscription ack{ORB_ID(vehicle_command_ack)};
	orb_advert_t mlog{nullptr};
	vehicle_status_s vs{};
	bool have_vs{false}, flying{false}, landed{false};
	bool held{false};            // 우리가 Hold 로 바꿨고 아직 풀리지 않음
	bool armed_by_us{false};     // 우리가 시동을 걸었고 아직 끄지 않음
	uint8_t prev_nav{0};         // Hold 로 바꾸기 전 모드

	void poll()
	{
		vehicle_land_detected_s ld{};
		have_vs = status.copy(&vs);
		const bool have_ld = land.copy(&ld);
		landed = have_ld && ld.landed;
		flying = have_vs && have_ld && vs.arming_state == vehicle_status_s::ARMING_STATE_ARMED && !ld.landed;
	}

	bool may_act() const { return have_vs && vs.arming_state == vehicle_status_s::ARMING_STATE_ARMED && (g_ground || flying); }

	/* 시동(지상 시험 전용, 프로펠러 없음): 땅에 있고 무장하지 않은 때에만 보통의 ARM 명령을 보낸다(강제 아님 → 무장 전 점검 적용) */
	int arm(hrt_abstime t_decision, uint32_t &lat_us)
	{
		if (!g_ground || !have_vs || !landed || vs.arming_state == vehicle_status_s::ARMING_STATE_ARMED) { return EV_SKIP_NOT_GROUND; }

		vehicle_command_ack_s a{};

		while (ack.update(&a)) {}                      // 앞서 나온 수락은 버린다
		g_t_ack = g_t_vs = 0;
		g_t_cmd = send(cmd, vs, vehicle_command_s::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
		armed_by_us = wait_arming(vehicle_status_s::ARMING_STATE_ARMED, t_decision, lat_us, &ack,
					  vehicle_command_s::VEHICLE_CMD_COMPONENT_ARM_DISARM);
		return armed_by_us ? EV_ARM : EV_CMD_NOT_TAKEN;
	}

	/* 우리가 건 시동만, 아직 땅에 있을 때만 끈다(강제 아님 → 비행 중이면 PX4 가 거부) */
	int disarm(hrt_abstime t_decision, uint32_t &lat_us)
	{
		const bool ours = armed_by_us;
		armed_by_us = false;

		if (!ours || !have_vs || !landed || vs.arming_state != vehicle_status_s::ARMING_STATE_ARMED) { return EV_CLEAR; }

		vehicle_command_ack_s a{};

		while (ack.update(&a)) {}
		g_t_ack = g_t_vs = 0;
		g_t_cmd = send(cmd, vs, vehicle_command_s::VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0f);
		return wait_arming(vehicle_status_s::ARMING_STATE_DISARMED, t_decision, lat_us, &ack,
				   vehicle_command_s::VEHICLE_CMD_COMPONENT_ARM_DISARM) ? EV_DISARM : EV_CMD_NOT_TAKEN;
	}

	int on_alert(uint32_t idx, hrt_abstime t_decision, uint32_t &lat_us)
	{
		if (g_action == ACT_NONE) { return EV_NONE; }

		if (g_action == ACT_ARM) {                                         // 시간을 재므로 알림 글은 명령 뒤에
			const int r = arm(t_decision, lat_us);
			mavlink_log_critical(&mlog, "SEP alert (replay tick %u)", (unsigned)idx);
			return r;
		}

		mavlink_log_critical(&mlog, "SEP alert (replay tick %u)", (unsigned)idx);

		if (g_action == ACT_NOTIFY) { return EV_NOTIFY; }

		if (!may_act()) { return EV_SKIP_NOT_FLYING; }

		if (vs.failsafe) { return EV_SKIP_FAILSAFE; }

		const uint8_t nav = vs.nav_state;

		if (nav != vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION && nav != vehicle_status_s::NAVIGATION_STATE_POSCTL
		    && nav != vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER) { return EV_SKIP_MODE; }

		if (g_action == ACT_LAND) {
			send(cmd, vs, vehicle_command_s::VEHICLE_CMD_NAV_LAND, NAN);
			return wait_nav(status, vehicle_status_s::NAVIGATION_STATE_AUTO_LAND, vehicle_status_s::NAVIGATION_STATE_DESCEND,
					lat_us) ? EV_LAND : EV_CMD_NOT_TAKEN;
		}

		prev_nav = nav;

		if (nav == vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER) {     // 이미 Hold: 명령 없이 기록만
			held = true;
			return EV_HOLD;
		}

		send(cmd, vs, vehicle_command_s::VEHICLE_CMD_SET_NAV_STATE, (float)vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER);
		held = wait_nav(status, vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER, vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER, lat_us);
		return held ? EV_HOLD : EV_CMD_NOT_TAKEN;
	}

	int on_clear(uint32_t idx, hrt_abstime t_decision, uint32_t &lat_us)
	{
		if (g_action == ACT_NONE) { return EV_NONE; }

		if (g_action == ACT_ARM) {
			const int r = disarm(t_decision, lat_us);
			mavlink_log_info(&mlog, "SEP all clear (replay tick %u)", (unsigned)idx);
			return r;
		}

		mavlink_log_info(&mlog, "SEP all clear (replay tick %u)", (unsigned)idx);

		const bool was_held = held;
		held = false;

		if (g_action != ACT_HOLD_RESUME || !was_held || prev_nav != vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION) {
			return EV_CLEAR;                                               // 재개는 임무에서 Hold 로 바꾼 때만. 나머지는 조종사에게
		}

		if (!may_act()) { return EV_SKIP_NOT_FLYING; }

		if (vs.failsafe) { return EV_SKIP_FAILSAFE; }

		if (vs.nav_state != vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER
		    || vs.nav_state_user_intention != vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER) { return EV_SKIP_PILOT; }

		send(cmd, vs, vehicle_command_s::VEHICLE_CMD_SET_NAV_STATE, (float)vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION);
		return wait_nav(status, vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION, vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION,
				lat_us) ? EV_RESUME : EV_CMD_NOT_TAKEN;
	}
};

static void status();

static hrt_abstime period_us(int ph)
{
	return ph == PH_B ? (hrt_abstime)g_period_ms * 1000ULL : ph == PH_C ? 20000ULL : ph == PH_WAIT ? 200000ULL : 1000000ULL;
}

static int next_phase(int ph)
{
	switch (ph) {
	case PH_WAIT: return g_base_s > 0 ? PH_A1 : PH_B;

	case PH_A1: return PH_B;

	case PH_B: return g_base_s > 0 ? (g_stress ? PH_C : PH_A2) : PH_DONE;

	case PH_C: return PH_A2;

	default: return PH_DONE;
	}
}

static int task(int argc, char *argv[])
{
	auto &pub_kv = g_pub_kv;
	auto &pub_vect = g_pub_vect;
	auto &pub_val = g_pub_val;
	Ctx c;
	pub_kv.advertise();                        // 로그 기록 작업이 첫 tick 전에 주제를 잡도록 미리 알린다(안 하면 첫 한두 tick 이 로그에서 빠짐)
	pub_vect.advertise();

	uORB::SubscriptionBlocking<debug_array_s> feed_sub{ORB_ID(debug_array)};
	static debug_array_s in;                   // 받은 입력(스택을 아끼려 정적)
	hrt_abstime t_last_in = 0;                 // 마지막으로 입력을 처리한 때(B 에 들어간 때부터)

	int ph = PH_WAIT;
	int prev_state = 0;
	hrt_abstime t_air = 0;                     // 공중 조건이 이어지기 시작한 때(0 = 아님)
	g_t_start = hrt_absolute_time();
	g_st[PH_WAIT].t_in = g_t_start;
	hrt_abstime next = g_t_start;
	const hrt_abstime base_us = (hrt_abstime)g_base_s * 1000000ULL;

	auto enter = [&](int to, hrt_abstime now) {
		g_st[ph].t_out = now;
		ph = to;
		g_phase = to;
		g_st[ph].t_in = now;
		prev_state = 0;

		if (to == PH_B || to == PH_C) {
			sepb_shadow_select(to == PH_B ? SEPB_SEG_DEMO : SEPB_SEG_BENCH);

			if (sepb_shadow_reset() != 0) {
				PX4_ERR("flight: restore failed");
				g_st[ph].err++;
			}
		}

		next = now + period_us(to);
		PX4_INFO("flight: phase %s", PH_NAME[to]);

		if (to == PH_B && g_action == ACT_ARM) {
			mavlink_log_critical(&c.mlog, "SEP bench: vehicle will ARM in this phase, propellers must be off");
		}

		if (to == PH_B && g_feed) {               // 보내는 쪽이 이 글을 보고 tick 0 부터 보낸다
			while (feed_sub.update(&in)) {}        // B 전에 온 것은 버린다

			t_last_in = now;
			mavlink_log_info(&c.mlog, "SEP feed: ready");
		}
	};

	while (g_run.load() == 1) {
		hrt_abstime now = hrt_absolute_time();
		const bool fed = g_feed && ph == PH_B;     // 이 단계의 입력은 바깥에서 온다
		bool have_in = false;

		if (fed) {                                 // 입력이 올 때까지(최대 1 s) 잔다. 주기는 보내는 쪽이 정한다
			have_in = feed_sub.updateBlocking(in, 1000000) && !strncmp(in.name, "sep_in", sizeof(in.name));
			now = hrt_absolute_time();

		} else if (next > now) {
			px4_usleep((useconds_t)(next - now));
			now = hrt_absolute_time();
		}

		c.poll();
		int ev = EV_NONE;
		const hrt_abstime in_phase = now - g_st[ph].t_in;
		const bool ticking = (ph == PH_B || ph == PH_C);

		if (ph != PH_WAIT && ph != PH_DONE && !g_ground && !c.flying) {  // 착륙·무장 해제 → 남은 단계는 하지 않음
			g_ended_early = true;
			enter(PH_DONE, now);

		} else if (ph == PH_WAIT) {
			if (g_ground) {
				enter(next_phase(ph), now);

			} else if (c.flying) {
				if (!t_air) { t_air = now; }

				if (now - t_air >= (hrt_abstime)g_delay_s * 1000000ULL) { enter(next_phase(ph), now); }

			} else {
				t_air = 0;
			}

		} else if ((ph == PH_A1 || ph == PH_A2 || ph == PH_C) && in_phase >= base_us) {
			enter(next_phase(ph), now);

		} else if (ticking) {
			Stat &s = g_st[ph];
			const hrt_abstime t0 = hrt_absolute_time();
			sepb_shadow_out_t o{};
			int r = -9;                                // -9 = 이번에는 처리한 tick 없음(바깥 입력을 기다리는 중)

			if (!fed) {
				r = sepb_shadow_step(ph == PH_C ? 1 : 0, &o);

			} else if (have_in) {                      // double 64비트 = 22 + 21 + 21 비트 정수 셋(float 로 정확히 실림)
				const uint64_t bits = (uint64_t)(uint32_t)in.data[0] | ((uint64_t)(uint32_t)in.data[1] << 22)
						      | ((uint64_t)(uint32_t)in.data[2] << 43);
				double x;
				memcpy(&x, &bits, sizeof(x));
				int same = 0;
				r = sepb_feed_step(in.id, x, &o, &same);

				if (r == -3) {                         // 차례가 아닌 번호
					r = -9;

					if (sepb_shadow_next() == 0) {
						g_fd.ignored++;                // 아직 시작 전: tick 0 을 기다린다

					} else {
						g_fd.lost++;                   // 중간에 빠짐: 처음부터 다시(tick 0 을 기다림)
						sepb_shadow_reset();
						prev_state = 0;
					}

				} else {
					g_fd.got++;
					g_fd.same += (uint32_t)same;
					t_last_in = now;
				}
			}

			const uint32_t us = (uint32_t)hrt_elapsed_time(&t0);

			if (r != -9) {
				s.ticks++;
				s.us_sum += us;

				if (us > s.us_max) { s.us_max = us; }

				if (r < 0) { s.err++; } else if (r > 0) { s.differ++; }
			}

			if (r >= 0) {
				s.alert += (o.state == 2);
				s.ran += o.ran;
				s.extra += o.extra_ran;
				g_last_state = o.state;

				debug_key_value_s m{};                                 // 판정 시각 = 이 메시지의 timestamp
				m.timestamp = hrt_absolute_time();
				strncpy(m.key, "sep_state", sizeof(m.key) - 1);
				m.value = (float)o.state;
				pub_kv.publish(m);

				if (fed) {                             // 수신(MAVLink 수신부가 uORB 로 낸 때) → 판정이 끝난 때
					const uint32_t lat = (uint32_t)(m.timestamp - in.timestamp);
					g_fd.lat_sum += lat;

					if (lat > g_fd.lat_max) { g_fd.lat_max = lat; }
				}

				debug_vect_s v{};                                      // 재생한 입력·상태·TCN 점수(돌지 않은 tick 은 -1)
				v.timestamp = m.timestamp;
				strncpy(v.name, "sep_tick", sizeof(v.name) - 1);
				v.x = o.x;
				v.y = (float)o.state;
				v.z = o.ran ? o.p : -1.0f;
				pub_vect.publish(v);

				if (ph == PH_B) {
					uint32_t lat_us = 0;

					if (o.state == 2 && prev_state != 2) {
						ev = c.on_alert(o.idx, m.timestamp, lat_us);          // m.timestamp = 판정이 끝난 때

					} else if (o.state != 2 && prev_state == 2) {
						ev = c.on_clear(o.idx, m.timestamp, lat_us);
					}

					if (ev != EV_NONE) { add_event(ph, ev, o.idx, o.pass, lat_us, fed ? in.timestamp : 0, m.timestamp); }
				}

				prev_state = o.state;
			}

			next += period_us(ph);
			const hrt_abstime done = hrt_absolute_time();

			if (fed) {                                                 // 주기는 보내는 쪽이 정한다: 늦음을 세지 않는다
				next = done;

			} else if (done > next) {                                  // 한 주기 넘게 밀림(모드 확인을 기다린 tick 은 세지 않음)
				if (ev == EV_NONE) { s.late++; }

				next = done + period_us(ph);
			}

			if (ph == PH_B && r >= 0 && o.idx + 1 >= sepb_shadow_ticks() && (fed || (int)o.pass + 1 >= g_passes)) {
				enter(next_phase(ph), hrt_absolute_time());

			} else if (fed && done - t_last_in > FEED_WAIT_US) {        // 입력이 오지 않음 → 남은 단계로
				g_fd.timeout = true;
				mavlink_log_critical(&c.mlog, "SEP feed: no input, giving up");
				enter(next_phase(ph), done);
			}
		}

		if (next <= now) { next = now + period_us(ph); }             // 쉬는 단계: 다음 깨어날 때(재생 단계는 위에서 이미 앞으로 감)

		debug_value_s d{};                                             // 단계 표시(쉬는 단계 1 Hz, 재생 단계는 tick 마다) + 동작 기록
		d.timestamp = hrt_absolute_time();
		d.ind = (int8_t)ph;
		d.value = (float)ev;
		pub_val.publish(d);

		if (g_auto && ph == PH_DONE) { break; }                        // auto: 끝났으면 결과를 쓰고 멈춘다
	}

	g_st[ph].t_out = hrt_absolute_time();
	g_stack_used = stack_used();

	if (g_auto) {
		char path[96];
		snprintf(path, sizeof(path), "%s/%s", g_dir, g_result);
		g_out = fopen(path, "w");
		g_run.store(2);                                                // status 가 'stopping' 으로 적음
		status();

		if (g_out) { fclose(g_out); g_out = nullptr; }

		mavlink_log_info(&c.mlog, "SEP bench finished, results in %s", g_dir);
		g_auto = false;
	}

	g_run.store(0);
	return 0;
}

static void status()
{
	const int run = g_run.load();
	out("flight %s  phase %s%s  action %s  baseline %d s  B: demo x%d at %d ms  C %s  take-off delay %d s%s  priority %d  last state %d",
	    run == 1 ? "running" : run == 2 ? "stopping" : "stopped", PH_NAME[g_phase], g_ended_early ? " (ended early: landed/disarmed)" : "",
	    ACT_NAME[g_action], g_base_s, g_passes, g_period_ms, g_stress ? "on" : "off", g_delay_s, g_ground ? "  GROUND TEST" : "", g_prio,
	    g_last_state);

	for (int p = PH_A1; p <= PH_A2; p++) {
		const Stat &s = g_st[p];

		if (!s.t_in) { continue; }

		const hrt_abstime end = s.t_out ? s.t_out : hrt_absolute_time();
		out("  %-2s %6.1f s  ticks %u  differ %u  errors %u  late %u  alert ticks %u  gated TCN %u  extra TCN %u  tick mean %.0f us max %u us",
		    PH_NAME[p], (double)(end - s.t_in) / 1e6, (unsigned)s.ticks, (unsigned)s.differ, (unsigned)s.err, (unsigned)s.late,
		    (unsigned)s.alert, (unsigned)s.ran, (unsigned)s.extra, s.ticks ? (double)s.us_sum / s.ticks : 0.0, (unsigned)s.us_max);
	}

	if (g_feed) {                                       // 줄을 짧게(콘솔·MAVLink 셸이 긴 줄을 자름)
		out("  input ticks %u same %u ignored %u lost %u%s", (unsigned)g_fd.got, (unsigned)g_fd.same, (unsigned)g_fd.ignored,
		    (unsigned)g_fd.lost, g_fd.timeout ? " TIMEOUT" : "");
		out("  input rx->decision mean %.0f us max %u us", g_fd.got ? (double)g_fd.lat_sum / g_fd.got : 0.0, (unsigned)g_fd.lat_max);
	}

	const uint32_t cap = sizeof(g_ev) / sizeof(g_ev[0]);
	const uint32_t n = g_nev < cap ? (uint32_t)g_nev : cap;

	for (uint32_t i = 0; i < n; i++) {
		const Event &e = g_ev[i];
		out("  event %u: phase %s pass %u tick %u code %d (%s), state change %.2f ms after the decision", (unsigned)i, PH_NAME[e.phase],
		    (unsigned)e.pass, (unsigned)e.idx, (int)e.code, ev_name(e.code), (double)e.lat_us / 1000.0);
		out("  event %u us rx %llu dec %llu cmd %ld ack %ld status %ld seen %lu", (unsigned)i, (unsigned long long)e.t_rx,
		    (unsigned long long)e.t_dec, (long)e.d_cmd, (long)e.d_ack, (long)e.d_vs, (unsigned long)e.lat_us);
	}

	if (g_nev > n) { out("  (%u more events not kept)", (unsigned)(g_nev - n)); }

	if (g_stack_used) { out("  task stack used %u of 7000 B", g_stack_used); }
}

static int start(int argc, char *argv[], bool automatic = false)
{
	if (g_run.load() != 0) { PX4_WARN("flight already running"); return 1; }

	if (shadow::g_run.load() != 0 || svc_running()) { PX4_ERR("shadow or svc is running: stop it first"); return 1; }

	g_action = ACT_NONE;
	g_base_s = 90;
	g_period_ms = 1000;
	g_passes = 1;
	g_delay_s = 10;
	g_stress = false;
	g_ground = false;
	g_feed = false;
	g_prio = SCHED_PRIORITY_DEFAULT - 30;

	for (int i = 3; i < argc; i++) {
		if (!strcmp(argv[i], "-x") && i + 1 < argc) {
			const char *a = argv[++i];
			int k = -1;

			for (int j = 0; j <= ACT_ARM; j++) { if (!strcmp(a, ACT_NAME[j])) { k = j; } }

			if (k < 0) { PX4_WARN("unknown action %s (none|notify|hold|hold-resume|land|arm)", a); return 1; }

			g_action = k;

		} else if (!strcmp(argv[i], "-t") && i + 1 < argc) { g_base_s = atoi(argv[++i]); }
		else if (!strcmp(argv[i], "-p") && i + 1 < argc) { g_period_ms = atoi(argv[++i]); }
		else if (!strcmp(argv[i], "-n") && i + 1 < argc) { g_passes = atoi(argv[++i]); }
		else if (!strcmp(argv[i], "-d") && i + 1 < argc) { g_delay_s = atoi(argv[++i]); }
		else if (!strcmp(argv[i], "-r") && i + 1 < argc) { g_prio = atoi(argv[++i]); }
		else if (!strcmp(argv[i], "-c")) { g_stress = true; }
		else if (!strcmp(argv[i], "-g")) { g_ground = true; }
		else if (!strcmp(argv[i], "-f")) { g_feed = true; }
		else { PX4_WARN("unknown option %s", argv[i]); return 1; }
	}

	if (g_base_s < 0) { g_base_s = 0; }

	if (g_period_ms < 100) { g_period_ms = 100; }   // B 는 모드 확인을 기다릴 수 있으므로 너무 빠르게 하지 않는다

	if (g_passes < 1) { g_passes = 1; }

	if (g_delay_s < 0) { g_delay_s = 0; }

	if (g_action == ACT_ARM && !g_ground) {      // 시동 명령은 지상 시험에서만(프로펠러 없음)
		PX4_ERR("action 'arm' is a ground test: add -g, and remove the propellers");
		return 1;
	}

	if (g_action == ACT_ARM) { PX4_WARN("the vehicle will ARM at the replayed alert: propellers must be removed"); }

	if (g_feed) { g_passes = 1; }                // 바깥 입력은 구간 한 번

	memset(g_st, 0, sizeof(g_st));
	memset(g_ev, 0, sizeof(g_ev));
	memset(&g_fd, 0, sizeof(g_fd));
	g_nev = 0;
	g_phase = PH_WAIT;
	g_ended_early = false;
	g_last_state = -1;
	g_stack_used = 0;
	g_auto = automatic;

	if (!automatic) { g_result = "plan.txt"; }

	g_run.store(1);
	px4_task_t t = px4_task_spawn_cmd("sep_flight", SCHED_DEFAULT, g_prio, 7000, task, nullptr);

	if (t < 0) { g_run.store(0); g_auto = false; PX4_ERR("flight: task spawn failed"); return 1; }

	const int total = (g_base_s > 0 ? g_base_s * (g_stress ? 3 : 2) : 0) + (int)((double)g_passes * sepb_demo_ticks() * g_period_ms / 1000.0);
	PX4_INFO("flight plan started: %sB (demo segment x%d)%s, about %d s after %s. action on alert: %s", g_base_s > 0 ? "A1, " : "", g_passes,
		 g_base_s > 0 ? (g_stress ? ", C, A2" : ", A2") : "", total, g_ground ? "now (ground test)" : "take-off", ACT_NAME[g_action]);

	if (g_feed) { PX4_INFO("B takes its input from MAVLink (DEBUG_FLOAT_ARRAY sep_in): the sender sets its pace"); }

	return 0;
}

static int main(int argc, char *argv[])
{
	if (argc < 3) {
		PX4_INFO("usage: sep_core_bench flight start [-x none|notify|hold|hold-resume|land|arm] [-t s] [-p ms] [-n passes] [-d s] [-c] [-g] [-f] [-r prio]"
			 " | status | stop");
		return 1;
	}

	if (!strcmp(argv[2], "start")) { return start(argc, argv); }

	if (!strcmp(argv[2], "status")) { status(); return 0; }

	if (!strcmp(argv[2], "stop")) {
		if (g_run.load() == 1) {
			g_run.store(2);

			for (int i = 0; i < 100 && g_run.load() != 0; i++) { px4_usleep(50000); }   // 최대 5 s
		}

		status();
		return 0;
	}

	PX4_WARN("unknown flight command %s", argv[2]);
	return 1;
}
} // namespace flight

static bool flight_running() { return flight::g_run.load() != 0; }

/* 판정 확인 + 처리 시간. 줄마다 out() 으로(콘솔, auto 에서는 SD 카드 파일에도) */
static int run_bench(int reps)
{
	double worst = 0.0;
	int bad = sepb_verify(log_line, &worst);
	double dtcn = sepb_verify_tcn();
	out("verify: %d of %u ticks differ, worst |dp| %.3g, tcn window |dp| %.3g, detector state %u B",
	    bad, (unsigned)sepb_segment_ticks(), worst, dtcn, (unsigned)sepb_state_bytes());

	if (bad != 0 || !(dtcn < 1e-5)) {
		out("verification FAILED -- timing not run");
		return 1;
	}

	out("verification passed");

	const bool dwt = dwt_start();
	const double per_us = dwt ? CPU_MHZ : 1.0;  // DWT 가 안 되면 hrt(µs)로
	out("timer: %s, reps %d (each rep = %u ticks + 1 TCN call; samples = 1 day of 2-s samples)",
	    dwt ? "DWT CYCCNT @ 480 MHz" : "hrt (us)", reps, (unsigned)sepb_segment_ticks());

	static sepb_timing_t t;
	sepb_time(dwt ? cyc_dwt : cyc_hrt, reps, &t);
	pr("tick_all", t.tick_all, per_us);
	pr("tick_tcn", t.tick_tcn, per_us);
	pr("tick_no_tcn", t.tick_no_tcn, per_us);
	pr("tick_bg_update", t.tick_bg_update, per_us);
	pr("tcn_call", t.tcn_call, per_us);
	pr("sample_push", t.sample_push, per_us);
	pr("sample_tick", t.sample_tick, per_us);

	hrt_abstime h0 = hrt_absolute_time();          // TCN 한 번을 hrt 로도(사이클 환산 확인용)
	sepb_verify_tcn();
	out("tcn_call (hrt cross-check) %llu us", (unsigned long long)(hrt_absolute_time() - h0));
	const unsigned su = stack_used();

	if (su) { out("command stack used %u of 8192 B", su); }

	return 0;
}

/* ---------------- 한 번에 다 재고 SD 카드에 남기기 ---------------- */
namespace autorun
{
static constexpr int32_t NEED_MODE = 2;            // SDLOG_MODE: 부팅부터 꺼질 때까지 기록(무장·해제와 무관하게 한 파일)
static constexpr int32_t NEED_BITS = 16 | 32;      // SDLOG_PROFILE: +16 고속(HIGH_RATE, 제어 주제를 매 주기) + 32 디버그(sep_state, 단계 표시).
                                                   // 11-14 판은 +4 를 썼는데 PX4 v1.16 에서 +4 는 THERMAL_CALIBRATION 이다(11-17 보드 로그에서 발견: 제어 주제가 약 20 ms 간격으로만 남음)

static void base_dir(char *b, size_t n) { snprintf(b, n, "%s/sep", PX4_STORAGEDIR); }

static bool make_run_dir()
{
	char base[40];
	base_dir(base, sizeof(base));
	mkdir(base, S_IRWXU | S_IRWXG | S_IRWXO);

	for (int n = 0; n < 1000; n++) {
		struct stat st;
		snprintf(g_dir, sizeof(g_dir), "%s/run%03d", base, n);

		if (stat(g_dir, &st) != 0) { return mkdir(g_dir, S_IRWXU | S_IRWXG | S_IRWXO) == 0; }
	}

	return false;
}

/* 로그 파라미터를 맞춘다. 바꿨으면 changed = true(재부팅해야 적용). 처음 바꿀 때의 값은 sep/params_before.txt 에 남긴다 */
static constexpr int32_t BIT_DEBUG = 32;          // 디버그 주제만(서비스·바깥 입력: 단계 표시, 고속 기록은 PC 가 e2 앞뒤로 켜고 끔)

static int logging_params(bool &changed, int32_t need_bits = NEED_BITS)
{
	changed = false;
	const param_t pm = param_find("SDLOG_MODE"), pp = param_find("SDLOG_PROFILE");

	if (pm == PARAM_INVALID || pp == PARAM_INVALID) { PX4_ERR("SDLOG parameters not found"); return 1; }

	int32_t mode = 0, prof = 0;
	param_get(pm, &mode);
	param_get(pp, &prof);

	if (mode == NEED_MODE && (prof & need_bits) == need_bits) { return 0; }

	char base[40], path[72];
	base_dir(base, sizeof(base));
	mkdir(base, S_IRWXU | S_IRWXG | S_IRWXO);
	snprintf(path, sizeof(path), "%s/params_before.txt", base);
	struct stat st;

	if (stat(path, &st) != 0) {
		FILE *f = fopen(path, "w");

		if (!f) { PX4_ERR("cannot write %s (is the SD card in?)", path); return 1; }

		fprintf(f, "%d %d\n", (int)mode, (int)prof);
		fclose(f);
	}

	int32_t m2 = NEED_MODE, p2 = prof | need_bits;
	param_set(pm, &m2);
	param_set(pp, &p2);
	PX4_WARN("logging parameters changed: SDLOG_MODE %d -> %d, SDLOG_PROFILE %d -> %d (old values in %s)", (int)mode, (int)m2, (int)prof,
		 (int)p2, path);
	changed = true;
	return 0;
}

static int restore()
{
	char base[40], path[72];
	base_dir(base, sizeof(base));
	snprintf(path, sizeof(path), "%s/params_before.txt", base);
	FILE *f = fopen(path, "r");
	int mode = 0, prof = 0;

	if (!f || fscanf(f, "%d %d", &mode, &prof) != 2) {
		if (f) { fclose(f); }

		PX4_ERR("no saved values in %s", path);
		return 1;
	}

	fclose(f);
	int32_t m = mode, p = prof;
	param_set(param_find("SDLOG_MODE"), &m);
	param_set(param_find("SDLOG_PROFILE"), &p);
	unlink(path);
	PX4_INFO("restored SDLOG_MODE %d, SDLOG_PROFILE %d (applied after a reboot)", mode, prof);
	return 0;
}

static int main(int argc, char *argv[])
{
	if (argc > 2 && !strcmp(argv[2], "restore")) { return restore(); }

	if (shadow::g_run.load() != 0 || flight_running() || svc_running()) {
		PX4_ERR("shadow or flight plan is running: 'sep_core_bench shadow stop' / 'flight stop' first");
		return 1;
	}

	bool arm = false;
	int base_s = 600;

	for (int i = 2; i < argc; i++) {
		if (!strcmp(argv[i], "arm")) { arm = true; }
		else if (!strcmp(argv[i], "-t") && i + 1 < argc) { base_s = atoi(argv[++i]); }
		else { PX4_INFO("usage: sep_core_bench auto [arm] [-t baseline s (default 600)] | auto restore"); return 1; }
	}

	if (base_s < 1) { base_s = 1; }

	bool changed = false;

	if (logging_params(changed) != 0) { return 1; }

	if (changed) {
		PX4_WARN("reboot the board now, then run the same command again");
		return 0;
	}

	if (!make_run_dir()) { PX4_ERR("cannot create a run folder under %s/sep (is the SD card in?)", PX4_STORAGEDIR); return 1; }

	char path[96];
	snprintf(path, sizeof(path), "%s/bench.txt", g_dir);
	g_out = fopen(path, "w");
	out("sep_core_bench auto%s: baseline %d s, results in %s (firmware version and board are in the ulog header)", arm ? " arm" : "", base_s, g_dir);
	const int r = run_bench(10);

	if (g_out) { fclose(g_out); g_out = nullptr; }

	if (r != 0) { return 1; }

	/* 비행 절차를 지상에서: A1 → B(1 s 에 tick 하나, 192 s) → C(부하) → A2. 끝나면 작업이 plan.txt 를 쓰고 멈춘다 */
	char t[12];
	snprintf(t, sizeof(t), "%d", base_s);
	char a0[] = "sep_core_bench", a1[] = "flight", a2[] = "start", a3[] = "-g", a4[] = "-c", a5[] = "-t", a7[] = "-x", a8n[] = "notify", a8a[] = "arm";
	char *av[] = {a0, a1, a2, a3, a4, a5, t, a7, arm ? a8a : a8n, nullptr};
	flight::g_result = "plan.txt";
	return flight::start(9, av, true);
}

/* 바깥 입력으로 한 번: 지상에서 A1 → B(입력을 MAVLink 로 받음) → A2. 결과는 sep/runNNN/feed.txt */
static int feed(int argc, char *argv[])
{
	if (shadow::g_run.load() != 0 || flight_running() || svc_running()) {
		PX4_ERR("shadow or flight plan is running: 'sep_core_bench shadow stop' / 'flight stop' first");
		return 1;
	}

	bool arm = false;
	int base_s = 30;

	for (int i = 2; i < argc; i++) {
		if (!strcmp(argv[i], "arm")) { arm = true; }
		else if (!strcmp(argv[i], "-t") && i + 1 < argc) { base_s = atoi(argv[++i]); }
		else { PX4_INFO("usage: sep_core_bench feed [arm] [-t baseline s (default 30)]"); return 1; }
	}

	if (base_s < 1) { base_s = 1; }

	bool changed = false;

	if (logging_params(changed, BIT_DEBUG) != 0) { return 1; }

	if (changed) {
		PX4_WARN("reboot the board now, then run the same command again");
		return 0;
	}

	if (!make_run_dir()) { PX4_ERR("cannot create a run folder under %s/sep (is the SD card in?)", PX4_STORAGEDIR); return 1; }

	PX4_INFO("sep_core_bench feed%s: baseline %d s, results in %s/feed.txt", arm ? " arm" : "", base_s, g_dir);
	char t[12];
	snprintf(t, sizeof(t), "%d", base_s);
	char a0[] = "sep_core_bench", a1[] = "flight", a2[] = "start", a3[] = "-g", a4[] = "-f", a5[] = "-t", a7[] = "-x", a8n[] = "notify", a8a[] = "arm";
	char *av[] = {a0, a1, a2, a3, a4, a5, t, a7, arm ? a8a : a8n, nullptr};
	flight::g_result = "feed.txt";
	return flight::start(9, av, true);
}
} // namespace autorun

/* ---------------- 서비스 검출기: 바깥에서 받은 입력으로 평가 기간 전체를 판정(2026-11-18) ----------------
 * 'sep_core_bench svc start' 로 작업을 띄우면 PC(board_session.py)가 MAVLink DEBUG_FLOAT_ARRAY 로 명령과 입력을 보낸다.
 * PX4 의 MAVLink 수신부가 그것을 uORB debug_array 로 내고, 이 작업이 받아 처리한 뒤 debug_vect "sv_ack" 로 답한다
 * (PC 가 DEBUG_VECT 스트림 간격을 짧게 맞춘다). 보내고-기다리기 한 묶음씩이라 묶음이 빠지거나 겹쳐도 판정은 같다.
 *   sv_ctl  data[0] = 명령. 1 열기(data[1] 모드 0..4 / 8 올린 상태 / 9 올린 표, data[2] 입력 0 tick / 1 표본, data[3..5] tick 0 의 끝 시각,
 *           data[6] 상태 저장 간격(tick, 0 = 안 함), data[7] 올린 바이트 수, data[8..9] 올린 것의 CRC32 위·아래 16비트),
 *           2 이어가기(data[1] 폴더 번호: 재부팅 뒤 저장 상태에서), 3 닫기(요약을 쓰고 알림), 4 올림 버퍼 비우기, 5 지금 상태로 답만,
 *           6 대기 구간 표시(data[1] = debug_value ind, 0 = 끔; 답 z = 8). 파일 입력(data[2] = 2)은 data[10] 조각 사이 잠(us),
 *           data[11..13]·[14..16] 구간 [i0, i1) 표본 번호(정수 셋), data[17] 배속(0 = 최대), data[18] 경보 때 시동(1) — 11-19
 *   sv_up   data[0] 바이트 위치, data[1] 개수(≤ 56), data[2..] 바이트(0–255)
 *   sv_tk   data[0] 묶음 번호, data[1] 첫 tick 번호, data[2] 개수(≤ 11), tick 마다 5개: x(64비트를 22·21·21 비트로 나눈 정수 셋),
 *           기대 부호(상태 + 4 × TCN 실행, -1 = 없음), 기대 점수(float, 없으면 NaN)
 *   sv_sm   data[0] 묶음 번호, data[1] 개수(≤ 8), 표본마다 7개: 시각 ms(정수 셋), 값(정수 셋), IFC 플래그(-1/0/1)
 *   답      debug_vect "sv_ack": x = 다음에 받을 묶음 번호, y = 기대값과 다른 tick 수, z = 부호(0 처리, 1 열림, 2 이어감, 3 닫힘,
 *           4 올림, 음수 = 오류: -1 명령, -2 안 열림, -3 복구 실패, -4 시작 실패, -5 파일, -6 tick 번호 어긋남, -7 CRC). 열 때 y = 폴더 번호
 * 결과(PX4_STORAGEDIR/sep/svNNN/): out.bin(tick 마다 56 바이트, bench_logic.h sepb_rec_t), state.bin(이어가기용), summary.txt */
namespace svc
{
static constexpr uint32_t MAGIC = 0x31535653u;          // "SVS1"
static constexpr int NB = 32;                           // 사이클 히스토그램: floor(log2(cycles)) 칸

struct Sum {                                            // 통계(상태 파일에 같이 저장 → 재부팅 뒤에도 이어서 셈)
	uint64_t ticks, samples, tcn, gate, alert_ticks, episodes, cmp, bad_state, bad_ran, bad_p, dup, ooo;
	uint64_t cyc_tcn, cyc_no, cyc_e2e, cyc_s;
	uint32_t n_tcn, n_no, n_e2e, max_tcn, max_no, max_e2e, max_s, saves, restores, crc;
	uint64_t cyc_e2e_tcn, cyc_rd, wall_us;              // 파일 입력(11-18): TCN 이 돈 tick 의 표본 처리, SD 읽기, 걸린 시간
	uint32_t n_e2e_tcn, max_e2e_tcn, n_rd, max_rd;
	uint32_t h_tcn[NB], h_no[NB], h_e2e[NB];
	double max_dp;
	int64_t first_bad_t[4];
	int64_t t_first, t_last;                            // 처음·마지막 tick 의 끝 시각
	int32_t last_state, pad;
};
struct Hdr {
	uint32_t magic, kind, mode, save_every;
	int64_t t0;
	uint32_t next_seq, next_idx;
	uint64_t next_sample;
	uint32_t det_n, pad;
	Sum sum;
};

static px4::atomic<int> g_run{0};
static int g_prio = 0;
static bool g_open = false;
static int g_dirn = -1;
static char g_sdir[64];
static Hdr g_h;
static int g_fd = -1;                                   // out.bin
static uint8_t g_wb[4032];                              // 기록 버퍼(56 × 72)
static uint32_t g_wn = 0;
static uint8_t g_up[sizeof(sep_det_t) + 16];            // 올림 버퍼(표 또는 상태)
static uint32_t g_up_n = 0;
static uint8_t g_sb[sizeof(sep_det_t) + 16];            // 저장 버퍼
static uint64_t g_acc = 0;                              // 표본 입력: 지난 tick 뒤로 쌓인 사이클
static bool g_tick_ran = false;                         // 이번 표본에서 낸 tick 에 TCN 이 돌았나
/* 파일 입력(kind 2, 11-18): SD 카드의 2초 표본 파일(20 바이트 [t i64, ifc i32, v f64])을 이 작업이 직접 읽는다. 탑재체 자료가 배선으로
   들어오는 경우에 해당하고, QEMU 표본 대조와 같은 파일이다. 읽기 시간은 따로 재고(cyc_rd), 표본 처리 시간(e2e)에 넣지 않는다.
   조각(450 표본 = tick 하나 분량)마다 잠깐 자서 우선순위가 더 낮은 작업(로그 기록)이 굶지 않게 한다 */
static int g_in_fd = -1;
static bool g_file_done = false;
static uint32_t g_sleep_us = 1000;
static uint32_t g_slices = 0;
static hrt_abstime g_file_t0 = 0;
static uint8_t g_rb[20 * 450];
/* 11-19: 보드 NuttX 는 CONFIG_FS_LARGEFILE 이 꺼져 off_t 가 32비트(2 GB 미만)라, 표본 파일을 조각(sep/in/sNN.bin, 조각마다 표본
 * PART_REC 개 = 1,000,000,000 B)으로 나눠 차례로 읽는다. 사례 재생(묶음 C·A)은 구간 [i0, i1) 만, 배속(g_speed > 0)이면 Jetson 공급기
 * (replay_feeder_node.py)와 같은 규칙으로 표본 450 개 조각을 "첫 조각 벽시계 + (조각 마지막 표본 시각 - 첫 표본 시각) / 배속"에 처리한다 */
static constexpr int64_t PART_REC = 50000000;
static int g_part = 0;
static bool g_rng = false;
static int64_t g_rng_left = 0;
static double g_speed = 0.0;
static hrt_abstime g_wall0 = 0;
static int64_t g_t0_data = 0;
static bool g_have_t0 = false;
static int g_pend_n = 0;                                 // 읽어 두고 처리 시각을 기다리는 표본 수
static hrt_abstime g_pend_at = 0;
/* 경보 때 시동(묶음 A, 프로펠러 없이): Jetson sc 노드 벤치 모드와 같은 규칙 */
static bool g_arm = false;
static int g_arm_prev = 0;
struct ArmReq { int8_t req; int64_t tick; hrt_abstime t_dec; };
static ArmReq g_areq[4];
static int g_nareq = 0;
struct ArmEv { int64_t tick; int8_t code; hrt_abstime t_dec, t_cmd, t_ack, t_vs; uint32_t seen_us; };
static ArmEv g_aev[24];
static uint32_t g_naev = 0;
static int g_mark = 0;                                   // 대기 구간 표시(debug_value ind, 0 = 안 함): 로그에서 CPU·전력·RAM 기준선을 가름

static int open_part(int k, int64_t rec_off)
{
	char in[64];
	snprintf(in, sizeof(in), "%s/sep/in/s%02d.bin", PX4_STORAGEDIR, k);
	const int fd = open(in, O_RDONLY);

	if (fd >= 0 && rec_off > 0 && lseek(fd, (off_t)(rec_off * 20), SEEK_SET) != (off_t)(rec_off * 20)) { close(fd); return -1; }

	return fd;
}

static uint32_t crc_upd(uint32_t crc, const uint8_t *p, uint32_t n)   // zlib.crc32 와 같음(이어서 셀 수 있음)
{
	uint32_t c = ~crc;

	for (uint32_t i = 0; i < n; i++) {
		c ^= p[i];

		for (int k = 0; k < 8; k++) { c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u))); }
	}

	return ~c;
}

static int lg2(uint32_t v) { int b = 0; while (v > 1 && b < NB - 1) { v >>= 1; b++; } return b; }

static double f2d(const float *d)                       // 정수 셋 → double 64비트
{
	const uint64_t bits = (uint64_t)(uint32_t)d[0] | ((uint64_t)(uint32_t)d[1] << 22) | ((uint64_t)(uint32_t)d[2] << 43);
	double x;
	memcpy(&x, &bits, sizeof(x));
	return x;
}

static int64_t f2i(const float *d)
{
	const uint64_t bits = (uint64_t)(uint32_t)d[0] | ((uint64_t)(uint32_t)d[1] << 22) | ((uint64_t)(uint32_t)d[2] << 43);
	return (int64_t)bits;
}

static void flush_out()
{
	if (g_fd >= 0 && g_wn) { write(g_fd, g_wb, g_wn); }

	g_wn = 0;
}

static void put_rec(const sepb_rec_t &r)
{
	Sum &s = g_h.sum;
	const uint8_t code = (uint8_t)(r.state + 4 * (r.ran ? 1 : 0));
	s.crc = crc_upd(s.crc, &code, 1);

	if (!s.ticks) { s.t_first = r.t; }

	s.t_last = r.t;
	s.ticks++;

	if (r.ran) { g_tick_ran = true; }

	s.tcn += r.ran ? 1 : 0;
	s.gate += r.gate ? 1 : 0;
	s.alert_ticks += r.state == 2;
	s.episodes += (r.state == 2 && s.last_state != 2);
	s.last_state = r.state;

	if (sizeof(g_wb) - g_wn < sizeof(r)) { flush_out(); }

	memcpy(g_wb + g_wn, &r, sizeof(r));
	g_wn += sizeof(r);
}

/* 경보 전환은 tick 기록이 나올 때(코어 안, 콜백 사이클은 측정에서 빠짐) 표시만 하고, 시동 명령은 그 표본 처리가 끝난 뒤 보낸다 */
static void rec_cb(const sepb_rec_t *r, void *)
{
	put_rec(*r);

	if (g_arm) {
		const int st = r->state;
		const int req = (st == 2 && g_arm_prev != 2) ? 1 : (st != 2 && g_arm_prev == 2) ? 2 : 0;

		if (req && g_nareq < 4) { g_areq[g_nareq++] = ArmReq{(int8_t)req, r->t, hrt_absolute_time()}; }

		g_arm_prev = st;
	}
}

/* 경보가 켜지면 ARM 하나, 풀리면 DISARM 하나(이미 해제돼 있으면 = PX4 가 스스로 껐으면 아무것도 안 함). 강제 아님(무장 전 점검 적용).
 * 단계 시각: 판정(t_dec) → 명령 발행 → commander 수락(ACCEPTED) → vehicle_status 무장 상태 → 이 작업이 봄(seen) */
static void arm_flush()
{
	static uORB::Subscription st{ORB_ID(vehicle_status)};
	static uORB::Subscription ackq{ORB_ID(vehicle_command_ack)};

	for (int i = 0; i < g_nareq; i++) {
		const ArmReq &q = g_areq[i];
		ArmEv e{};
		e.tick = q.tick;
		e.t_dec = q.t_dec;
		vehicle_status_s vs{};
		const bool have = st.copy(&vs);
		const bool armed = have && vs.arming_state == vehicle_status_s::ARMING_STATE_ARMED;

		if (!have) { e.code = -2; }
		else if (q.req == 1 && armed) { e.code = 4; }
		else if (q.req == 2 && !armed) { e.code = 3; }
		else {
			vehicle_command_ack_s a{};

			while (ackq.update(&a)) {}                          // 앞서 나온 수락은 버린다

			flight::g_t_ack = flight::g_t_vs = 0;
			e.t_cmd = flight::send(g_pub_cmd, vs, vehicle_command_s::VEHICLE_CMD_COMPONENT_ARM_DISARM, q.req == 1 ? 1.0f : 0.0f);
			uint32_t lat = 0;
			const bool ok = flight::wait_arming(q.req == 1 ? vehicle_status_s::ARMING_STATE_ARMED : vehicle_status_s::ARMING_STATE_DISARMED,
							     q.t_dec, lat, &ackq, vehicle_command_s::VEHICLE_CMD_COMPONENT_ARM_DISARM);
			e.t_ack = flight::g_t_ack;
			e.t_vs = flight::g_t_vs;
			e.seen_us = lat;
			e.code = ok ? q.req : -1;
		}

		if (g_naev < sizeof(g_aev) / sizeof(g_aev[0])) { g_aev[g_naev] = e; }

		g_naev++;
	}

	g_nareq = 0;
}

/* 답은 debug_vect 로(전역 발행기 g_pub_vect, 위 설명). 작업이 돌 때만 보낸다 */
static uORB::Publication<debug_vect_s> *g_ack_pub = nullptr;

static void ack(float x, float y, float z)
{
	if (!g_ack_pub) { return; }

	debug_vect_s v{};
	v.timestamp = hrt_absolute_time();
	strncpy(v.name, "sv_ack", sizeof(v.name) - 1);
	v.x = x;
	v.y = y;
	v.z = z;
	g_ack_pub->publish(v);
}

static float bad_total() { const Sum &s = g_h.sum; return (float)(s.bad_state + s.bad_ran + s.bad_p); }

static void path(char *b, size_t n, const char *f) { snprintf(b, n, "%s/%s", g_sdir, f); }

static int save_state()                                 // state.tmp 에 쓰고 이름을 바꾼다(쓰다 꺼져도 앞 파일이 남음)
{
	flush_out();

	if (g_fd >= 0) { fsync(g_fd); }

	const int n = sepb_svc_save(g_sb, sizeof(g_sb));

	if (n <= 0) { return -1; }

	g_h.det_n = (uint32_t)n;
	g_h.sum.saves++;
	char a[96], b[96];
	path(a, sizeof(a), "state.tmp");
	path(b, sizeof(b), "state.bin");
	const int fd = open(a, O_WRONLY | O_CREAT | O_TRUNC, 0666);

	if (fd < 0) { return -1; }

	const bool ok = write(fd, &g_h, sizeof(g_h)) == (ssize_t)sizeof(g_h) && write(fd, g_sb, n) == n;
	fsync(fd);
	close(fd);

	if (!ok) { return -1; }

	unlink(b);
	return rename(a, b) == 0 ? 0 : -1;
}

static void summary()
{
	flush_out();
	char p[96];
	path(p, sizeof(p), "summary.txt");
	g_out = fopen(p, "w");
	const Sum &s = g_h.sum;                             // 줄마다 짧게(PX4 콘솔·MAVLink 셸이 긴 줄을 자른다)
	out("svc sv%03d %s mode %u ticks %llu samples %llu", g_dirn, g_h.kind == 2 ? "file" : g_h.kind ? "samples" : "ticks", (unsigned)g_h.mode,
	    (unsigned long long)s.ticks, (unsigned long long)s.samples);
	out("svc tcn %llu gate %llu alert_ticks %llu episodes %llu", (unsigned long long)s.tcn, (unsigned long long)s.gate,
	    (unsigned long long)s.alert_ticks, (unsigned long long)s.episodes);
	out("svc compared %llu state_diff %llu ran_diff %llu p_diff %llu maxdp %.3g", (unsigned long long)s.cmp,
	    (unsigned long long)s.bad_state, (unsigned long long)s.bad_ran, (unsigned long long)s.bad_p, s.max_dp);
	out("svc crc %08lx first %lld last %lld", (unsigned long)s.crc, (long long)s.t_first, (long long)s.t_last);

	for (int i = 0; i < 4 && s.first_bad_t[i]; i++) { out("svc bad_t %lld", (long long)s.first_bad_t[i]); }

	out("svc no_tcn n %lu mean %.2f max %.2f us", (unsigned long)s.n_no, s.n_no ? s.cyc_no / CPU_MHZ / s.n_no : 0.0, s.max_no / CPU_MHZ);
	out("svc tcn_tick n %lu mean %.2f max %.2f us", (unsigned long)s.n_tcn, s.n_tcn ? s.cyc_tcn / CPU_MHZ / s.n_tcn : 0.0, s.max_tcn / CPU_MHZ);
	out("svc e2e n %lu mean %.2f max %.2f us", (unsigned long)s.n_e2e, s.n_e2e ? s.cyc_e2e / CPU_MHZ / s.n_e2e : 0.0, s.max_e2e / CPU_MHZ);
	out("svc sample mean %.3f max %.2f us", s.samples ? s.cyc_s / CPU_MHZ / s.samples : 0.0, s.max_s / CPU_MHZ);
	out("svc e2e_tcn n %lu mean %.2f max %.2f us", (unsigned long)s.n_e2e_tcn, s.n_e2e_tcn ? s.cyc_e2e_tcn / CPU_MHZ / s.n_e2e_tcn : 0.0,
	    s.max_e2e_tcn / CPU_MHZ);
	out("svc read n %lu mean %.2f max %.2f us wall %.1f s", (unsigned long)s.n_rd, s.n_rd ? s.cyc_rd / CPU_MHZ / s.n_rd : 0.0, s.max_rd / CPU_MHZ,
	    (double)s.wall_us / 1e6);
	out("svc dup %llu ooo %llu saves %lu restores %lu", (unsigned long long)s.dup, (unsigned long long)s.ooo, (unsigned long)s.saves,
	    (unsigned long)s.restores);

	if (g_h.kind == 2) { out("svc range %d speed %.0f part %d arm %d", g_rng ? 1 : 0, g_speed, g_part, g_arm ? 1 : 0); }

	if (g_arm || g_naev) {
		out("svc arm n %lu", (unsigned long)g_naev);

		for (uint32_t i = 0; i < g_naev && i < sizeof(g_aev) / sizeof(g_aev[0]); i++) {
			const ArmEv &e = g_aev[i];
			out("svc arm %lu code %d tick %lld dec %llu", (unsigned long)i, (int)e.code, (long long)e.tick, (unsigned long long)e.t_dec);
			out("svc arm %lu cmd %ld ack %ld vs %ld seen %lu", (unsigned long)i, (long)flight::rel(e.t_cmd, e.t_dec),
			    (long)flight::rel(e.t_ack, e.t_dec), (long)flight::rel(e.t_vs, e.t_dec), (unsigned long)e.seen_us);
		}
	}
	char line[120];

	for (int h = 0; h < 3; h++) {                       // 히스토그램: floor(log2(cycles)):개수, 한 줄에 여섯 칸까지
		const uint32_t *v = h == 0 ? s.h_no : h == 1 ? s.h_tcn : s.h_e2e;
		int n = 0, k = 0;

		for (int b = 0; b < NB; b++) {
			if (!v[b]) { continue; }

			if (k == 0) { n = snprintf(line, sizeof(line), "svc hist %s", h == 0 ? "no_tcn" : h == 1 ? "tcn" : "e2e"); }

			n += snprintf(line + n, sizeof(line) - n, " %d:%lu", b, (unsigned long)v[b]);

			if (++k == 6) { out("%s", line); k = 0; }
		}

		if (k) { out("%s", line); }
	}

	if (g_out) { fclose(g_out); g_out = nullptr; }
}

static int open_dir(bool create, int num)
{
	char base[40];
	snprintf(base, sizeof(base), "%s/sep", PX4_STORAGEDIR);
	mkdir(base, S_IRWXU | S_IRWXG | S_IRWXO);

	if (!create) {
		snprintf(g_sdir, sizeof(g_sdir), "%s/sv%03d", base, num);
		g_dirn = num;
		return 0;
	}

	for (int n = 0; n < 1000; n++) {
		struct stat st;
		snprintf(g_sdir, sizeof(g_sdir), "%s/sv%03d", base, n);

		if (stat(g_sdir, &st) != 0) { g_dirn = n; return mkdir(g_sdir, S_IRWXU | S_IRWXG | S_IRWXO); }
	}

	return -1;
}

static void close_run()
{
	if (g_in_fd >= 0) { close(g_in_fd); g_in_fd = -1; }

	if (g_open) { summary(); }

	if (g_fd >= 0) { close(g_fd); g_fd = -1; }

	g_open = false;
}

static void cmd_open(const float *d, orb_advert_t &mlog)
{
	close_run();
	const int mode = (int)d[1];
	const uint32_t up_crc = ((uint32_t)d[8] << 16) | (uint32_t)d[9];
	int r = -1;

	if (mode >= 0 && mode <= 4) {
		r = sepb_svc_init(mode);

	} else if (mode == 8 || mode == 9) {
		if ((uint32_t)d[7] != g_up_n || crc_upd(0, g_up, g_up_n) != up_crc) { ack(0, 0, -7); return; }

		r = mode == 8 ? sepb_svc_restore(g_up, g_up_n) : sepb_svc_init_cfg(g_up, g_up_n);
	}

	if (r != 0) { ack(0, 0, mode == 8 ? -3 : -4); return; }

	if (open_dir(true, 0) != 0) { ack(0, 0, -5); return; }

	memset(&g_h, 0, sizeof(g_h));
	g_h.magic = MAGIC;
	g_h.kind = (uint32_t)d[2];
	g_h.mode = (uint32_t)mode;
	g_h.t0 = f2i(d + 3);
	g_h.save_every = (uint32_t)d[6];
	g_h.sum.last_state = 0;
	char p[96];
	path(p, sizeof(p), "out.bin");
	g_fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0666);

	if (g_fd < 0) { ack(0, 0, -5); return; }

	g_file_done = false;
	g_rng = false;
	g_speed = 0.0;
	g_arm = false;
	g_pend_n = 0;
	g_nareq = 0;
	g_naev = 0;

	if (g_h.kind == 2) {                                    // 파일 입력: <저장소>/sep/in/sNN.bin(조각). data[11..13] i0, [14..16] i1(표본 번호, i1 > i0 이면 구간),
		const int64_t i0 = f2i(d + 11), i1 = f2i(d + 14);  // [17] 배속(0 = 최대 속도), [18] 경보 때 시동(1)
		g_rng = i1 > i0;
		g_rng_left = g_rng ? i1 - i0 : 0;
		g_part = g_rng ? (int)(i0 / PART_REC) : 0;
		g_in_fd = open_part(g_part, g_rng ? i0 % PART_REC : 0);

		if (g_in_fd < 0) { close(g_fd); g_fd = -1; ack(0, 0, -8); return; }

		g_sleep_us = d[10] > 0 ? (uint32_t)d[10] : 1000;
		g_speed = d[17] > 0 ? (double)d[17] : 0.0;
		g_arm = d[18] > 0.5f;
		g_arm_prev = 0;
		g_have_t0 = false;
		g_slices = 0;
		g_file_t0 = hrt_absolute_time();
	}

	g_wn = 0;
	g_acc = 0;
	g_open = true;
	mavlink_log_info(&mlog, "SEP svc sv%03d open: mode %d, %s, cfg %u B", g_dirn, mode,
			 g_h.kind == 2 ? "file" : g_h.kind ? "samples" : "ticks", (unsigned)sepb_svc_cfg_size());
	ack(0, (float)g_dirn, 1);
}

static void cmd_resume(int num, orb_advert_t &mlog)
{
	close_run();
	open_dir(false, num);
	char p[96];
	path(p, sizeof(p), "state.bin");
	int fd = open(p, O_RDONLY);
	Hdr h;
	bool ok = fd >= 0 && read(fd, &h, sizeof(h)) == (ssize_t)sizeof(h) && h.magic == MAGIC && h.det_n <= sizeof(g_sb)
		  && read(fd, g_sb, h.det_n) == (ssize_t)h.det_n;

	if (fd >= 0) { close(fd); }

	if (!ok || sepb_svc_restore(g_sb, h.det_n) != 0) { ack(0, 0, -3); return; }

	g_h = h;
	g_h.sum.restores++;
	path(p, sizeof(p), "out.bin");
	g_fd = open(p, O_WRONLY | O_CREAT | O_APPEND, 0666);   // 저장 뒤에 쓴 tick 이 있으면 다시 처리되어 겹친다(분석에서 같은지 확인)

	if (g_fd < 0) { ack(0, 0, -5); return; }

	g_wn = 0;
	g_acc = 0;
	g_open = true;
	mavlink_log_info(&mlog, "SEP svc sv%03d resumed at batch %lu", num, (unsigned long)g_h.next_seq);
	ack((float)g_h.next_seq, bad_total(), 2);
}

static void batch_ticks(const float *d)
{
	Sum &s = g_h.sum;
	const uint32_t first = (uint32_t)d[1];
	const int n = (int)d[2];

	if (first != g_h.next_idx || n < 1 || n > 11) { ack((float)g_h.next_seq, bad_total(), -6); return; }

	const int64_t bin = sepb_svc_bin_ms();

	for (int i = 0; i < n; i++) {
		const float *q = d + 3 + 5 * i;
		sepb_rec_t r;

		if (sepb_svc_tick(g_h.t0 + (int64_t)(first + i) * bin, f2d(q), cyc_dwt, &r) != 0) { ack((float)g_h.next_seq, bad_total(), -4); return; }

		if (r.ran) {
			s.n_tcn++; s.cyc_tcn += r.cyc; s.h_tcn[lg2(r.cyc)]++;

			if (r.cyc > s.max_tcn) { s.max_tcn = r.cyc; }

		} else {
			s.n_no++; s.cyc_no += r.cyc; s.h_no[lg2(r.cyc)]++;

			if (r.cyc > s.max_no) { s.max_no = r.cyc; }
		}

		const int ec = (int)q[3];

		if (ec >= 0) {                                        // 파이썬 코어 출력과 비교
			bool bad = false;
			s.cmp++;

			if (r.state != (ec & 3)) { s.bad_state++; bad = true; }

			if ((r.ran ? 1 : 0) != (ec >> 2)) { s.bad_ran++; bad = true; }

			if (r.ran && (ec >> 2)) {
				const double dp = fabs(r.p - (double)q[4]);

				if (dp > s.max_dp) { s.max_dp = dp; }

				if (!(dp < 1e-5)) { s.bad_p++; bad = true; }
			}

			if (bad) { for (int k = 0; k < 4; k++) { if (!s.first_bad_t[k]) { s.first_bad_t[k] = r.t; break; } } }
		}

		put_rec(r);
	}

	g_h.next_idx += (uint32_t)n;
	g_h.next_seq++;

	if (g_h.save_every && (g_h.next_idx / g_h.save_every) != ((g_h.next_idx - n) / g_h.save_every)) {
		if (save_state() != 0) { ack((float)g_h.next_seq, bad_total(), -5); return; }
	}

	ack((float)g_h.next_seq, bad_total(), 0);
}

/* 표본 하나(MAVLink 묶음·파일 공통). 사이클에는 기록·CRC(rec_cb)가 들어가지 않는다(bench_logic 이 뺌) */
static int one_sample(int64_t t, double v, int32_t ifc)
{
	Sum &s = g_h.sum;
	uint32_t cyc = 0;
	g_tick_ran = false;
	const int k = sepb_svc_sample(t, v, ifc, cyc_dwt, rec_cb, nullptr, &cyc);

	if (k < 0) { return k; }

	s.samples++;
	s.cyc_s += cyc;

	if (cyc > s.max_s) { s.max_s = cyc; }

	g_acc += cyc;

	if (k > 0) {                                          // 한 tick 의 표본 전부(그 tick 의 판정 포함)에 든 사이클
		const uint32_t e = g_acc > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)g_acc;
		s.n_e2e++; s.cyc_e2e += e; s.h_e2e[lg2(e)]++;

		if (e > s.max_e2e) { s.max_e2e = e; }

		if (g_tick_ran) {
			s.n_e2e_tcn++; s.cyc_e2e_tcn += e;

			if (e > s.max_e2e_tcn) { s.max_e2e_tcn = e; }
		}

		if (g_wn >= sizeof(sepb_rec_t)) {                  // 방금 쓴 tick 기록에 그 tick 의 표본 처리 사이클을 적는다(분포를 SD 기록에서 낼 수 있게)
			memcpy(g_wb + g_wn - sizeof(sepb_rec_t) + offsetof(sepb_rec_t, cyc), &e, sizeof(e));
		}

		g_acc = 0;
	}

	return k;
}

static void batch_samples(const float *d)
{
	const int n = (int)d[1];

	if (n < 1 || n > 8) { ack((float)g_h.next_seq, bad_total(), -6); return; }

	for (int i = 0; i < n; i++) {
		const float *q = d + 2 + 7 * i;

		if (one_sample(f2i(q), f2d(q + 3), (int32_t)q[6]) < 0) { ack((float)g_h.next_seq, bad_total(), -4); return; }
	}

	g_h.next_sample += (uint64_t)n;
	g_h.next_seq++;
	ack((float)g_h.next_seq, bad_total(), 0);
}

static void file_done(orb_advert_t &mlog)
{
	Sum &s = g_h.sum;
	uint32_t fc = 0;                                        // 입력 끝: 마지막 미완성 tick 을 닫는다(Jetson 끝 메시지·QEMU 시험과 같은 tick 수, 11-19)
	g_tick_ran = false;

	if (sepb_svc_flush(cyc_dwt, rec_cb, nullptr, &fc) > 0) {
		const uint64_t acc = g_acc + fc;
		const uint32_t e = acc > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)acc;
		s.n_e2e++; s.cyc_e2e += e; s.h_e2e[lg2(e)]++;

		if (e > s.max_e2e) { s.max_e2e = e; }

		if (g_tick_ran) { s.n_e2e_tcn++; s.cyc_e2e_tcn += e; if (e > s.max_e2e_tcn) { s.max_e2e_tcn = e; } }

		if (g_wn >= sizeof(sepb_rec_t)) { memcpy(g_wb + g_wn - sizeof(sepb_rec_t) + offsetof(sepb_rec_t, cyc), &e, sizeof(e)); }

		g_acc = 0;

		if (g_nareq) { arm_flush(); }
	}

	g_file_done = true;
	s.wall_us = hrt_elapsed_time(&g_file_t0);
	flush_out();

	if (g_in_fd >= 0) { close(g_in_fd); g_in_fd = -1; }

	mavlink_log_info(&mlog, "SEP svc sv%03d file done: %llu ticks", g_dirn, (unsigned long long)s.ticks);
	ack((float)s.ticks, bad_total(), 6);
}

/* 파일 입력 한 조각(표본 최대 450 개): 읽고(시간 따로), 표본을 처리하고, 최대 속도면 잠깐 잔다. 끝이면 g_file_done.
 * 조각 파일 끝이면 다음 조각으로. 배속이면 처리 시각까지 50 ms 씩 나눠 기다린다(그동안 명령을 받음) */
static void file_slice(orb_advert_t &mlog, uORB::Publication<debug_value_s> &pub_val)
{
	Sum &s = g_h.sum;

	if (g_pend_n == 0) {
		size_t want = sizeof(g_rb);

		if (g_rng) {
			if (g_rng_left <= 0) { file_done(mlog); return; }

			if ((int64_t)(want / 20) > g_rng_left) { want = (size_t)g_rng_left * 20; }
		}

		uint32_t a = cyc_dwt();
		ssize_t r = read(g_in_fd, g_rb, want);
		uint32_t rc = cyc_dwt() - a;

		if (r == 0) {                                       // 이 조각 끝 → 다음 조각(없으면 끝)
			close(g_in_fd);
			g_in_fd = open_part(++g_part, 0);

			if (g_in_fd < 0) { file_done(mlog); return; }

			a = cyc_dwt();
			r = read(g_in_fd, g_rb, want);
			rc += cyc_dwt() - a;
		}

		if (r < 20) {                                       // 끝 또는 읽기 오류
			if (r < 0) { mavlink_log_critical(&mlog, "SEP svc file: read error"); }

			file_done(mlog);
			return;
		}

		s.n_rd++; s.cyc_rd += rc;

		if (rc > s.max_rd) { s.max_rd = rc; }

		if ((r % 20) != 0) { lseek(g_in_fd, -(off_t)(r % 20), SEEK_CUR); }

		g_pend_n = (int)(r / 20);

		if (g_rng) { g_rng_left -= g_pend_n; }

		if (g_speed > 0.0) {
			int64_t t_first, t_last;
			memcpy(&t_first, g_rb, 8);
			memcpy(&t_last, g_rb + 20 * (g_pend_n - 1), 8);

			if (!g_have_t0) { g_have_t0 = true; g_wall0 = hrt_absolute_time(); g_t0_data = t_first; }

			g_pend_at = g_wall0 + (hrt_abstime)((double)(t_last - g_t0_data) * 1000.0 / g_speed);
		}
	}

	if (g_speed > 0.0) {
		const hrt_abstime now = hrt_absolute_time();

		if (now < g_pend_at) {
			const hrt_abstime w = g_pend_at - now;
			px4_usleep((useconds_t)(w > 50000 ? 50000 : w));
			return;
		}
	}

	const int n = g_pend_n;
	g_pend_n = 0;

	for (int i = 0; i < n; i++) {
		int64_t t; int32_t ifc; double v;
		memcpy(&t, g_rb + 20 * i, 8); memcpy(&ifc, g_rb + 20 * i + 8, 4); memcpy(&v, g_rb + 20 * i + 12, 8);

		if (one_sample(t, v, ifc) < 0) { mavlink_log_critical(&mlog, "SEP svc file: core error"); file_done(mlog); return; }

		if (g_nareq) { arm_flush(); }
	}

	g_h.next_sample += (uint64_t)n;

	if (g_speed > 0.0 || (++g_slices & 255u) == 0) {      // 단계 표시(최대 속도면 약 1 s 마다, 배속이면 조각마다)
		debug_value_s v{};
		v.timestamp = hrt_absolute_time();
		v.ind = (int8_t)(20 + 10 * (int)g_h.kind + (int)(g_h.mode > 9 ? 9 : g_h.mode));
		pub_val.publish(v);
	}

	if (g_speed <= 0.0) { px4_usleep(g_sleep_us); }
}

static int task(int, char **)
{
	uORB::SubscriptionBlocking<debug_array_s> sub{ORB_ID(debug_array)};
	auto &pub_val = g_pub_val;
	g_pub_vect.advertise();
	g_ack_pub = &g_pub_vect;
	orb_advert_t mlog{nullptr};
	static debug_array_s in;
	dwt_start();
	mavlink_log_info(&mlog, "SEP svc: ready");
	ack(0, 0, 5);

	while (g_run.load() == 1) {
		if (g_open && g_h.kind == 2 && !g_file_done) {          // 파일 입력 중: 명령이 와 있으면 받고, 없으면 한 조각
			if (!sub.update(&in)) { file_slice(mlog, pub_val); continue; }

		} else if (!sub.updateBlocking(in, g_mark ? 500000 : 1000000)) {
			if (g_mark && !(g_open && g_h.kind == 2 && !g_file_done)) {   // 대기 구간 표시(0.5 s 마다)
				debug_value_s v{};
				v.timestamp = hrt_absolute_time();
				v.ind = (int8_t)g_mark;
				pub_val.publish(v);
			}

			continue;
		}

		const float *d = in.data;

		if (!strncmp(in.name, "sv_ctl", sizeof(in.name))) {
			const int c = (int)d[0];

			if (c == 1) { cmd_open(d, mlog); }
			else if (c == 2) { cmd_resume((int)d[1], mlog); }
			else if (c == 3) {
				const bool was = g_open;
				close_run();
				mavlink_log_info(&mlog, "SEP svc sv%03d closed", g_dirn);
				ack((float)g_h.next_seq, bad_total(), was ? 3 : -2);
			} else if (c == 4) { g_up_n = 0; ack(0, 0, 4); }
			else if (c == 6) { g_mark = (int)d[1]; ack(0, (float)g_mark, 8); }   // 대기 구간 표시 켜기(data[1] = ind)·끄기(0)
			else if (c == 5) {                                    // 상태. 파일 입력이면 x = 지금까지 tick, z = 6(끝)·7(도는 중)
				if (g_open && g_h.kind == 2) { ack((float)g_h.sum.ticks, bad_total(), g_file_done ? 6 : 7); }
				else { ack((float)g_h.next_seq, bad_total(), g_open ? 0 : -2); }
			}
			else { ack(0, 0, -1); }

		} else if (!strncmp(in.name, "sv_up", sizeof(in.name))) {
			const uint32_t off = (uint32_t)d[0], n = (uint32_t)d[1];

			if (n > 56 || off + n > sizeof(g_up) || off != g_up_n) { ack((float)g_up_n, 0, -6); continue; }

			for (uint32_t i = 0; i < n; i++) { g_up[off + i] = (uint8_t)d[2 + i]; }

			g_up_n = off + n;
			ack((float)g_up_n, 0, 4);

		} else if (!strncmp(in.name, "sv_tk", sizeof(in.name)) || !strncmp(in.name, "sv_sm", sizeof(in.name))) {
			if (!g_open) { ack(0, 0, -2); continue; }

			const uint32_t seq = (uint32_t)d[0];

			if (seq < g_h.next_seq) { g_h.sum.dup++; ack((float)g_h.next_seq, bad_total(), 0); continue; }   // 이미 처리한 묶음: 답만 다시

			if (seq > g_h.next_seq) { g_h.sum.ooo++; ack((float)g_h.next_seq, bad_total(), 0); continue; }   // 앞 묶음이 빠짐: 다시 보내라는 답

			if (in.name[3] == 't') { batch_ticks(d); } else { batch_samples(d); }

			debug_value_s v{};                                    // 단계 표시(ulog 에서 서비스 구간을 가름): 20 + 10 × 입력 + 모드
			v.timestamp = hrt_absolute_time();
			v.ind = (int8_t)(20 + 10 * (int)g_h.kind + (int)(g_h.mode > 9 ? 9 : g_h.mode));
			v.value = 0.0f;                                        // 0 = 동작 없음(flight_ulog.py 가 0 이 아닌 값을 동작 기록으로 읽음)
			pub_val.publish(v);
		}
	}

	close_run();
	g_ack_pub = nullptr;
	g_run.store(0);
	return 0;
}

static int main(int argc, char *argv[])
{
	if (argc < 3) { PX4_INFO("usage: sep_core_bench svc start | stop | status"); return 1; }

	if (!strcmp(argv[2], "start")) {
		if (g_run.load() != 0) { PX4_WARN("svc already running"); return 0; }

		if (shadow::g_run.load() != 0 || flight_running() || svc_running()) { PX4_ERR("shadow or flight plan is running: stop it first"); return 1; }

		bool changed = false;

		if (autorun::logging_params(changed, autorun::BIT_DEBUG) != 0) { return 1; }

		if (changed) { PX4_WARN("reboot the board now, then run the same command again"); return 0; }

		g_prio = SCHED_PRIORITY_DEFAULT - 30;               // 비행 절차와 같게: 추정·제어 작업 큐보다 낮게
		g_run.store(1);
		px4_task_t t = px4_task_spawn_cmd("sep_svc", SCHED_DEFAULT, g_prio, 6000, task, nullptr);

		if (t < 0) { g_run.store(0); PX4_ERR("svc: task spawn failed"); return 1; }

		PX4_INFO("svc started: priority %d, detector state %u B, table %u B", g_prio, (unsigned)sepb_state_bytes(), (unsigned)sepb_svc_cfg_size());
		return 0;
	}

	if (!strcmp(argv[2], "stop")) {
		if (g_run.load() == 1) {
			g_run.store(2);
			debug_array_s w{};                                  // 기다리는 작업을 깨운다(모의 비행 시계에서는 대기 시간 초과가 오지 않음)
			w.timestamp = hrt_absolute_time();
			strncpy(w.name, "sv_wake", sizeof(w.name) - 1);
			g_pub_wake.publish(w);

			for (int i = 0; i < 100 && g_run.load() != 0; i++) { px4_usleep(50000); }
		}

		PX4_INFO("svc %s", g_run.load() == 0 ? "stopped" : "did not stop");
		return 0;
	}

	if (!strcmp(argv[2], "status")) {
		PX4_INFO("svc %s, run sv%03d %s, next batch %lu, ticks %llu, differing %.0f", g_run.load() ? "running" : "stopped", g_dirn,
			 g_open ? "open" : "closed", (unsigned long)g_h.next_seq, (unsigned long long)g_h.sum.ticks, (double)bad_total());
		return 0;
	}

	PX4_WARN("unknown svc command %s", argv[2]);
	return 1;
}
} // namespace svc

static bool svc_running() { return svc::g_run.load() != 0; }

// 가중치 표(2026-12-05): 운용점 표처럼 궤도에서 바꾸는 TCN 가중치. SD 에 올린 파일(core/sep_tcn.c 형식, CRC)을 읽어 RAM 표로 바꾼다.
// 재부팅하면 컴파일된 기본값. 판정이 돌지 않을 때만(TCN 버퍼를 같이 씀). 만드는 법: mcu/export_tcn_c.py --blob <체크포인트> <파일>
static int weights_cmd(int argc, char *argv[])
{
	uint32_t crc = 0;

	if (argc >= 4 && !strcmp(argv[2], "load")) {
		FILE *f = fopen(argv[3], "rb");

		if (!f) { PX4_ERR("weights: cannot open %s", argv[3]); return 1; }

		fseek(f, 0, SEEK_END);
		long n = ftell(f);
		fseek(f, 0, SEEK_SET);

		if (n <= 0 || n > 65536) { fclose(f); PX4_ERR("weights: size %ld", n); return 1; }

		uint8_t *buf = (uint8_t *)malloc((size_t)n);

		if (!buf) { fclose(f); PX4_ERR("weights: no memory for %ld B", n); return 1; }

		size_t got = fread(buf, 1, (size_t)n, f);
		fclose(f);
		int rc = (got == (size_t)n) ? sep_tcn_load(buf, (uint32_t)n) : -100;
		free(buf);
		int loaded = sep_tcn_loaded(&crc);
		PX4_INFO("weights load %s: %s (rc %d), %ld B, now %s crc %08lx", argv[3], rc == 0 ? "accepted" : "rejected", rc, n,
			 loaded ? "uploaded" : "builtin", (unsigned long)crc);
		return rc == 0 ? 0 : 1;
	}

	if (argc >= 3 && !strcmp(argv[2], "builtin")) {
		sep_tcn_use_builtin();
		PX4_INFO("weights: builtin (compiled) table");
		return 0;
	}

	if (argc >= 3 && !strcmp(argv[2], "status")) {
		int loaded = sep_tcn_loaded(&crc);
		PX4_INFO("weights: %s, %lu params, crc %08lx", loaded ? "uploaded table" : "builtin (compiled) table", (unsigned long)sep_tcn_params(),
			 (unsigned long)crc);
		return 0;
	}

	PX4_INFO("usage: sep_core_bench weights load <file> | builtin | status");
	return 1;
}

int sep_core_bench_main(int argc, char *argv[])
{
	if (argc > 1 && !strcmp(argv[1], "shadow")) {
		return shadow::main(argc, argv);
	}
	if (argc > 1 && !strcmp(argv[1], "flight")) {
		return flight::main(argc, argv);
	}
	if (argc > 1 && !strcmp(argv[1], "auto")) {
		return autorun::main(argc, argv);
	}
	if (argc > 1 && !strcmp(argv[1], "feed")) {
		return autorun::feed(argc, argv);
	}
	if (argc > 1 && !strcmp(argv[1], "svc")) {
		return svc::main(argc, argv);
	}
	if (shadow::g_run.load() != 0 || flight_running() || svc_running()) {   // TCN 버퍼(정적)를 같이 쓰므로 동시에 돌리지 않는다
		PX4_ERR("shadow or flight plan is running: 'sep_core_bench shadow stop' / 'flight stop' first");
		return 1;
	}

	if (argc > 1 && !strcmp(argv[1], "weights")) {                         // 판정이 돌지 않을 때만(위에서 확인)
		return weights_cmd(argc, argv);
	}

	int reps = (argc > 1) ? atoi(argv[1]) : 3;
	if (reps < 1) { reps = 3; }

	return run_bench(reps);
}
