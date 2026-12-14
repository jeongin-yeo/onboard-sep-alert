"""Draws the flight-software structure figure of the detector (ROS 2 nodes on the Jetson beside the C99 core calls on the Pixhawk) as fig_fsw_{en,ko}.pdf/png.

탐지기의 비행 소프트웨어 구조 그림. 다른 그림과 같은 스타일: code/lib/paper_style.py 의 Arial·글자 크기·
FILL/EDGE 색·상자·화살표, 벡터 PDF. 설계 폭 = TEXTWIDTH_IN / 0.66(본문 폭 전체에 놓았을 때 다른 그림과 글자 크기가 같다).
왼쪽: AI 보조 프로세서(Jetson Orin Nano)의 ROS 2 노드(프로세스마다 하나), 상자 셋째 줄 = 그 노드가 내는 토픽. 오른쪽: Cortex-M7(Pixhawk 6X 비행 컴퓨터의
PX4 사용자 응용)의 C99 코어 함수 호출. 양옆 판에서 같은 자리의 상자가 서로 대응한다.
Usage (from sem2/): python code/7_paper/11_fsw_figure.py   → outputs/paper/tables_figs/figs 와 outputs/paper/manuscript/figs 의 fig_fsw_{en,ko}.pdf(.png)
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = (_EW / "sem2/outputs/paper/tables_figs")
sys.path.insert(0, str((_EW / "sem2/outputs/paper/tables_figs")))
import paper_style as S  # noqa: E402

TXT = {
    "en": dict(font="Arial",
               top=("AI co-processor (Jetson Orin Nano)", "ROS 2 nodes, one process each"),
               bot=("Flight computer (Pixhawk 6X, PX4)", "C99 core, function calls in one task"),
               L=dict(inp=("Input replay", "replay_feeder_node", "out: /l1a_samples"), bg=("Background, rule", "wp_poes_node", "out: /wp_results"),
                      ap=("Alert states", "ap_fsm_node", "out: /sep_alert"), out=("Command, log", "sc_offboard_node", "out: uXRCE-DDS"),
                      act=("Action", "log, or arm PX4", ""), tcn=("TCN score", "ai_tcn_node", "out: /ai_verdict"),
                      tab=("Operating point,", "weight tables", "table_load, tcn.load")),   # 표 = TC(table_load.load_*), 가중치 = 체크포인트(tcn.load)
               # 함수 이름은 실제 코드 기준: sep_core.c(sep_tick_wp 의 bg_update_if_due·rule_watch·bg_push),
               # bench_logic.c svc_cb → sep_core_bench.cpp rec_cb·arm_flush(vehicle_command).
               R=dict(inp=("Input", "sep_push_sample()", ""), bg=("Bin, background, rule", "rs_push, bg_update_if_due,", "rule_watch"),
                      ap=("Alert states", "ap_step,", "ap_step_window"), out=("Output", "rec_cb, arm_flush", "vehicle_command (uORB)"),
                      act=("Action", "log, or arm", "via commander"), tcn=("TCN score", "sep_tcn_prob()", ""),
                      tab=("Operating point,", "weight tables", "sep_init, sep_tcn_load")),
               buf="z buffer,\nevery tick", gate="only while the\ngate is open", leg_data="data", leg_req="request",
               leg_upd="update, no rebuild"),
    "ko": dict(font="Malgun Gothic",
               top=("AI 보조 프로세서(Jetson Orin Nano)", "ROS 2 노드, 노드마다 프로세스 하나"),
               bot=("비행 컴퓨터(Pixhawk 6X, PX4)", "C99 코어, 한 태스크 안의 함수 호출"),
               L=dict(inp=("입력 재생", "replay_feeder_node", "out: /l1a_samples"), bg=("배경, Rule", "wp_poes_node", "out: /wp_results"),
                      ap=("경보 상태", "ap_fsm_node", "out: /sep_alert"), out=("명령, 기록", "sc_offboard_node", "out: uXRCE-DDS"),
                      act=("동작", "기록, 또는 PX4 무장", ""), tcn=("TCN 점수", "ai_tcn_node", "out: /ai_verdict"),
                      tab=("운용점·가중치 표", "재빌드 없이 갱신", "table_load, tcn.load")),
               R=dict(inp=("입력", "sep_push_sample()", ""), bg=("묶기, 배경, Rule", "rs_push, bg_update_if_due,", "rule_watch"),
                      ap=("경보 상태", "ap_step,", "ap_step_window"), out=("출력", "rec_cb, arm_flush", "vehicle_command (uORB)"),
                      act=("동작", "기록, 또는", "commander 로 무장"), tcn=("TCN 점수", "sep_tcn_prob()", ""),
                      tab=("운용점·가중치 표", "재빌드 없이 갱신", "sep_init, sep_tcn_load")),
               buf="z 버퍼,\ntick 마다", gate="게이트가 열린\n동안만", leg_data="자료", leg_req="요청", leg_upd="표 갱신"),
}


def main():
    ctx = S.Ctx("paper")
    # 본문 폭 전체(\textwidth)에 놓는 그림. 판마다 입력·동작을 왼쪽 칸에 두어 세 줄(ㄷ자 흐름)로 그린다.
    # 글자 크기는 다른 그림(설계 폭 TEXTWIDTH_IN 을 0.66\textwidth 에 넣은 것)과 같게: 설계 폭 = TEXTWIDTH_IN / 0.66
    W, H = S.TEXTWIDTH_IN / 0.66, 1.92
    for lang, D in TXT.items():
        S.apply(ctx)
        plt.rcParams["font.family"] = [D["font"], "DejaVu Sans"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        fs, fs2 = ctx.annot, ctx.annot - 1

        def box(x, y, w, h, title, l2, l3="", key=None):
            fc, ec = (S.FILL[key], S.EDGE[key]) if key else ("white", S.SUBTLE)
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=ctx.spine))
            lines = [t for t in (l2, l3) if t]
            ty = y + h / 2 + 0.06 * len(lines)
            ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, color=S.TEXT)
            for k, t in enumerate(lines):
                ax.text(x + w / 2, ty - (k + 1) * 0.125, t, ha="center", va="center", fontsize=fs2, color=S.SUBTLE_TEXT)

        DOT = (0, (1, 1.6))                                              # 표 갱신(재빌드 없이) = 점선, 요청 = 파선

        def arrow(x1, y1, x2, y2, dashed=False, dotted=False):
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=ctx.spine, color=S.SUBTLE, shrinkA=0, shrinkB=0,
                                                                          mutation_scale=7,
                                                                          linestyle=DOT if dotted else (0, (3, 2)) if dashed else "-"))

        def note(x, y, t, ha="center", va="center"):
            ax.text(x, y, t, ha=ha, va=va, fontsize=fs2, color=S.SUBTLE_TEXT, linespacing=1.1)

        GAP = 0.08
        PW = (W - 0.04 - GAP) / 2
        bh, gp = 0.42, 0.16
        top = H - 0.30
        ys = [top - bh - k * (bh + gp) for k in range(3)]                  # 세 줄
        for side, (x0, title, B, nt) in enumerate(((0.02, D["top"], D["L"], D["buf"]), (0.02 + PW + GAP, D["bot"], D["R"], D["buf"]))):
            ax.add_patch(FancyBboxPatch((x0, 0.03), PW, H - 0.06, boxstyle="round,pad=0,rounding_size=0.05", fc="none", ec=S.LEG_EDGE, lw=ctx.spine))
            ax.text(x0 + 0.08, H - 0.08, title[0], ha="left", va="top", fontsize=fs, fontweight="bold", color=S.TEXT)
            ax.text(x0 + PW - 0.08, H - 0.08, title[1], ha="right", va="top", fontsize=fs2, color=S.SUBTLE_TEXT)
            wa, wb, wc = 1.05, 1.45, 0.95                                   # 왼쪽(입력·동작) · 가운데(배경·경보·출력) · 오른쪽(TCN)
            xa = x0 + 0.08
            xb = xa + wa + 0.2
            xc = x0 + PW - 0.08 - wc
            box(xa, ys[0], wa, bh, *B["inp"])
            box(xb, ys[0], wb, bh, *B["bg"])
            box(xb, ys[1], wb, bh, *B["ap"], key="gated")
            box(xb, ys[2], wb, bh, *B["out"])
            box(xa, ys[2], wa, bh, *B["act"])
            box(xc, ys[1], wc, bh, *B["tcn"], key="tcn")
            arrow(xa + wa, ys[0] + bh / 2, xb, ys[0] + bh / 2)            # 입력 → 배경
            arrow(xb + wb / 2, ys[0], xb + wb / 2, ys[1] + bh)            # 배경 → 경보
            arrow(xb + wb / 2, ys[1], xb + wb / 2, ys[2] + bh)            # 경보 → 출력
            arrow(xb, ys[2] + bh / 2, xa + wa, ys[2] + bh / 2)            # 출력 → 동작
            yb = ys[0] + bh / 2                                           # 배경 → TCN 입력 버퍼(매 tick)
            ax.plot([xb + wb, xc + wc / 2], [yb, yb], color=S.SUBTLE, lw=ctx.spine)
            arrow(xc + wc / 2, yb, xc + wc / 2, ys[1] + bh)
            note(xc + wc / 2 + 0.05, (yb + ys[1] + bh) / 2 + 0.01, nt, ha="left")
            arrow(xb + wb, ys[1] + bh * 0.72, xc, ys[1] + bh * 0.72, dashed=True)   # 요청(게이트가 열린 동안)
            arrow(xc, ys[1] + bh * 0.28, xb + wb, ys[1] + bh * 0.28)                 # 점수
            # 운용점·가중치 표 상자와 점선 화살표는 그리지 않는다(표는 배경·Rule 의 k·D, 경보의 진입·해제 수,
            # TCN 의 τ·가중치에 다 들어가 화살표 하나로는 틀리고 셋이면 어지럽다). TXT 의 tab·leg_upd 항목은 그래서 쓰이지 않는다.
            if side == 1:
                note(xc + wc / 2, ys[2] + bh / 2, D["gate"])
            else:
                lx, ly = xc + 0.05, ys[2] + bh / 2
                for k_, (lab, ls_) in enumerate(((D["leg_data"], "-"), (D["leg_req"], (0, (3, 2))))):
                    yy = ly + 0.09 - 0.18 * k_
                    ax.plot([lx, lx + 0.25], [yy, yy], color=S.SUBTLE, lw=ctx.spine, ls=ls_)
                    note(lx + 0.3, yy, lab, ha="left")
        for out in (HERE / "figs", _EW / "sem2/outputs/paper/manuscript/figs"):   # 원고 폴더(manuscript/figs)에도 같이 저장
            fig.savefig(out / f"fig_fsw_{lang}.pdf")
            fig.savefig(out / f"fig_fsw_{lang}.png", dpi=300)
        plt.close(fig)
        print("fig_fsw", lang, round(W, 2), H)


if __name__ == "__main__":
    main()
