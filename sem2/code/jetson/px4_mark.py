"""Send a no-op PX4 vehicle command (MAV_CMD_USER_1) so that a numbered segment marker appears in the PX4 flight log.

px4_mark.py -- PX4 비행 로그(ulog)에 구간 표시를 남긴다. Jetson 은 uXRCE-DDS 로만 PX4 에 붙어 있어 debug 주제를 못 보내므로,
아무 동작도 하지 않는 사용자 명령 MAV_CMD_USER_1(31010, param1 = 구간 번호)을 /fmu/in/vehicle_command 로 보낸다. commander 는 지원하지 않는
명령으로 답하고(UNSUPPORTED) 아무것도 바꾸지 않는다. vehicle_command 는 PX4 기본 로그에 남으므로 flight_ulog.py 가 이 표시로 구간을 나눈다.
구간 번호는 보드(board_session.py·sep_core_bench)의 debug_value ind 와 같다: 1 A1, 2 B, 3 C, 4 A2(간섭), 19 대기, 40+모드 사례 재생, 9 데우기.
Usage (from sem2/): python3 code/jetson/px4_mark.py <번호> [--repeat 3]
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
import time

CMD_USER_1 = 31010


def main():
    code = float(sys.argv[1])
    rep = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 3
    import rclpy
    from px4_msgs.msg import VehicleCommand
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    rclpy.init()
    n = rclpy.create_node("px4_mark")
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = n.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
    # Agent 쪽 구독과 연결되기 전에 보낸 표시는 사라진다(1 s 만 기다리면 64개 중 약 40개만 로그에 남았다).
    # 구독이 붙을 때까지 최대 5 s 기다린다. 못 붙으면 그래도 보내고 알린다.
    t_end = time.time() + 5.0
    while pub.get_subscription_count() == 0 and time.time() < t_end:
        time.sleep(0.05)
    matched = pub.get_subscription_count() > 0
    time.sleep(0.2)
    for _ in range(rep):                              # 최선 전달(best effort)이라 몇 번 보낸다(같은 번호는 한 구간)
        v = VehicleCommand()
        v.timestamp = int(n.get_clock().now().nanoseconds / 1000)
        v.command, v.param1 = CMD_USER_1, code
        v.target_system = v.target_component = v.source_system = v.source_component = 1
        v.from_external = True
        pub.publish(v)
        time.sleep(0.05)
    print(f"[px4_mark] {code:g} at {time.time():.3f}{'' if matched else ' (구독 연결 안 됨: 로그에 없을 수 있음)'}", flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
