"""
src/bridge_server.py
ITSCS Real-Time WebSocket Controller Bridge
Bridges the 3D Three.js WebGL simulation with the Python Fuzzy Engine & Signal FSM.

Protocol
--------
Browser -> Python (every frame):
    {
      "queues": {"S": int, "E": int, "N": int, "W": int},
      "is_adaptive": bool,        # True = fuzzy/actuated, False = fixed 30s
      "arrival_trigger": bool,    # a vehicle crossed the arrival detector
      "reset_saved": bool         # Reset Sim was pressed
    }

Python -> Browser (reply to every frame):
    {
      "active_approach", "state", "timer", "allocated_duration",
      "extensions", "headway", "last_event",
      "total_green_saved", "is_adaptive", "fuzzy_eval"
    }
"""

import asyncio
import json
import logging
import time

import websockets

from fuzzy_controller import calculate_green_time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

APPROACHES = ["S", "E", "N", "W"]


# ---------------------------------------------------------------------------
# Cached fuzzy evaluation
# scikit-fuzzy is slow, and the browser sends ~60 messages per second.
# Queue counts are small integers, so caching by count is safe and fast.
# ---------------------------------------------------------------------------
_fuzzy_cache: dict[int, float] = {}


def fuzzy_green(queue_count) -> float:
    try:
        q = max(0, int(queue_count))
    except (TypeError, ValueError):
        q = 0
    if q not in _fuzzy_cache:
        try:
            _fuzzy_cache[q] = float(calculate_green_time(q))
        except Exception as exc:  # never let the fuzzy engine kill the signal loop
            logging.error(f"Fuzzy engine failed for queue={q}: {exc}. Using 15s fallback.")
            return 15.0
    return _fuzzy_cache[q]


class BridgeSignalFSM:
    """
    4-approach actuated signal controller.
    - Adaptive mode: fuzzy base green + extensions + gap-out + max-out.
    - Fixed mode: constant 30s green per approach (benchmark baseline).
    """

    def __init__(self):
        self.max_green = 60.0
        self.extension_step = 2.5
        self.extension_cooldown = 1.0   # min seconds between extensions (see register_arrival)
        self.max_gap = 3.0
        self.min_green = 6.0            # green that must be served before a gap-out
        self.yellow_duration = 4.0
        self.fixed_green = 30.0
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self):
        self.active_idx = 0
        self.is_adaptive = True
        self.total_green_saved = 0.0
        self.init_phase(0)

    def get_active_approach(self):
        return APPROACHES[self.active_idx]

    def init_phase(self, queue_count: int):
        if self.is_adaptive:
            self.allocated_duration = fuzzy_green(queue_count)
            self.last_event = f"Fuzzy Alloc ({self.allocated_duration:.0f}s)"
        else:
            self.allocated_duration = self.fixed_green
            self.last_event = "Fixed 30s"

        self.timer = self.allocated_duration
        self.last_vehicle_seen = 0.0
        self.since_extension = 999.0
        self.extensions = 0
        self.state = "GREEN"
        logging.info(
            f"Phase -> {self.get_active_approach()} | queue={queue_count} | "
            f"green={self.allocated_duration:.1f}s | adaptive={self.is_adaptive}"
        )

    def set_mode(self, is_adaptive: bool, active_queue: int):
        """Switch between adaptive and fixed-time. Takes effect immediately on
        green; if we're mid-yellow it applies from the next phase."""
        if is_adaptive == self.is_adaptive:
            return
        self.is_adaptive = is_adaptive
        logging.info(f"Mode switched to {'ADAPTIVE ITSCS' if is_adaptive else 'FIXED-TIME 30s'}")
        if self.state == "GREEN":
            self.init_phase(active_queue)

    # -- detector input ----------------------------------------------------
    def register_arrival(self):
        """A vehicle crossed the inbound arrival zone."""
        if self.state != "GREEN" or not self.is_adaptive:
            return
        self.last_vehicle_seen = 0.0

        # The browser flags a vehicle on every frame it is inside the zone, so
        # without a cooldown a single car could trigger several extensions.
        if self.since_extension < self.extension_cooldown:
            return

        if self.timer < 12.0 and (self.allocated_duration + self.extension_step <= self.max_green):
            self.timer += self.extension_step
            self.allocated_duration += self.extension_step
            self.extensions += 1
            self.since_extension = 0.0
            self.last_event = f"+{self.extension_step}s Extension"
            logging.info(f"Extension on {self.get_active_approach()} | remaining {self.timer:.1f}s")

    # -- main tick ---------------------------------------------------------
    def update(self, dt: float, active_queue: int, next_queue: int):
        self.timer -= dt
        self.last_vehicle_seen += dt
        self.since_extension += dt

        if self.state == "GREEN":
            gap_out = (
                self.is_adaptive
                and self.last_vehicle_seen >= self.max_gap
                and self.timer <= self.allocated_duration - self.min_green
                and active_queue == 0
            )
            max_out = self.timer <= 0.0

            if gap_out or max_out:
                if gap_out and self.timer > 0.0:
                    self.total_green_saved += self.timer
                    self.last_event = f"Gap-Out (Saved {self.timer:.1f}s)"
                else:
                    self.last_event = "Timer Max-Out" if self.is_adaptive else "Fixed 30s Done"
                self.state = "YELLOW"
                self.timer = self.yellow_duration
                logging.info(f"{self.get_active_approach()} -> YELLOW | {self.last_event}")

        elif self.state == "YELLOW":
            if self.timer <= 0.0:
                self.active_idx = (self.active_idx + 1) % len(APPROACHES)
                # Size the new green using the queue of the approach that is
                # about to receive it (not the one that just finished).
                self.init_phase(next_queue)

    def to_dict(self):
        return {
            "active_approach": self.get_active_approach(),
            "state": self.state,
            "timer": max(0.0, self.timer),
            "allocated_duration": self.allocated_duration,
            "extensions": self.extensions,
            "headway": self.last_vehicle_seen,
            "last_event": self.last_event,
            "total_green_saved": self.total_green_saved,
            "is_adaptive": self.is_adaptive,
        }


async def handle_telemetry(websocket):
    """
    Per-connection loop:
    1. Ingest queue counts, mode flag, arrival pulse and reset flag from Three.js.
    2. Advance the signal state machine.
    3. Reply with the authoritative signal state.
    """
    logging.info(f"3D Simulation connected via WebSocket: {websocket.remote_address}")

    # One controller per connection, so multiple tabs don't fight over one signal.
    controller = BridgeSignalFSM()
    last_time = time.monotonic()

    try:
        async for raw_message in websocket:
            now = time.monotonic()
            dt = min(now - last_time, 0.1)
            last_time = now

            try:
                data = json.loads(raw_message)
            except json.JSONDecodeError:
                logging.warning("Ignoring malformed JSON packet.")
                continue

            raw_queues = data.get("queues") or {}
            queues = {a: int(raw_queues.get(a, 0) or 0) for a in APPROACHES}

            # 1. Reset Sim pressed in the browser
            if data.get("reset_saved"):
                mode = controller.is_adaptive
                controller.reset()
                controller.is_adaptive = mode
                controller.init_phase(0)
                logging.info("Controller reset by browser.")

            active = controller.get_active_approach()
            next_app = APPROACHES[(controller.active_idx + 1) % len(APPROACHES)]

            # 2. Mode toggle (adaptive vs fixed-time)
            if "is_adaptive" in data:
                controller.set_mode(bool(data["is_adaptive"]), queues[active])

            # 3. Arrival pulse from the 3D detector zone
            if data.get("arrival_trigger"):
                controller.register_arrival()

            # 4. Advance the state machine
            controller.update(dt, queues[active], queues[next_app])

            # 5. Build and send the response
            response = controller.to_dict()
            response["fuzzy_eval"] = {a: fuzzy_green(queues[a]) for a in APPROACHES}
            await websocket.send(json.dumps(response))

    except websockets.exceptions.ConnectionClosed:
        logging.warning("3D Simulation disconnected from WebSocket.")


async def main():
    HOST = "localhost"
    PORT = 8765
    logging.info(f"Starting ITSCS Python Controller Bridge at ws://{HOST}:{PORT}")
    async with websockets.serve(handle_telemetry, HOST, PORT):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Bridge server stopped cleanly by user.")