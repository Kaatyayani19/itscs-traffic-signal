"""
src/bridge_server.py
ITSCS Real-Time WebSocket Controller Bridge
Bridges the 3D Three.js WebGL simulation with the Python Fuzzy Engine & Signal FSM.
"""

import asyncio
import json
import logging
import time
from fuzzy_controller import calculate_green_time

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class BridgeSignalFSM:
    """
    Central 4-approach state machine driven directly by Python's scikit-fuzzy logic.
    """
    def __init__(self):
        self.approaches = ['S', 'E', 'N', 'W']
        self.active_idx = 0
        self.state = 'GREEN'  # 'GREEN', 'YELLOW'
        self.timer = 15.0
        self.allocated_duration = 15.0
        self.last_vehicle_seen = 0.0
        self.max_green = 60.0
        self.extension_step = 2.5
        self.max_gap = 3.0
        self.yellow_duration = 4.0
        self.extensions = 0
        self.last_event = "Fuzzy Cold-Start"

    def get_active_approach(self):
        return self.approaches[self.active_idx]

    def init_phase(self, queue_count: int):
        # Defuzzify queue count using Stop 6 scikit-fuzzy engine
        self.allocated_duration = float(calculate_green_time(queue_count))
        self.timer = self.allocated_duration
        self.last_vehicle_seen = 0.0
        self.extensions = 0
        self.state = 'GREEN'
        self.last_event = f"Fuzzy Alloc: {self.allocated_duration:.1f}s"
        logging.info(f"Phase switched to {self.get_active_approach()} | Queue: {queue_count} | Base Green: {self.allocated_duration:.1f}s")

    def register_arrival(self):
        """Called when a vehicle crosses the inbound gap-out arrival zone."""
        if self.state != 'GREEN':
            return
        self.last_vehicle_seen = 0.0
        if self.timer < 12.0 and (self.allocated_duration + self.extension_step <= self.max_green):
            self.timer += self.extension_step
            self.allocated_duration += self.extension_step
            self.extensions += 1
            self.last_event = f"+{self.extension_step}s Extension"
            logging.info(f"Extension granted on {self.get_active_approach()}! New Remaining: {self.timer:.1f}s")

    def update(self, dt: float, current_active_queue: int):
        self.timer -= dt
        self.last_vehicle_seen += dt

        if self.state == 'GREEN':
            # Gap-Out condition: traffic dissipated + headway exceeded cutoff + minimum green served
            gap_out = (self.last_vehicle_seen >= self.max_gap) and (self.timer <= self.allocated_duration - 6.0) and (current_active_queue == 0)
            max_out = self.timer <= 0.0

            if gap_out or max_out:
                self.state = 'YELLOW'
                self.timer = self.yellow_duration
                self.last_event = "Gap-Out (Saved Green)" if gap_out else "Phase Max-Out"
                logging.info(f"Transitioning {self.get_active_approach()} to YELLOW. Reason: {self.last_event}")

        elif self.state == 'YELLOW':
            if self.timer <= 0.0:
                self.active_idx = (self.active_idx + 1) % len(self.approaches)
                self.init_phase(current_active_queue)

    def to_dict(self):
        return {
            "active_approach": self.get_active_approach(),
            "state": self.state,
            "timer": max(0.0, self.timer),
            "allocated_duration": self.allocated_duration,
            "extensions": self.extensions,
            "headway": self.last_vehicle_seen,
            "last_event": self.last_event
        }

# Global FSM instance
controller = BridgeSignalFSM()
controller.init_phase(0)

# Real-time state cache received from the 3D world
latest_sim_telemetry = {
    "queues": {"S": 0, "E": 0, "N": 0, "W": 0},
    "arrivals": []
}

import websockets

async def handle_telemetry(websocket):
    """
    Bi-directional communication loop:
    1. Ingests real-time queue counts and arrival triggers from Three.js.
    2. Runs the state machine calculation.
    3. Broadcasts the authoritative phase states and timers back to the browser.
    """
    global controller, latest_sim_telemetry
    logging.info(f"3D Simulation connected via WebSocket: {websocket.remote_address}")

    last_time = time.time()

    try:
        async for raw_message in websocket:
            now = time.time()
            dt = min(now - last_time, 0.1)
            last_time = now

            # 1. Parse client packet
            data = json.loads(raw_message)
            queues = data.get("queues", {"S": 0, "E": 0, "N": 0, "W": 0})
            latest_sim_telemetry["queues"] = queues

            # Check if an arrival pulse was sent from 3D IDM vehicles
            if data.get("arrival_trigger"):
                controller.register_arrival()

            # 2. Advance the Python controller with the active queue count
            active_queue = queues.get(controller.get_active_approach(), 0)
            controller.update(dt, active_queue)

            # 3. Formulate the actuation response packet
            response = controller.to_dict()
            response["fuzzy_eval"] = {
                app: float(calculate_green_time(count))
                for app, count in queues.items()
            }

            # 4. Stream back to the browser
            await websocket.send(json.dumps(response))

    except websockets.exceptions.ConnectionClosed:
        logging.warning("3D Simulation disconnected from WebSocket.")

async def main():
    HOST = "localhost"
    PORT = 8765
    logging.info(f"Starting ITSCS Python Controller Bridge at ws://{HOST}:{PORT}")
    async with websockets.serve(handle_telemetry, HOST, PORT):
        await asyncio.Future()  # Run forever

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Bridge server stopped cleanly by user.")