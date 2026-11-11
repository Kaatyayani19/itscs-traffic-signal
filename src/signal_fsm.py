import time
from fuzzy_controller import calculate_green_time

class AdaptiveSignalFSM:
    def __init__(self, yellow_time=3.0, red_time=15.0, extension_step=2.5, max_green=60.0, max_gap=3.0):
        self.yellow_time = yellow_time
        self.red_time = red_time
        self.extension_step = extension_step
        self.max_green = max_green
        self.max_gap = max_gap

        self.current_state = 'GREEN'
        self.state_start_time = time.time()
        self.last_vehicle_seen_time = time.time()

        # Initial baseline green computed by fuzzy logic for cold start
        self.allocated_duration = float(calculate_green_time(0))
        self.previous_lane_count = 0

    def update(self, current_vehicle_count: int):
        """Advances state transitions and evaluates dynamic vehicle extensions."""
        now = time.time()
        elapsed = now - self.state_start_time

        if self.current_state == 'GREEN':
            # Detect incoming vehicle arrival: count increase indicates a new car entered ROI
            if current_vehicle_count > self.previous_lane_count:
                self.last_vehicle_seen_time = now
                # Extend green time dynamically if headroom exists below max_green
                if self.allocated_duration + self.extension_step <= self.max_green:
                    self.allocated_duration += self.extension_step
                else:
                    self.allocated_duration = self.max_green

            self.previous_lane_count = current_vehicle_count

            # Evaluate termination conditions:
            # 1. Base fuzzy duration satisfied AND traffic gap exceeded (Gap-Out)
            time_since_last_car = now - self.last_vehicle_seen_time
            gap_out = (elapsed >= self.allocated_duration) and (time_since_last_car >= self.max_gap)
            
            # 2. Hard limit reached (Max-Out)
            max_out = elapsed >= self.max_green

            if gap_out or max_out or (elapsed >= self.allocated_duration and current_vehicle_count == 0):
                self.current_state = 'YELLOW'
                self.allocated_duration = self.yellow_time
                self.state_start_time = time.time()

        elif self.current_state == 'YELLOW':
            if elapsed >= self.allocated_duration:
                self.current_state = 'RED'
                self.allocated_duration = self.red_time
                self.state_start_time = time.time()

        elif self.current_state == 'RED':
            if elapsed >= self.allocated_duration:
                # Transition back to GREEN: Sample current queue and recompute via Fuzzy Logic
                self.current_state = 'GREEN'
                self.allocated_duration = float(calculate_green_time(current_vehicle_count))
                self.state_start_time = time.time()
                self.last_vehicle_seen_time = time.time()
                self.previous_lane_count = current_vehicle_count

    def get_remaining_time(self) -> int:
        elapsed = time.time() - self.state_start_time
        return max(0, int(round(self.allocated_duration - elapsed)))

    def get_state(self) -> str:
        return self.current_state