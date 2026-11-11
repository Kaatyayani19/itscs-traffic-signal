import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# 1. Define Input (Vehicles: 0 to 20) and Output (Green Light Time: 10 to 60s)
vehicles = ctrl.Antecedent(np.arange(0, 21, 1), 'vehicles')
green_time = ctrl.Consequent(np.arange(10, 61, 1), 'green_time')

# 2. Define Membership Functions (Triangular curves)
# Low: peaks at 0, drops to 0 at 8
vehicles['low'] = fuzz.trimf(vehicles.universe, [0, 0, 8])
# Medium: starts at 4, peaks at 10, drops at 16
vehicles['medium'] = fuzz.trimf(vehicles.universe, [4, 10, 16])
# High: starts at 12, peaks at 20
vehicles['high'] = fuzz.trimf(vehicles.universe, [12, 20, 20])

# Green Light Durations
green_time['short'] = fuzz.trimf(green_time.universe, [10, 10, 25])
green_time['medium'] = fuzz.trimf(green_time.universe, [20, 35, 45])
green_time['long'] = fuzz.trimf(green_time.universe, [40, 60, 60])

# 3. IF-THEN Rules
rule1 = ctrl.Rule(vehicles['low'], green_time['short'])
rule2 = ctrl.Rule(vehicles['medium'], green_time['medium'])
rule3 = ctrl.Rule(vehicles['high'], green_time['long'])

# 4. Build Control System Simulation
traffic_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
traffic_sim = ctrl.ControlSystemSimulation(traffic_ctrl)

def calculate_green_time(car_count: int) -> int:
    """Takes vehicle count and returns dynamic green light time in seconds via Defuzzification."""
    bounded_count = min(max(car_count, 0), 20)
    traffic_sim.input['vehicles'] = bounded_count
    traffic_sim.compute()
    return int(round(traffic_sim.output['green_time']))

# Standalone test when running this file directly
if __name__ == "__main__":
    print("Testing Fuzzy Controller:")
    test_cases = [0, 2, 5, 8, 12, 17, 20]
    for count in test_cases:
        allocated = calculate_green_time(count)
        print(f"Vehicle Count: {count:2d} -> Allocated Green Time: {allocated:2d} seconds")