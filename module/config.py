"""Configuration for CARLA closed-loop Alpamayo pipeline."""

# Alpamayo Configuration
# The camera count and rig are version-specific and come from the selected
# ``--version`` adapter (module.adapters); they are no longer fixed here.
IMG_HEIGHT = 1080
IMG_WIDTH = 1920
IMG_CHANNELS = 3
# Cap on the pinhole render width behind each Kannala-Brandt camera (module.fisheye).
# The 120-degree cameras need ~4550 px for the full center focal length; 2880 keeps
# them at ~0.65x of it, still about twice the resolution the models consume.
FISHEYE_RENDER_MAX_WIDTH = 2880
# Offscreen Epic rendering can flicker heavily with CARLA camera postprocess bloom/exposure.
CAMERA_ENABLE_POSTPROCESS_EFFECTS = True
NUM_HISTORY = 16
NUM_FRAMES = 4
NUM_TRAJ_SAMPLES = 1
# Seed set before every trajectory inference. Alpamayo samples its CoT (temperature
# 0.6) and diffusion noise; reusing one seed keeps consecutive plans comparable
# instead of jumping by several metres between 0.1 s ticks.
INFERENCE_SEED = 42

# Video Configuration
SAVE_VIDEO = True
OUTPUT_VIDEO = "carla_alpamayo_closed_loop_result.mp4"
OPEN_LOOP_OUTPUT_VIDEO = "carla_alpamayo_open_loop_result.mp4"
LIVE_OPEN_LOOP_OUTPUT_VIDEO = "carla_alpamayo_live_open_loop_result.mp4"
VIDEO_FPS = 10
PYGAME_WINDOW_WIDTH = 1280
PYGAME_WINDOW_HEIGHT = 900

# CARLA Configuration
CARLA_MAP = "Town03"  # Urban-style map
NPC_VEHICLE_COUNT = 50
NPC_WALKER_COUNT = 50
NPC_EXCLUDED_VEHICLE_KEYWORDS = (
    "ambulance",
    "carlacola",
    "cybertruck",
    "firetruck",
    "fusorosa",
    "sprinter",
)

# Ego vehicle (vehicle.lincoln.mkz_2020). Alpamayo's ego frame and the calibrated
# camera rig are anchored at the rear axle; this is its x offset from the CARLA
# actor origin, and the wheelbase, both measured on CARLA 0.9.16.
EGO_REAR_AXLE_X = -1.3886
EGO_WHEELBASE_M = 2.86
# Forward-center cameras are raised this far above the ego bounding box.
CAMERA_BODY_CLEARANCE_M = 0.08

# Control config
CONTROL_DT = 0.1
# Closed loop (sync): plan once, then execute this many CONTROL_DT steps of the plan
# before the next inference (--control-steps). 1 replans every tick; CARLA's official
# Alpamayo example executes 10 (1 s) with the simulation paused during inference.
CONTROL_STEPS = 1
# Throttle while the first observation window fills after a spawn or respawn (the
# official example's bootstrap), so the first plan does not start from rest. The
# official 0.25 leaves the 0.9.16 MKZ in neutral for 1.6 s, past the 1.5 s window of
# versions 1, 1.5 and 2; 0.45 engages first gear after 0.9 s.
BOOTSTRAP_THROTTLE = 0.45

# Async closed loop: brake instead of following a prediction older than this
# (simulation seconds since its inputs were captured).
TRAJECTORY_MAX_AGE_SEC = 3.0

# Auto-respawn after collision.
RESPAWN_COLLISION_COOLDOWN_FRAMES = 10

# Trajectory tracker (module.trajectory_follower), the defaults of CARLA's official
# Alpamayo example: pure-pursuit steering from the rear axle to the first plan point
# TRACKER_LOOKAHEAD_M past the nearest one, normalized by TRACKER_MAX_WHEEL_ANGLE_DEG and
# rate-limited; a PID on the plan's speed at the current trajectory time step. A
# planned speed at or below TRACKER_STOP_TARGET_SPEED_MPS is a stop: brake at least
# TRACKER_MIN_STOP_BRAKE while moving, TRACKER_HOLD_BRAKE below TRACKER_HOLD_SPEED_MPS.
TRACKER_LOOKAHEAD_M = 3.0
TRACKER_MAX_WHEEL_ANGLE_DEG = 70.0
TRACKER_STEERING_GAIN = 1.0
TRACKER_MAX_STEER_RATE_PER_S = 1.0
TRACKER_SPEED_KP = 0.35
TRACKER_SPEED_KI = 0.04
TRACKER_SPEED_KD = 0.02
TRACKER_SPEED_INTEGRAL_LIMIT = 5.0
TRACKER_STOP_TARGET_SPEED_MPS = 0.25
TRACKER_HOLD_SPEED_MPS = 0.15
TRACKER_MIN_STOP_BRAKE = 0.25
TRACKER_HOLD_BRAKE = 1.0
# CARLA 0.9.16 calibration, not in the official tracker: throttle that holds a steady
# speed on a flat road for the MKZ 2020 (linear in m/s), added to the PID effort when
# the plan does not request a stop.
TRACKER_FF_THROTTLE_AT_ZERO = 0.36
TRACKER_FF_THROTTLE_PER_MPS = 0.0167
# The feedforward fades to zero as the ego exceeds the planned speed by this much, so a
# slowing plan brakes (on Bench2Drive the ego coasted into a stopped car otherwise).
TRACKER_FF_FADE_MPS = 0.5
# Replanning every tick (--control-steps 1) always sits at the plan's first 0.1 s step,
# which from rest is below the stop speed, so the ego never pulls away. That mode reads
# the speed this many steps ahead instead; the official cycle and --async read the
# plan at the ticks elapsed since its inputs.
PER_TICK_SPEED_LEAD_STEPS = 10
# A plan made at rest often waits 1-3 s before moving. Driving only its first steps and
# replanning from rest pushes that start back every time, so the ego never pulls away.
# Such a plan is followed from its start when it reaches TRACKER_LAUNCH_MIN_SPEED_MPS
# within this many seconds; longer waits (mostly yields) and plans that only creep
# ("remain stopped" with a few cm/s of drift) still hold.
TRACKER_LAUNCH_WINDOW_S = 3.0
TRACKER_LAUNCH_MIN_SPEED_MPS = 1.0
