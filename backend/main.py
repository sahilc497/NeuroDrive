"""NeuroDrive local simulation API. Start with one Uvicorn worker."""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.brain.adapter import BrainAdapter
from backend.simulation.scenarios import SCENARIOS, MOVING_SCENARIOS, random_obstacles
from backend.simulation.world import Simulation
from backend.simulation.bicycle_world import BicycleNavigation
from backend.simulation.road_dashboard import RoadDashboardSimulation, ROAD_SCENARIOS
from backend.simulation.intersection_dashboard import (
    IntersectionDashboardSimulation, INTERSECTION_SCENARIOS,
)

ALL_ROAD_SCENARIOS = ROAD_SCENARIOS | INTERSECTION_SCENARIOS

ROOT = Path(__file__).resolve().parent.parent
lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.brain = BrainAdapter()
    app.state.sim = Simulation(app.state.brain)
    app.state.scenario = "single"
    app.state.motion_model = "legacy" 
    app.state.seed = 42
    app.state.sim.obstacles = list(SCENARIOS["single"])
    app.state.sim.reset()
    yield


app = FastAPI(title="NeuroDrive", version="0.4.0", lifespan=lifespan)


class SteeringRequest(BaseModel):
    error: float = Field(ge=-180, le=180)


class ScenarioRequest(BaseModel):
    scenario: Literal[
        "single", "multiple", "corridor", "random", "dynamic",
        "road_straight", "road_curve", "road_s_curve",
        "road_straight_heading_error", "road_left_arc_r3",
        "road_tight_right_arc", "road_reverse_s_curve",
        "road_long_s_faster", "road_angled_narrow_straight",
        "road_signal_red_wait", "road_signal_green_pass", "road_signal_late_green",
        "road_traffic_clear_before_arrival", "road_traffic_cross_during_green",
        "road_traffic_two_crossings", "road_traffic_red_with_cross_traffic",
    ]
    seed: int = Field(default=42, ge=0, le=2147483647)
    motion_model: Literal["legacy", "bicycle", "road"] = "legacy"
    controller: Literal["flybrain", "proportional"] = "flybrain"
    lane_width: float = Field(default=1.2, ge=0.85, le=1.8)
    initial_offset: float = Field(default=0.0, ge=-0.35, le=0.35)


def current_state():
    """Call while holding lock; keep the world model unchanged."""
    return {
        **app.state.sim.state(),
        "scenario": app.state.scenario,
        "motion_model": app.state.motion_model,
        "seed": app.state.seed,
    }


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/health")
def health():
    return {"status": "online", "engine": "FlyBrain"}


@app.post("/brain/steer")
def steer(request: SteeringRequest):
    with lock:
        if app.state.sim.status == "running":
            raise HTTPException(409, "Reset or stop the simulation first.")
        return app.state.brain.steer(request.error)


@app.post("/brain/reset")
def reset_brain():
    with lock:
        if app.state.sim.status == "running":
            raise HTTPException(409, "Reset or stop the simulation first.")
        app.state.brain.reset()
        return {"status": "reset"}


@app.get("/simulation/state")
def simulation_state():
    with lock:
        return current_state()


@app.post("/simulation/step")
def simulation_step():
    with lock:
        app.state.sim.step()
        return current_state()


@app.post("/simulation/reset")
def simulation_reset():
    with lock:
        app.state.sim.reset()
        return current_state()


@app.post("/simulation/stop")
def simulation_stop():
    with lock:
        if app.state.sim.status in ("ready", "running"):
            app.state.sim.status = "stopped"
        return current_state()


@app.post("/simulation/scenario")
def change_scenario(request: ScenarioRequest):
    if request.motion_model == "road":
        if request.scenario not in ALL_ROAD_SCENARIOS:
            raise HTTPException(422, "Choose a road environment for road mode.")
        with lock:
            try:
                if request.scenario in INTERSECTION_SCENARIOS:
                    candidate = IntersectionDashboardSimulation(
                        app.state.brain, request.scenario, request.controller,
                    )
                else:
                    candidate = RoadDashboardSimulation(
                        app.state.brain, request.scenario, request.controller,
                        request.lane_width, request.initial_offset,
                    )
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            app.state.sim = candidate
            app.state.motion_model = "road"
            app.state.scenario = request.scenario
            app.state.seed = request.seed
            return current_state()

    if request.scenario in ALL_ROAD_SCENARIOS:
        raise HTTPException(422, "Choose road mode for road environments.")

    # Generate and validate before altering the current simulation.
    try:
        obstacles = (
            random_obstacles(count=3, seed=request.seed)
            if request.scenario == "random"
            else SCENARIOS[request.scenario]
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    with lock:
        if request.motion_model == "bicycle":
            app.state.sim = BicycleNavigation(
                app.state.brain,
                obstacles,
                moving_obstacles=MOVING_SCENARIOS.get(
                    request.scenario, []
                )
            )
        else:
            if not isinstance(app.state.sim, Simulation):
                app.state.sim = Simulation(app.state.brain)

            app.state.sim.obstacles = list(obstacles)
            app.state.sim.moving_obstacles = list(
                MOVING_SCENARIOS.get(request.scenario, [])
            )
            app.state.sim.reset()

        app.state.motion_model = request.motion_model
        app.state.scenario = request.scenario
        app.state.seed = request.seed
        return current_state()
