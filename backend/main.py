from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.brain.adapter import BrainAdapter
from backend.simulation.world import Simulation

lock = Lock()

ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app):
    app.state.brain = BrainAdapter()
    app.state.sim = Simulation(app.state.brain)
    yield


app = FastAPI(
    title="NeuroDrive API",
    version="0.2.0",
    lifespan=lifespan
)


class SteeringRequest(BaseModel):
    error: float = Field(ge=-180, le=180)


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "online",
        "engine": "FlyBrain"
    }


@app.post("/brain/steer")
def steer(request: SteeringRequest):
    with lock:
        if app.state.sim.status == "running":
            raise HTTPException(409, "Simulation running")

        return app.state.brain.steer(request.error)


@app.post("/brain/reset")
def reset_brain():
    with lock:
        if app.state.sim.status == "running":
            raise HTTPException(409, "Simulation running")

        app.state.brain.reset()

    return {"status": "reset"}


@app.get("/simulation/state")
def get_state():
    with lock:
        return app.state.sim.state()


@app.post("/simulation/step")
def step():
    with lock:
        return app.state.sim.step()


@app.post("/simulation/reset")
def reset():
    with lock:
        return app.state.sim.reset()


@app.post("/simulation/stop")
def stop():
    with lock:
        if app.state.sim.status in ("ready", "running"):
            app.state.sim.status = "stopped"

        return app.state.sim.state()