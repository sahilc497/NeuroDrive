"""NeuroDrive Phase 8 dashboard. Local simulation only; one server worker."""
from pathlib import Path
from threading import Lock
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from backend.rl.research_session import ResearchSession,SCENARIOS,CONTROLLERS

ROOT=Path(__file__).resolve().parents[1]


class ResetRequest(BaseModel):
    controller:Literal["proportional","ppo","flybrain_original","flybrain_residual_ppo"]="proportional"
    scenario:str="random"
    seed:int=Field(default=60000,ge=0,lt=90000)
    noisy:bool=False


def create_app(session=None):
    session=session if session is not None else ResearchSession()
    lock=Lock()
    app=FastAPI(title="NeuroDrive research simulator",version="0.6.0-preview")
    @app.get("/")
    def index():
        return FileResponse(ROOT/"frontend"/"research.html")
    @app.get("/api/options")
    def options():
        return {"controllers":list(CONTROLLERS),"scenarios":SCENARIOS}
    @app.get("/api/state")
    def state():
        with lock:
            return session.state()
    @app.post("/api/reset")
    def reset(request:ResetRequest):
        with lock:
            try:
                return session.reset(request.controller,request.scenario,request.seed,request.noisy)
            except (ValueError,FileNotFoundError) as error:
                raise HTTPException(422,str(error)) from error
            except Exception as error:
                raise HTTPException(500,str(error)) from error
    @app.post("/api/step")
    def step():
        with lock:
            try:
                return session.step()
            except Exception as error:
                raise HTTPException(500,str(error)) from error
    @app.post("/api/stop")
    def stop():
        with lock:
            return session.stop()
    return app


app=create_app()
