from pydantic import BaseModel, ConfigDict


class ApiModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class RequestModel(ApiModel):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid")   # unknown fields -> 422


class ModelRef(ApiModel):
    model_name: str
    model_version: str
    calibration: str