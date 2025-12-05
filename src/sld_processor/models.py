from enum import Enum
from typing import List, Optional, Tuple, Union
from pydantic import BaseModel, Field

class ElementType(str, Enum):
    BUS = "bus"
    LINE = "line"
    TRANSFORMER = "transformer"
    SWITCH = "switch"
    LOAD = "load"
    GENERATOR = "generator"
    CIRCUIT_BREAKER = "circuit_breaker"
    FUSE = "fuse"
    RELAY = "relay"
    METER = "meter"
    MOTOR = "motor"
    GROUND = "ground"
    CONNECTOR = "connector"
    LIGHTING = "lighting"
    CAPACITOR = "capacitor"
    INDUCTOR = "inductor"
    RESISTOR = "resistor"
    DIODE = "diode"
    TEXT = "text"
    UNKNOWN = "unknown"

class BoundingBox(BaseModel):
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x_min + self.x_max) // 2, (self.y_min + self.y_max) // 2

class Annotation(BaseModel):
    text: str
    bbox: Optional[BoundingBox] = None
    confidence: float = 1.0

class SLDElement(BaseModel):
    id: str = Field(..., description="Unique identifier for the element")
    type: ElementType
    label: Optional[str] = None
    bbox: Optional[BoundingBox] = None
    confidence: float = 1.0
    metadata: dict = Field(default_factory=dict)
    annotations: List[Annotation] = Field(default_factory=list)

class Bus(SLDElement):
    type: ElementType = ElementType.BUS
    voltage_kv: Optional[float] = None

class Line(SLDElement):
    type: ElementType = ElementType.LINE
    length_km: Optional[float] = None

class Transformer(SLDElement):
    type: ElementType = ElementType.TRANSFORMER
    hv_kv: Optional[float] = None
    lv_kv: Optional[float] = None

class Switch(SLDElement):
    type: ElementType = ElementType.SWITCH
    is_open: Optional[bool] = None

class Load(SLDElement):
    type: ElementType = ElementType.LOAD
    p_mw: Optional[float] = None

class Generator(SLDElement):
    type: ElementType = ElementType.GENERATOR
    p_mw: Optional[float] = None

class Connection(BaseModel):
    source_id: str
    target_id: str
    type: str = "electrical"

class SLDDiagram(BaseModel):
    filename: str
    original_path: str
    elements: List[Union[Bus, Line, Transformer, Switch, Load, Generator, SLDElement]]
    connections: List[Connection]
    metadata: dict = Field(default_factory=dict)
