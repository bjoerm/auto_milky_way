import tomllib
from pathlib import Path
from pydantic import BaseModel, Field

class PathsConfig(BaseModel):
    input_dir: str = "input"
    output_dir: str = "output"
    darktable_cli_path: str = "darktable-cli"
    lightcraft_cli_path: str = "lightcraft-cli"
    raw_engine: str = "darktable"  # "darktable" or "lightcraft"

class ProcessingConfig(BaseModel):
    color_temperature: int = 5000
    exposure_boost_ev: float = 0.5
    clahe_clip_limit: float = 1.8
    clahe_tile_grid_size: int = 16
    sky_threshold: int = 30
    mask_blur_radius: int = 21
    saturation_boost: float = 1.3
    milky_way_brightness_multiplier: float = 1.0
    milky_way_percentile_min: float = 30.0
    milky_way_percentile_max: float = 99.0
    milky_way_mask_exponent: float = 1.3
    milky_way_rb_suppression: float = 0.8
    milky_way_horizon_suppression: float = 0.5
    
    # Multi-signal detection weights
    mw_star_density_weight: float = 0.55
    mw_nebulosity_weight: float = 0.45
    mw_lp_suppression_strength: float = 0.75
    mw_confidence_threshold: float = 0.05

    # Astrophotography popping enhancement controls
    sky_denoise_strength: float = 14.0
    sky_dehaze_strength: float = 0.28
    mw_clarity_fine_strength: float = 0.0
    mw_clarity_broad_strength: float = 0.85
    mw_core_luminance_boost: float = 0.25
    mw_vibrance_boost: float = 0.40

class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)

def load_config(config_path: str = "options.toml") -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        # Return default if not exists
        return AppConfig()
        
    with open(path, "rb") as f:
        data = tomllib.load(f)
        
    return AppConfig(**data)
