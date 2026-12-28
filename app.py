import os
from pathlib import Path

import numpy as np
import xarray as xr
from PIL import Image, ImageFile

from dash import Dash, dcc, html, Input, Output, Patch
import plotly.graph_objects as go


# ============================================================
# EARTHAI 3D — PYTHON-ONLY DASH APPLICATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"

TEXTURE_FILE = Path(
    os.environ.get("EARTH_TEXTURE_FILE", ASSET_DIR / "earth_texture_21600.jpg")
)
WEATHER_FILE = Path(
    os.environ.get("ERA5_FILE", ASSET_DIR / "era5_global_temperature.nc")
)

# Original globe presentation settings
EARTH_RADIUS = 1.0
LAT_POINTS = 241
LON_POINTS = 480
WEATHER_BLEND = 0.48
ROTATION_INTERVAL = 30
ROTATION_STEP = 0.065
CAMERA_DISTANCE = 0.85
CAMERA_HEIGHT = 0.12
AXIS_LIMIT = 1.05

BACKGROUND = "#07111f"
PANEL = "#10243a"
TEXT = "#e7edf7"
MUTED = "#8da9c4"

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = False


def load_texture():
    if not TEXTURE_FILE.exists():
        raise FileNotFoundError(
            f"NASA texture not found: {TEXTURE_FILE}. "
            "Copy earth_texture_21600.jpg into the assets folder."
        )
    print("Loading NASA Earth texture...")
    with Image.open(TEXTURE_FILE) as source:
        image = source.convert("RGB")
        image.thumbnail((1920, 960), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8)


def load_weather():
    if not WEATHER_FILE.exists():
        raise FileNotFoundError(
            f"ERA5 file not found: {WEATHER_FILE}. "
            "Copy era5_global_temperature.nc into the assets folder."
        )

    print("Loading ERA5 temperature...")
    with xr.open_dataset(WEATHER_FILE) as ds:
        if "t2m" not in ds:
            raise KeyError("The ERA5 NetCDF must contain variable 't2m'.")

        field = ds["t2m"]

        # Use the latest available time if the file contains a time dimension.
        for time_name in ("valid_time", "time"):
            if time_name in field.dims and field.sizes[time_name] > 1:
                field = field.isel({time_name: -1})
            elif time_name in field.dims:
                field = field.isel({time_name: 0})

        field = field.squeeze(drop=True)

        if "latitude" not in field.coords or "longitude" not in field.coords:
            raise ValueError("ERA5 data needs latitude and longitude coordinates.")

        lon = field.longitude.values
        normalized_lon = ((lon + 180.0) % 360.0) - 180.0
        field = field.assign_coords(longitude=normalized_lon)
        field = field.sortby("latitude").sortby("longitude")

        mean_value = float(field.mean(skipna=True).values)
        if mean_value > 100:
            field = field - 273.15

        lat_grid = np.linspace(-89.5, 89.5, LAT_POINTS)
        lon_grid = np.linspace(-179.625, 179.625, LON_POINTS)

        sampled = field.interp(
            latitude=lat_grid,
            longitude=lon_grid,
            method="linear"
        ).values.astype(np.float32)

        valid_time = "ERA5 available time"
        for time_name in ("valid_time", "time"):
            if time_name in ds.coords:
                time_values = ds[time_name].values
                valid_time = str(np.asarray(time_values).reshape(-1)[-1])
                break

    if not np.isfinite(sampled).any():
        raise ValueError("ERA5 temperature grid contains no valid values.")

    low = float(np.nanpercentile(sampled, 2))
    high = float(np.nanpercentile(sampled, 98))
    if high <= low:
        high = low + 1.0

    print(f"ERA5 loaded: {valid_time}; {low:.1f} to {high:.1f} °C")
    return lat_grid, lon_grid, sampled, valid_time, low, high


def rgb_hex(rgb):
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb.reshape(-1, 3)]


def build_figure():
    texture = load_texture()
    globe_lat, globe_lon, temperature, valid_time, temp_min, temp_max = load_weather()

    # Earth geometry
    earth_lat = np.linspace(-89.5, 89.5, LAT_POINTS)
    earth_lon = np.linspace(-180.0, 180.0, LON_POINTS, endpoint=False)
    lon2d, lat2d = np.meshgrid(earth_lon, earth_lat)
    lat_rad = np.radians(lat2d)
    lon_rad = np.radians(lon2d)

    x = EARTH_RADIUS * np.cos(lat_rad) * np.cos(lon_rad)
    y = EARTH_RADIUS * np.cos(lat_rad) * np.sin(lon_rad)
    z = EARTH_RADIUS * np.sin(lat_rad)

    h, w, _ = texture.shape
    px = np.clip(((lon2d + 180.0) / 360.0 * (w - 1)).astype(int), 0, w - 1)
    py = np.clip(((90.0 - lat2d) / 180.0 * (h - 1)).astype(int), 0, h - 1)
    colors = rgb_hex(texture[py, px])

    rows, cols = x.shape
    idx = np.arange(rows * cols).reshape(rows, cols)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, :-1].ravel()
    d = idx[1:, 1:].ravel()

    earth = go.Mesh3d(
        x=x.ravel(), y=y.ravel(), z=z.ravel(),
        i=np.concatenate((a, b)),
        j=np.concatenate((b, d)),
        k=np.concatenate((c, c)),
        vertexcolor=colors,
        flatshading=False,
        name="NASA Earth",
        hoverinfo="skip",
        lighting=dict(ambient=0.88, diffuse=0.65, specular=0.12, roughness=0.85)
    )

    # ERA5 temperature overlay on a slightly raised globe surface
    temp_lon2d, temp_lat2d = np.meshgrid(globe_lon, globe_lat)
    tr = EARTH_RADIUS * 1.008
    tlat = np.radians(temp_lat2d)
    tlon = np.radians(temp_lon2d)
    tx = tr * np.cos(tlat) * np.cos(tlon)
    ty = tr * np.cos(tlat) * np.sin(tlon)
    tz = tr * np.sin(tlat)

    temp_surface = go.Surface(
        x=tx, y=ty, z=tz,
        surfacecolor=temperature,
        colorscale="RdBu_r",
        cmin=temp_min, cmax=temp_max,
        opacity=WEATHER_BLEND,
        showscale=True,
        colorbar=dict(
            title=dict(text="Temperature (°C)", font=dict(color=TEXT)),
            thickness=14, len=0.68,
            tickfont=dict(color=TEXT),
            outlinewidth=0
        ),
        customdata=np.dstack((temp_lat2d, temp_lon2d)),
        hovertemplate=(
            "Latitude: %{customdata[0]:.2f}°<br>"
            "Longitude: %{customdata[1]:.2f}°<br>"
            "Temperature: %{surfacecolor:.2f} °C"
            "<extra></extra>"
        ),
        name="ERA5 temperature"
    )

    fig = go.Figure(data=[earth, temp_surface])
    fig.update_layout(
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font=dict(color=TEXT, family="Arial"),
        margin=dict(l=0, r=0, t=8, b=0),
        height=820,
        showlegend=False,
        uirevision="earthai-fixed",
        scene=dict(
            bgcolor=BACKGROUND,
            xaxis=dict(visible=False, range=[-AXIS_LIMIT, AXIS_LIMIT]),
            yaxis=dict(visible=False, range=[-AXIS_LIMIT, AXIS_LIMIT]),
            zaxis=dict(visible=False, range=[-AXIS_LIMIT, AXIS_LIMIT]),
            aspectmode="cube",
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(
                eye=dict(x=0, y=-CAMERA_DISTANCE, z=CAMERA_HEIGHT),
                up=dict(x=0, y=0, z=1),
                projection=dict(type="orthographic")
            )
        )
    )
    return fig, valid_time, temp_min, temp_max


print("Starting EarthAI 3D...")
FIGURE, VALID_TIME, TEMP_MIN, TEMP_MAX = build_figure()

app = Dash(__name__)
server = app.server
app.title = "EarthAI 3D | Global Weather Visualization"

app.layout = html.Div(
    style={
        "backgroundColor": BACKGROUND,
        "minHeight": "100vh",
        "margin": "0",
        "padding": "0",
        "color": TEXT,
        "fontFamily": "Arial, sans-serif",
        "overflow": "hidden"
    },
    children=[
        html.Div(
            style={
                "height": "68px",
                "display": "flex",
                "alignItems": "center",
                "justifyContent": "space-between",
                "padding": "0 28px",
                "backgroundColor": "#091827",
                "borderBottom": "1px solid #18334d"
            },
            children=[
                html.Div([
                    html.Div("EarthAI 3D", style={"fontSize": "23px", "fontWeight": "700"}),
                    html.Div("GLOBAL WEATHER VISUALIZATION",
                             style={"fontSize": "10px", "letterSpacing": "2.5px", "color": MUTED})
                ]),
                html.Div("ERA5 · 2m AIR TEMPERATURE",
                         style={"fontSize": "11px", "letterSpacing": "1.5px", "color": MUTED})
            ]
        ),
        html.Div(
            style={"display": "flex", "minHeight": "calc(100vh - 68px)"},
            children=[
                html.Div(
                    style={
                        "width": "230px",
                        "minWidth": "230px",
                        "backgroundColor": "#0a1a2a",
                        "borderRight": "1px solid #18334d",
                        "padding": "24px 18px",
                        "boxSizing": "border-box"
                    },
                    children=[
                        html.Div("GLOBAL DATA", style={"fontSize": "10px", "letterSpacing": "2px", "color": MUTED}),
                        html.Div("2m Air Temperature", style={"fontSize": "14px", "marginTop": "14px"}),
                        html.Div("ERA5 Reanalysis", style={"fontSize": "12px", "color": MUTED, "marginTop": "7px"}),
                        html.Hr(style={"borderColor": "#18334d", "margin": "22px 0"}),
                        html.Div("TEMPERATURE RANGE", style={"fontSize": "10px", "letterSpacing": "1.5px", "color": MUTED}),
                        html.Div(f"{TEMP_MIN:.1f}°C to {TEMP_MAX:.1f}°C",
                                 style={"fontSize": "14px", "marginTop": "12px"}),
                        html.Hr(style={"borderColor": "#18334d", "margin": "22px 0"}),
                        html.Div("DATA TIME", style={"fontSize": "10px", "letterSpacing": "1.5px", "color": MUTED}),
                        html.Div(VALID_TIME, style={"fontSize": "11px", "marginTop": "12px", "lineHeight": "1.5"})
                    ]
                ),
                html.Div(
                    style={"flex": "1", "minWidth": "0", "padding": "0"},
                    children=[
                        dcc.Graph(
                            id="earth-globe",
                            figure=FIGURE,
                            style={"height": "calc(100vh - 68px)", "width": "100%"},
                            config={
                                "responsive": True,
                                "displayModeBar": False,
                                "scrollZoom": True,
                                "doubleClick": False
                            }
                        ),
                        dcc.Interval(
                            id="earth-rotation",
                            interval=ROTATION_INTERVAL,
                            n_intervals=0
                        )
                    ]
                )
            ]
        )
    ]
)


@app.callback(
    Output("earth-globe", "figure"),
    Input("earth-rotation", "n_intervals"),
    prevent_initial_call=True
)
def rotate_earth(interval_count):
    # Fixed viewer + reverse camera orbit gives the visual effect of
    # Earth geometry rotating West-to-East around its north-south axis.
    angle = (interval_count * ROTATION_STEP) % (2.0 * np.pi)
    horizontal = np.sqrt(max(CAMERA_DISTANCE**2 - CAMERA_HEIGHT**2, 0.01))

    patch = Patch()
    patch["layout"]["scene"]["camera"]["eye"] = {
        "x": -horizontal * np.sin(angle),
        "y": -horizontal * np.cos(angle),
        "z": CAMERA_HEIGHT
    }
    patch["layout"]["scene"]["camera"]["up"] = {"x": 0, "y": 0, "z": 1}
    return patch


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8050"))
    print(f"EarthAI 3D running on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
