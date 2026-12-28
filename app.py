
import os
from pathlib import Path

import numpy as np
import xarray as xr
from PIL import Image, ImageFile

from dash import Dash, dcc, html, Input, Output, Patch
import plotly.graph_objects as go


# ============================================================
# EARTHAI 3D — GLOBAL WEATHER VISUALIZATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"

TEXTURE_FILE = Path(
    os.environ.get(
        "EARTH_TEXTURE_FILE",
        ASSET_DIR / "earth_texture_21600.jpg"
    )
)

WEATHER_FILE = Path(
    os.environ.get(
        "ERA5_FILE",
        ASSET_DIR / "era5_global_temperature.nc"
    )
)


# ============================================================
# CONFIGURATION
# ============================================================

EARTH_RADIUS = 1.0

LAT_POINTS = 241
LON_POINTS = 480

WEATHER_BLEND = 0.42

ROTATION_INTERVAL = 30
ROTATION_STEP = 0.065

# IMPORTANT: Camera must be outside the Earth.
CAMERA_DISTANCE = 2.35
CAMERA_HEIGHT = 0.35

AXIS_LIMIT = 1.12

TEXTURE_WIDTH = 1440
TEXTURE_HEIGHT = 720

BACKGROUND = "#07111f"
TEXT = "#e7edf7"
MUTED = "#8da9c4"

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = False


# ============================================================
# NASA TEXTURE
# ============================================================

def load_texture():

    if not TEXTURE_FILE.exists():
        raise FileNotFoundError(
            f"NASA texture not found: {TEXTURE_FILE}"
        )

    print("Loading optimized NASA Earth texture...")

    with Image.open(TEXTURE_FILE) as source:

        source.draft(
            "RGB",
            (TEXTURE_WIDTH, TEXTURE_HEIGHT)
        )

        image = source.convert("RGB")

        image.thumbnail(
            (TEXTURE_WIDTH, TEXTURE_HEIGHT),
            Image.Resampling.LANCZOS
        )

        texture = np.asarray(
            image,
            dtype=np.uint8
        )

    print(
        f"NASA texture loaded: "
        f"{texture.shape[1]} x {texture.shape[0]}"
    )

    return texture


# ============================================================
# ERA5 DATA
# ============================================================

def load_weather():

    if not WEATHER_FILE.exists():
        raise FileNotFoundError(
            f"ERA5 file not found: {WEATHER_FILE}"
        )

    print("Loading ERA5 temperature data...")

    with xr.open_dataset(WEATHER_FILE) as ds:

        if "t2m" not in ds:
            raise KeyError(
                "ERA5 NetCDF must contain variable t2m."
            )

        field = ds["t2m"]

        for time_name in ("valid_time", "time"):

            if time_name in field.dims:
                field = field.isel(
                    {time_name: -1}
                )

        field = field.squeeze(drop=True)

        longitude = field.longitude.values

        normalized_lon = (
            (longitude + 180.0) % 360.0
        ) - 180.0

        field = field.assign_coords(
            longitude=normalized_lon
        )

        field = (
            field
            .sortby("latitude")
            .sortby("longitude")
        )

        mean_value = float(
            field.mean(skipna=True).values
        )

        if mean_value > 100:
            field = field - 273.15

        # Add cyclic longitude copies so interpolation
        # also works correctly at the international date line.
        west = field.assign_coords(
            longitude=field.longitude - 360
        )

        east = field.assign_coords(
            longitude=field.longitude + 360
        )

        field = xr.concat(
            [west, field, east],
            dim="longitude"
        ).sortby("longitude")

        globe_lat = np.linspace(
            -89.5,
            89.5,
            LAT_POINTS
        )

        # Duplicate longitude endpoint closes the globe.
        globe_lon = np.linspace(
            -180.0,
            180.0,
            LON_POINTS + 1
        )

        temperature = field.interp(
            latitude=globe_lat,
            longitude=globe_lon,
            method="linear"
        ).values.astype(np.float32)

        # Explicitly close the weather-data seam.
        temperature[:, -1] = temperature[:, 0]

        valid_time = "ERA5 available time"

        for time_name in ("valid_time", "time"):

            if time_name in ds.coords:

                valid_time = str(
                    np.asarray(
                        ds[time_name].values
                    ).reshape(-1)[-1]
                )

                break

    if not np.isfinite(temperature).any():
        raise ValueError(
            "ERA5 temperature grid contains no valid values."
        )

    low = float(
        np.nanpercentile(temperature, 2)
    )

    high = float(
        np.nanpercentile(temperature, 98)
    )

    if high <= low:
        high = low + 1.0

    print(
        f"ERA5 loaded: {valid_time}; "
        f"{low:.1f} to {high:.1f} °C"
    )

    return (
        globe_lat,
        globe_lon,
        temperature,
        valid_time,
        low,
        high
    )


# ============================================================
# TEMPERATURE COLOUR MAP
# ============================================================

def temperature_rgb(values, low, high):

    stops = np.array(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        dtype=np.float32
    )

    palette = np.array(
        [
            [35, 75, 150],
            [95, 175, 215],
            [235, 240, 240],
            [250, 150, 105],
            [160, 20, 45]
        ],
        dtype=np.float32
    )

    normalized = np.clip(
        (values - low) / (high - low),
        0.0,
        1.0
    )

    output = np.empty(
        values.shape + (3,),
        dtype=np.float32
    )

    for channel in range(3):

        output[..., channel] = np.interp(
            normalized,
            stops,
            palette[:, channel]
        )

    return output


# ============================================================
# BUILD EARTH
# ============================================================

def build_figure():

    texture = load_texture()

    (
        globe_lat,
        globe_lon,
        temperature,
        valid_time,
        temp_min,
        temp_max
    ) = load_weather()

    print("Building EarthAI 3D globe...")

    # --------------------------------------------------------
    # GEOMETRY
    # --------------------------------------------------------

    lon2d, lat2d = np.meshgrid(
        globe_lon,
        globe_lat
    )

    lat_rad = np.radians(lat2d)
    lon_rad = np.radians(lon2d)

    x = (
        EARTH_RADIUS
        * np.cos(lat_rad)
        * np.cos(lon_rad)
    )

    y = (
        EARTH_RADIUS
        * np.cos(lat_rad)
        * np.sin(lon_rad)
    )

    z = (
        EARTH_RADIUS
        * np.sin(lat_rad)
    )

    # --------------------------------------------------------
    # NASA IMAGE MAPPING
    # --------------------------------------------------------

    h, w, _ = texture.shape

    px = np.clip(
        (
            (lon2d + 180.0)
            / 360.0
            * (w - 1)
        ).astype(np.int32),
        0,
        w - 1
    )

    py = np.clip(
        (
            (90.0 - lat2d)
            / 180.0
            * (h - 1)
        ).astype(np.int32),
        0,
        h - 1
    )

    nasa_rgb = texture[py, px].astype(
        np.float32
    )

    # Explicitly close NASA texture seam.
    nasa_rgb[:, -1] = nasa_rgb[:, 0]

    # --------------------------------------------------------
    # BLEND ERA5 TEMPERATURE WITH NASA TEXTURE
    # --------------------------------------------------------

    weather_rgb = temperature_rgb(
        temperature,
        temp_min,
        temp_max
    )

    valid = np.isfinite(temperature)

    blended = nasa_rgb.copy()

    blended[valid] = (
        nasa_rgb[valid] * (1.0 - WEATHER_BLEND)
        +
        weather_rgb[valid] * WEATHER_BLEND
    )

    blended = np.clip(
        blended,
        0,
        255
    ).astype(np.uint8)

    blended[:, -1] = blended[:, 0]

    vertex_colors = [
        f"#{r:02x}{g:02x}{b:02x}"
        for r, g, b in blended.reshape(-1, 3)
    ]

    # --------------------------------------------------------
    # MESH TRIANGLES
    # --------------------------------------------------------

    rows, cols = x.shape

    idx = np.arange(
        rows * cols,
        dtype=np.int32
    ).reshape(rows, cols)

    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, :-1].ravel()
    d = idx[1:, 1:].ravel()

    i = np.concatenate((a, b))
    j = np.concatenate((b, d))
    k = np.concatenate((c, c))

    # --------------------------------------------------------
    # HOVER INFORMATION
    # --------------------------------------------------------

    customdata = np.stack(
        [
            lat2d,
            lon2d,
            np.nan_to_num(
                temperature,
                nan=-9999.0
            )
        ],
        axis=-1
    ).reshape(-1, 3)

    # --------------------------------------------------------
    # SINGLE SPHERE MESH
    # --------------------------------------------------------

    earth = go.Mesh3d(

        x=x.ravel(),
        y=y.ravel(),
        z=z.ravel(),

        i=i,
        j=j,
        k=k,

        vertexcolor=vertex_colors,

        customdata=customdata,

        flatshading=False,

        name="EarthAI Global Weather",

        hovertemplate=(
            "Latitude: %{customdata[0]:.2f}°<br>"
            "Longitude: %{customdata[1]:.2f}°<br>"
            "Temperature: %{customdata[2]:.2f} °C"
            "<extra></extra>"
        ),

        lighting=dict(
            ambient=0.92,
            diffuse=0.55,
            specular=0.08,
            roughness=0.9
        ),

        lightposition=dict(
            x=100,
            y=200,
            z=300
        )

    )

    # --------------------------------------------------------
    # FIGURE
    # --------------------------------------------------------

    fig = go.Figure(
        data=[earth]
    )

    fig.update_layout(

        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,

        font=dict(
            color=TEXT,
            family="Arial"
        ),

        margin=dict(
            l=0,
            r=0,
            t=0,
            b=0
        ),

        height=820,

        showlegend=False,

        uirevision="earthai-fixed",

        scene=dict(

            bgcolor=BACKGROUND,

            xaxis=dict(
                visible=False,
                range=[-AXIS_LIMIT, AXIS_LIMIT]
            ),

            yaxis=dict(
                visible=False,
                range=[-AXIS_LIMIT, AXIS_LIMIT]
            ),

            zaxis=dict(
                visible=False,
                range=[-AXIS_LIMIT, AXIS_LIMIT]
            ),

            aspectmode="cube",

            aspectratio=dict(
                x=1,
                y=1,
                z=1
            ),

            camera=dict(

                # Camera is now safely outside the Earth.
                eye=dict(
                    x=0,
                    y=-CAMERA_DISTANCE,
                    z=CAMERA_HEIGHT
                ),

                up=dict(
                    x=0,
                    y=0,
                    z=1
                ),

                projection=dict(
                    type="orthographic"
                )

            )

        )

    )

    print("EarthAI 3D globe created successfully.")

    return (
        fig,
        valid_time,
        temp_min,
        temp_max
    )


# ============================================================
# START APPLICATION
# ============================================================

print("Starting EarthAI 3D...")

(
    FIGURE,
    VALID_TIME,
    TEMP_MIN,
    TEMP_MAX
) = build_figure()


app = Dash(__name__)

server = app.server

app.title = "EarthAI 3D | Global Weather Visualization"


# ============================================================
# USER INTERFACE
# ============================================================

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

        # HEADER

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

                    html.Div(
                        "EarthAI 3D",
                        style={
                            "fontSize": "23px",
                            "fontWeight": "700"
                        }
                    ),

                    html.Div(
                        "GLOBAL WEATHER VISUALIZATION",
                        style={
                            "fontSize": "10px",
                            "letterSpacing": "2.5px",
                            "color": MUTED
                        }
                    )

                ]),

                html.Div(
                    "ERA5 · 2m AIR TEMPERATURE",
                    style={
                        "fontSize": "11px",
                        "letterSpacing": "1.5px",
                        "color": MUTED
                    }
                )

            ]

        ),

        # MAIN AREA

        html.Div(

            style={

                "display": "flex",

                "minHeight": "calc(100vh - 68px)"

            },

            children=[

                # SIDEBAR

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

                        html.Div(
                            "GLOBAL DATA",
                            style={
                                "fontSize": "10px",
                                "letterSpacing": "2px",
                                "color": MUTED
                            }
                        ),

                        html.Div(
                            "2m Air Temperature",
                            style={
                                "fontSize": "14px",
                                "marginTop": "14px"
                            }
                        ),

                        html.Div(
                            "ERA5 Reanalysis",
                            style={
                                "fontSize": "12px",
                                "color": MUTED,
                                "marginTop": "7px"
                            }
                        ),

                        html.Hr(
                            style={
                                "borderColor": "#18334d",
                                "margin": "22px 0"
                            }
                        ),

                        html.Div(
                            "TEMPERATURE RANGE",
                            style={
                                "fontSize": "10px",
                                "letterSpacing": "1.5px",
                                "color": MUTED
                            }
                        ),

                        html.Div(
                            f"{TEMP_MIN:.1f}°C to {TEMP_MAX:.1f}°C",
                            style={
                                "fontSize": "14px",
                                "marginTop": "12px"
                            }
                        ),

                        html.Hr(
                            style={
                                "borderColor": "#18334d",
                                "margin": "22px 0"
                            }
                        ),

                        html.Div(
                            "DATA TIME",
                            style={
                                "fontSize": "10px",
                                "letterSpacing": "1.5px",
                                "color": MUTED
                            }
                        ),

                        html.Div(
                            VALID_TIME,
                            style={
                                "fontSize": "11px",
                                "marginTop": "12px",
                                "lineHeight": "1.5"
                            }
                        )

                    ]

                ),

                # GLOBE

                html.Div(

                    style={

                        "flex": "1",

                        "minWidth": "0",

                        "padding": "0"

                    },

                    children=[

                        dcc.Graph(

                            id="earth-globe",

                            figure=FIGURE,

                            style={

                                "height": "calc(100vh - 68px)",

                                "width": "100%"

                            },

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


# ============================================================
# AUTOMATIC ROTATION
# ============================================================

@app.callback(

    Output(
        "earth-globe",
        "figure"
    ),

    Input(
        "earth-rotation",
        "n_intervals"
    ),

    prevent_initial_call=True

)

def rotate_earth(interval_count):

    angle = (
        interval_count * ROTATION_STEP
    ) % (2.0 * np.pi)

    horizontal = np.sqrt(
        CAMERA_DISTANCE ** 2
        - CAMERA_HEIGHT ** 2
    )

    patch = Patch()

    patch["layout"]["scene"]["camera"]["eye"] = {

        "x": -horizontal * np.sin(angle),

        "y": -horizontal * np.cos(angle),

        "z": CAMERA_HEIGHT

    }

    patch["layout"]["scene"]["camera"]["up"] = {

        "x": 0,

        "y": 0,

        "z": 1

    }

    return patch


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            "8050"
        )
    )

    print(
        f"EarthAI 3D running on port {port}"
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
