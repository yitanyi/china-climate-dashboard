
import dash_bootstrap_components as dbc
from dash import dcc, html
from config import CITIES_DATA
from utils.helpers import image_to_base64
import plotly.graph_objects as go


china_map = go.Figure()
china_map.add_trace(go.Scattermapbox(lat=[], lon=[], mode='markers', marker=dict(size=0)))
china_map.update_layout(
    mapbox=dict(style="open-street-map", zoom=3, center=dict(lat=35, lon=105)),
    margin={"r":0,"t":0,"l":0,"b":0},
    height=650,
    width=410
)


image_base64 = image_to_base64("assets/background.png")
background_style = f"url('data:image/png;base64,{image_base64}') no-repeat center center fixed" if image_base64 else "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"

def create_layout():
 
    return dbc.Container([
        html.Div([
            # 欢迎界面
            html.Div(
                id='welcome-container',
                children=[
                    dbc.Row([
                        dbc.Col([
                            html.Div([
                                html.Div([
                                    html.Span("气象万千·华夏云图", 
                                             className="text-center title-special",
                                             style={'verticalAlign': 'middle', 'fontSize': '4rem'})
                                ], style={'textAlign': 'center', 'marginBottom': '1rem'}),
                                html.P("探索中国主要城市的气候变化规律，分析温度、降水、风速等多维度数据",
                                      className="text-center mb-3",
                                      style={'color': '#7f8c8d', 'fontSize': '18px', 'fontFamily': 'SimHei'}),
                                html.Div(className="loading-animation", children=[
                                    html.Div(className="pulse")
                                ], style={'marginBottom': '0.2rem'}),
                                html.Div([
                                    html.Button("开始探索", id="start-explore-btn", className="start-button", n_clicks=0)
                                ], className="text-center mt-3"),
                                html.Div([
                                    html.Small("数据来源: Open-Meteo气象数据API", 
                                              style={'color': '#95a5a6', 'marginTop': '15px', 'fontFamily': 'SimHei'})
                                ], className="text-center")
                            ], className="welcome-screen", style={'padding': '40px 20px'})
                        ], width=12)
                    ])
                ],
                className="welcome-page",
                style={'background': background_style, 
                       'backgroundSize': 'cover',
                       'display': 'flex',
                       'alignItems': 'center',
                       'justifyContent': 'center'}
            ),
        
            html.Div(
                id='main-content-container',
                children=[
                    dbc.Row([
                        dbc.Col(html.H1("中国城市气候数据分析平台", 
                                       className="text-center p-2",
                                       style={
                                           'background': '#88d0ba',
                                           'color': '#1f2937',
                                           'fontSize': '1.5rem', 
                                           'padding': '1rem', 
                                           'borderRadius': '15px',
                                           'marginBottom': '1rem',
                                           'fontFamily': 'SimHei'
                                       }),
                               width=12)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            html.H4("选择城市:", className="mb-1", style={'fontSize': '1rem', 'fontFamily': 'SimHei'}),
                            dcc.Dropdown(
                                id='city-selector',
                                options=[{'label': k, 'value': k} for k in CITIES_DATA.keys()],
                                value="北京",
                                clearable=False,
                                style={'fontSize': '0.7rem', 'fontFamily': 'SimHei'}
                            ),
                            html.Br(),
                            html.H4("选择年份:", className="mb-1", style={'fontSize': '1rem', 'fontFamily': 'SimHei'}),
                            dcc.Dropdown(
                                id='year-selector',
                                options=[{'label': str(year), 'value': year} for year in [2024,2023,2022,2021]],
                                value=2024,
                                clearable=False,
                                style={'fontSize': '0.7rem', 'fontFamily': 'SimHei'}
                            ),
                            html.Br(),
                            dbc.Button("更新数据", id="fetch-data-btn", color="primary", className="w-100",
                                      style={'background': "#90beb0", 'color': '#1f2937', 'fontSize': '0.9rem', 'padding': '0.3rem', 'fontFamily': 'SimHei'}),
                            html.Br(), html.Br(),
                            dcc.Loading(
                                id="loading-data",
                                type="circle",
                                children=html.Div(id="data-status", style={'fontSize': '0.9rem', 'fontFamily': 'SimHei'}),
                                style={'backgroundColor': 'rgba(255, 255, 255, 0.8)', 'borderRadius': '12px'}
                            ),
                            html.Br(),
                            dcc.Graph(id='china-map', figure=china_map, style={'height': '640px'})
                        ], width=3, style={'paddingRight': '10px'}),
                        dbc.Col([
                            dcc.Tabs([
                                dcc.Tab(label='温度分析', children=[
                                    dbc.Row([
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='year-temp-plot', style={'height': '350px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4),
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='temp-decomposition-plot', style={'height': '350px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4),
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='radial-temp-plot', style={'height': '350px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4)
                                    ], className="mb-1"),
                                    dbc.Row([
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='raincloud-temp-plot', style={'height': '400px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4),
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='season-temp-bar', style={'height': '400px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4),
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='temp-sankey-plot', style={'height': '400px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4)
                                    ])
                                ]),
                                dcc.Tab(label='降水分析', children=[
                                    dbc.Row([
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='precipitation-histogram', style={'height': '360px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4),
                                        dbc.Col([
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='wind-rose-precipitation', style={'height': '180px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ]),
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='wind-rose-season', style={'height': '180px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ])
                                        ], width=4),
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='precipitation-ridge-plot', style={'height': '360px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4)
                                    ], className="mb-1"),
                                    dbc.Row([
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='temp-precip-heatmap', style={'height': '370px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4),
                                        dbc.Col([
                                            html.Div([
                                                html.H5("最大降水量过程动画", style={'textAlign': 'center', 'fontSize': '12px', 'color': 'white', 'fontFamily': 'SimHei'}),
                                                html.Div([
                                                    dcc.Slider(
                                                        id='precip-animation-slider',
                                                        min=0, max=30, step=1, value=0,
                                                        marks={i: str(i) for i in range(0, 31, 5)},
                                                        tooltip={"placement": "bottom", "always_visible": True}
                                                    )
                                                ], style={'marginBottom': '10px'}),
                                                html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='precip-animation-plot', style={'height': '292px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ])
                                            ])
                                        ], width=4),
                                        dbc.Col(html.Div(className="chart-border", children=[
                                            dcc.Graph(id='precipitation-contour', style={'height': '370px', 'width': '100%'}),
                                            html.Div(className="corner-top-right"),
                                            html.Div(className="corner-bottom-left"),
                                            html.Div(className="corner-bottom-right")
                                        ]), width=4)
                                    ])
                                ]),
                                dcc.Tab(label='风速分析', children=[
                                    dbc.Row([
                                        dbc.Col([
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='wind-plot', style={'height': '250px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ], className="mb-1"),
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='season-wind-bar', style={'height': '180px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ], className="mb-1"),
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='wind-radial-plot', style={'height': '300px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ])
                                        ], width=4),
                                        dbc.Col([
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='wind-temp-scatter', style={'height': '350px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ], className="mb-1"),
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='wind-vector-field', style={'height': '400px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ])
                                        ], width=4),
                                        dbc.Col([
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='temp-precip-wind-3d', style={'height': '360px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ], className="mb-1"),
                                            dbc.Row([
                                                dbc.Col(html.Div(className="chart-border", children=[
                                                    dcc.Graph(id='precip-wind-ridge', style={'height': '400px', 'width': '100%'}),
                                                    html.Div(className="corner-top-right"),
                                                    html.Div(className="corner-bottom-left"),
                                                    html.Div(className="corner-bottom-right")
                                                ]), width=12)
                                            ])
                                        ], width=4)
                                    ])
                                ]),
                                dcc.Tab(label='数据详情', children=[
                                    dbc.Row([
                                        dbc.Col(html.Div(id='data-table'), width=12)
                                    ])
                                ])
                            ], style={'fontSize': '0.8rem', 'fontFamily': 'SimHei'})
                        ], width=9)
                    ], className="flex-grow")
                ],
                className="main-page main-content-bg"
            )
        ], id='app-container', className="app-container slide-right")
    ], fluid=True, style={'fontSize': '0.9rem', 'padding': '0', 'overflow': 'hidden', 'height': '100vh', 'fontFamily': 'SimHei'})